import types
import unittest

import torch
import torch.nn as nn

import fit_capture as fc


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            self.down_proj.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0],
                                                      [0.0, 1.0, 0.0, 0.0]]))

    def forward(self, hidden):
        return self.down_proj(torch.cat([hidden, hidden], dim=-1))


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinyMLP()

    def forward(self, hidden):
        return self.mlp(hidden)


class TinyQwen(nn.Module):
    def __init__(self, nlayers=36, fail_layer=None, with_norm=True):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer() for _ in range(nlayers)])
        self.model.norm = nn.Identity() if with_norm else None
        self.embed = nn.Embedding(10, 2)
        with torch.no_grad():
            self.embed.weight.copy_(torch.arange(20, dtype=torch.float32).reshape(10, 2))
        self.lm_head = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.arange(6, dtype=torch.float32).reshape(3, 2) / 10.0)
        self.fail_layer = fail_layer

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        hidden = self.embed(input_ids)
        for i, layer in enumerate(self.model.layers):
            if self.fail_layer is not None and i == self.fail_layer:
                raise RuntimeError("invented layer failure")
            hidden = layer(hidden)
        hidden = self.model.norm(hidden)
        return types.SimpleNamespace(logits=self.lm_head(hidden))


CORRECT_HIDDEN = torch.tensor([[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]])
CORRECT_DOWN = torch.tensor([[[2.0, 3.0, 2.0, 3.0], [4.0, 5.0, 4.0, 5.0],
                              [6.0, 7.0, 6.0, 7.0]]])
INCORRECT_HIDDEN = torch.tensor([[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]])


def targets(model):
    out = [model.model.norm, model.lm_head]
    for layer in model.model.layers:
        out.extend((layer.mlp, layer.mlp.down_proj))
    return out


class T(unittest.TestCase):
    def assert_no_hooks(self, model):
        for module in targets(model):
            self.assertFalse(getattr(module, "_forward_hooks", {}))
            self.assertFalse(getattr(module, "_forward_pre_hooks", {}))

    def run_capture(self, observer, label, ids, positions):
        input_ids = torch.tensor([ids], dtype=torch.long)
        observer(label, input_ids, positions, "before")
        observer.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                       use_cache=False, return_dict=True)
        observer(label, input_ids, positions, "after")
        return input_ids

    def test_capture_keys_values_and_metadata(self):
        model = TinyQwen()
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        self.run_capture(observer, "CORRECT", [0, 1, 2, 3], [1, 2, 3])
        payload = observer.by_label["CORRECT"]
        tensors = payload["tensors"]
        expected = set()
        for i in range(36):
            expected.update((f"layer.{i}.mlp.in", f"layer.{i}.mlp.out",
                             f"layer.{i}.down.in"))
        expected.update(("norm.in", "norm.out", "lm_head.in"))
        self.assertEqual(set(tensors), expected)
        self.assertEqual(len(tensors), 111)
        for i in range(36):
            for key in (f"layer.{i}.mlp.in", f"layer.{i}.mlp.out"):
                self.assertTrue(torch.equal(tensors[key], CORRECT_HIDDEN))
            self.assertTrue(torch.equal(tensors[f"layer.{i}.down.in"], CORRECT_DOWN))
        for key in ("norm.in", "norm.out", "lm_head.in"):
            self.assertTrue(torch.equal(tensors[key], CORRECT_HIDDEN))
        self.assertEqual(payload["metadata"]["positions"], (1, 2, 3))
        self.assertEqual(payload["metadata"]["seq"], 4)
        self.assertEqual(payload["metadata"]["head"]["weight_shape"], (3, 2))
        self.assertEqual(payload["metadata"]["head"]["weight_dtype"], "torch.float32")
        self.assertEqual(payload["metadata"]["head"]["weight_device"], "cpu")
        observer.close()

    def test_two_labels_clone_isolation_and_no_mutation(self):
        model = TinyQwen()
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        correct_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        incorrect_ids = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        correct_input = correct_ids.clone()
        incorrect_input = incorrect_ids.clone()
        observer("CORRECT", correct_ids, [1, 2, 3], "before")
        model(input_ids=correct_ids, attention_mask=torch.ones_like(correct_ids),
              use_cache=False, return_dict=True)
        observer("CORRECT", correct_ids, [1, 2, 3], "after")
        observer("INCORRECT", incorrect_ids, [1, 2, 3, 4], "before")
        model(input_ids=incorrect_ids, attention_mask=torch.ones_like(incorrect_ids),
              use_cache=False, return_dict=True)
        observer("INCORRECT", incorrect_ids, [1, 2, 3, 4], "after")
        correct = observer.by_label["CORRECT"]["tensors"]["norm.in"]
        incorrect = observer.by_label["INCORRECT"]["tensors"]["norm.in"]
        self.assertEqual(tuple(correct.shape), (1, 3, 2))
        self.assertEqual(tuple(incorrect.shape), (1, 4, 2))
        self.assertTrue(torch.equal(correct, CORRECT_HIDDEN))
        self.assertTrue(torch.equal(incorrect, INCORRECT_HIDDEN))
        self.assertIsNot(correct, incorrect)
        self.assertNotEqual(correct.data_ptr(), incorrect.data_ptr())
        incorrect_before = incorrect.clone()
        correct[0, 0, 0] = 999.0
        self.assertTrue(torch.equal(incorrect, incorrect_before))
        for key, value in state.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value))
        self.assertTrue(torch.equal(correct_ids, correct_input))
        self.assertTrue(torch.equal(incorrect_ids, incorrect_input))
        observer.reset()
        self.assertEqual(observer.by_label, {})
        observer.close()
        observer.close()

    def test_missing_layers_norm_head_rejected(self):
        with self.assertRaises(ValueError):
            fc.FitCaptureObserver(TinyQwen(nlayers=35), require_cuda=False)
        with self.assertRaises(ValueError):
            fc.FitCaptureObserver(TinyQwen(with_norm=False), require_cuda=False)
        model = TinyQwen()
        model.model.layers[0].mlp.down_proj = None
        with self.assertRaises(ValueError):
            fc.FitCaptureObserver(model, require_cuda=False)

    def test_invalid_positions_and_inputs_before_hooks(self):
        model = TinyQwen()
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        for positions in ([1, 4], [True], [2, 1], []):
            with self.assertRaises(ValueError):
                observer("BAD", input_ids, positions, "before")
            self.assertFalse(observer.active)
            self.assert_no_hooks(model)
        with self.assertRaises(ValueError):
            observer("BAD", torch.tensor([[0, 1, 2, 3]], dtype=torch.bool),
                     [1], "before")
        self.assertFalse(observer.active)
        self.assert_no_hooks(model)
        observer.close()

    def test_duplicate_before_reset_and_close(self):
        model = TinyQwen()
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        observer("A", input_ids, [1, 2, 3], "before")
        with self.assertRaises(RuntimeError):
            observer("B", input_ids, [1, 2, 3], "before")
        with self.assertRaises(RuntimeError):
            observer.reset()
        observer.close()
        observer.close()
        self.assertFalse(observer.active)
        self.assert_no_hooks(model)

    def test_layer_failure_preserves_partial_and_cleans(self):
        model = TinyQwen(fail_layer=5)
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        observer("FAIL", input_ids, [1, 2, 3], "before")
        with self.assertRaises(RuntimeError):
            model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  use_cache=False, return_dict=True)
        with self.assertRaises(RuntimeError):
            observer("FAIL", input_ids, [1, 2, 3], "after")
        self.assertFalse(observer.active)
        self.assert_no_hooks(model)
        self.assertGreater(len(observer._captured), 0)
        self.assertLess(len(observer._captured), 111)

    def test_foreign_hooks_rejected_and_preserved(self):
        model = TinyQwen()
        foreign = model.model.norm.register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            fc.FitCaptureObserver(model, require_cuda=False)
        self.assertIn(foreign.id, model.model.norm._forward_hooks)
        foreign.remove()
        observer = fc.FitCaptureObserver(model, require_cuda=False)
        foreign2 = model.model.layers[0].mlp.register_forward_hook(lambda *args: None)
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        with self.assertRaises(ValueError):
            observer("A", input_ids, [1], "before")
        self.assertIn(foreign2.id, model.model.layers[0].mlp._forward_hooks)
        foreign2.remove()
        observer.close()

    def test_require_cuda_rejects_cpu_input_before_hooks(self):
        model = TinyQwen()
        observer = fc.FitCaptureObserver(model, require_cuda=True)
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        with self.assertRaises(ValueError):
            observer("A", input_ids, [1], "before")
        self.assertFalse(observer.active)
        self.assert_no_hooks(model)
        observer.close()


if __name__ == "__main__":
    unittest.main()
