"""Explicit forward-hook capture observer for the native Qwen judge model."""
import torch

LAYERS = 36
EXPECTED = LAYERS * 3 + 3


class FitCaptureObserver:
    def __init__(self, model, require_cuda=True):
        self.model = model
        self.require_cuda = bool(require_cuda)
        try:
            self.layers = list(model.model.layers)
            self.norm = model.model.norm
            self.head = model.lm_head
        except (AttributeError, TypeError) as exc:
            raise ValueError("model is missing required Qwen modules") from exc
        if len(self.layers) != LAYERS:
            raise ValueError(f"expected exactly {LAYERS} model.model.layers")
        if self.norm is None or self.head is None:
            raise ValueError("model is missing final norm or lm_head")
        for layer in self.layers:
            if (not hasattr(layer, "mlp") or not hasattr(layer.mlp, "down_proj")
                    or layer.mlp.down_proj is None):
                raise ValueError("every layer must have mlp.down_proj")
        self._targets = []
        for layer in self.layers:
            self._targets.extend((layer.mlp, layer.mlp.down_proj))
        self._targets.extend((self.norm, self.head))
        self._check_no_hooks()
        self.by_label = {}
        self._active = False
        self._handles = []
        self._captured = {}
        self._seen = set()
        self._metadata = {}
        self._label = None
        self._positions = ()
        self._seq = None
        self._index = None
        self._head_facts = None
        self._expected = self._expected_keys()

    @property
    def active(self):
        return self._active

    def _expected_keys(self):
        keys = set()
        for i in range(LAYERS):
            keys.update((f"layer.{i}.mlp.in", f"layer.{i}.mlp.out",
                         f"layer.{i}.down.in"))
        keys.update(("norm.in", "norm.out", "lm_head.in"))
        return keys

    def _check_no_hooks(self):
        for module in self._targets:
            for name in ("_forward_hooks", "_forward_pre_hooks",
                         "_backward_hooks", "_backward_pre_hooks"):
                if getattr(module, name, None):
                    raise ValueError("target module already has hooks")

    def __call__(self, label, input_ids, predictor_positions, phase):
        if phase == "before":
            return self._begin(label, input_ids, predictor_positions)
        if phase == "after":
            return self._end(label)
        raise ValueError("phase must be 'before' or 'after'")

    def _begin(self, label, input_ids, predictor_positions):
        if self._active:
            raise RuntimeError("capture is already active")
        if self._captured:
            raise RuntimeError("reset required before starting another item")
        if not isinstance(label, str) or not label:
            raise ValueError("label must be a nonempty string")
        if label in self.by_label:
            raise ValueError("label already captured")
        if (not torch.is_tensor(input_ids) or input_ids.dim() != 2
                or input_ids.shape[0] != 1 or input_ids.shape[1] < 1):
            raise ValueError("input_ids must have shape [1, seq]")
        if (input_ids.dtype == torch.bool or torch.is_floating_point(input_ids)
                or torch.is_complex(input_ids)):
            raise ValueError("input_ids must be an integer tensor")
        if self.require_cuda and not input_ids.is_cuda:
            raise ValueError("require_cuda input_ids must be CUDA resident")
        seq = int(input_ids.shape[1])
        positions = self._validate_positions(predictor_positions, seq)
        self._check_no_hooks()
        self._active = True
        self._label = label
        self._positions = tuple(positions)
        self._seq = seq
        self._index = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
        self._captured = {}
        self._seen = set()
        self._metadata = {}
        self._head_facts = None
        try:
            for i, layer in enumerate(self.layers):
                self._handles.append(layer.mlp.register_forward_pre_hook(
                    self._pre(f"layer.{i}.mlp.in")))
                self._handles.append(layer.mlp.register_forward_hook(
                    self._post(f"layer.{i}.mlp.out")))
                self._handles.append(layer.mlp.down_proj.register_forward_pre_hook(
                    self._pre(f"layer.{i}.down.in")))
            self._handles.append(self.norm.register_forward_pre_hook(self._pre("norm.in")))
            self._handles.append(self.norm.register_forward_hook(self._post("norm.out")))
            self._handles.append(self.head.register_forward_pre_hook(self._pre("lm_head.in")))
        except Exception:
            self._cleanup()
            raise

    def _validate_positions(self, positions, seq):
        if (isinstance(positions, (str, bytes))
                or not isinstance(positions, (list, tuple)) or not positions):
            raise ValueError("predictor_positions must be a nonempty list")
        out = []
        for position in positions:
            if (isinstance(position, bool) or not isinstance(position, int)
                    or position < 0 or position >= seq):
                raise ValueError("predictor position is invalid for input_ids")
            out.append(position)
        if any(left >= right for left, right in zip(out, out[1:])):
            raise ValueError("predictor_positions must be distinct and ascending")
        return out

    def _pre(self, key):
        def hook(module, args):
            if not args:
                raise RuntimeError("forward pre-hook received no input")
            self._capture(key, args[0])
        return hook

    def _post(self, key):
        def hook(module, args, output):
            self._capture(key, output)
        return hook

    def _capture(self, key, tensor):
        if not self._active:
            raise RuntimeError("capture hook fired while observer is inactive")
        if key in self._seen:
            raise RuntimeError(f"hook fired more than once: {key}")
        if not torch.is_tensor(tensor) or tensor.dim() != 3:
            raise ValueError("captured value must be a 3D tensor")
        if tensor.shape[0] != 1 or tensor.shape[1] != self._seq or tensor.shape[2] < 1:
            raise ValueError("captured tensor must have shape [1, seq, width]")
        if not torch.is_floating_point(tensor):
            raise ValueError("captured tensor must be floating point")
        if self.require_cuda and (not tensor.is_cuda or tensor.dtype != torch.bfloat16):
            raise ValueError("require_cuda captured tensors must be CUDA BF16")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("captured tensor contains nonfinite values")
        snapshot = tensor.detach().index_select(1, self._index).clone().cpu()
        if not bool(torch.isfinite(snapshot).all()):
            raise ValueError("captured snapshot contains nonfinite values")
        self._captured[key] = snapshot
        self._seen.add(key)
        self._metadata[key] = {"device": str(tensor.device), "dtype": str(tensor.dtype),
                               "full_shape": tuple(tensor.shape),
                               "positions": tuple(self._positions)}
        if key == "lm_head.in":
            weight = self.head.weight
            self._head_facts = {"weight_shape": tuple(weight.shape),
                                "weight_dtype": str(weight.dtype),
                                "weight_device": str(weight.device)}

    def _end(self, label):
        try:
            if not self._active:
                raise RuntimeError("capture is not active")
            if label != self._label:
                raise ValueError("after label does not match before label")
            missing = self._expected - self._seen
            if missing or len(self._captured) != EXPECTED:
                raise RuntimeError(f"missing captures: {sorted(missing)}")
            for key, snapshot in self._captured.items():
                if not bool(torch.isfinite(snapshot).all()):
                    raise ValueError(f"nonfinite captured snapshot: {key}")
            payload = {
                "label": label,
                "tensors": dict(self._captured),
                "metadata": {
                    "positions": tuple(self._positions),
                    "seq": self._seq,
                    "modules": dict(self._metadata),
                    "head": dict(self._head_facts or {}),
                },
            }
            self.by_label[label] = payload
            self._captured = {}
        finally:
            self._cleanup()

    def _cleanup(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._active = False

    def close(self):
        self._cleanup()

    def reset(self):
        if self._active:
            raise RuntimeError("cannot reset while capture is active")
        self.by_label.clear()
        self._captured = {}
        self._seen = set()
        self._metadata = {}
        self._label = None
        self._positions = ()
        self._seq = None
        self._index = None
        self._head_facts = None
