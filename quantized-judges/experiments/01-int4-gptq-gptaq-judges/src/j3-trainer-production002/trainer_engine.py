"""Shared strict-uninterrupted trainer engine with a CPU Toy provider.

One loop drives the frozen scorer, scale/Adam core and normal v1 journal.  The
provider only supplies actual model references, parents, bindings and identity;
it does not contain a second optimizer or state machine.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

import byte_export
import causal_score
import journal_controller as jc
import quant_linear
import scale_core as sc
import state_schema as schema
import state_storage as storage
import toy_causal
from toy_causal import ToyCausal

SIGMA = 12.155303389461697
REG_COEFF = 0.001
PROGRAMS = ("C_ADAM_0003", "A_COHERENCE_050")
ROWS = 1200


def _canonical(v):
    return schema._canonical(v)


def _sha(v):
    return schema._sha(v)


def _raw_sha(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bundle_sha(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).name.encode())
        h.update(Path(path).read_bytes())
    return h.hexdigest()


class ToyProvider:
    """Canonical 14-scale provider over the frozen ToyCausal source."""

    def __init__(self, model_dir, inputs_dir, program="C_ADAM_0003"):
        model_dir = Path(model_dir)
        inputs_dir = Path(inputs_dir)
        self.model_dir = model_dir
        self.inputs_dir = inputs_dir
        if program not in PROGRAMS:
            raise ValueError("Toy M1 program is not one of the two frozen IDs")
        self.program = program
        self.program_allowlist = PROGRAMS
        manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["scale_fields"] != 14 or manifest["scale_entries"] != 2304:
            raise ValueError("invented model scale count differs")
        self.model = ToyCausal(scale_divisor=32)
        self.device = torch.device("cpu")
        torch.set_num_threads(4)
        self.fields = {f["scale_name"]: f for f in manifest["fields"]}
        self.names = [f["scale_name"] for f in manifest["fields"]]
        self.toy_names = {f["scale_name"]: f["toy_name"] for f in manifest["fields"]}
        self.a, self.parent, self.bindings = {}, {}, {}
        for name in self.names:
            module = self._module(self.toy_names[name])
            if tuple(module.parent.shape) != tuple(self.fields[name]["shape"]):
                raise ValueError("toy parent shape differs from canonical field")
            if _raw_sha(module.parent) != self.fields[name]["parent_raw_sha256"]:
                raise ValueError("toy parent bytes differ from invented model manifest")
            self.a[name] = module.a
            self.parent[name] = module.parent
            self.bindings[name] = module.binding
        self.parent_np = {n: np.ascontiguousarray(
            self.parent[n].detach().cpu().numpy(), dtype="<f2") for n in self.names}
        self.immutable_sha256 = self.immutable_sha()
        self.parent_packet = load_file(str(model_dir / "parent-scales.safetensors"))
        if set(self.parent_packet) != set(self.names):
            raise ValueError("parent packet canonical names differ")
        for name in self.names:
            if self.parent_packet[name].tobytes() != self.parent_np[name].tobytes():
                raise ValueError("parent packet bytes differ from toy parent")
        rows = [json.loads(line) for line in (inputs_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(rows) != ROWS:
            raise ValueError("invented rows count differs")
        self.rows = {r["item_id"]: r for r in rows}
        schedule = json.loads((inputs_dir / "schedule.json").read_text(encoding="utf-8"))
        self.ordered = schedule["ordered_1200"]
        if len(self.ordered) != ROWS or len(set(self.ordered)) != ROWS:
            raise ValueError("ordered schedule differs")
        self.binding = {"CORRECT": [3, 7, 255], "INCORRECT": [5, 9, 12, 255]}
        self.teacher = 0.5
        self.bounds = {name: sc.make_bounds(self.parent[name]) for name in self.names}
        frozen = [Path(__file__), Path(causal_score.__file__), Path(sc.__file__),
                  Path(jc.__file__), Path(schema.__file__), Path(storage.__file__),
                  Path(byte_export.__file__), Path(toy_causal.__file__),
                  Path(quant_linear.__file__)]
        self.source_bundle_sha256 = _bundle_sha(frozen)
        self.numerical_spec_sha256 = _sha({"sigma": SIGMA, "reg_coeff": REG_COEFF,
                                           "programs": list(PROGRAMS), "teacher": 0.5,
                                           "schedule_sha256": schema._schedule_sha(self.ordered)[0]})
        self.runtime_profile_sha256 = _sha({"torch": torch.__version__,
                                            "threads": 4, "device": "cpu",
                                            "forward": "bf16", "latent": "fp32"})
        self.parent_model_sha256 = _file_sha(model_dir / "model.safetensors")
        self.filemap_sha256 = _file_sha(model_dir / "manifest.json")
        self.parent_packet_sha256 = _file_sha(model_dir / "parent-scales.safetensors")
        self.fit_targets_sha256 = _file_sha(inputs_dir / "rows.jsonl")
        self.endpoint_proof_sha256 = _sha({n: {k: _raw_sha(v) for k, v in self.bounds[n].items()}
                                           for n in self.names})
        self.bounds_np = {n: {k: np.ascontiguousarray(
            v.detach().cpu().numpy(),
            dtype=("<f2" if k in ("L16", "U16") else "<f4"))
            for k, v in self.bounds[n].items()} for n in self.names}
        self.context = self._context(manifest)
        zeros = {}
        for name in self.names:
            shape = tuple(self.fields[name]["shape"])
            zeros[f"a::{name}"] = np.zeros(shape, dtype="<f4")
            zeros[f"m::{name}"] = np.zeros(shape, dtype="<f4")
            zeros[f"v::{name}"] = np.zeros(shape, dtype="<f4")
        st = schema.validate_state(zeros, expected_schema={k: tuple(v) for k, v in self.context["state_schema"].items()}, initial=True)
        self.init_state_hash = st["state_digest"]
        self.init = {"run_id": "invented-trainer-run", "trial_id": "invented-trainer-trial",
                     "claim": "0" * 64, "program": self.program,
                     "initial_state_hash": self.init_state_hash,
                     "schedule_ids": list(self.ordered),
                     "schedule_sha256": schema._schedule_sha(self.ordered)[0]}

    def _module(self, toy_name):
        parts = toy_name.split(".")
        obj = self.model
        for part in parts:
            obj = getattr(obj, part)
        return obj

    def _context(self, manifest):
        state_schema = {}
        parent_hashes = {}
        bound_hashes = {}
        for name in self.names:
            shape = list(self.fields[name]["shape"])
            for prefix in ("a", "m", "v"):
                state_schema[f"{prefix}::{name}"] = shape
                parent_hashes[f"{prefix}::{name}"] = _raw_sha(self.parent[name])
                bound_hashes[f"{prefix}::{name}"] = {k: _raw_sha(v)
                                                     for k, v in self.bounds[name].items()}
        bindings = {
            "parent_model": self.parent_model_sha256,
            "model_filemap": self.filemap_sha256,
            "packed_frozen": self.parent_packet_sha256,
            "bounds_packet": self.parent_packet_sha256,
            "bounds_payload": self.parent_packet_sha256,
            "endpoint_proof": self.endpoint_proof_sha256,
            "schedule": schema._schedule_sha(self.ordered)[0],
            "fit_targets": self.fit_targets_sha256,
            "code_bundle": self.source_bundle_sha256,
            "runtime_profile": self.runtime_profile_sha256,
            "numerical_spec": self.numerical_spec_sha256,
        }
        return {"schema": "j3-state-storage-context-v1", "version": 1,
                "run_id": self.init["run_id"] if hasattr(self, "init") else "invented-trainer-run",
                "trial_id": "invented-trainer-trial", "program": self.program,
                "state_schema": state_schema, "bindings": bindings,
                "parent_raw_hashes": parent_hashes, "bound_raw_hashes": bound_hashes}

    def arrays(self):
        arrays = {}
        for name in self.names:
            arrays[f"a::{name}"] = np.ascontiguousarray(
                self.a[name].detach().cpu().numpy(), dtype="<f4")
            arrays[f"m::{name}"] = np.ascontiguousarray(
                self.m[f"m::{name}"].detach().cpu().numpy(), dtype="<f4")
            arrays[f"v::{name}"] = np.ascontiguousarray(
                self.v[f"v::{name}"].detach().cpu().numpy(), dtype="<f4")
        return arrays

    def init_state(self):
        self.m = {f"m::{n}": torch.zeros_like(self.a[n]) for n in self.names}
        self.v = {f"v::{n}": torch.zeros_like(self.a[n]) for n in self.names}
        self.last_packet = {n: self.parent[n].detach().clone() for n in self.names}

    def stored(self):
        return {n: sc.stored_scale_export(self.parent[n], self.a[n], self.bindings[n]) for n in self.names}

    def layer_calls(self):
        return [layer.calls for layer in self.model.layers]

    def immutable_sha(self):
        h = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            if name.endswith(".a"):
                continue
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def verify_live(self):
        if self.immutable_sha() != self.immutable_sha256:
            raise ValueError("immutable non-a model tensors changed")
        for name in self.names:
            module = self._module(self.toy_names[name])
            if module.a is not self.a[name]:
                raise ValueError("live a Parameter identity changed")
            if _raw_sha(module.parent) != self.fields[name]["parent_raw_sha256"]:
                raise ValueError("immutable parent bytes changed")
            if module.binding != self.bindings[name]:
                raise ValueError("trusted binding changed")


class Trainer:
    def __init__(self, provider, root, allowed_root):
        self.p = provider
        self.root = Path(root)
        self.allowed = Path(allowed_root)
        self.ctl = None
        self.rows_done = 0
        self._created = False
        self._finalized = False
        self._terminal = False

    def create(self, parent_packet_path):
        if self._created:
            raise ValueError("trainer root already started; restart is forbidden")
        self._created = True
        self.p.init_state()
        receipt = {"state_digest": self.p.init_state_hash,
                   "grads": {f"a::{n}": None for n in self.p.names}}
        self.ctl, _ = jc.JournalController.create(
            self.root, self.allowed, self.p.context, self.p.init,
            self.p.parent_np, self.p.bounds_np,
            parent_packet_path, receipt)
        return self.ctl

    def _write_work(self, receipt):
        d = self.root / "work"
        d.mkdir(exist_ok=True)
        path = d / f"{receipt['update']:03d}-{receipt['microbatch']:d}.json"
        raw = _canonical(receipt)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return path

    def _verify_work(self):
        records = jc._read_journal(self.root / "journal.frames")[1]
        by_seq = {r["seq"]: r for r in records}
        files = sorted((self.root / "work").glob("*.json"))
        if len(files) != 2048:
            raise ValueError("observed-work receipt count is not 2048")
        seen = set()
        done_by_key = {(r["update"], r["microbatch"]): r for r in records
                       if r.get("kind") == "BACKWARD_DONE"}
        total_fwd = total_rec = total_tokens = 0
        for path in files:
            r = json.loads(path.read_text(encoding="utf-8"))
            key = (r["update"], r["microbatch"])
            if key in seen:
                raise ValueError("duplicate observed-work receipt")
            seen.add(key)
            rec = by_seq.get(r["backward_start_seq"])
            if (rec is None or rec.get("kind") != "BACKWARD_START"
                    or _sha(rec) != r["backward_start_sha256"]
                    or rec["update"] != r["update"] or rec["microbatch"] != r["microbatch"]
                    or rec["item_id"] != r["item_id"]):
                raise ValueError("observed-work receipt does not join BACKWARD_START")
            if r["phase"] != "COMPLETED" or r["suffix_callbacks"] != 2:
                raise ValueError("observed-work receipt is not completed")
            done = done_by_key.get(key)
            if done is None or done["item_id"] != r["item_id"]:
                raise ValueError("observed-work receipt lacks matching DONE identity")
            if (sum(r["forward_calls"]) != r["forward_total"]
                    or sum(r["recompute_calls"]) != r["recompute_total"]):
                raise ValueError("observed-work totals differ")
            if any(v != 2 for v in r["forward_calls"]) or any(v != 2 for v in r["recompute_calls"]):
                raise ValueError("observed per-layer work differs from two+two")
            total_fwd += r["forward_total"]
            total_rec += r["recompute_total"]
            total_tokens += r["suffix_tokens"]
        done = [r for r in records if r.get("kind") == "BACKWARD_DONE"]
        if len(done) != 2048:
            raise ValueError("DONE count is not 2048")
        return {"receipts": 2048, "forward_total": total_fwd,
                "recompute_total": total_rec, "suffix_tokens": total_tokens,
                "receipts_sha256": _bundle_sha(files)}

    def _digest_grads(self):
        h = hashlib.sha256()
        for name in sorted(self.p.names):
            g = self.p.a[name].grad
            if g is None:
                raise ValueError("missing actual gradient")
            h.update(name.encode())
            h.update(g.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def update(self, update, program):
        if self._terminal:
            raise ValueError("trainer is terminal after a failed update; no retry")
        try:
            return self._update_impl(update, program)
        except BaseException:
            self._terminal = True
            raise

    def _update_impl(self, update, program):
        if program not in getattr(self.p, "program_allowlist", PROGRAMS):
            raise ValueError("program is not closed for this provider")
        if program != self.p.program:
            raise ValueError("program changed mid-trajectory")
        ctl = self.ctl
        self.p.verify_live()
        prev_hash = self.p.init_state_hash if update == 1 else self._last_hash
        live = schema.validate_state(
            self.p.arrays(), expected_schema={k: tuple(v) for k, v in self.p.context["state_schema"].items()},
            initial=(update == 1))
        if live["state_digest"] != prev_hash:
            raise ValueError("live a/m/v digest differs from previous committed state")
        offset = 8 * (update - 1)
        positions = list(range(offset, offset + 8))
        ids = [self.p.ordered[(offset + j) % ROWS] for j in range(8)]
        current = self.p.stored()
        for name in self.p.names:
            if (current[name].detach().cpu().numpy().tobytes()
                    != self.p.last_packet[name].detach().cpu().numpy().tobytes()):
                raise ValueError("stored scale differs from previous committed packet")
        ctl.begin(update, prev_hash, offset, offset % ROWS, positions, ids)
        for micro in range(8):
            item_id = ids[micro]
            row = self.p.rows[item_id]
            ctl.forward_start(update, micro, positions[micro], item_id, 0)
            before = self.p.layer_calls()
            events = []
            def callback(phase, **kw):
                events.append({"phase": phase, **kw})
            with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                score = causal_score.score_causal(self.p.model, row["prompt_ids"],
                                                  self.p.binding, device=self.p.device,
                                                  callback=callback, checkpoint=True)
                loss = causal_score.margin_loss(score["margin"], row["teacher_margin"],
                                                sigma=SIGMA) / 8.0
                after_forward = self.p.layer_calls()
                bs = ctl.backward_start(update, micro, positions[micro], item_id)
                loss.backward()
            after = self.p.layer_calls()
            if self.p.device.type == "cuda":
                torch.cuda.synchronize(self.p.device)
            finite = all(torch.all(torch.isfinite(self.p.a[n].grad)).item()
                         for n in self.p.names)
            if not finite:
                raise ValueError("nonfinite actual gradient")
            forward_calls = [a - b for a, b in zip(after_forward, before)]
            recompute = [a - b for a, b in zip(after, after_forward)]
            if any(v != 2 for v in forward_calls) or any(v != 2 for v in recompute):
                raise ValueError(f"observed forward/recompute layer work differs: {forward_calls} {recompute}")
            successful = [e for e in events if e.get("phase") == "after" and e.get("success")]
            befores = [e for e in events if e.get("phase") == "before"]
            if len(successful) != 2 or len(befores) != 2:
                raise ValueError("frozen scorer did not complete exactly two suffix callbacks")
            receipt = {
                "schema": "j3-trainer-observed-work-v1",
                "update": update, "microbatch": micro, "position": positions[micro],
                "item_id": item_id, "run_id": self.p.init["run_id"],
                "source_bundle_sha256": self.p.source_bundle_sha256,
                "backward_start_seq": bs["seq"], "backward_start_sha256": _sha(bs),
                "layer_count": len(before), "forward_calls": forward_calls,
                "recompute_calls": recompute,
                "forward_total": sum(forward_calls),
                "recompute_total": sum(recompute),
                "suffix_callbacks": len(successful),
                "suffix_tokens": sum(e["input_token_count"] for e in befores),
                "suffix_positions": sum(e["position_count"] for e in befores),
                "suffix_input_sha256": [e["input_sha"] for e in befores],
                "planned": {"forward_calls_per_layer": 2, "recompute_calls_per_layer": 2},
                "phase": "COMPLETED",
            }
            self._write_work(receipt)
            ctl.backward_done(update, micro, positions[micro], item_id, True, True)
            self.rows_done += 1
        data_digest = self._digest_grads()
        ctl.regularizer_start(update)
        named_stored = {n: sc.ste_stored_scale(self.p.parent[n], self.p.a[n], self.p.bindings[n])
                        for n in self.p.names}
        reg = sc.regularizer(named_stored, {n: self.p.parent[n] for n in self.p.names})
        (REG_COEFF * reg).backward()
        if self.p.device.type == "cuda":
            torch.cuda.synchronize(self.p.device)
        if not bool(torch.isfinite(reg)) or not bool(torch.all(torch.isfinite(reg))):
            raise ValueError("nonfinite actual regularizer")
        if any(self.p.a[n].grad is None or not bool(torch.all(torch.isfinite(self.p.a[n].grad)))
               for n in self.p.names):
            raise ValueError("nonfinite accumulated gradient after regularizer")
        ctl.regularizer_done(update)
        ctl.step_start(update)
        named_g = {n: self.p.a[n].grad for n in self.p.names}
        named_m = {n: self.p.m[f"m::{n}"] for n in self.p.names}
        named_v = {n: self.p.v[f"v::{n}"] for n in self.p.names}
        out = sc.adam_coherence_step({n: self.p.a[n].detach() for n in self.p.names},
                                     named_m, named_v, named_g, update, program, self.p.bounds)
        with torch.no_grad():
            for n in self.p.names:
                self.p.a[n].copy_(out["a"][n])
                self.p.m[f"m::{n}"] = out["m"][n]
                self.p.v[f"v::{n}"] = out["v"][n]
                self.p.a[n].grad = None
        arrays = self.p.arrays()
        st = schema.validate_state(arrays, expected_schema={k: tuple(v) for k, v in self.p.context["state_schema"].items()})
        packet = self.p.stored()
        packet_path = self.root / "incoming" / f"u{update:03d}.safetensors"
        packet_path.parent.mkdir(exist_ok=True)
        save_file({n: v.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
                   for n, v in packet.items()}, str(packet_path))
        ctl.step_done(update, st["state_digest"], storage._sha_file(packet_path))
        receipt = ctl.publish_and_commit(update, arrays, packet_path,
                                         {"state_digest": st["state_digest"],
                                          "grads": {k: None for k in self.p.context["state_schema"]
                                                    if k.startswith("a::")}})
        self._last_hash = st["state_digest"]
        self.p.last_packet = {n: packet[n].detach().clone() for n in self.p.names}
        return {"update": update, "state_digest": st["state_digest"],
                "data_grad_digest": data_digest, "rows_done": self.rows_done,
                "packet_sha256": storage._sha_file(packet_path), **receipt}

    def export(self, *args, **kwargs):
        raise ValueError("export refused: strict uninterrupted full256 normal proof not present")

    def finalize(self, output_path):
        if self._terminal:
            raise ValueError("terminal trainer cannot finalize")
        if not self._created or self.rows_done != 2048:
            raise ValueError("finalization requires one complete 2048-row trajectory")
        if self.ctl.inspect()["committed"] != 256:
            raise ValueError("finalization requires 256 committed updates")
        proof = self.ctl.final_proof()
        work = self._verify_work()
        snap = storage.read_snapshot(self.root, 256, self.p.parent_np, self.p.bounds_np)
        live = self.p.arrays()
        for key, value in live.items():
            if snap["arrays"][key].tobytes() != value.tobytes():
                raise ValueError("final live a/m/v differs from published snapshot")
        packet = self.p.stored()
        manifest = json.loads((self.root / "published" / "256.manifest.json").read_text())
        packet_path = storage._safe_relative(self.root, manifest["paths"]["stored_scales"])
        if _file_sha(packet_path) != manifest["s16_packet_sha256"]:
            raise ValueError("final stored packet file differs")
        if proof["final_state_digest"] != snap["state_digest"]:
            raise ValueError("final proof state digest differs")
        if proof["final_s16_packet_sha256"] != manifest["s16_packet_sha256"]:
            raise ValueError("final proof packet digest differs")
        published_packet = load_file(str(packet_path))
        for name in self.p.names:
            if packet[name].detach().cpu().numpy().tobytes() != published_packet[name].tobytes():
                raise ValueError("final live packet differs from published packet")
        receipt = byte_export.patch_scales(
            self.p.model_dir / "model.safetensors", packet_path, Path(output_path),
            self.p.parent_model_sha256, manifest["s16_packet_sha256"],
            self.p.names, self.allowed)
        self._finalized = True
        return {"proof": proof, "export": receipt, "observed_work": work,
                "output": str(output_path)}

    def run(self, program, updates):
        if not isinstance(updates, int) or not 1 <= updates <= 256:
            raise ValueError("updates must be an integer in 1..256")
        self._last_hash = self.p.init_state_hash
        out = []
        for u in range(1, updates + 1):
            out.append(self.update(u, program))
        return {"program": program, "updates": updates, "rows_done": self.rows_done,
                "last_state_hash": self._last_hash, "results": out,
                "status": "PARTIAL_STRICT_UNINTERRUPTED", "ready_for_fit": False,
                "full256": updates == 256 and self.rows_done == 2048}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--program", required=True, choices=PROGRAMS)
    parser.add_argument("--root", required=True)
    parser.add_argument("--allowed", required=True)
    parser.add_argument("--updates", type=int, default=256)
    parser.add_argument("--output")
    parser.add_argument("--model-dir")
    parser.add_argument("--inputs-dir")
    args = parser.parse_args(argv)
    if not isinstance(args.updates, int) or not 1 <= args.updates <= 256:
        raise ValueError("updates must be an integer in 1..256")
    if args.updates == 256 and not args.output:
        raise ValueError("full256 run requires --output before any run root is created")
    root = Path(args.root)
    if root.exists() or root.is_symlink():
        raise ValueError("trial root already exists; restart is forbidden")
    allowed = Path(args.allowed)
    if allowed.is_symlink() or not allowed.is_dir():
        raise ValueError("allowed output root must be an existing real directory")
    base = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parent.parent))
    model_dir = Path(args.model_dir) if args.model_dir else base / "refs" / "j3-trainer-invented-model009b"
    inputs_dir = Path(args.inputs_dir) if args.inputs_dir else base / "refs" / "j3-trainer-invented009"
    provider = ToyProvider(model_dir, inputs_dir, program=args.program)
    trainer = Trainer(provider, args.root, args.allowed)
    trainer.create(provider.model_dir / "parent-scales.safetensors")
    result = trainer.run(args.program, args.updates)
    if args.updates == 256:
        if not args.output:
            raise ValueError("full256 run requires --output")
        result["final"] = trainer.finalize(args.output)
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
