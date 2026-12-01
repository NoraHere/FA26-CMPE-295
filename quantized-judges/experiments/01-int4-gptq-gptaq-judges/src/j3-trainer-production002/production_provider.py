"""Production adapter for the frozen J3 surrogate and actual FIT-target schema.

This module is deliberately not exercised with a real checkpoint in CPU tests.
It hardpins the frozen loader; tests use pure schema/preflight helpers and
denied-loader assertions.  No recovery/composite code is imported.
"""
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch

import causal_score
import journal_controller as jc
import quant_linear
import scale_core as sc
import state_schema as schema
import state_storage as storage
import sys
ALLOCATED_ROOT = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parent.parent)) / "j3-allocated-loader003"
if str(ALLOCATED_ROOT) not in sys.path:
    sys.path.insert(0, str(ALLOCATED_ROOT))
import allocated_surrogate as surrogate
import allocation_guard as allocation

ACTUAL_FIT_SHA = "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84"
FIT_KIND = "FROZEN_ALL1200_FIT_TEACHER_TARGETS_NO_GOLD_FIELDS"
CORRECT = [52320, 44840, 151645]
INCORRECT = [38439, 868, 44840, 151645]
SIGMA = 12.155303389461697
PRODUCTION_PROGRAMS = ("C_ADAM_0001", "C_ADAM_0003", "C_ADAM_0010",
                       "A_COHERENCE_025", "A_COHERENCE_050", "A_COHERENCE_075")
SCALE_COUNT = 252
SCALE_ENTRIES = 21_676_032
COUNTS = {"source_tensors": 1190, "frozen_biases": 108,
          "nonquant_bf16_tensors": 182, "quantized_modules": 252}
LAYERS = 36
CODE_ROOT = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parent.parent))
SOURCE_CONTRACT = CODE_ROOT / "refs" / "j3-loader-input-schema001" / "source-contract.json"
BOUNDS_PACKET_META = CODE_ROOT / "refs" / "j3-loader-input-schema001" / "bounds-packet.json"
ACTUAL_PLAN_SHA = "7388a833d11e73e4da31be7af1b35f22dbe89908db57c00ca12243c49ffe94b9"
SCHEDULE_SHA = "66e9b218a36c11b2ea5c3c69f42169bf2aaf2e07f2b68b2b1271b4a8648bb215"
PLAN_KEYS = {"kind", "astra_spec_sha256", "fit_targets_sha256", "parent", "parent_model_filemap",
             "parent_export_record_sha256", "parent_tensor_proof_sha256", "schedule_ids",
             "schedule_sha256", "schedule_serialization", "ordered_fit_ids",
             "qualification_repeat_ids", "qualification_repeat_selection",
             "zero_update_qualification_contexts", "zero_update_qualification_token_logprobs",
             "new_native_repeat_teacher_path_forwards", "surrogate_repeat_path_forwards",
             "effective_batch", "updates_per_trial", "gradient_example_ceiling_per_trial",
             "trials", "fit_only", "CONF_calls",
             "candidate_native_outcomes_must_wait_for_all_six_final_manifests_or_failure_receipts"}


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hex(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{64}", v))


def _sha(v):
    return schema._sha(v)


def _raw_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def validate_fit_document(doc, expected_sha=None):
    """Pure schema validator; production passes the hardpinned actual SHA."""
    if not isinstance(doc, dict) or doc.get("kind") != FIT_KIND:
        raise ValueError("FIT kind differs")
    required = {"kind", "binding", "sigma", "teacher_score_file_sha256",
                "parent_score_file_sha256", "development_items_sha256",
                "source_order", "training_schedule_selected", "rows"}
    if set(doc) != required:
        raise ValueError("FIT top-level fields differ")
    if not isinstance(doc["source_order"], str) or not doc["source_order"]:
        raise ValueError("FIT source_order invalid")
    if doc["training_schedule_selected"] is not False:
        raise ValueError("FIT target must precede schedule selection")
    if doc["binding"] != {"CORRECT": CORRECT, "INCORRECT": INCORRECT}:
        raise ValueError("FIT continuation binding differs")
    if doc["sigma"] != SIGMA:
        raise ValueError("FIT sigma differs")
    for key in ("teacher_score_file_sha256", "parent_score_file_sha256",
                "development_items_sha256"):
        if not _hex(doc[key]):
            raise ValueError(f"FIT {key} invalid")
    rows = doc["rows"]
    if not isinstance(rows, list) or len(rows) != 1200:
        raise ValueError("FIT rows must be 1200")
    seen, groups = set(), {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("FIT row must be object")
        rk = {"item_id", "problem_id", "variant_index", "input_ids",
              "prompt_sha256", "token_sha256", "teacher_margin",
              "teacher_logprobs", "parent_WIKI_frozen_native_teacher_margin"}
        if set(row) != rk:
            raise ValueError("FIT row fields differ")
        pid, iid, variant = row["problem_id"], row["item_id"], row["variant_index"]
        if not isinstance(pid, str) or not pid:
            raise ValueError("FIT problem_id invalid")
        if "invented-j3" in pid or "invented-j3" in iid:
            raise ValueError("invented namespace is forbidden in production FIT")
        if not isinstance(iid, str) or iid != f"{pid}|v{variant}":
            raise ValueError("FIT item identity differs")
        if type(variant) is not int or not 1 <= variant <= 6:
            raise ValueError("FIT variant index differs")
        if iid in seen:
            raise ValueError("duplicate FIT item")
        seen.add(iid)
        groups.setdefault(pid, []).append(variant)
        if (not isinstance(row["input_ids"], list) or not row["input_ids"]
                or any(type(t) is not int or t < 0 for t in row["input_ids"])):
            raise ValueError("FIT input_ids invalid")
        compact = json.dumps(row["input_ids"], separators=(",", ":")).encode()
        if hashlib.sha256(compact).hexdigest() != row["token_sha256"]:
            raise ValueError("FIT token hash differs from compact input_ids")
        for key in ("prompt_sha256", "token_sha256"):
            if not _hex(row[key]):
                raise ValueError(f"FIT {key} invalid")
        if not _finite_number(row["teacher_margin"]):
            raise ValueError("FIT teacher_margin invalid")
        if not _finite_number(row["parent_WIKI_frozen_native_teacher_margin"]):
            raise ValueError("FIT WIKI margin invalid")
        logs = row["teacher_logprobs"]
        if not isinstance(logs, dict) or set(logs) != {"CORRECT", "INCORRECT"}:
            raise ValueError("FIT teacher_logprobs fields differ")
        sums = {}
        for name, ids in (("CORRECT", CORRECT), ("INCORRECT", INCORRECT)):
            vals = logs[name]
            if (not isinstance(vals, list) or len(vals) != len(ids)
                    or any(not _finite_number(v) for v in vals)):
                raise ValueError(f"FIT {name} logprobs invalid")
            sums[name] = math.fsum(vals)
        if row["teacher_margin"] != sums["CORRECT"] - sums["INCORRECT"]:
            raise ValueError("FIT teacher margin differs from exact logprob sums")
        if any(t >= 151936 for t in row["input_ids"]):
            raise ValueError("FIT input token outside vocabulary")
    if len(groups) != 200 or any(sorted(v) != [1, 2, 3, 4, 5, 6] for v in groups.values()):
        raise ValueError("FIT must contain 200 complete six-variant groups")
    if expected_sha is not None and expected_sha != ACTUAL_FIT_SHA:
        raise ValueError("production FIT SHA is not the hardpinned actual file")
    return {"rows": rows, "groups": len(groups), "items": len(seen)}


def load_fit(path, require_actual=True):
    actual = _file_sha(path)
    if require_actual and actual != ACTUAL_FIT_SHA:
        raise ValueError("FIT file SHA differs from the hardpinned actual file")
    return validate_fit_document(json.loads(Path(path).read_text(encoding="utf-8")),
                                 actual if require_actual else None)


def load_plan(path, require_actual=True):
    actual = _file_sha(path)
    if require_actual and actual != ACTUAL_PLAN_SHA:
        raise ValueError("production plan SHA differs from frozen actual plan")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(doc) != PLAN_KEYS:
        raise ValueError("production plan fields differ")
    if len(doc["ordered_fit_ids"]) != 1200 or len(set(doc["ordered_fit_ids"])) != 1200:
        raise ValueError("production ordered_fit_ids differ")
    if len(doc["schedule_ids"]) != 2048:
        raise ValueError("production schedule_ids differ")
    if doc["schedule_sha256"] != SCHEDULE_SHA:
        raise ValueError("production schedule SHA differs")
    if doc["fit_targets_sha256"] != ACTUAL_FIT_SHA:
        raise ValueError("production fit_targets_sha256 differs")
    trials = doc["trials"]
    if not isinstance(trials, list) or len(trials) != 6:
        raise ValueError("production trial set must be six")
    ids = []
    for trial in trials:
        if not isinstance(trial, dict) or set(trial) != {"id", "family", "lr", "alpha"}:
            raise ValueError("production trial fields differ")
        if trial["id"] not in PRODUCTION_PROGRAMS or trial["id"] in ids:
            raise ValueError("production trial ID differs")
        ids.append(trial["id"])
        lr, alpha = sc.PROGRAMS[trial["id"]]
        if trial["lr"] != lr or trial["alpha"] != alpha:
            raise ValueError("production trial hyperparameters differ")
        expected_family = ("conventional" if trial["id"].startswith("C_ADAM_")
                           else "agent")
        if trial["family"] != expected_family:
            raise ValueError("production trial family differs")
    if set(ids) != set(PRODUCTION_PROGRAMS):
        raise ValueError("production trial closure differs")
    if doc["fit_only"] is not True or doc["CONF_calls"] != 0:
        raise ValueError("production plan fit-only flags differ")
    return doc


def validate_plan_join(fit, plan):
    """Rows stay in source order; make_schedule derives the training order."""
    schedule = sc.make_schedule(fit["rows"])
    if schedule["ordered"] != plan["ordered_fit_ids"]:
        raise ValueError("plan ordered_fit_ids differ from frozen make_schedule")
    if schedule["schedule_ids"] != plan["schedule_ids"]:
        raise ValueError("plan expanded schedule differs")
    if schedule["sha256"] != plan["schedule_sha256"]:
        raise ValueError("plan schedule SHA differs")
    return schedule


def _helper_hashes():
    paths = [Path(__file__), Path(__file__).parent / "trainer_engine.py",
             Path(causal_score.__file__), Path(sc.__file__),
             Path(jc.__file__), Path(schema.__file__), Path(storage.__file__),
             Path(quant_linear.__file__), Path(surrogate.__file__),
             Path(allocation.__file__)]
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


class ProductionAdapter:
    """Same provider interface as ToyProvider, over one verified loader result."""

    def __init__(self, loaded, program, fit, plan, run_id, trial_id, device="cuda:0",
                 parent_dir=None, expected_scales=SCALE_COUNT, expected_entries=SCALE_ENTRIES,
                 expected_counts=COUNTS, expected_layers=LAYERS):
        if program not in PRODUCTION_PROGRAMS:
            raise ValueError("production program is not closed")
        self.model = loaded["model"]
        self.device = torch.device(device)
        self.names = _scale_names(loaded, expected_scales, expected_entries,
                                  expected_counts, expected_layers)
        self.a = loaded["a"]
        self.parent = loaded["parent"]
        self.bindings = {n: self.model.get_submodule(n[:-7]).binding for n in self.names}
        self.bounds = loaded["bounds"]
        self.rows = {}
        for r in fit["rows"]:
            mapped = dict(r)
            mapped["prompt_ids"] = list(r["input_ids"])
            self.rows[r["item_id"]] = mapped
        self.ordered = list(plan["ordered_fit_ids"])
        self.binding = {"CORRECT": list(CORRECT), "INCORRECT": list(INCORRECT)}
        self.program = program
        self.program_allowlist = PRODUCTION_PROGRAMS
        self.run_id = run_id
        self.trial_id = trial_id
        self.model_dir = Path(parent_dir) if parent_dir is not None else Path(__file__).resolve().parent
        self.source_bundle_sha256 = _helper_hashes()
        self.parent_np = {n: np.ascontiguousarray(self.parent[n].detach().cpu().numpy(), dtype="<f2")
                          for n in self.names}
        self.bounds_np = {n: {k: np.ascontiguousarray(v.detach().cpu().numpy(),
                                                       dtype=("<f2" if k in ("L16", "U16") else "<f4"))
                              for k, v in self.bounds[n].items()} for n in self.names}
        contract = json.loads(SOURCE_CONTRACT.read_text(encoding="utf-8"))
        self.parent_model_sha256 = contract["parent_model_sha256"]
        self.counts = dict(loaded["counts"])
        self._parent_raw = {n: _raw_sha(self.parent[n]) for n in self.names}
        self._binding_raw = {n: {k: _raw_sha(v) for k, v in self.bounds[n].items()}
                             for n in self.names}
        self._immutable_sha256 = self.immutable_sha()
        self._state = None
        self._counters = [0] * expected_layers
        for i, layer in enumerate(self.model.model.layers):
            layer.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def hook(module, inputs, output):
            self._counters[i] += 1
        return hook

    def _ensure_state(self):
        if self._state is not None:
            return
        self.m = {f"m::{n}": torch.zeros_like(self.a[n]) for n in self.names}
        self.v = {f"v::{n}": torch.zeros_like(self.a[n]) for n in self.names}
        self.last_packet = {n: self.parent[n].detach().clone() for n in self.names}
        self.context = self._context()
        zeros = {}
        for n in self.names:
            shape = tuple(self.parent[n].shape)
            zeros[f"a::{n}"] = np.zeros(shape, dtype="<f4")
            zeros[f"m::{n}"] = np.zeros(shape, dtype="<f4")
            zeros[f"v::{n}"] = np.zeros(shape, dtype="<f4")
        st = schema.validate_state(zeros, expected_schema={k: tuple(v) for k, v in self.context["state_schema"].items()}, initial=True)
        self.init_state_hash = st["state_digest"]
        self.init = {"run_id": self.run_id, "trial_id": self.trial_id, "claim": "0" * 64,
                     "program": self.program, "initial_state_hash": st["state_digest"],
                     "schedule_ids": list(self.ordered),
                     "schedule_sha256": schema._schedule_sha(self.ordered)[0]}
        self._state = True

    def _context(self):
        state_schema, parent_hashes, bound_hashes = {}, {}, {}
        for n in self.names:
            shape = list(self.parent[n].shape)
            for prefix in ("a", "m", "v"):
                state_schema[f"{prefix}::{n}"] = shape
                parent_hashes[f"{prefix}::{n}"] = _raw_sha(self.parent[n])
                bound_hashes[f"{prefix}::{n}"] = {k: _raw_sha(v) for k, v in self.bounds[n].items()}
        contract = json.loads(SOURCE_CONTRACT.read_text(encoding="utf-8"))
        bindings = {
            "parent_model": contract["parent_model_sha256"],
            "model_filemap": _sha(contract["parent_model_filemap"]),
            "packed_frozen": contract["bounds_packet_sha256"],
            "bounds_packet": contract["bounds_packet_sha256"],
            "bounds_payload": contract["bounds_payload_sha256"],
            "endpoint_proof": _sha({n: {k: _raw_sha(v) for k, v in self.bounds[n].items()} for n in self.names}),
            "schedule": schema._schedule_sha(self.ordered)[0],
            "fit_targets": ACTUAL_FIT_SHA,
            "code_bundle": self.source_bundle_sha256,
            "runtime_profile": _sha({"torch": torch.__version__, "device": str(self.device)}),
            "numerical_spec": _sha({"sigma": SIGMA, "reg_coeff": 0.001,
                                    "programs": list(PRODUCTION_PROGRAMS)}),
        }
        return {"schema": "j3-state-storage-context-v1", "version": 1,
                "run_id": self.run_id, "trial_id": self.trial_id,
                "program": self.program, "state_schema": state_schema,
                "bindings": bindings, "parent_raw_hashes": parent_hashes,
                "bound_raw_hashes": bound_hashes}

    def init_state(self):
        self._ensure_state()

    def arrays(self):
        return {**{f"a::{n}": np.ascontiguousarray(self.a[n].detach().cpu().numpy(), dtype="<f4")
                   for n in self.names},
                **{f"m::{n}": np.ascontiguousarray(self.m[f"m::{n}"].detach().cpu().numpy(), dtype="<f4")
                   for n in self.names},
                **{f"v::{n}": np.ascontiguousarray(self.v[f"v::{n}"].detach().cpu().numpy(), dtype="<f4")
                   for n in self.names}}

    def stored(self):
        return {n: sc.stored_scale_export(self.parent[n], self.a[n], self.bindings[n])
                for n in self.names}

    def layer_calls(self):
        return list(self._counters)

    def immutable_sha(self):
        h = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            if name.endswith(".a"):
                continue
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def verify_live(self):
        if self.immutable_sha() != self._immutable_sha256:
            raise ValueError("production immutable non-a tensors changed")
        for n in self.names:
            module = self.model.get_submodule(n[:-7])
            if module.a is not self.a[n] or module.parent is not self.parent[n]:
                raise ValueError("production a/parent identity changed")
            if module.binding is not self.bindings[n]:
                raise ValueError("production binding identity changed")
            if _raw_sha(self.parent[n]) != self._parent_raw[n]:
                raise ValueError("production parent bytes changed")
            if {k: _raw_sha(v) for k, v in self.bounds[n].items()} != self._binding_raw[n]:
                raise ValueError("production bound bytes changed")
            if bool(torch.any(module.a != 0)) and self._state is None:
                raise ValueError("production initial a is not zero")


def preflight_inputs(parent_dir, bounds_packet_path, bounds_payload_path):
    """Reject source/parent/bounds mismatches before importing/calling loader."""
    parent_dir = Path(parent_dir)
    contract = json.loads(SOURCE_CONTRACT.read_text(encoding="utf-8"))
    meta = json.loads(BOUNDS_PACKET_META.read_text(encoding="utf-8"))
    if _file_sha(parent_dir / "model.safetensors") != contract["parent_model_sha256"]:
        raise ValueError("parent model SHA differs from frozen source contract")
    if _file_sha(bounds_packet_path) != contract["bounds_packet_sha256"]:
        raise ValueError("bounds packet SHA differs")
    if _file_sha(bounds_payload_path) != contract["bounds_payload_sha256"]:
        raise ValueError("bounds payload SHA differs")
    if meta["parent_model_sha256"] != contract["parent_model_sha256"]:
        raise ValueError("bounds metadata parent differs")
    if meta["parent_scale_tensors"] != SCALE_COUNT or meta["parent_entries"] != SCALE_ENTRIES:
        raise ValueError("bounds metadata scale counts differ")
    return contract


def _scale_names(loaded, expected_scales=SCALE_COUNT, expected_entries=SCALE_ENTRIES,
                 expected_counts=COUNTS, expected_layers=LAYERS):
    names = sorted(loaded["a"])
    if len(names) != expected_scales:
        raise ValueError("production scale name count differs")
    if sum(v.numel() for v in loaded["parent"].values()) != expected_entries:
        raise ValueError("production scale entry count differs")
    for name in names:
        if not name.endswith(".scales"):
            raise ValueError("production scale name does not end .scales")
        module_name = name[:-7]
        module = loaded["model"].get_submodule(module_name)
        if module.a is not loaded["a"][name] or module.parent is not loaded["parent"][name]:
            raise ValueError("loader a/parent identity differs")
        if module.binding is None:
            raise ValueError("loader binding missing")
        if bool(torch.any(module.a != 0)):
            raise ValueError("production initial a is not zero")
    if len(loaded["model"].model.layers) != expected_layers:
        raise ValueError("production layer count differs")
    counts = loaded["counts"]
    for key, value in expected_counts.items():
        if counts.get(key) != value:
            raise ValueError(f"production loader count differs: {key}")
    return names


class ProductionProvider:
    """Production provider; constructor performs preflight before the real loader."""

    def __init__(self, parent_dir, bounds_packet_path, bounds_payload_path,
                 fit_path, plan_path, program, run_id, trial_id,
                 qualification=None, device="cuda:0", allocation_observation=None):
        if program not in PRODUCTION_PROGRAMS:
            raise ValueError("production program is not closed")
        if allocation_observation is None:
            raise ValueError("current cs003 allocation observation is missing")
        surrogate.set_allocation_observation(allocation_observation)
        surrogate._require_allocation()
        contract = preflight_inputs(parent_dir, bounds_packet_path, bounds_payload_path)
        fit = load_fit(fit_path, require_actual=True)
        plan = load_plan(plan_path)
        validate_plan_join(fit, plan)
        self.fit = fit
        self.plan = plan
        self.qualification = qualification
        self.device = torch.device(device)
        loaded = surrogate.load_surrogate(parent_dir, bounds_packet_path,
                                          bounds_payload_path, target_device=str(self.device))
        checkpoint = surrogate.configure_checkpointing(loaded["model"], enabled=True)
        if checkpoint.get("enabled") is not True or checkpoint.get("use_reentrant") is not False:
            raise ValueError("production checkpoint configuration differs")
        self.loaded = loaded
        self.checkpoint = checkpoint
        self.adapter = ProductionAdapter(loaded, program, fit, plan, run_id, trial_id,
                                         device=str(self.device), parent_dir=parent_dir)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        adapter = self.__dict__.get("adapter")
        if adapter is None:
            raise AttributeError(name)
        return getattr(adapter, name)

    def start_fit(self):
        raise ValueError("fit entry HOLD: actual M1/M2/M3/raw-audit/quota readiness not supplied")
