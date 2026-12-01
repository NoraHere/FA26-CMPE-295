"""Root-operated source verification and label/state separation. Never print source text."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from run_router import canonical, file_digest


def opaque(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def label(value):
    if value not in ("CORRECT", "INCORRECT", "INVALID") or not isinstance(value, str):
        raise ValueError("parsed_label must be exact CORRECT/INCORRECT/INVALID enum")
    return {"CORRECT": True, "INCORRECT": False, "INVALID": None}[value]


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def prepare(source, arms, dev_groups=75, expected_groups=300, variants=6):
    if not isinstance(source, list):
        raise ValueError("source must be a JSON array")
    ids, group_counts = set(), Counter()
    for row in source:
        iid, gid = row["item_id"], str(row["problem_id"])
        if iid in ids:
            raise ValueError("duplicate source item_id")
        ids.add(iid); group_counts[gid] += 1
        if not isinstance(row["text"], str) or not row["text"]:
            raise ValueError("empty or nonstring source text")
        if opaque(row["text"]) != row["prompt_sha256"]:
            raise ValueError("source prompt_sha256 mismatch")
        if not isinstance(row["audit_correct"], bool):
            raise ValueError("audit_correct must be boolean")
        if not isinstance(row["input_ids"], list):
            raise ValueError("input_ids must be a list")
    if len(group_counts) != expected_groups or set(group_counts.values()) != {variants}:
        raise ValueError("unexpected source group or variant counts")
    for gid in group_counts:
        indices = [r["variant_index"] for r in source if str(r["problem_id"]) == gid]
        if any(type(i) is not int for i in indices) or sorted(indices) != list(range(1, variants + 1)):
            raise ValueError("each group requires unique variant indices 1..variants")
    if not 0 < dev_groups < expected_groups:
        raise ValueError("invalid DEV group count")
    ordered = sorted(group_counts, key=lambda g: (opaque("router-pilot-001|" + g), g))
    dev = set(ordered[:dev_groups])
    by_arm = {}
    for name, rows in arms.items():
        by_id = {r["item_id"]: r for r in rows}
        if len(by_id) != len(rows) or set(by_id) != ids:
            raise ValueError(f"arm {name}: duplicate or mismatched IDs")
        by_arm[name] = by_id
    sanitized, outcomes = [], []
    for row in source:
        iid, gid = row["item_id"], str(row["problem_id"])
        split = "DEV" if gid in dev else "TEST"
        identity = dict(id=opaque(iid), group_id=opaque(gid), split=split)
        sanitized.append(dict(**identity, state=row["text"]))
        gold = row["audit_correct"]
        result = dict(**identity, prompt_sha256=row["prompt_sha256"], char_count=len(row["text"]),
                      source_token_count=len(row["input_ids"]), variant_index=row["variant_index"], gold=gold,
                      correct={}, valid={})
        for name, by_id in by_arm.items():
            archived = by_id[iid]
            if str(archived["problem_id"]) != gid:
                raise ValueError(f"arm {name}: group identity mismatch")
            if "prompt_sha256" in archived and archived["prompt_sha256"] != row["prompt_sha256"]:
                raise ValueError(f"arm {name}: prompt SHA mismatch")
            if "variant_index" in archived and archived["variant_index"] != row["variant_index"]:
                raise ValueError(f"arm {name}: variant identity mismatch")
            if "audit_correct" in archived and (type(archived["audit_correct"]) is not bool or archived["audit_correct"] != gold):
                raise ValueError(f"arm {name}: gold identity mismatch")
            parsed = label(archived.get("parsed_label"))
            result["valid"][name] = parsed is not None
            result["correct"][name] = parsed is not None and parsed == gold
        outcomes.append(result)
    return sanitized, outcomes


def write_new(path, rows):
    with Path(path).open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(canonical(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--bf16", required=True, type=Path)
    ap.add_argument("--primary", required=True, type=Path)
    ap.add_argument("--secondary", required=True, type=Path)
    ap.add_argument("--source-sha256", required=True)
    ap.add_argument("--sanitized-output", required=True, type=Path)
    ap.add_argument("--outcomes-output", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    a = ap.parse_args()
    for path in (a.sanitized_output, a.outcomes_output, a.manifest):
        if path.exists():
            raise FileExistsError("output already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
    if file_digest(a.source) != a.source_sha256:
        raise ValueError("source file SHA mismatch")
    source = json.loads(a.source.read_text(encoding="utf-8-sig"))
    paths = dict(bf16=a.bf16, primary=a.primary, secondary=a.secondary)
    sanitized, outcomes = prepare(source, {k: read_jsonl(v) for k, v in paths.items()})
    write_new(a.sanitized_output, sanitized); write_new(a.outcomes_output, outcomes)
    manifest = dict(source_file_sha256=file_digest(a.source), arm_file_sha256={k: file_digest(v) for k, v in paths.items()},
                    sanitized_file_sha256=file_digest(a.sanitized_output), outcomes_file_sha256=file_digest(a.outcomes_output),
                    preparation_script_sha256=file_digest(__file__), rows=len(sanitized),
                    split_rows=dict(Counter(r["split"] for r in sanitized)),
                    split_groups={s: len({r["group_id"] for r in sanitized if r["split"] == s}) for s in ("DEV", "TEST")},
                    invalid_labels={k: sum(not r["valid"][k] for r in outcomes) for k in paths})
    a.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
