"""Does the local sandbox reproduce Pavan's canonical_status / canonical_base_status?

    python3 -m tools.code_repro_check [--n 20] [--workers 4]
Takes the reference (canonical) solution of N tasks (the two known failures plus an evenly spaced
sample of mbpp and HumanEval tasks) and compares the local outcome with the v1 labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from tools import codesandbox_local as S
from tools.common import DATASETS, read_jsonl


def pick(tasks, n):
    bad = [t for t in tasks if t["canonical_status"] != "pass"]
    rest = [t for t in tasks if t["canonical_status"] == "pass"]
    k = max(0, n - len(bad))
    step = max(1, len(rest) // max(1, k))
    return bad + rest[::step][:k]


def outcome(t, which):
    test, call = (t["plus_test"], t["plus_call"]) if which == "plus" else (t["base_test"], "")
    return S.run(S.program(t["imports"], t["canonical"], test, call), timeout_s=t["time_limit"] * 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default=str(DATASETS / "v1" / "code_data" / "tasks.jsonl"))
    a = ap.parse_args(argv)
    ts = pick(read_jsonl(a.tasks), a.n)
    print("isolation:", S.isolation(), "| numpy:", S.numpy_available())

    def one(t):
        return t, outcome(t, "plus"), outcome(t, "base")
    mism = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for t, p, b in ex.map(one, ts):
            ok = p["status"] == t["canonical_status"] and b["status"] == t["canonical_base_status"]
            mism += not ok
            print(f"{'ok ' if ok else 'DIFF'} {t['problem_id']:16s} v1 plus/base={t['canonical_status']}/{t['canonical_base_status']}  "
                  f"here={p['status']}/{b['status']} ({p['kind']}, {p['seconds']}s)")
    print(f"{len(ts) - mism}/{len(ts)} reproduced")
    return int(mism > 0)


if __name__ == "__main__":
    raise SystemExit(main())
