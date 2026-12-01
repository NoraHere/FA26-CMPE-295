"""Fetch model weights and task data into the project-local HF cache.

Judges (per advisor-approved substitution of Qwen2.5-1.5B/3B -> Qwen3):
    Qwen/Qwen3-1.7B   small judge   (size axis, low end)
    Qwen/Qwen3-4B     large judge   (size axis, high end)

Candidate sources:
    Qwen/Qwen3-1.7B                       in-family generator (= the policy stand-in)
    HuggingFaceTB/SmolLM2-1.7B-Instruct   NON-Qwen generator.  Required by the
        Preference-Leakage control (arXiv 2502.01534): with a Qwen policy and a
        Qwen judge, every bank partition must contain at least one non-Qwen
        candidate source, or generator-judge family relatedness confounds the FPR.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

MODELS = {
    "judge_small": "Qwen/Qwen3-1.7B",
    "judge_large": "Qwen/Qwen3-4B",
    "gen_nonqwen": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}

# Weight shards + config/tokenizer only.  Skips .pth/.gguf/onnx mirrors.
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE", "*.md"]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def fetch_models(roles):
    from huggingface_hub import snapshot_download

    manifest = {}
    for role in roles:
        repo = MODELS[role]
        t0 = time.time()
        print(f"[download] {role:12s} {repo} ...", flush=True)
        path = snapshot_download(repo_id=repo, allow_patterns=ALLOW)
        # HF snapshots are symlinks into ../blobs; follow them (os.stat, not lstat)
        size = sum(
            os.stat(os.path.join(dp, f)).st_size
            for dp, _, fs in os.walk(path)
            for f in fs
        )
        print(f"[download]   -> {path}  ({human(size)}, {time.time() - t0:.0f}s)", flush=True)
        manifest[role] = {"repo_id": repo, "local_path": path, "bytes": size}
    return manifest


def fetch_gsm8k():
    from datasets import load_dataset

    print("[download] dataset openai/gsm8k (main) ...", flush=True)
    ds = load_dataset("openai/gsm8k", "main")
    info = {split: len(ds[split]) for split in ds}
    print(f"[download]   -> splits {info}", flush=True)
    return {"dataset": "openai/gsm8k:main", "splits": info}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    root = os.environ["QJUDGE_ROOT"]
    manifest = {"hf_home": os.environ["HF_HOME"], "models": fetch_models(args.roles)}
    if not args.skip_data:
        manifest["data"] = fetch_gsm8k()

    out = os.path.join(root, "models", "manifest.json")
    with open(out, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\n[download] manifest -> {out}")
    total = sum(m["bytes"] for m in manifest["models"].values())
    print(f"[download] total weights on disk: {human(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
