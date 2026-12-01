"""Pure deterministic token plans for the direct INT4 judge pilot."""
import hashlib, json
from collections import namedtuple
PREFIX = "direct-int4-judge-001|split|"
FIT_N, SELECT_N, WIKI_N, WIKI_LEN = 200, 100, 128, 2048
PROMPT_N, BUDGET, WINDOW, MIX_WIKI = 1200, 131072, 2048, 64
Split = namedtuple("Split", "FIT SELECT")
def _rank(pid):
    return hashlib.sha256((PREFIX + pid).encode("utf-8")).digest()
def split_groups(ids):
    if isinstance(ids, (str, bytes)):
        raise ValueError("ids must be a collection, not a string")
    try:
        ids = list(ids)
    except TypeError:
        raise ValueError("ids must be an iterable of strings") from None
    if len(ids) != FIT_N + SELECT_N:
        raise ValueError("exactly 300 IDs are required")
    if any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("IDs must be distinct")
    ordered = sorted(ids, key=lambda x: (_rank(x), x))
    return Split(ordered[:FIT_N], ordered[FIT_N:])
def _rows(value, label, count, length=None, nonempty=False):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of rows")
    if len(value) != count:
        raise ValueError(f"{label} must contain exactly {count} rows")
    out = []
    for i, row in enumerate(value):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ValueError(f"{label}[{i}] must be a token list")
        if length is not None and len(row) != length:
            raise ValueError(f"{label}[{i}] must contain exactly {length} tokens")
        if nonempty and not row:
            raise ValueError(f"{label}[{i}] must be nonempty")
        tokens = []
        for token in row:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError(f"{label}[{i}] has an invalid token ID")
            tokens.append(token)
        out.append(tokens)
    return out
def _canon(rows):
    data = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()
def calibration_plans(wiki_rows, fit_prompts, eos_id):
    wiki = _rows(wiki_rows, "wiki_rows", WIKI_N, WIKI_LEN)
    prompts = _rows(fit_prompts, "fit_prompts", PROMPT_N, nonempty=True)
    if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError("eos_id must be a nonnegative integer")
    stream = []
    for prompt in prompts:
        stream.extend(prompt)
        stream.append(eos_id)
    original = len(stream)
    if original >= BUDGET:
        judge_stream, repeated = stream[:BUDGET], False
    else:
        repeated = True
        reps = (BUDGET + original - 1) // original
        judge_stream = (stream * reps)[:BUDGET]
    windows = [judge_stream[i:i + WINDOW] for i in range(0, BUDGET, WINDOW)]
    wiki_replay = [row[:] for row in wiki]
    judge_mix = [row[:] for row in wiki[:MIX_WIKI]] + windows
    provenance = {
        "original_stream_length": original,
        "requested_token_budget": BUDGET,
        "emitted_token_budget": len(judge_stream),
        "requested_judge_windows": BUDGET // WINDOW,
        "repetition": repeated,
        "canonical_sha256": {
            "WIKI_REPLAY": _canon(wiki_replay),
            "JUDGE_MIX": _canon(judge_mix),
        },
        "equal_unique_information_claimed": False,
        "note": "Repeated tokens may duplicate information; no equal-unique-information claim.",
    }
    return {"WIKI_REPLAY": wiki_replay, "JUDGE_MIX": judge_mix, "provenance": provenance}
