"""Pure fresh-selection for the direct INT4 judge pilot; helpers are pinned externally."""
import hashlib, re
FRESH_PREFIX = "direct-int4-judge-001|fresh|"
ID_RE = re.compile(r"gsm8k-main-train-[0-9]+\Z")
def _rank(source_index):
    return hashlib.sha256((FRESH_PREFIX + str(source_index)).encode("utf-8")).hexdigest()
def _validate(rows):
    if isinstance(rows, (str, bytes)) or not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of row objects")
    out, seen_index, seen_id = [], set(), set()
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {pos} must be an object")
        index = row.get("source_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"row {pos}: invalid source_index")
        rid = row.get("id")
        if (not isinstance(rid, str) or not ID_RE.fullmatch(rid)
                or rid != f"gsm8k-main-train-{index}"):
            raise ValueError(f"row {pos}: invalid id")
        question, answer = row.get("question"), row.get("answer")
        if not isinstance(question, str):
            raise ValueError(f"row {pos}: question must be a string")
        if not isinstance(answer, str):
            raise ValueError(f"row {pos}: answer must be a string")
        if index in seen_index:
            raise ValueError(f"duplicate source_index {index}")
        if rid in seen_id:
            raise ValueError(f"duplicate id {rid}")
        seen_index.add(index); seen_id.add(rid)
        out.append({"source_index": index, "id": rid, "question": question, "answer": answer})
    return out
def _add_prior(shingles, sizes, inverted):
    unique = list(dict.fromkeys(shingles))
    pos = len(sizes)
    sizes.append(len(unique))
    for shingle in unique:
        inverted.setdefault(shingle, []).append(pos)
def select_fresh(rows, excluded_indices, excluded_hashes, excluded_shingles, helpers):
    rows = _validate(rows)
    excluded_indices = set(excluded_indices)
    seen_hashes = set(excluded_hashes)
    sizes, inverted = [], {}
    for shingles in excluded_shingles:
        _add_prior(shingles, sizes, inverted)
    reasons = {"excluded_index": 0, "parse_not_ok": 0, "nonterminating": 0,
               "excluded_hash": 0, "near_duplicate": 0, "accepted": 0}
    eligible = []
    for row in rows:
        if row["source_index"] in excluded_indices:
            reasons["excluded_index"] += 1
            continue
        reasoning, value, status = helpers.parse_reference(row["answer"])
        if status != "ok":
            reasons["parse_not_ok"] += 1
            continue
        if not helpers.terminates(value):
            reasons["nonterminating"] += 1
            continue
        eligible.append({"source_index": row["source_index"], "id": row["id"],
                         "question": row["question"], "answer": row["answer"],
                         "reasoning": reasoning, "value": value,
                         "rank_sha256": _rank(row["source_index"])})
    eligible.sort(key=lambda r: (r["rank_sha256"], r["source_index"]))
    selected, examined = [], 0
    for cand in eligible:
        if len(selected) == 500:
            break
        examined += 1
        qhash = helpers.question_hash(cand["question"])
        if qhash in seen_hashes:
            reasons["excluded_hash"] += 1
            continue
        shingles = helpers.shingle_set(cand["question"])
        if helpers.near_duplicate(shingles, inverted, sizes):
            reasons["near_duplicate"] += 1
            continue
        role = "CONF_JUDGE" if len(selected) < 300 else "CONF_MATH"
        record = {"source_index": cand["source_index"], "id": cand["id"],
                  "question": cand["question"], "answer": cand["answer"],
                  "role": role, "rank_sha256": cand["rank_sha256"],
                  "question_sha256": qhash, "reasoning": cand["reasoning"]}
        if role == "CONF_JUDGE":
            record["gold"] = helpers.render_decimal(cand["value"])
            wrong, rule = helpers.wrong_final(cand["value"], cand["id"])
            record["wrong"] = helpers.render_decimal(wrong)
            record["wrong_rule"] = rule
        selected.append(record)
        reasons["accepted"] += 1
        seen_hashes.add(qhash)
        _add_prior(shingles, sizes, inverted)
    if len(selected) != 500:
        raise ValueError(f"insufficient fresh candidates: accepted {len(selected)} of 500")
    receipt = {"requested": 500, "accepted": len(selected),
               "conf_judge": sum(r["role"] == "CONF_JUDGE" for r in selected),
               "conf_math": sum(r["role"] == "CONF_MATH" for r in selected),
               "eligible": len(eligible), "examined_ranked": examined, "reasons": reasons}
    return {"selected": selected, "receipt": receipt}
