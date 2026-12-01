"""Pure score-alignment kernel, threshold fit, and a thin lazy-torch wrapper."""
import math
from collections import namedtuple

ThresholdFit = namedtuple("ThresholdFit", "threshold counts balancedacc nfit")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _logits(logits):
    if isinstance(logits, (str, bytes)) or not isinstance(logits, (list, tuple)) or not logits:
        raise ValueError("logits must be a nonempty 2D list")
    rows, width = [], None
    for row in logits:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)) or not row:
            raise ValueError("logits rows must be nonempty lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("logits must be rectangular")
        values = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("logits must be numeric")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("logits must be finite")
            values.append(value)
        rows.append(values)
    return rows, width


def score_from_logits(logits, prompt_length, continuation_ids):
    rows, width = _logits(logits)
    if not _is_int(prompt_length) or prompt_length < 1 or prompt_length > len(rows):
        raise ValueError("invalid prompt_length")
    if (isinstance(continuation_ids, (str, bytes))
            or not isinstance(continuation_ids, (list, tuple)) or not continuation_ids):
        raise ValueError("continuation_ids must be a nonempty list")
    ids = []
    for token in continuation_ids:
        if not _is_int(token) or token < 0 or token >= width:
            raise ValueError("invalid continuation token ID")
        ids.append(token)
    if prompt_length - 1 + len(ids) > len(rows):
        raise ValueError("missing predictor positions")
    logprobs = []
    for offset, target in enumerate(ids):
        row = rows[prompt_length - 1 + offset]
        maximum = max(row)
        logsumexp = maximum + math.log(sum(math.exp(value - maximum) for value in row))
        logprobs.append(row[target] - logsumexp)
    total = sum(logprobs)
    if not all(math.isfinite(value) for value in logprobs) or not math.isfinite(total):
        raise ValueError("nonfinite log probability")
    return logprobs, total


def _ids(values, label):
    if (isinstance(values, (str, bytes))
            or not isinstance(values, (list, tuple)) or not values):
        raise ValueError(f"{label} must be a nonempty list of token IDs")
    out = []
    for token in values:
        if not _is_int(token) or token < 0:
            raise ValueError(f"{label} has an invalid token ID")
        out.append(token)
    return out


def _continuations(value):
    if isinstance(value, dict):
        if "CORRECT" not in value or "INCORRECT" not in value:
            raise ValueError("continuations must contain CORRECT and INCORRECT")
        correct, incorrect = value["CORRECT"], value["INCORRECT"]
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        correct, incorrect = value
    else:
        raise ValueError("continuations must be CORRECT/INCORRECT pair")
    correct = _ids(correct, "CORRECT")
    incorrect = _ids(incorrect, "INCORRECT")
    if (len(correct), len(incorrect)) != (3, 4):
        raise ValueError("canonical continuation lengths must be 3 and 4")
    if correct[-1] != incorrect[-1]:
        raise ValueError("continuations must share terminal EOS")
    return correct, incorrect


def _score_one(model, prompt_ids, continuation, device, torch, observer, label):
    input_ids = torch.tensor([prompt_ids + continuation[:-1]], device=device)
    attention_mask = torch.ones_like(input_ids)
    start = len(prompt_ids) - 1
    positions = list(range(start, start + len(continuation)))
    try:
        if observer is not None:
            observer(label, input_ids, positions, "before")
        output = model(input_ids=input_ids, attention_mask=attention_mask,
                       use_cache=False, return_dict=True)
    finally:
        if observer is not None:
            observer(label, input_ids, positions, "after")
    logits = output.logits[0, start:start + len(continuation), :].float()
    targets = torch.tensor(continuation, device=device)
    values = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    values = values.detach().cpu().clone().tolist()
    total = sum(values)
    if not all(math.isfinite(value) for value in values) or not math.isfinite(total):
        raise ValueError(f"{label} produced nonfinite log probabilities")
    return {"logprobs": values, "sum": total}


def score_pair(model, prompt_ids, continuations, device, observer=None):
    prompt = _ids(prompt_ids, "prompt_ids")
    correct, incorrect = _continuations(continuations)
    if getattr(model, "training", False):
        raise ValueError("model must be in eval mode (training=False)")
    import torch
    with torch.no_grad():
        correct_score = _score_one(model, prompt, correct, device, torch, observer, "CORRECT")
        incorrect_score = _score_one(model, prompt, incorrect, device, torch, observer, "INCORRECT")
    margin = correct_score["sum"] - incorrect_score["sum"]
    verdict = "CORRECT" if margin > 0 else "INCORRECT"
    return {"CORRECT": correct_score, "INCORRECT": incorrect_score,
            "margin": margin, "zero_threshold_verdict": verdict}


def fit_threshold(margins, labels):
    if (isinstance(margins, (str, bytes)) or not isinstance(margins, (list, tuple))
            or isinstance(labels, (str, bytes)) or not isinstance(labels, (list, tuple))
            or len(margins) != len(labels) or not margins):
        raise ValueError("margins and labels must be nonempty and equal length")
    values, truth = [], []
    for margin in margins:
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise ValueError("margins must be numeric")
        margin = float(margin)
        if not math.isfinite(margin):
            raise ValueError("margins must be finite")
        values.append(margin)
    for label in labels:
        if not isinstance(label, bool):
            raise ValueError("labels must be bool")
        truth.append(label)
    if not any(truth) or all(truth):
        raise ValueError("both label classes are required")
    unique = sorted(set(values))
    candidates = set()
    for left, right in zip(unique, unique[1:]):
        midpoint = left / 2.0 + right / 2.0
        if not math.isfinite(midpoint) or not left < midpoint < right:
            raise ValueError("unrepresentable candidate boundary")
        candidates.add(midpoint)
    for edge, direction in ((unique[0], -math.inf), (unique[-1], math.inf)):
        boundary = math.nextafter(edge, direction)
        if not math.isfinite(boundary):
            raise ValueError("unrepresentable candidate boundary")
        candidates.add(boundary)
    positives = sum(truth)
    negatives = len(truth) - positives
    best_key = best_threshold = best_counts = None
    for threshold in sorted(candidates):
        correct_accept = wrong_accept = correct_fail = wrong_fail = 0
        for margin, label in zip(values, truth):
            if margin > threshold:
                if label:
                    correct_accept += 1
                else:
                    wrong_accept += 1
            elif label:
                correct_fail += 1
            else:
                wrong_fail += 1
        score = correct_accept * negatives + wrong_fail * positives
        key = (score, -wrong_accept, -correct_fail, threshold)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_counts = {"correct_accept": correct_accept, "wrong_accept": wrong_accept,
                           "correct_fail": correct_fail, "wrong_fail": wrong_fail}
    balanced = (best_counts["correct_accept"] / positives
                + best_counts["wrong_fail"] / negatives) / 2.0
    return ThresholdFit(best_threshold, best_counts, balanced, len(values))
