"""Differentiable full-causal two-suffix margin scorer (no loader/generation)."""
import hashlib
import json
import math

import torch

SIGMA = 12.155303389461697


def validate_binding(binding):
    if not isinstance(binding, dict) or set(binding) != {"CORRECT", "INCORRECT"}:
        raise ValueError("binding must have exactly CORRECT/INCORRECT")
    out = {}
    for name in ("CORRECT", "INCORRECT"):
        ids = binding[name]
        if (not isinstance(ids, list) or not ids
                or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError(f"{name} must be nonempty nonnegative int ids")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} ids must be unique")
        out[name] = list(ids)
    if len(out["CORRECT"]) != 3 or len(out["INCORRECT"]) != 4:
        raise ValueError("continuation lengths must be 3 and 4")
    if out["CORRECT"][-1] != out["INCORRECT"][-1]:
        raise ValueError("continuations must share terminal EOS")
    return out


def _prompt(prompt_ids, vocab):
    if (not isinstance(prompt_ids, (list, tuple)) or not prompt_ids
            or any(type(t) is not int or t < 0 for t in prompt_ids)):
        raise ValueError("prompt_ids must be nonempty nonnegative ints")
    if any(t >= vocab for t in prompt_ids):
        raise ValueError("prompt id outside vocabulary")
    return list(prompt_ids)


def _one(model, prompt, continuation, device, callback, name, checkpoint=False,
         vocab=None):
    ids = prompt + continuation[:-1]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(input_ids)
    positions = torch.arange(len(prompt) - 1,
                             len(prompt) - 1 + len(continuation), device=device)
    if callback:
        compact = json.dumps(ids, separators=(",", ":")).encode("utf-8")
        callback("before", path=name,
                 positions=positions.detach().cpu().tolist(),
                 input_token_count=len(ids), position_count=len(positions),
                 input_sha=hashlib.sha256(compact).hexdigest())
    try:
        kwargs = {"input_ids": input_ids, "attention_mask": mask,
                  "use_cache": False, "past_key_values": None,
                  "return_dict": True, "logits_to_keep": positions}
        if getattr(model, "supports_checkpoint", False):
            kwargs["checkpoint"] = checkpoint
        out = model(**kwargs)
        logits = getattr(out, "logits", None)
        if logits is None:
            raise ValueError("model did not return selected logits")
        if logits.dtype != torch.bfloat16:
            raise ValueError("selected logits must be BF16")
        if tuple(logits.shape) != (1, len(continuation), vocab):
            raise ValueError("selected logits shape differs from [1,len(cont),vocab]")
        if not bool(torch.all(torch.isfinite(logits))):
            raise ValueError("selected logits must be finite")
        targets = torch.tensor(continuation, dtype=torch.long, device=device)
        lp = torch.log_softmax(logits[0].to(torch.float32), dim=-1)
        values = lp.gather(1, targets[:, None]).squeeze(1)
        total = torch.sum(values, dtype=torch.float32)
        if not bool(torch.all(torch.isfinite(values))) or not bool(torch.isfinite(total)):
            raise ValueError("nonfinite continuation log probability")
        if callback:
            callback("after", path=name, success=True,
                     values_sha=hashlib.sha256(
                         str(tuple(values.detach().cpu().tolist())).encode()).hexdigest())
        return values, total
    except BaseException:
        if callback:
            callback("after", path=name, success=False)
        raise


def _vocab_size(model):
    explicit = getattr(model, "vocab_size", None)
    config = getattr(model, "config", None)
    configured = getattr(config, "vocab_size", None) if config is not None else None
    if explicit is not None and type(explicit) is not int:
        raise ValueError("model.vocab_size must be an integer")
    if configured is not None and type(configured) is not int:
        raise ValueError("model.config.vocab_size must be an integer")
    if explicit is not None and configured is not None and explicit != configured:
        raise ValueError("model.vocab_size and config.vocab_size differ")
    vocab = configured if configured is not None else explicit
    if type(vocab) is not int or vocab <= 0:
        raise ValueError("positive integer model/config vocab_size is required")
    return vocab


def score_causal(model, prompt_ids, binding, device="cpu", callback=None,
                 checkpoint=False):
    """Score both fresh full-causal suffix paths and return raw differentiable sums."""
    binding = validate_binding(binding)
    vocab = _vocab_size(model)
    prompt = _prompt(prompt_ids, vocab)
    if any(t >= vocab for ids in binding.values() for t in ids):
        raise ValueError("continuation id outside vocabulary")
    correct_values, correct_sum = _one(
        model, prompt, binding["CORRECT"], device, callback, "CORRECT",
        checkpoint, vocab)
    incorrect_values, incorrect_sum = _one(
        model, prompt, binding["INCORRECT"], device, callback, "INCORRECT",
        checkpoint, vocab)
    margin = correct_sum - incorrect_sum
    if not bool(torch.isfinite(margin)):
        raise ValueError("nonfinite margin")
    return {"correct_logprobs": correct_values,
            "incorrect_logprobs": incorrect_values,
            "correct_sum": correct_sum, "incorrect_sum": incorrect_sum,
            "margin": margin,
            "prompt_ids": list(prompt),
            "binding": binding}


def margin_loss(margin, teacher_margin, sigma=SIGMA):
    """Scalar per-example squared margin loss; teacher is a non-grad F32 scalar."""
    if (not isinstance(margin, torch.Tensor) or margin.numel() != 1
            or margin.dtype != torch.float32 or not bool(torch.isfinite(margin))):
        raise ValueError("margin must be finite FP32 scalar tensor")
    teacher = torch.as_tensor(teacher_margin, dtype=torch.float32, device=margin.device)
    if teacher.numel() != 1 or not bool(torch.isfinite(teacher)):
        raise ValueError("teacher margin must be finite scalar")
    sigma_t = torch.as_tensor(sigma, dtype=torch.float32, device=margin.device)
    if not bool(torch.isfinite(sigma_t)) or float(sigma_t) <= 0:
        raise ValueError("sigma must be positive finite")
    return ((margin - teacher.detach()) / sigma_t) ** 2
