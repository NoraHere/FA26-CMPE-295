"""First-generated-token external logit control for C05/C10/C20."""

POS = 52320
NEG = 38439


class FirstTokenLogitBias:
    """Modify exactly two incoming scores at the first generated step."""

    def __init__(self, prompt_len, beta):
        if type(prompt_len) is not int or prompt_len <= 0:
            raise ValueError("prompt_len must be a positive int")
        if not isinstance(beta, (int, float)) or not beta > 0:
            raise ValueError("beta must be positive")
        self.prompt_len = prompt_len
        self.beta = float(beta)
        self.done = False

    def __call__(self, input_ids, scores):
        shape = getattr(input_ids, "shape", None)
        if shape is None or len(shape) != 2 or int(shape[0]) != 1:
            raise ValueError("first-token processor requires batch-1 input_ids")
        out = scores.clone()
        if self.done or int(shape[1]) != self.prompt_len:
            return out
        if out.shape[-1] <= max(POS, NEG):
            raise ValueError("score vector lacks controlled token IDs")
        import torch
        fp32 = out.to(torch.float32)
        delta = torch.as_tensor(self.beta / 2.0, dtype=torch.float32,
                                device=fp32.device)
        fp32[0, POS] = fp32[0, POS] + delta
        fp32[0, NEG] = fp32[0, NEG] - delta
        out[0, POS] = fp32[0, POS].to(out.dtype)
        out[0, NEG] = fp32[0, NEG].to(out.dtype)
        self.done = True
        return out

    def config(self):
        return {"class": "FirstTokenLogitBias", "prompt_len": self.prompt_len,
                "beta": self.beta, "positive_token_id": POS,
                "negative_token_id": NEG, "first_generated_token_only": True,
                "later_tokens_unchanged": True,
                "new_instance_per_request": True}
