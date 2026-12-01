"""Scoped top-model forward accounting without copying activations, IDs or weights."""
import contextlib


class ForwardCounter:
    def __init__(self, model):
        self.model = model
        self.trace = {}
        self._phase = None
        self._pending = []
        self._handles = [
            model.register_forward_pre_hook(self._pre, with_kwargs=True),
            model.register_forward_hook(self._post, with_kwargs=True, always_call=True),
        ]

    @contextlib.contextmanager
    def phase(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("forward phase must be a nonempty string")
        previous = self._phase
        self._phase = name
        try:
            yield
        finally:
            self._phase = previous

    def _entry(self, name):
        return self.trace.setdefault(name, {"attempts": 0, "completed": 0,
                                             "input_tokens": 0})

    def _pre(self, module, args, kwargs):
        phase = self._phase or "untagged"
        entry = self._entry(phase)
        entry["attempts"] += 1
        ids = (kwargs or {}).get("input_ids")
        if ids is None and args:
            ids = args[0]
        if hasattr(ids, "shape") and len(ids.shape) >= 2:
            entry["input_tokens"] += int(ids.shape[0] * ids.shape[1])
        self._pending.append(phase)

    def _post(self, module, args, kwargs, output):
        phase = self._pending.pop() if self._pending else (self._phase or "untagged")
        if output is not None:
            self._entry(phase)["completed"] += 1

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
