import hashlib
import math
import re
from types import SimpleNamespace


class FakeEmbedder:
    """Deterministic stand-in for the local model: words hash into a 384-d vector,
    and a few words share a 'meaning' so tests can tell meaning from word matches."""

    SAME_MEANING = {"jira": "ticket", "tickets": "ticket", "broker": "queue", "redis": "queue", "queues": "queue"}
    ready = True
    error = None

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 384
        for w in re.findall(r"\w+", text.lower()):
            w = self.SAME_MEANING.get(w, w)
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def passages(self, texts):
        return [self._vec(t) for t in texts]

    async def query(self, text):
        return self._vec(text)


class FakeClient:
    """Stands in for AsyncAnthropic: returns canned structured output, records prompts."""

    def __init__(self, *outputs, stop_reason="end_turn"):
        self.outputs = list(outputs)
        self.prompts = []
        self.calls = []
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    async def _parse(self, **kwargs):
        self.calls.append(kwargs)
        self.prompts.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(stop_reason=self.stop_reason, stop_details=None,
                               parsed_output=self.outputs.pop(0) if self.outputs else None)
