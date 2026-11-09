from types import SimpleNamespace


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
