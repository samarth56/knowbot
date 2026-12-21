from langchain_core.language_models import FakeListChatModel

import knowbot.llm
from knowbot.config import GEMINI_MODEL


class OverloadedModel(FakeListChatModel):
    def _call(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE")


def test_fallback_answers_when_main_model_fails(monkeypatch):
    def fake_model(name, api_key, **kwargs):
        kind = OverloadedModel if name == GEMINI_MODEL else FakeListChatModel
        return kind(responses=["from fallback"])

    monkeypatch.setattr(knowbot.llm, "load_model", fake_model)
    assert knowbot.llm.load_llm("key").invoke("hi").content == "from fallback"
