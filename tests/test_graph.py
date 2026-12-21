import pytest
from langchain_core.language_models import FakeListChatModel

from knowbot.graph import NO_ANSWER, build_graph


class RecordingLLM(FakeListChatModel):
    prompts: list = []

    def _call(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._call(messages, *args, **kwargs)


@pytest.fixture
def ask(store):
    store.add("cats.txt", b"cats purr when happy")
    store.add("dogs.txt", b"dogs bark when happy")

    def run(question, *responses, history=()):
        llm = RecordingLLM(responses=list(responses) or ["unused"], prompts=[])
        result = build_graph(store, llm).invoke(
            {"question": question, "history": list(history)})
        return result, llm.prompts

    return run


def test_answer_lists_only_cited_sources(ask):
    result, prompts = ask("when happy cats purr", "They purr [1].")
    assert result["answer"] == "They purr [1]."
    assert [s["name"] for s in result["sources"]] == ["cats.txt"]
    assert "cats purr when happy" in prompts[0][-1].content


@pytest.mark.parametrize("answer, count", [
    ("Both [1, 2].", 2), ("Both [1][2].", 2), ("No citation.", 2), ("Invented [9].", 2)])
def test_citation_formats(ask, answer, count):
    assert len(ask("when happy", answer)[0]["sources"]) == count


def test_unrelated_question_is_rejected_without_llm(ask):
    result, prompts = ask("quantum computing")
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == [] and prompts == []


@pytest.mark.parametrize("reply", ["NOT_FOUND", "NOT_FOUND.", " "])
def test_llm_can_reject(ask, reply):
    result, prompts = ask("cats purr happy lifespan", reply)
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == [] and len(prompts) == 1


def test_follow_up_is_rewritten_before_search(ask):
    history = [("human", "tell me about dogs"), ("ai", "Dogs {bark} [1].")]
    result, prompts = ask("why?", "why do dogs bark", "Happy [1].", history=history)
    assert result["query"] == "why do dogs bark"
    assert result["sources"][0]["name"] == "dogs.txt"
    assert len(prompts) == 2
