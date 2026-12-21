"""Runs the real Streamlit script with a fake embedding model and LLM."""
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import knowbot.llm
import knowbot.store
from knowbot.graph import NO_ANSWER
from tests.conftest import WordEmbeddings

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    monkeypatch.setattr(knowbot.store, "load_embeddings", WordEmbeddings)
    monkeypatch.setattr(knowbot.llm, "load_llm",
                        lambda key: FakeListChatModel(responses=["They purr [1]."]))
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    return app


def test_chat_is_disabled_without_documents(app):
    assert app.chat_input[0].disabled


def test_ask_then_delete_document(app):
    app.session_state.store.add("cats.txt", b"cats purr when happy")
    app.run()
    app.chat_input[0].set_value("cats purr").run()
    assert not app.exception
    assert app.chat_message[1].markdown[0].value == "They purr [1]."
    assert app.expander[0].label == "Sources (1)"

    next(b for b in app.button if b.key and b.key.startswith("delete-")).click().run()
    assert app.session_state.store.documents == {}
    assert app.chat_input[0].disabled


def test_unrelated_question(app):
    app.session_state.store.add("cats.txt", b"cats purr when happy")
    app.run()
    app.chat_input[0].set_value("quantum computing").run()
    assert app.chat_message[1].markdown[0].value == NO_ANSWER
    assert not app.expander


def test_llm_failure_shows_error_and_keeps_chat_clean(app, monkeypatch):
    def fail(key):
        raise RuntimeError("bad key")

    monkeypatch.setattr(knowbot.llm, "load_llm", fail)
    app.session_state.store.add("cats.txt", b"cats purr when happy")
    app.run()
    app.chat_input[0].set_value("cats purr").run()
    assert "could not answer" in app.error[0].value
    assert app.session_state.messages == []


def test_upload_form_reports_bad_files_and_duplicates(app):
    good = ("cats.txt", b"cats purr when happy", "text/plain")
    bad = ("broken.pdf", b"not a pdf", "application/pdf")

    def upload(*files):
        app.file_uploader[0].set_value(list(files))
        next(b for b in app.button if b.label == "Add documents").click().run()
        assert not app.exception

    upload(good, bad)
    assert [d.name for d in app.session_state.store.documents.values()] == ["cats.txt"]
    assert "broken.pdf" in app.error[0].value
    assert not app.chat_input[0].disabled

    upload(good)
    assert "already uploaded" in app.info[0].value
