"""KnowBot Streamlit interface. Run with: streamlit run app.py"""
import logging
import os

import streamlit as st

from knowbot import llm as llm_module
from knowbot import store as store_module
from knowbot.documents import SUPPORTED_TYPES, DocumentError
from knowbot.graph import build_graph

logger = logging.getLogger("knowbot")

st.set_page_config(page_title="KnowBot", page_icon="📚")


@st.cache_resource(show_spinner="Loading the embedding model…")
def get_embeddings():
    return store_module.load_embeddings()


def index_files(files) -> None:
    for file in files:
        try:
            with st.spinner(f"Indexing {file.name}…"):
                added = store.add(file.name, file.getvalue())
        except DocumentError as exc:
            st.error(f"{file.name}: {exc}.")
        else:
            if not added:
                st.info(f"{file.name} is already uploaded.")


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            page = f", page {source['page']}" if source["page"] else ""
            st.text(f"[{source['number']}] {source['name']}{page}"
                    f"  (similarity {source['score']:.2f})")
            st.code(source["text"], language=None, wrap_lines=True)


# Each browser session has its own store, so users never see each other's files.
if "store" not in st.session_state:
    st.session_state.store = store_module.DocumentStore(get_embeddings())
    st.session_state.messages = []
store = st.session_state.store
messages: list[dict] = st.session_state.messages

with st.sidebar:
    st.header("Documents")
    with st.form("upload", clear_on_submit=True, border=False):
        uploads = st.file_uploader(
            "Upload PDF, TXT or DOCX files",
            type=list(SUPPORTED_TYPES),
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Add documents", width="stretch")
    if submitted:
        index_files(uploads)

    for doc_id, document in list(store.documents.items()):
        name_column, button_column = st.columns([5, 1], vertical_alignment="center")
        count = len(document.chunk_ids)
        name_column.text(f"{document.name} ({count} chunk{'s' if count != 1 else ''})")
        if button_column.button("✕", key=f"delete-{doc_id}", help="Delete document"):
            store.remove(doc_id)
            st.rerun()

    st.divider()
    api_key = os.getenv("GOOGLE_API_KEY") or st.text_input(
        "Gemini API key",
        type="password",
        help="Get one at https://aistudio.google.com/apikey, or set "
        "GOOGLE_API_KEY in a .env file.",
    )
    if st.button("Clear chat", disabled=not messages, width="stretch"):
        messages.clear()
        st.rerun()

st.title("📚 KnowBot")
st.caption("Ask questions about your documents. Answers come only from what you upload.")

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if not store.documents:
    st.info("Upload a document in the sidebar to get started.")
elif not api_key:
    st.info("Enter your Gemini API key in the sidebar to start asking questions.")

question = st.chat_input(
    "Ask about your documents", disabled=not (store.documents and api_key)
)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    history = [
        ("human" if m["role"] == "user" else "ai", m["content"]) for m in messages
    ]
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents…"):
                result = build_graph(store, llm_module.load_llm(api_key)).invoke(
                    {"question": question, "history": history}
                )
        except Exception:
            logger.exception("Question failed")
            st.error("Gemini could not answer. Check your API key, quota and "
                     "connection, then try again. Details are in the terminal.")
        else:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": result["answer"],
                             "sources": result["sources"]})
            st.rerun()
