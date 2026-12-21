# KnowBot

Upload documents, ask questions, and get answers based only on those documents, with sources. If the documents don't contain the answer, KnowBot says so.

![KnowBot answering a question with a citation](docs/screenshot.png)

## Features

- Upload multiple PDF, TXT and DOCX files, and delete them again
- Semantic search with HuggingFace embeddings and FAISS
- Answers from Gemini with numbered citations: file, page and the exact excerpt
- Rejection of questions the documents don't answer
- Chat history, so follow-up questions like "give me another example" work

## Setup

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
streamlit run app.py
```

Put your key in `.env`, or paste it in the sidebar. The first start downloads the embedding model (about 90 MB).

To try it, upload the two files in `samples/` and ask "Explain decorators with an example", then "What is quantum computing?".

## How it works

```mermaid
flowchart TD
    U[PDF / TXT / DOCX] --> C[Extract text and split into chunks]
    C --> E[HuggingFace embeddings]
    E --> F[(FAISS)]
    Q[Question] --> X[contextualize]
    X --> R[retrieve]
    F --> R
    R --> K{check relevance}
    K -- relevant --> G[generate with Gemini]
    K -- unrelated --> N[reject]
    G -- answered --> A[Answer and sources]
    G -- not in excerpts --> N
```

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `knowbot/documents.py` | Text extraction and chunking |
| `knowbot/store.py` | Embeddings and FAISS index |
| `knowbot/graph.py` | LangGraph workflow and prompts |
| `knowbot/config.py` | Settings |
| `evaluate.py` | RAG evaluation |

### Design choices

- **Chunks of 800 characters with 120 overlap.** The embedding model (`all-MiniLM-L6-v2`) reads at most 256 tokens, so larger chunks would be cut off. PDFs are split page by page to keep page numbers exact.
- **Cosine similarity.** Embeddings are normalized and stored in an exact inner-product index, so scores are cosine similarities.
- **Two checks against hallucination.** A low similarity threshold removes clearly unrelated chunks without an answer call to Gemini. Gemini then has to reply `NOT_FOUND` if the remaining excerpts don't answer the question. A strict threshold alone would also reject valid questions that are worded differently from the document.
- **A fallback model.** If the main Gemini model fails or takes longer than 15 seconds, for example because it is overloaded, the question goes to a lighter one. Set `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL` in `.env` to change them.
- **Follow-ups are rewritten before searching.** "Why is that?" retrieves nothing useful on its own, so it is first turned into a standalone question.

## Tests and evaluation

```powershell
pip install -r requirements-dev.txt
pytest                      # no API key or model needed
python evaluate.py          # retrieval quality
python evaluate.py --llm    # also evaluates Gemini's answers
```

Retrieval results on the 12 answerable and 7 unanswerable sample questions:

| Threshold | Correct passage in top 4 | MRR | Unanswerable questions stopped before Gemini |
| --- | --- | --- | --- |
| 0.25 | 10/12 | 0.83 | 7/7 |
| **0.15** (used) | 12/12 | 0.96 | 3/7 |

At 0.15 the other four unanswerable questions go to Gemini, which rejected all of them. Full workflow results with `gemini-3.5-flash-lite`:

- Answers containing the expected fact: 12/12
- Unanswerable questions rejected: 7/7

This set is small and was also used to choose the threshold, so treat it as a sanity check, not a benchmark.

## Limitations

- Documents are kept in memory for the browser session and are gone after a page refresh.
- The excerpts used for an answer are sent to the Gemini API.
- Scanned PDFs need OCR first.
- Only the four best chunks are used, so "summarize the whole document" is not supported.

If you get a `MemoryError` or "paging file is too small" on Windows, close other programs. Setting `OPENBLAS_NUM_THREADS=1` before starting also lowers memory use.
