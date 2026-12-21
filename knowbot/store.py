"""FAISS index over document chunks, with support for removing documents."""
from dataclasses import dataclass, field

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from knowbot.config import EMBEDDING_MODEL
from knowbot.documents import document_id, load_chunks


def load_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings  # slow import (torch)

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
    )


@dataclass
class StoredDocument:
    name: str
    chunk_ids: list[str] = field(repr=False)


class DocumentStore:
    """In-memory store. Embeddings must be normalized, so that the inner
    product used by the index equals cosine similarity."""

    def __init__(self, embeddings: Embeddings):
        dimension = len(embeddings.embed_query("dimension"))
        self._index = FAISS(
            embedding_function=embeddings,
            index=faiss.IndexFlatIP(dimension),
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        self.documents: dict[str, StoredDocument] = {}

    def add(self, name: str, data: bytes) -> bool:
        """Index a file. Returns False if the same content is already indexed."""
        doc_id = document_id(data)
        if doc_id in self.documents:
            return False
        chunk_ids = self._index.add_documents(load_chunks(name, data))
        self.documents[doc_id] = StoredDocument(name, chunk_ids)
        return True

    def remove(self, doc_id: str) -> None:
        self._index.delete(self.documents[doc_id].chunk_ids)
        del self.documents[doc_id]

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Return up to k chunks with cosine similarity, best first."""
        if not self.documents:
            return []
        results = self._index.similarity_search_with_score(query, k=k)
        return [(doc, float(score)) for doc, score in results]
