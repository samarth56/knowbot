import re
import zlib

import pytest
from langchain_core.embeddings import Embeddings

from knowbot.store import DocumentStore


class WordEmbeddings(Embeddings):
    """Deterministic bag-of-words vectors, so tests need no model."""

    def embed_query(self, text):
        vector = [0.0] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def store():
    return DocumentStore(WordEmbeddings())
