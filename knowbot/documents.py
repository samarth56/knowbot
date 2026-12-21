"""Turn uploaded files into chunks that carry their source metadata."""
import hashlib
import io
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from knowbot.config import CHUNK_OVERLAP, CHUNK_SIZE

SUPPORTED_TYPES = ("pdf", "txt", "docx")

Sections = list[tuple[str, int | None]]  # (text, page number if known)


class DocumentError(Exception):
    """A file could not be used. The message is safe to show to the user."""


def document_id(data: bytes) -> str:
    """Identify a file by content, so re-uploading it is detected."""
    return hashlib.sha256(data).hexdigest()[:16]


def _read_pdf(data: bytes) -> Sections:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("the PDF is password-protected")
    return [
        (page.extract_text() or "", number)
        for number, page in enumerate(reader.pages, start=1)
    ]


def _read_txt(data: bytes) -> Sections:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return [(data.decode("utf-16"), None)]
    try:
        return [(data.decode("utf-8-sig"), None)]
    except UnicodeDecodeError:
        return [(data.decode("cp1252", errors="replace"), None)]


def _read_docx(data: bytes) -> Sections:
    parts = []
    for block in DocxDocument(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(c.text for c in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return [("\n".join(parts), None)]


_READERS = {"pdf": _read_pdf, "txt": _read_txt, "docx": _read_docx}


def load_chunks(name: str, data: bytes) -> list[Document]:
    """Extract and split a file. Raises DocumentError if it has no usable text."""
    reader = _READERS.get(Path(name).suffix.lower().lstrip("."))
    if reader is None:
        raise DocumentError("this file type is not supported")
    try:
        sections = reader(data)
    except DocumentError:
        raise
    except Exception as exc:  # parsers raise many types on malformed files
        raise DocumentError("the file is damaged or could not be read") from exc

    doc_id = document_id(data)
    pages = [
        Document(text, metadata={"source": name, "doc_id": doc_id, "page": page})
        for text, page in sections
        if text.strip()
    ]
    if not pages:
        raise DocumentError("no text found (scanned documents need OCR first)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(pages)
