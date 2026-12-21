import io

import pytest
from docx import Document as DocxDocument
from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

from knowbot.config import CHUNK_SIZE
from knowbot.documents import DocumentError, load_chunks


def make_pdf(*pages):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def encrypted_pdf():
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf("secret"))))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_keeps_page_numbers():
    chunks = load_chunks("a.PDF", make_pdf("first page", "second page"))
    assert [(c.page_content, c.metadata["page"]) for c in chunks] == [
        ("first page", 1), ("second page", 2)]
    assert chunks[0].metadata["source"] == "a.PDF"


def test_docx_reads_paragraphs_and_tables():
    doc = DocxDocument()
    doc.add_paragraph("intro")
    table = doc.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "key", "value"
    buffer = io.BytesIO()
    doc.save(buffer)
    assert load_chunks("a.docx", buffer.getvalue())[0].page_content == "intro\nkey | value"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_txt_encodings(encoding):
    assert load_chunks("a.txt", "café".encode(encoding))[0].page_content == "café"


def test_long_text_is_split():
    chunks = load_chunks("a.txt", b"some words here. " * 300)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= CHUNK_SIZE for c in chunks)


@pytest.mark.parametrize("name, data, message", [
    ("a.pdf", b"not a pdf", "damaged"),
    ("a.docx", b"not a docx", "damaged"),
    ("a.pdf", make_pdf(""), "no text"),
    ("a.txt", b"  \n", "no text"),
    ("a.exe", b"x", "not supported"),
    ("a.pdf", encrypted_pdf(), "password"),
], ids=["bad-pdf", "bad-docx", "blank-pdf", "blank-txt", "bad-type", "encrypted"])
def test_unusable_files_are_reported(name, data, message):
    with pytest.raises(DocumentError, match=message):
        load_chunks(name, data)
