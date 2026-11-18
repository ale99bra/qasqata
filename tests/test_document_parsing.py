from src.document_parser import parse_document


def test_parse_pdf_preserves_page_boundaries(tmp_path):
    from io import BytesIO
    from PyPDF2 import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    pdf_bytes = BytesIO()
    writer.write(pdf_bytes)

    source = tmp_path / "company.pdf"
    source.write_bytes(pdf_bytes.getvalue())

    document = parse_document(str(source))

    assert document.metadata["num_pages"] == 2
    assert document.metadata["page_texts"] == ["", ""]


def test_parse_rtf_document(tmp_path):
    source = tmp_path / "company.rtf"
    source.write_text(r"{\rtf1\ansi Company headquarters are in Paris.}", encoding="utf-8")

    document = parse_document(str(source))

    assert "Company headquarters are in Paris." in document.content
    assert document.metadata["parser"] == "striprtf"
