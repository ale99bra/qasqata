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
    assert document.metadata["parser"] == "pdfplumber"


def test_parse_rtf_document(tmp_path):
    source = tmp_path / "company.rtf"
    source.write_text(r"{\rtf1\ansi Company headquarters are in Paris.}", encoding="utf-8")

    document = parse_document(str(source))

    assert "Company headquarters are in Paris." in document.content
    assert document.metadata["parser"] == "striprtf"


def test_markdown_frontmatter_becomes_metadata_and_is_removed_from_content(tmp_path):
    source = tmp_path / "article.md"
    source.write_text(
        '---\n'
        'source: "Wikipedia API"\n'
        'source_url: "https://en.wikipedia.org/wiki/Example"\n'
        'article_title: "Example Article"\n'
        'word_count: 42\n'
        '---\n\n'
        '# Example Article\n\nCollected reference text.\n',
        encoding="utf-8",
    )

    document = parse_document(str(source))

    assert document.metadata["source"] == "Wikipedia API"
    assert document.metadata["source_url"] == "https://en.wikipedia.org/wiki/Example"
    assert document.metadata["article_title"] == "Example Article"
    assert document.metadata["word_count"] == 42
    assert document.content.startswith("# Example Article")
    assert "source_url:" not in document.content


def test_markdown_without_article_title_uses_first_heading(tmp_path):
    source = tmp_path / "legacy_article.md"
    source.write_text(
        '---\nsource: "GitHub README API"\n---\n\n# Legacy title\n\nText.\n',
        encoding="utf-8",
    )

    document = parse_document(str(source))

    assert document.metadata["article_title"] == "Legacy title"
