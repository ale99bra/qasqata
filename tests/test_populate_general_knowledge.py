import pytest

from populate_general_knowledge import (
    Article,
    Fetcher,
    MarkdownHTMLParser,
    collect_topic,
    fetch_rss,
    parse_args,
)


def test_unavailable_source_falls_back_to_cc0_wikidata(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    def nasa_unavailable(*_args):
        raise RuntimeError("rights service unavailable")

    monkeypatch.setattr(
        collector,
        "fetch_nasa_ntrs",
        nasa_unavailable,
    )
    monkeypatch.setattr(
        collector,
        "fetch_wikidata",
        lambda *_args: [
            Article(
                "Stellar evolution",
                "Wikidata structured data",
                "https://www.wikidata.org/wiki/Q123",
                "wikidata_api",
                "# Stellar evolution\n\nCC0 structured fact.",
                source_license="CC0-1.0",
                license_url="https://www.wikidata.org/wiki/Wikidata:Copyright",
                references=["https://example.test/statement-source"],
            )
        ],
    )

    count = collect_topic(
        "Vector Search",
        tmp_path,
        1,
        ["nasa_ntrs", "wikidata"],
        [],
        [],
        [],
        False,
        False,
        Fetcher(delay=0),
    )

    files = list((tmp_path / "vector_search").glob("*.md"))
    assert count == 1
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert text.startswith("---\nsource: \"Wikidata structured data\"")
    assert 'article_title: "Stellar evolution"' in text
    assert 'source_url: "https://www.wikidata.org/wiki/Q123"' in text
    assert 'source_license: "CC0-1.0"' in text
    assert 'references: ["https://example.test/statement-source"]' in text
    assert "collection_method: wikidata_api" in text
    assert "CC0 structured fact." in text


def test_dry_run_does_not_create_topic_folder(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    monkeypatch.setattr(
        collector,
        "fetch_wikidata",
        lambda *_args: [Article(
            "Article",
            "Wikidata structured data",
            "https://www.wikidata.org/wiki/Q123",
            "wikidata_api",
            "text",
            source_license="CC0-1.0",
            license_url="https://www.wikidata.org/wiki/Wikidata:Copyright",
        )],
    )

    count = collect_topic(
        "Example",
        tmp_path,
        1,
        ["wikidata"],
        [],
        [],
        [],
        True,
        False,
        Fetcher(delay=0),
    )

    assert count == 1
    assert not (tmp_path / "example").exists()


def test_existing_topic_is_skipped_without_append(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    folder = tmp_path / "existing"
    folder.mkdir()
    (folder / "already.md").write_text(
        '---\n'
        'source: "Wikidata structured data"\n'
        'collection_method: wikidata_api\n'
        'source_license: "CC0-1.0"\n'
        'license_url: "https://www.wikidata.org/wiki/Wikidata:Copyright"\n'
        '---\n\nExisting CC0 data.\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        collector,
        "fetch_wikidata",
        lambda *_args: (_ for _ in ()).throw(AssertionError("collector should not run")),
    )

    count = collect_topic(
        "Existing",
        tmp_path,
        1,
        ["wikidata"],
        [],
        [],
        [],
        False,
        False,
        Fetcher(delay=0),
    )

    assert count == 0
    assert "Existing CC0 data." in (folder / "already.md").read_text(encoding="utf-8")


def test_legacy_unlicensed_topic_does_not_block_safe_repopulation(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    folder = tmp_path / "example"
    folder.mkdir()
    legacy_file = folder / "wikipedia.md"
    legacy_file.write_text(
        '---\nsource: "Wikipedia API"\ncollection_method: api_fetch\n---\nLegacy text.\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        collector,
        "fetch_wikidata",
        lambda *_args: [Article(
            "Example",
            "Wikidata structured data",
            "https://www.wikidata.org/wiki/Q123",
            "wikidata_api",
            "An approved fact.",
            source_license="CC0-1.0",
            license_url="https://www.wikidata.org/wiki/Wikidata:Copyright",
        )],
    )

    count = collect_topic(
        "Example",
        tmp_path,
        1,
        ["wikidata"],
        [],
        [],
        [],
        False,
        False,
        Fetcher(delay=0),
    )

    files = list(folder.glob("*.md"))
    assert count == 1
    assert len(files) == 2
    assert legacy_file.read_text(encoding="utf-8").endswith("Legacy text.\n")


def test_html_parser_keeps_markdown_structure_and_omits_navigation():
    parser = MarkdownHTMLParser(base_url="https://example.test/docs/")
    parser.feed(
        "<nav>ignore</nav><h1>Guide</h1><p>Readable <code>code</code> and "
        "<a href='chapter'>chapter</a> plus "
        "<a href='javascript:alert(1)'>unsafe</a>.</p>"
        "<ul><li>First</li><li>Second</li></ul><script>ignore()</script>"
    )

    output = "".join(parser.parts)

    assert "# Guide" in output
    assert "`code`" in output
    assert "[chapter](https://example.test/docs/chapter)" in output
    assert "javascript:" not in output
    assert "- First" in output
    assert "ignore" not in output


def test_html_entities_are_decoded_once():
    parser = MarkdownHTMLParser()
    parser.feed("<p>&amp;amp;</p>")

    assert "".join(parser.parts).strip() == "&amp;"


def test_rss_reader_supports_atom_link_attributes_and_topic_filter():
    class FakeFetcher:
        def allowed_by_robots(self, _url):
            return True

        def get(self, *_args, **_kwargs):
            return b"""<?xml version="1.0"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
              <entry>
                <title>Python release notes</title>
                <link href="https://example.test/python"/>
                <summary>New Python features.</summary>
              </entry>
              <entry>
                <title>Gardening tips</title>
                <link href="https://example.test/garden"/>
                <summary>Plant a garden.</summary>
              </entry>
            </feed>"""

    articles = fetch_rss("https://example.test/feed.xml", FakeFetcher(), "Python", 3)

    assert len(articles) == 1
    assert articles[0].url == "https://example.test/python"
    assert "New Python features." in articles[0].content


def test_cli_accepts_multiple_topics_and_defaults_to_rights_filtered_sources():
    args = parse_args(["--topics", "astronomy,physics"])

    assert args.topics_list == ["astronomy", "physics"]
    assert args.sources_list == ["wikidata", "nasa_ntrs"]


def test_cli_rejects_non_public_domain_sources_and_arbitrary_urls():
    with pytest.raises(SystemExit):
        parse_args(["--topic", "example", "--sources", "wikipedia"])

    with pytest.raises(SystemExit):
        parse_args(["--topic", "example", "--url", "https://example.test/article"])
