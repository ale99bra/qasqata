import pytest

from src.document_parser import parse_document
from src.knowledge_sources import (
    is_policy_eligible_general_knowledge,
    wikipedia_attribution_metadata,
)
from populate_general_knowledge import (
    Article,
    Fetcher,
    MarkdownHTMLParser,
    collect_topic,
    fetch_rss,
    main,
    parse_args,
)


@pytest.fixture(autouse=True)
def online_test_mode(monkeypatch):
    monkeypatch.setenv("OFFLINE", "false")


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


def test_wikipedia_collection_saves_revision_attribution_and_passes_policy(
    tmp_path, monkeypatch
):
    import populate_general_knowledge as collector

    title = "Example article"
    revision_id = 12345
    metadata = wikipedia_attribution_metadata(
        title,
        revision_id=revision_id,
        revision_timestamp="2026-11-26T12:00:00Z",
    )
    metadata.update({
        "article_title": title,
        "source_url": "https://en.wikipedia.org/wiki/Example_article",
        "collection_method": "wikipedia_api",
    })
    monkeypatch.setattr(
        collector,
        "search_wikipedia",
        lambda *_args, **_kwargs: [{
            "content": "An attributed article excerpt.",
            "metadata": metadata,
        }],
    )

    articles = collector.fetch_wikipedia("example article", Fetcher(delay=0), 1)
    assert articles[0].source_revision_id == revision_id
    assert articles[0].source_revision_url.endswith(f"oldid={revision_id}")

    monkeypatch.setattr(collector, "fetch_wikipedia", lambda *_args: articles)
    count = collect_topic(
        "Example article",
        tmp_path,
        1,
        ["wikipedia"],
        [],
        [],
        [],
        False,
        False,
        Fetcher(delay=0),
    )

    files = list((tmp_path / "example_article").glob("*.md"))
    assert count == 1
    assert len(files) == 1
    document = parse_document(str(files[0]))
    assert document.metadata["source"] == "Wikipedia"
    assert document.metadata["collection_method"] == "wikipedia_api"
    assert document.metadata["source_revision_id"] == revision_id
    assert document.metadata["source_revision_url"].endswith(f"oldid={revision_id}")
    assert document.metadata["source_revision_timestamp"] == "2026-11-26T12:00:00Z"
    assert document.metadata["source_history_url"] == metadata["source_history_url"]
    assert document.metadata["attribution_text"] == metadata["attribution_text"]
    assert is_policy_eligible_general_knowledge(document.metadata)


def test_collection_interleaves_wikidata_and_wikipedia_within_topic_limit(
    tmp_path, monkeypatch
):
    import populate_general_knowledge as collector

    calls = []

    def fake_wikidata(_topic, _fetcher, limit):
        calls.append(("wikidata", limit))
        return [
            Article(
                f"Wikidata item {index}",
                "Wikidata structured data",
                f"https://www.wikidata.org/wiki/Q{index}",
                "wikidata_api",
                f"Structured fact {index}.",
                source_license="CC0-1.0",
                license_url="https://www.wikidata.org/wiki/Wikidata:Copyright",
            )
            for index in range(1, limit + 1)
        ]

    def fake_wikipedia(_topic, _fetcher, limit):
        calls.append(("wikipedia", limit))
        articles = []
        for index in range(1, limit + 1):
            title = f"Wikipedia article {index}"
            revision_id = 1000 + index
            metadata = wikipedia_attribution_metadata(title, revision_id)
            articles.append(Article(
                title,
                "Wikipedia",
                f"https://en.wikipedia.org/wiki/Wikipedia_article_{index}",
                "wikipedia_api",
                f"Narrative article {index}.",
                source_license=metadata["source_license"],
                license_url=metadata["license_url"],
                source_revision_id=metadata["source_revision_id"],
                source_revision_url=metadata["source_revision_url"],
                source_history_url=metadata["source_history_url"],
                attribution_text=metadata["attribution_text"],
                content_change_notice=metadata["content_change_notice"],
            ))
        return articles

    monkeypatch.setattr(collector, "fetch_wikidata", fake_wikidata)
    monkeypatch.setattr(collector, "fetch_wikipedia", fake_wikipedia)

    count = collect_topic(
        "Nuclear fusion",
        tmp_path,
        4,
        ["wikidata", "wikipedia"],
        [],
        [],
        [],
        False,
        False,
        Fetcher(delay=0),
    )

    documents = [
        parse_document(str(path))
        for path in (tmp_path / "nuclear_fusion").glob("*.md")
    ]
    sources = [document.metadata["source"] for document in documents]
    assert count == 4
    assert calls == [("wikidata", 4), ("wikipedia", 4)]
    assert sources.count("Wikidata structured data") == 2
    assert sources.count("Wikipedia") == 2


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


def test_cli_accepts_multiple_topics_and_defaults_to_both_sources():
    args = parse_args(["--topics", "astronomy,physics"])

    assert args.topics_list == ["astronomy", "physics"]
    assert args.sources_list == ["wikidata", "wikipedia"]


def test_cli_allows_wikipedia_only_when_explicitly_selected():
    args = parse_args(["--topic", "example", "--sources", "wikipedia"])

    assert args.sources_list == ["wikipedia"]


def test_cli_returns_failure_when_a_source_fails(monkeypatch, tmp_path):
    import populate_general_knowledge as collector

    monkeypatch.setattr(collector, "Fetcher", lambda: object())

    def fail_source(*_args, **_kwargs):
        raise RuntimeError("rights service unavailable")

    monkeypatch.setattr(collector, "fetch_wikidata", fail_source)

    args = [
        "--topic", "example",
        "--sources", "wikidata",
        "--output-dir", str(tmp_path),
    ]
    result = collector.collect_documents(args)

    assert result["total_documents"] == 0
    assert any("rights service unavailable" in error for error in result["errors"])
    assert main(args) == 1


def test_cli_rejects_collection_in_offline_mode(monkeypatch):
    import populate_general_knowledge as collector

    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        collector,
        "Fetcher",
        lambda: pytest.fail("offline collection must not create a fetcher"),
    )

    assert collector.main(["--topic", "example"]) == 1


def test_cli_rejects_unknown_sources_and_arbitrary_urls():
    with pytest.raises(SystemExit):
        parse_args(["--topic", "example", "--sources", "unknown"])
    with pytest.raises(SystemExit):
        parse_args(["--topic", "example", "--url", "https://example.test/article"])
