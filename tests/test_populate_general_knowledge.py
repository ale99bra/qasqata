import json

from populate_general_knowledge import (
    Article,
    Fetcher,
    MarkdownHTMLParser,
    collect_topic,
    collect_documents,
    fetch_rss,
    parse_args,
    read_config,
)


def test_source_failure_falls_back_and_writes_attributed_markdown(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    def wikipedia_unavailable(*_args):
        raise RuntimeError("offline")

    monkeypatch.setattr(collector, "fetch_wikipedia", wikipedia_unavailable)
    monkeypatch.setattr(
        collector,
        "fetch_github",
        lambda *_args: [
            Article(
                "Vector Search",
                "GitHub README API",
                "https://github.com/example/vector-search",
                "api_fetch",
                "# Vector Search\n\nUseful public documentation.",
            )
        ],
    )

    count = collect_topic(
        "Vector Search",
        tmp_path,
        1,
        ["wikipedia", "github"],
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
    assert text.startswith("---\nsource: \"GitHub README API\"")
    assert 'article_title: "Vector Search"' in text
    assert 'source_url: "https://github.com/example/vector-search"' in text
    assert "collection_method: api_fetch" in text
    assert "Useful public documentation." in text


def test_dry_run_does_not_create_topic_folder(tmp_path, monkeypatch):
    import populate_general_knowledge as collector

    monkeypatch.setattr(
        collector,
        "fetch_wikipedia",
        lambda *_args: [Article("Article", "Wikipedia API", "https://example.test/a", "api_fetch", "text")],
    )

    count = collect_topic(
        "Example",
        tmp_path,
        1,
        ["wikipedia"],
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
    (folder / "already.md").write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        collector,
        "fetch_wikipedia",
        lambda *_args: (_ for _ in ()).throw(AssertionError("collector should not run")),
    )

    count = collect_topic(
        "Existing",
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

    assert count == 0
    assert (folder / "already.md").read_text(encoding="utf-8") == "existing"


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


def test_cli_accepts_multiple_topics_and_source_config(tmp_path):
    config_path = tmp_path / "sources.json"
    config_path.write_text(json.dumps({"urls": ["https://example.test/docs"]}), encoding="utf-8")
    args = parse_args(["--topics", "python,ml", "--config", str(config_path)])

    assert args.topics_list == ["python", "ml"]
    assert read_config(config_path)["urls"] == ["https://example.test/docs"]


def test_invalid_config_is_reported_without_network_requests(tmp_path):
    result = collect_documents([
        "--topic", "example",
        "--config", str(tmp_path / "missing.json"),
    ])

    assert result["total_documents"] == 0
    assert result["errors"]
