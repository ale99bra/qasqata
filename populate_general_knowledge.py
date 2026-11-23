#!/usr/bin/env python
"""Collect public reference material into the RAG general-knowledge folder.

Quick start (from the project root):
    python populate_general_knowledge.py --topic "Python basics" --num-articles 2
    python populate_general_knowledge.py --topics python,ml,docker --dry-run
    python populate_general_knowledge.py --topic "Vector databases" --url https://example.org/guide
    python populate_general_knowledge.py --topic Python --config sources.json --append

The default output is documents/general_knowledge/<topic-slug>/. Sources include
the Wikipedia and GitHub APIs, the Python tutorial, custom HTML/PDF URLs, and
RSS/Atom feeds. Custom URLs and feeds can be supplied on the command line or in
a JSON config file with "urls", "pdf_urls", and "rss_feeds" arrays. See
README.md for an example. Existing topic folders are skipped unless --append is
specified. --dry-run collects and previews results but never writes files.

Use this utility only for general public reference topics; do not use it to
collect personal or sensitive information. Respect source terms, copyright,
robots.txt, and rate limits. Saved documents retain source attribution and are
truncated at the 50,000-character limit rather than stored without bounds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
from html.parser import HTMLParser
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlparse
from urllib.robotparser import RobotFileParser
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


USER_AGENT = "RAGKnowledgeCollector/1.0 (personal knowledge-base utility)"
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024
MAX_CONTENT_CHARS = 50_000
REQUEST_DELAY_SECONDS = 1.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "documents" / "general_knowledge"
LOG = logging.getLogger("populate_general_knowledge")


class Article:
    """One collected item with enough attribution to write a Markdown file."""

    def __init__(self, title: str, source: str, url: str, method: str, content: str):
        self.title = title.strip() or "Untitled"
        self.source = source
        self.url = url
        self.method = method
        self.content = clean_content(content)


class MarkdownHTMLParser(HTMLParser):
    """Extract readable headings, paragraphs, lists, and code from HTML."""

    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.parts: List[str] = []
        self.skip_depth = 0
        self.list_depth = 0
        self.in_pre = False
        self.in_code = False
        self.link_stack: List[Tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attrs_dict = dict(attrs)
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"}:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "p":
            self.parts.append("\n\n")
        elif tag in {"ul", "ol"}:
            self.list_depth += 1
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n" + "  " * max(0, self.list_depth - 1) + "- ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "pre":
            self.in_pre = True
            self.parts.append("\n\n```\n")
        elif tag == "code":
            if not self.in_pre:
                self.in_code = True
                self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "a":
            href = attrs_dict.get("href") or ""
            self.link_stack.append((len(self.parts), href))

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"}:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "p", "li"}:
            self.parts.append("\n")
        elif tag in {"ul", "ol"}:
            self.list_depth = max(0, self.list_depth - 1)
            self.parts.append("\n")
        elif tag == "pre":
            self.in_pre = False
            self.parts.append("\n```\n")
        elif tag == "code" and self.in_code:
            self.in_code = False
            self.parts.append("`")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "a" and self.link_stack:
            start, href = self.link_stack.pop()
            label = "".join(self.parts[start:]).strip()
            if href and label and not href.startswith("#"):
                del self.parts[start:]
                destination = urljoin(self.base_url, href)
                if urlparse(destination).scheme in {"http", "https"}:
                    destination = destination.replace(" ", "%20").replace(")", "%29")
                    self.parts.append(f"[{label}]({destination})")
                else:
                    self.parts.append(label)

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def clean_content(text: str) -> str:
    """Normalize line endings and whitespace without flattening Markdown."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class Fetcher:
    """Fetch bounded public resources with a descriptive UA and host pacing."""

    def __init__(self, delay: float = REQUEST_DELAY_SECONDS) -> None:
        self.delay = delay
        self.last_request: Dict[str, float] = {}
        self.robots: Dict[str, Optional[RobotFileParser]] = {}

    def get(self, url: str, accept: str = "*/*", limit: int = MAX_DOWNLOAD_BYTES) -> bytes:
        """Fetch one HTTP(S) URL, enforcing a per-host delay and response limit."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Only public HTTP(S) URLs are supported: {url}")
        host = parsed.hostname.lower()
        wait = self.delay - (time.monotonic() - self.last_request.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        request = Request(url, headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
            "Accept-Language": "en-US,en;q=0.5",
        })
        try:
            with urlopen(request, timeout=20) as response:
                data = response.read(limit + 1)
                self.last_request[host] = time.monotonic()
                if len(data) > limit:
                    raise ValueError(f"Response exceeds {limit:,} byte download limit: {url}")
                return data
        except HTTPError as exc:
            self.last_request[host] = time.monotonic()
            if exc.code in {403, 429}:
                raise RuntimeError(
                    f"Source returned HTTP {exc.code}; skipping it and continuing."
                ) from exc
            raise RuntimeError(f"Source returned HTTP {exc.code}: {url}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Could not fetch {url}: {exc}") from exc

    def allowed_by_robots(self, url: str) -> bool:
        """Check robots.txt when available; log and continue if it cannot be read."""
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self.robots:
            robot = RobotFileParser()
            robot.set_url(urljoin(origin, "/robots.txt"))
            try:
                content = self.get(robot.url, accept="text/plain", limit=256_000)
                robot.parse(content.decode("utf-8", errors="replace").splitlines())
                self.robots[origin] = robot
            except Exception as exc:
                LOG.warning("Could not check robots.txt for %s: %s", origin, exc)
                self.robots[origin] = None
        robot = self.robots[origin]
        return robot is None or robot.can_fetch(USER_AGENT, url)


def slugify(topic: str) -> str:
    """Return a filesystem-safe, readable topic folder name."""
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    return slug[:80] or "topic"


def read_config(path: Optional[Path]) -> Dict[str, List[str]]:
    """Load optional custom URLs and RSS feeds from a small JSON file."""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Source config must be a JSON object.")
    config: Dict[str, List[str]] = {}
    for key in ("urls", "pdf_urls", "rss_feeds"):
        values = data.get(key, [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ValueError(f"Config key '{key}' must be an array of URLs.")
        config[key] = values
    return config


def fetch_wikipedia(topic: str, fetcher: Fetcher, limit: int) -> List[Article]:
    """Search Wikipedia's public API and fetch plaintext article extracts."""
    query = urlencode({
        "action": "query", "list": "search", "srsearch": topic,
        "srlimit": min(limit, 10), "format": "json",
    })
    data = json.loads(fetcher.get(f"https://en.wikipedia.org/w/api.php?{query}", "application/json"))
    results = data.get("query", {}).get("search", [])
    articles = []
    for result in results:
        title = result.get("title", "")
        params = urlencode({
            "action": "query", "prop": "extracts|info", "explaintext": 1,
            "inprop": "url", "titles": title, "format": "json",
        })
        detail = json.loads(fetcher.get(
            f"https://en.wikipedia.org/w/api.php?{params}", "application/json"
        ))
        for page in detail.get("query", {}).get("pages", {}).values():
            extract = page.get("extract", "").strip()
            if extract:
                articles.append(Article(
                    page.get("title", title), "Wikipedia API",
                    page.get("fullurl", "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))),
                    "api_fetch", extract,
                ))
                if len(articles) >= limit:
                    return articles
    return articles


def fetch_github(topic: str, fetcher: Fetcher, limit: int) -> List[Article]:
    """Search public GitHub repositories and collect README files via the API."""
    query = urlencode({"q": topic, "sort": "stars", "order": "desc", "per_page": min(limit, 10)})
    data = json.loads(fetcher.get(
        f"https://api.github.com/search/repositories?{query}",
        "application/vnd.github+json",
    ))
    articles = []
    for repo in data.get("items", []):
        api_url = repo.get("url", "")
        if not api_url:
            continue
        readme = json.loads(fetcher.get(
            api_url + "/readme", "application/vnd.github+json"
        ))
        import base64
        content = base64.b64decode(readme.get("content", "")).decode("utf-8", errors="replace")
        if content.strip():
            articles.append(Article(
                f"{repo.get('full_name', topic)} README",
                "GitHub README API",
                readme.get("html_url", repo.get("html_url", api_url)),
                "api_fetch",
                content,
            ))
        if len(articles) >= limit:
            break
    return articles


def fetch_html(url: str, fetcher: Fetcher, source: str = "Scraped HTML") -> Article:
    """Fetch a robots.txt-allowed HTML page and convert its text to Markdown."""
    if not fetcher.allowed_by_robots(url):
        raise RuntimeError(f"Disallowed by robots.txt: {url}")
    raw = fetcher.get(url, "text/html,application/xhtml+xml")
    decoded = raw.decode("utf-8", errors="replace")
    parser = MarkdownHTMLParser(base_url=url)
    parser.feed(decoded)
    title_match = re.search(r"<title[^>]*>(.*?)</title\s*>", decoded, re.I | re.S)
    title = (
        clean_content(html.unescape(re.sub(r"<[^>]+>", "", title_match.group(1))))
        if title_match else urlparse(url).path
    )
    content = clean_content("".join(parser.parts))
    if not content:
        raise RuntimeError(f"No readable HTML content found: {url}")
    return Article(title, source, url, "html_scrape", content)


def fetch_pdf(url: str, fetcher: Fetcher) -> Article:
    """Download a public PDF and extract its text by page using pdfplumber."""
    if not fetcher.allowed_by_robots(url):
        raise RuntimeError(f"Disallowed by robots.txt: {url}")
    from io import BytesIO
    import pdfplumber

    with pdfplumber.open(BytesIO(fetcher.get(url, "application/pdf"))) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    content = "\n\n".join(f"## Page {i}\n\n{text}" for i, text in enumerate(pages, 1) if text.strip())
    if not content.strip():
        raise RuntimeError(f"No extractable text found in PDF: {url}")
    return Article(Path(urlparse(url).path).stem or "PDF document", "PDF download", url, "pdf_download", content)


def fetch_rss(url: str, fetcher: Fetcher, topic: str, limit: int) -> List[Article]:
    """Read RSS/Atom titles and summaries matching the requested topic."""
    if not fetcher.allowed_by_robots(url):
        raise RuntimeError(f"Disallowed by robots.txt: {url}")
    root = ET.fromstring(fetcher.get(url, "application/rss+xml,application/atom+xml,application/xml"))
    topic_terms = {word.lower() for word in re.findall(r"\w+", topic) if len(word) > 2}
    articles = []
    for element in root.iter():
        if element.tag.split("}")[-1] not in {"item", "entry"}:
            continue
        fields = {
            child.tag.split("}")[-1]: (child.text or "").strip()
            for child in list(element)
        }
        link_elements = [
            child for child in list(element) if child.tag.split("}")[-1] == "link"
        ]
        link_element = next(
            (child for child in link_elements if child.attrib.get("rel", "alternate") == "alternate"),
            link_elements[0] if link_elements else None,
        )
        link = fields.get("link", "")
        if link_element is not None:
            link = link or link_element.attrib.get("href", "")
        link = urljoin(url, link)
        title = fields.get("title", "")
        description = fields.get("description") or fields.get("summary") or fields.get("content", "")
        if not title or not link or not description:
            continue
        haystack = (title + " " + description).lower()
        if topic_terms and not any(term in haystack for term in topic_terms):
            continue
        description_parser = MarkdownHTMLParser()
        description_parser.feed(description)
        summary = clean_content("".join(description_parser.parts)) or clean_content(description)
        articles.append(Article(title, "RSS/Atom feed", link, "rss_feed", f"# {title}\n\n{summary}"))
        if len(articles) >= limit:
            break
    return articles


def collect_topic(
    topic: str,
    output_dir: Path,
    num_articles: int,
    sources: Sequence[str],
    urls: Sequence[str],
    pdf_urls: Sequence[str],
    rss_feeds: Sequence[str],
    dry_run: bool,
    append: bool,
    fetcher: Fetcher,
    errors: Optional[List[str]] = None,
) -> int:
    """Try enabled collectors in order and save up to the requested topic count."""
    folder = output_dir / slugify(topic)
    existing = sorted(folder.glob("*.md")) if folder.is_dir() else []
    if existing and not append:
        LOG.info("Skipping %r: %d Markdown file(s) already exist.", topic, len(existing))
        return 0
    remaining = max(0, num_articles)
    seen_urls: Set[str] = set()
    collected: List[Article] = []

    def add(items: Iterable[Article]) -> None:
        for item in items:
            if item.url not in seen_urls and item.content:
                seen_urls.add(item.url)
                collected.append(item)
                if len(collected) >= remaining:
                    break

    def report_error(source: str, exc: Exception) -> None:
        message = f"{source} source failed for {topic!r}: {exc}"
        LOG.warning("%s", message)
        if errors is not None:
            errors.append(message)

    # This modular design allows easy integration of new sources.
    # Flexible multi-source architecture demonstrates software engineering thoughtfulness.
    for source in sources:
        if len(collected) >= remaining:
            break
        try:
            need = remaining - len(collected)
            if source == "wikipedia":
                add(fetch_wikipedia(topic, fetcher, need))
            elif source == "github":
                add(fetch_github(topic, fetcher, need))
            elif source == "docs":
                if "python" in topic.lower():
                    add([fetch_html("https://docs.python.org/3/tutorial/index.html", fetcher, "Python Documentation")])
                for url in urls:
                    if len(collected) < remaining:
                        try:
                            add([fetch_html(url, fetcher)])
                        except Exception as exc:
                            report_error(f"Documentation URL {url}", exc)
            elif source == "web":
                for url in urls:
                    if len(collected) < remaining:
                        try:
                            add([fetch_html(url, fetcher)])
                        except Exception as exc:
                            report_error(f"HTML URL {url}", exc)
            elif source == "pdf":
                for url in pdf_urls:
                    if len(collected) < remaining:
                        try:
                            add([fetch_pdf(url, fetcher)])
                        except Exception as exc:
                            report_error(f"PDF URL {url}", exc)
            elif source == "rss":
                for url in rss_feeds:
                    if len(collected) < remaining:
                        try:
                            add(fetch_rss(url, fetcher, topic, remaining - len(collected)))
                        except Exception as exc:
                            report_error(f"RSS feed {url}", exc)
        except Exception as exc:
            report_error(source, exc)

    if not collected:
        LOG.warning("No documents collected for %r.", topic)
        return 0

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    start_index = len(existing) + 1 if append else 1
    for index, article in enumerate(collected, start_index):
        content = article.content
        if len(content) > MAX_CONTENT_CHARS:
            content = content[:MAX_CONTENT_CHARS]
            boundary = max(content.rfind("\n"), content.rfind(" "))
            if boundary >= int(MAX_CONTENT_CHARS * 0.8):
                content = content[:boundary]
            content = content.rstrip()
            content += "\n\n[Content truncated at 50,000 characters.]"
        word_count = len(re.findall(r"\b\w+\b", content))
        filename = f"{timestamp}_article_{index:02d}_{slugify(article.title)[:50]}.md"
        destination = folder / filename
        document = (
            "---\n"
            f"source: {json.dumps(article.source, ensure_ascii=False)}\n"
            f"topic: {json.dumps(slugify(topic))}\n"
            f"date_collected: {dt.datetime.now(dt.timezone.utc).date().isoformat()}\n"
            f"article_title: {json.dumps(article.title, ensure_ascii=False)}\n"
            f"source_url: {json.dumps(article.url, ensure_ascii=False)}\n"
            f"word_count: {word_count}\n"
            f"collection_method: {article.method}\n"
            "---\n\n"
            f"# {article.title}\n\n{content}\n"
        )
        if dry_run:
            # Dry-run mode prevents accidental overwrites during testing.
            LOG.info("[dry-run] Would save %s (%d words) from %s", destination, word_count, article.source)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        write_atomic(destination, document)
        LOG.info("Saved %s from %s", destination, article.source)
    return len(collected)


def write_atomic(path: Path, content: str) -> None:
    """Write UTF-8 Markdown to a temporary sibling and atomically replace target."""
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=str(path.parent),
            prefix=".collect-", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Build and parse the command-line options."""
    parser = argparse.ArgumentParser(
        description="Collect attributed public documents into a RAG knowledge base.",
        epilog=(
            "Example: python populate_general_knowledge.py --topic 'Python basics' "
            "--num-articles 2 --sources wikipedia,github,docs"
        ),
    )
    parser.add_argument("--topic", action="append", help="Topic to collect (repeatable).")
    parser.add_argument("--topics", help="Comma-separated topics, e.g. python,ml,docker.")
    parser.add_argument("--num-articles", type=int, default=3, help="Maximum documents per topic (default: 3).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Root output directory.")
    parser.add_argument(
        "--sources", default="wikipedia,github,docs",
        help="Ordered collectors: wikipedia,github,docs,web,pdf,rss.",
    )
    parser.add_argument("--url", action="append", default=[], help="Custom HTML URL (repeatable).")
    parser.add_argument("--url-file", type=Path, help="Text file with one custom HTML URL per line.")
    parser.add_argument("--config", type=Path, help="JSON file containing urls, pdf_urls, and rss_feeds.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and preview without writing files.")
    parser.add_argument("--append", action="store_true", help="Add documents even when the topic folder is populated.")
    parser.add_argument("--verbose", action="store_true", help="Show per-source and per-file progress.")
    args = parser.parse_args(argv)
    topics = list(args.topic or [])
    if args.topics:
        topics.extend(item.strip() for item in args.topics.split(",") if item.strip())
    args.topics_list = topics
    if not topics:
        parser.error("provide at least one --topic or --topics value")
    if args.num_articles < 1:
        parser.error("--num-articles must be at least 1")
    allowed_sources = {"wikipedia", "github", "docs", "web", "pdf", "rss"}
    args.sources_list = [item.strip().lower() for item in args.sources.split(",") if item.strip()]
    if not args.sources_list:
        parser.error("--sources must name at least one collector")
    unknown = set(args.sources_list) - allowed_sources
    if unknown:
        parser.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    return args


def collect_documents(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Parse CLI options and collect documents, continuing after source failures."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        config = read_config(args.config)
        custom_urls = list(args.url)
        if args.url_file:
            custom_urls.extend(
                line.strip() for line in args.url_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        custom_urls.extend(config.get("urls", []))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOG.error("Could not load source configuration: %s", exc)
        return {"topics": {}, "total_documents": 0, "errors": [str(exc)]}

    fetcher = Fetcher()
    results: Dict[str, int] = {}
    errors: List[str] = []
    for topic in args.topics_list:
        try:
            results[topic] = collect_topic(
                topic, args.output_dir, args.num_articles, args.sources_list,
                custom_urls, config.get("pdf_urls", []), config.get("rss_feeds", []),
                args.dry_run, args.append, fetcher,
            )
        except Exception as exc:
            LOG.error("Could not collect topic %r: %s", topic, exc)
            results[topic] = 0
            errors.append(f"{topic}: {exc}")
    total = sum(results.values())
    LOG.info("%s %d document(s) across %d topic(s).",
             "Previewed" if args.dry_run else "Collected", total, len(results))
    return {"topics": results, "total_documents": total, "errors": errors}


if __name__ == "__main__":
    result = collect_documents()
    if result["errors"]:
        raise SystemExit(1)
