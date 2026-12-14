#!/usr/bin/env python
"""Collect rights-filtered public knowledge into the RAG general-knowledge folder.

Quick start (from the project root):
    python populate_general_knowledge.py --topic "stellar evolution" --num-articles 2
    python populate_general_knowledge.py --topics astronomy,physics --dry-run

The default output is documents/general_knowledge/<topic-slug>/. Wikidata
structured facts and Wikipedia text under CC BY-SA 4.0 are selected by default;
use --sources wikidata to exclude Wikipedia. Arbitrary URLs and items with
unknown rights are not saved. Existing topic folders are skipped unless
--append is specified. --dry-run previews results but never writes files.

Use this utility only for general public reference topics; do not collect
personal or sensitive information. Saved documents retain source attribution
and rights metadata and are truncated at the 50,000-character limit.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlparse
from urllib.robotparser import RobotFileParser
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from src.document_parser import parse_document
from src.config import is_offline_mode
from src.knowledge_sources import (
    is_policy_eligible_general_knowledge,
    search_wikipedia,
    search_wikidata,
)


USER_AGENT = "RAGKnowledgeCollector/1.0 (personal knowledge-base utility)"
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024
MAX_CONTENT_CHARS = 50_000
REQUEST_DELAY_SECONDS = 1.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "documents" / "general_knowledge"
LOG = logging.getLogger("populate_general_knowledge")


class Article:
    """One collected item with enough attribution to write a Markdown file."""

    def __init__(
        self,
        title: str,
        source: str,
        url: str,
        method: str,
        content: str,
        source_license: Optional[str] = None,
        license_url: Optional[str] = None,
        rights_scope: Optional[str] = None,
        rights_evidence: Optional[str] = None,
        references: Optional[List[str]] = None,
        source_revision_id: Optional[int] = None,
        source_revision_url: Optional[str] = None,
        source_revision_timestamp: Optional[str] = None,
        source_history_url: Optional[str] = None,
        attribution_text: Optional[str] = None,
        content_change_notice: Optional[str] = None,
    ):
        self.title = title.strip() or "Untitled"
        self.source = source
        self.url = url
        self.method = method
        self.content = clean_content(content)
        self.source_license = source_license
        self.license_url = license_url
        self.rights_scope = rights_scope
        self.rights_evidence = rights_evidence
        self.references = references or []
        self.source_revision_id = source_revision_id
        self.source_revision_url = source_revision_url
        self.source_revision_timestamp = source_revision_timestamp
        self.source_history_url = source_history_url
        self.attribution_text = attribution_text
        self.content_change_notice = content_change_notice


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
        if is_offline_mode():
            raise RuntimeError(
                "Offline mode is enabled. Set OFFLINE=false to collect "
                "general knowledge from public sources."
            )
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
    """Collect Wikipedia text with revision and license attribution metadata."""
    records = search_wikipedia(topic, fetcher, limit=limit)
    return [
        Article(
            record["metadata"]["article_title"],
            record["metadata"]["source"],
            record["metadata"]["source_url"],
            record["metadata"]["collection_method"],
            record["content"],
            source_license=record["metadata"]["source_license"],
            license_url=record["metadata"]["license_url"],
            source_revision_id=record["metadata"].get("source_revision_id"),
            source_revision_url=record["metadata"].get("source_revision_url"),
            source_revision_timestamp=record["metadata"].get(
                "source_revision_timestamp"
            ),
            source_history_url=record["metadata"].get("source_history_url"),
            attribution_text=record["metadata"].get("attribution_text"),
            content_change_notice=record["metadata"].get("content_change_notice"),
        )
        for record in records
    ]


def fetch_wikidata(topic: str, fetcher: Fetcher, limit: int) -> List[Article]:
    """Collect CC0 structured-data descriptions from Wikidata."""
    records = search_wikidata(topic, fetcher, limit=limit)
    return [
        Article(
            record["metadata"]["article_title"],
            record["metadata"]["source"],
            record["metadata"]["source_url"],
            "wikidata_api",
            record["content"],
            source_license=record["metadata"]["source_license"],
            license_url=record["metadata"]["license_url"],
            rights_scope=record["metadata"]["rights_scope"],
            references=record["metadata"].get("references", []),
        )
        for record in records
    ]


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
    """Collect a balanced mix from enabled sources up to the topic count."""
    folder = output_dir / slugify(topic)
    existing = sorted(folder.glob("*.md")) if folder.is_dir() else []
    eligible_existing = []
    for existing_file in existing:
        try:
            existing_document = parse_document(str(existing_file))
        except (OSError, RuntimeError) as exc:
            LOG.warning("Could not verify existing source policy for %s: %s", existing_file, exc)
            continue
        if is_policy_eligible_general_knowledge(existing_document.metadata):
            eligible_existing.append(existing_file)
    if eligible_existing and not append:
        LOG.info(
            "Skipping %r: %d policy-eligible Markdown file(s) already exist.",
            topic,
            len(eligible_existing),
        )
        return 0
    remaining = max(0, num_articles)
    seen_urls: Set[str] = set()
    collected: List[Article] = []

    def report_error(source: str, exc: Exception) -> None:
        message = f"{source} source failed for {topic!r}: {exc}"
        LOG.warning("%s", message)
        if errors is not None:
            errors.append(message)

    allowed_sources = {"wikidata", "wikipedia"}
    selected_sources = list(dict.fromkeys(sources))
    articles_by_source: Dict[str, List[Article]] = {}
    for source in selected_sources:
        if source not in allowed_sources:
            report_error(
                source,
                ValueError(
                    "This collector only saves sources with an approved license "
                    "and required attribution: choose wikidata or wikipedia."
                ),
            )
    selected_sources = [
        source for source in selected_sources if source in allowed_sources
    ]

    for source in selected_sources:
        if remaining == 0:
            break
        try:
            if source == "wikidata":
                items = fetch_wikidata(topic, fetcher, remaining)
            else:
                items = fetch_wikipedia(topic, fetcher, remaining)
            eligible_items = []
            for item in items:
                metadata = {
                    "source": item.source,
                    "article_title": item.title,
                    "source_url": item.url,
                    "collection_method": item.method,
                    "source_license": item.source_license,
                    "license_url": item.license_url,
                    "rights_scope": item.rights_scope,
                    "rights_evidence": item.rights_evidence,
                    "source_revision_id": item.source_revision_id,
                    "source_revision_url": item.source_revision_url,
                    "source_history_url": item.source_history_url,
                    "attribution_text": item.attribution_text,
                    "content_change_notice": item.content_change_notice,
                }
                if not is_policy_eligible_general_knowledge(metadata):
                    report_error(
                        item.source,
                        ValueError(
                            "Item did not pass the configured license and attribution policy."
                        ),
                    )
                    continue
                if item.url and item.content:
                    eligible_items.append(item)
            articles_by_source[source] = eligible_items
        except Exception as exc:
            report_error(source, exc)

    # Interleave source results so an early source cannot consume the whole limit.
    source_positions = {source: 0 for source in selected_sources}
    while len(collected) < remaining:
        added_this_round = False
        for source in selected_sources:
            items = articles_by_source.get(source, [])
            position = source_positions[source]
            while position < len(items) and items[position].url in seen_urls:
                position += 1
            source_positions[source] = position
            if position >= len(items):
                continue
            item = items[position]
            source_positions[source] += 1
            seen_urls.add(item.url)
            collected.append(item)
            added_this_round = True
            if len(collected) >= remaining:
                break
        if not added_this_round:
            break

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
        metadata_lines = [
            f"source: {json.dumps(article.source, ensure_ascii=False)}",
            f"topic: {json.dumps(slugify(topic))}",
            f"date_collected: {dt.datetime.now(dt.timezone.utc).date().isoformat()}",
            f"article_title: {json.dumps(article.title, ensure_ascii=False)}",
            f"source_url: {json.dumps(article.url, ensure_ascii=False)}",
            f"word_count: {word_count}",
            f"collection_method: {article.method}",
        ]
        if article.source_license:
            metadata_lines.append(
                f"source_license: {json.dumps(article.source_license, ensure_ascii=False)}"
            )
        if article.license_url:
            metadata_lines.append(
                f"license_url: {json.dumps(article.license_url, ensure_ascii=False)}"
            )
        if article.rights_scope:
            metadata_lines.append(
                f"rights_scope: {json.dumps(article.rights_scope, ensure_ascii=False)}"
            )
        if article.rights_evidence:
            metadata_lines.append(
                f"rights_evidence: {json.dumps(article.rights_evidence, ensure_ascii=False)}"
            )
        if article.references:
            metadata_lines.append(
                f"references: {json.dumps(article.references, ensure_ascii=False)}"
            )
        for field in (
            "source_revision_id",
            "source_revision_url",
            "source_revision_timestamp",
            "source_history_url",
            "attribution_text",
            "content_change_notice",
        ):
            value = getattr(article, field)
            if value is not None:
                metadata_lines.append(
                    f"{field}: {json.dumps(value, ensure_ascii=False)}"
                )
        document = (
            "---\n" + "\n".join(metadata_lines) + "\n---\n\n"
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
            "Example: python populate_general_knowledge.py --topic 'stellar evolution' "
            "--num-articles 2 --sources wikidata,wikipedia"
        ),
    )
    parser.add_argument("--topic", action="append", help="Topic to collect (repeatable).")
    parser.add_argument("--topics", help="Comma-separated topics, e.g. python,ml,docker.")
    parser.add_argument("--num-articles", type=int, default=3, help="Maximum documents per topic (default: 3).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Root output directory.")
    parser.add_argument(
        "--sources", default="wikidata,wikipedia",
        help="Collectors: wikidata,wikipedia (default: both).",
    )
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
    allowed_sources = {"wikidata", "wikipedia"}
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
    if is_offline_mode():
        raise RuntimeError(
            "Offline mode is enabled. Set OFFLINE=false to collect "
            "general knowledge from public sources."
        )
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    fetcher = Fetcher()
    results: Dict[str, int] = {}
    errors: List[str] = []
    for topic in args.topics_list:
        try:
            results[topic] = collect_topic(
                topic, args.output_dir, args.num_articles, args.sources_list,
                [], [], [],
                args.dry_run, args.append, fetcher, errors=errors,
            )
        except Exception as exc:
            LOG.error("Could not collect topic %r: %s", topic, exc)
            results[topic] = 0
            errors.append(f"{topic}: {exc}")
    total = sum(results.values())
    LOG.info("%s %d document(s) across %d topic(s).",
             "Previewed" if args.dry_run else "Collected", total, len(results))
    return {"topics": results, "total_documents": total, "errors": errors}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the collector and return a nonzero status for source failures."""
    try:
        result = collect_documents(argv)
    except RuntimeError as exc:
        LOG.error("%s", exc)
        return 1
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
