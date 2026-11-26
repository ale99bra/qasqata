"""Rights-filtered public knowledge sources for query-time research."""

import json
import re
from typing import Any, Dict, List, Protocol, Tuple
from urllib.parse import quote, urlencode, urljoin, urlparse


WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_LICENSE_URL = "https://www.wikidata.org/wiki/Wikidata:Copyright"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
WIKIPEDIA_LICENSE_DESCRIPTION = (
    "CC BY-SA 4.0 (default Wikipedia text license; check page-specific notices)"
)
WIKIPEDIA_HISTORY_URL = "https://en.wikipedia.org/w/index.php"
NASA_NTRS_API = "https://ntrs.nasa.gov/api/citations/search"
NASA_NTRS_URL = "https://ntrs.nasa.gov"
NASA_RIGHTS_URL = "https://sti.nasa.gov/disclaimers/"
OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_LICENSE_URL = "https://help.openalex.org/api/"
MAX_QUERY_LENGTH = 120
MAX_WIKIPEDIA_CHARS = 6_000
MAX_NTRS_BYTES = 2 * 1024 * 1024
MAX_NTRS_CHARS = 12_000
WIKIDATA_PROPERTIES = {
    "P17": "country",
    "P31": "instance of",
    "P36": "capital",
    "P61": "discoverer or inventor",
    "P106": "occupation",
    "P136": "genre",
    "P279": "subclass of",
    "P361": "part of",
    "P527": "has part",
    "P571": "inception",
    "P577": "publication date",
}


def _is_canonical_wikipedia_article_url(value: Any) -> bool:
    """Accept only canonical HTTPS article URLs on the English Wikipedia host."""
    if not isinstance(value, str):
        return False
    try:
        parsed_url = urlparse(value)
        custom_port = parsed_url.port
    except ValueError:
        return False
    return bool(
        parsed_url.scheme == "https"
        and parsed_url.hostname == "en.wikipedia.org"
        and parsed_url.path.startswith("/wiki/")
        and not parsed_url.username
        and not parsed_url.password
        and custom_port is None
    )


def is_policy_eligible_general_knowledge(metadata: Dict[str, Any]) -> bool:
    """Check source metadata against the app's policy, not make a legal determination."""
    collection_method = metadata.get("collection_method")
    if collection_method == "wikidata_api":
        return (
            metadata.get("source") == "Wikidata structured data"
            and metadata.get("source_license") == "CC0-1.0"
            and metadata.get("license_url") == WIKIDATA_LICENSE_URL
        )
    if collection_method == "api_fetch" and metadata.get("source") == "Wikipedia API":
        source_url = metadata.get("source_url")
        return bool(
            _is_canonical_wikipedia_article_url(source_url)
            and metadata.get("source_license") in (None, WIKIPEDIA_LICENSE_DESCRIPTION)
            and metadata.get("license_url") in (None, WIKIPEDIA_LICENSE_URL)
        )
    if collection_method == "nasa_ntrs_api":
        return (
            metadata.get("source") == "NASA Technical Reports Server"
            and metadata.get("source_license")
            == "U.S. Government work; public domain in the United States"
            and metadata.get("license_url") == NASA_RIGHTS_URL
            and metadata.get("rights_scope") == "United States"
            and bool(metadata.get("rights_evidence"))
        )
    return False


def wikipedia_attribution_metadata(
    article_title: str,
    revision_id: Any = None,
    revision_timestamp: Any = None,
) -> Dict[str, Any]:
    """Build attribution and license metadata for Wikipedia article text."""
    normalized_title = article_title.replace(" ", "_")
    history_query = urlencode({
        'title': normalized_title,
        'action': 'history',
    })
    history_url = f"{WIKIPEDIA_HISTORY_URL}?{history_query}"
    metadata = {
        "source": "Wikipedia",
        "source_license": WIKIPEDIA_LICENSE_DESCRIPTION,
        "license_url": WIKIPEDIA_LICENSE_URL,
        "attribution_text": f"{article_title} on Wikipedia; see contributor history.",
        "source_history_url": history_url,
        "content_change_notice": (
            "Text only (no media) was excerpted from this revision; the generated "
            "answer may summarize or adapt it. Check page-specific notices and "
            "third-party exceptions."
        ),
    }
    if isinstance(revision_id, int) and not isinstance(revision_id, bool) and revision_id > 0:
        metadata["source_revision_id"] = revision_id
        revision_query = urlencode({"oldid": revision_id})
        metadata["source_revision_url"] = f"{WIKIPEDIA_HISTORY_URL}?{revision_query}"
    if isinstance(revision_timestamp, str):
        metadata["source_revision_timestamp"] = revision_timestamp
    return metadata


class Fetcher(Protocol):
    """Minimal interface required from the project's rate-limited Fetcher."""

    def get(self, url: str, accept: str = "*/*", limit: int = 10 * 1024 * 1024) -> bytes:
        """Fetch a bounded HTTP response."""


def _validate_query(query: str) -> str:
    """Normalize and bound a query before sending it to a fixed API endpoint."""
    normalized = " ".join(query.split())
    if not normalized:
        raise ValueError("Research query must not be blank.")
    if len(normalized) > MAX_QUERY_LENGTH:
        raise ValueError(f"Research query must be at most {MAX_QUERY_LENGTH} characters.")
    return normalized


def _request_json(fetcher: Fetcher, url: str) -> Dict[str, Any]:
    """Fetch and decode a JSON API response, reporting malformed responses."""
    try:
        response = json.loads(fetcher.get(url, accept="application/json").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Knowledge source returned malformed JSON.") from exc
    if not isinstance(response, dict):
        raise RuntimeError(f"Knowledge source returned an invalid response: {url}")
    api_error = response.get("error")
    if isinstance(api_error, dict):
        error_code = api_error.get("code", "unknown")
        error_info = api_error.get("info", "No details provided.")
        raise RuntimeError(
            f"Knowledge source API error ({error_code}): {error_info}"
        )
    return response


def search_wikidata(query: str, fetcher: Fetcher, limit: int = 5) -> List[Dict[str, Any]]:
    """Search CC0 descriptions and referenced statements from Wikidata."""
    query = _validate_query(query)
    if limit < 1:
        raise ValueError("Wikidata result limit must be at least one.")

    params = urlencode({
        "action": "wbsearchentities",
        "search": query,
        "language": "en",
        "uselang": "en",
        "type": "item",
        "limit": min(limit, 5),
        "format": "json",
    })
    payload = _request_json(fetcher, f"{WIKIDATA_API}?{params}")
    results = payload.get("search", [])
    if not isinstance(results, list):
        raise RuntimeError("Wikidata returned an invalid search result list.")

    entities = []
    for result in results[:limit]:
        if not isinstance(result, dict):
            continue
        entity_id = result.get("id")
        title = result.get("label")
        description = result.get("description")
        if (
            isinstance(entity_id, str)
            and re.fullmatch(r"Q\d+", entity_id)
            and isinstance(title, str)
            and title.strip()
        ):
            entities.append({
                "id": entity_id,
                "title": title.strip(),
                "description": description.strip() if isinstance(description, str) else "",
                "claims": {},
            })

    entity_params = urlencode({
        "action": "wbgetentities",
        "ids": "|".join(entity["id"] for entity in entities),
        "props": "claims",
        "format": "json",
    })
    if entities:
        detail_payload = _request_json(fetcher, f"{WIKIDATA_API}?{entity_params}")
        details = detail_payload.get("entities", {})
        if isinstance(details, dict):
            for entity in entities:
                details_for_entity = details.get(entity["id"], {})
                if isinstance(details_for_entity, dict):
                    entity["claims"] = details_for_entity.get("claims", {})

    claim_records = []
    label_ids = set()
    for entity in entities:
        claims = entity["claims"]
        if not isinstance(claims, dict):
            continue
        for property_id, property_label in WIKIDATA_PROPERTIES.items():
            statements = claims.get(property_id, [])
            if not isinstance(statements, list):
                continue
            for statement in statements[:2]:
                if not isinstance(statement, dict) or statement.get("rank") == "deprecated":
                    continue
                mainsnak = statement.get("mainsnak", {})
                if not isinstance(mainsnak, dict):
                    continue
                datavalue = mainsnak.get("datavalue", {})
                if not isinstance(datavalue, dict):
                    continue
                value_data = datavalue.get("value")
                if not isinstance(value_data, (dict, str, int, float)):
                    continue
                value_id = value_data.get("id") if isinstance(value_data, dict) else None
                if isinstance(value_id, str) and re.fullmatch(r"Q\d+", value_id):
                    label_ids.add(value_id)
                reference_urls = []
                references = statement.get("references", [])
                if not isinstance(references, list):
                    references = []
                for reference in references:
                    if not isinstance(reference, dict):
                        continue
                    snaks = reference.get("snaks", {})
                    if not isinstance(snaks, dict):
                        continue
                    for snak in snaks.get("P854", []):
                        if not isinstance(snak, dict):
                            continue
                        datavalue = snak.get("datavalue", {})
                        if not isinstance(datavalue, dict):
                            continue
                        reference_url = datavalue.get("value")
                        if not isinstance(reference_url, str):
                            continue
                        parsed_url = urlparse(reference_url)
                        if (
                            parsed_url.scheme in {"http", "https"}
                            and parsed_url.hostname
                            and not parsed_url.username
                            and not parsed_url.password
                        ):
                            reference_urls.append(reference_url)
                claim_records.append({
                    "entity_id": entity["id"],
                    "property_id": property_id,
                    "property_label": property_label,
                    "value_data": value_data,
                    "value_id": value_id,
                    "reference_urls": list(dict.fromkeys(reference_urls)),
                })
                if len(claim_records) >= 12:
                    break
            if len(claim_records) >= 12:
                break
        if len(claim_records) >= 12:
            break

    labels = {}
    if label_ids:
        label_params = urlencode({
            "action": "wbgetentities",
            "ids": "|".join(sorted(label_ids)),
            "props": "labels",
            "languages": "en",
            "format": "json",
        })
        label_payload = _request_json(fetcher, f"{WIKIDATA_API}?{label_params}")
        label_entities = label_payload.get("entities", {})
        if isinstance(label_entities, dict):
            for entity_id, label_entity in label_entities.items():
                if not isinstance(label_entity, dict):
                    continue
                labels_data = label_entity.get("labels", {})
                if not isinstance(labels_data, dict):
                    continue
                label_data = labels_data.get("en", {})
                label_value = label_data.get("value") if isinstance(label_data, dict) else None
                if isinstance(label_value, str):
                    labels[entity_id] = label_value

    facts_by_entity: Dict[str, List[str]] = {}
    references_by_entity: Dict[str, List[str]] = {}
    for claim in claim_records:
        if claim["value_id"]:
            value = labels.get(claim["value_id"], claim["value_id"])
        else:
            value_data = claim["value_data"]
            if isinstance(value_data, dict):
                value = value_data.get("time") or value_data.get("amount")
                if not value:
                    text_value = value_data.get("text")
                    if isinstance(text_value, str):
                        value = text_value
                    elif isinstance(text_value, dict):
                        value = text_value.get("value")
                if not value and "latitude" in value_data and "longitude" in value_data:
                    value = f"{value_data['latitude']}, {value_data['longitude']}"
            else:
                value = str(value_data)
        if not value:
            continue
        value = str(value)[:300]
        facts_by_entity.setdefault(claim["entity_id"], []).append(
            f"{claim['property_label']}: {value}"
        )
        references_by_entity.setdefault(claim["entity_id"], []).extend(
            claim["reference_urls"]
        )

    records = []
    for entity in entities:
        entity_id = entity["id"]
        title = entity["title"]
        source_url = f"https://www.wikidata.org/wiki/{entity_id}"
        if entity["description"]:
            content_parts = [entity["description"]]
        else:
            content_parts = [title]
        content_parts.extend(facts_by_entity.get(entity_id, []))
        references = list(dict.fromkeys(references_by_entity.get(entity_id, [])))[:10]
        content = ". ".join(content_parts)
        records.append({
            "content": content,
            "metadata": {
                "source": "Wikidata structured data",
                "article_title": title,
                "source_url": source_url,
                "source_id": entity_id,
                "source_license": "CC0-1.0",
                "license_url": WIKIDATA_LICENSE_URL,
                "rights_scope": "Wikidata structured data",
                "collection_method": "wikidata_api",
                "references": references,
            },
        })
    return records


def _ntrs_text_is_public_domain(record: Dict[str, Any]) -> bool:
    """Require explicit NASA ownership and absence of third-party material."""
    copyright_record = record.get("copyright")
    if not isinstance(copyright_record, dict):
        return False
    return (
        copyright_record.get("belongsToUsGov") is True
        and copyright_record.get("containsThirdPartyMaterial") is False
        and copyright_record.get("belongsToContractor") is False
        and copyright_record.get("belongsToPublisher") is False
        and copyright_record.get("determinationType") == "GOV_PUBLIC_USE_PERMITTED"
        and record.get("distribution") == "PUBLIC"
        and record.get("downloadsAvailable") is True
    )


def _ntrs_download_url(record: Dict[str, Any]) -> str:
    """Return only an NTRS-hosted full-text URL from a search result."""
    downloads = record.get("downloads")
    if not isinstance(downloads, list):
        return ""
    for download in downloads:
        if not isinstance(download, dict):
            continue
        links = download.get("links")
        if not isinstance(links, dict):
            continue
        path = links.get("fulltext")
        if not isinstance(path, str) or not path:
            continue
        url = urljoin(NASA_NTRS_URL + "/", path)
        parsed = urlparse(url)
        if (
            parsed.scheme == "https"
            and parsed.hostname == "ntrs.nasa.gov"
            and parsed.path.startswith("/api/citations/")
            and parsed.path.endswith(".txt")
        ):
            return url
    return ""


def _wikipedia_title_search_query(query: str) -> str:
    title_query = re.sub(
        r"^(?:when|where|who|what|why|how)\s+"
        r"(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would)\s+",
        "",
        query,
        flags=re.IGNORECASE,
    )
    title_query = re.sub(
        r"\s+(?:release|released|release date|launch|launched|launch date|"
        r"publication date|published|created|founded|born|died|invented)"
        r"[?.!]*$",
        "",
        title_query,
        flags=re.IGNORECASE,
    )
    return title_query.strip(" \t?!.")


def _search_wikipedia_once(
    query: str,
    fetcher: Fetcher,
    limit: int,
) -> List[Dict[str, Any]]:
    params = urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 0,
        "gsrlimit": min(limit, 3),
        "prop": "extracts|info|revisions",
        "explaintext": 1,
        "exchars": MAX_WIKIPEDIA_CHARS,
        "inprop": "url",
        "rvprop": "ids|timestamp",
        "format": "json",
        "formatversion": 2,
    })
    payload = _request_json(fetcher, f"{WIKIPEDIA_API}?{params}")
    query_data = payload.get("query", {})
    pages = query_data.get("pages", []) if isinstance(query_data, dict) else []
    if isinstance(pages, dict):
        pages = list(pages.values())
    if not isinstance(pages, list):
        raise RuntimeError("Wikipedia returned an invalid search result list.")

    documents = []
    for page in pages[:limit]:
        if not isinstance(page, dict):
            continue
        title = page.get("title")
        extract = page.get("extract")
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(extract, str) or not extract.strip():
            continue
        extract = extract.strip()
        if len(extract) > MAX_WIKIPEDIA_CHARS:
            extract = extract[:MAX_WIKIPEDIA_CHARS].rsplit(" ", 1)[0].rstrip()
            extract += " [Excerpt truncated.]"

        page_url = page.get("fullurl")
        if not _is_canonical_wikipedia_article_url(page_url):
            page_slug = quote(title.strip().replace(" ", "_"), safe="()")
            page_url = f"https://en.wikipedia.org/wiki/{page_slug}"

        revisions = page.get("revisions", [])
        revision = revisions[0] if isinstance(revisions, list) and revisions else {}
        if not isinstance(revision, dict):
            revision = {}
        revision_id = revision.get("revid")
        if not isinstance(revision_id, int) or isinstance(revision_id, bool):
            revision_id = None
        revision_timestamp = revision.get("timestamp")
        if not isinstance(revision_timestamp, str):
            revision_timestamp = None
        page_id = page.get("pageid")
        source_id = (
            f"wikipedia:{page_id}:{revision_id}"
            if isinstance(page_id, int) and not isinstance(page_id, bool)
            else f"wikipedia:{title.strip()}"
        )
        metadata = wikipedia_attribution_metadata(
            title.strip(),
            revision_id=revision_id,
            revision_timestamp=revision_timestamp,
        )
        metadata.update({
            "article_title": title.strip(),
            "source_url": page_url,
            "source_id": source_id,
            "collection_method": "wikipedia_api",
        })
        documents.append({"content": extract, "metadata": metadata})
    return documents


def search_wikipedia(
    query: str,
    fetcher: Fetcher,
    limit: int = 2,
) -> List[Dict[str, Any]]:
    """Fetch bounded Wikipedia text excerpts with article, history, and license attribution."""
    query = _validate_query(query)
    if limit < 1:
        raise ValueError("Wikipedia result limit must be at least one.")

    title_query = _wikipedia_title_search_query(query)
    search_queries = []
    title_search = f'intitle:"{title_query}"'
    if title_query and len(title_search) <= MAX_QUERY_LENGTH:
        search_queries.append(title_search)
    if query not in search_queries:
        search_queries.append(query)

    for search_query in search_queries:
        documents = _search_wikipedia_once(search_query, fetcher, limit)
        if documents:
            return documents
    return []


def search_nasa_ntrs(
    query: str,
    fetcher: Fetcher,
    limit: int = 2,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Fetch only NTRS text with explicit U.S.-government rights evidence."""
    query = _validate_query(query)
    if limit < 1:
        raise ValueError("NASA NTRS result limit must be at least one.")

    params = urlencode({"q": query, "sort": "mostRelevant", "limit": min(limit * 5, 10)})
    payload = _request_json(fetcher, f"{NASA_NTRS_API}?{params}")
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise RuntimeError("NASA NTRS returned an invalid search result list.")

    documents = []
    rejected = 0
    for record in results:
        if not isinstance(record, dict):
            continue
        if not _ntrs_text_is_public_domain(record):
            rejected += 1
            continue
        download_url = _ntrs_download_url(record)
        if not download_url:
            rejected += 1
            continue

        raw_content = fetcher.get(
            download_url,
            accept="text/plain",
            limit=MAX_NTRS_BYTES,
        )
        content = raw_content.decode("utf-8", errors="replace")
        content = re.sub(r"\s+", " ", content).strip()
        if not content or content.startswith("%PDF"):
            rejected += 1
            continue
        if len(content) > MAX_NTRS_CHARS:
            content = content[:MAX_NTRS_CHARS].rsplit(" ", 1)[0].rstrip()
            content += " [Text truncated for this answer.]"

        record_id = record.get("id")
        title = record.get("title")
        if (
            isinstance(record_id, bool)
            or not isinstance(record_id, (str, int))
            or not isinstance(title, str)
            or not title.strip()
        ):
            rejected += 1
            continue
        authors = []
        affiliations = record.get("authorAffiliations", [])
        if not isinstance(affiliations, list):
            affiliations = []
        for affiliation in affiliations:
            if not isinstance(affiliation, dict):
                continue
            author_meta = affiliation.get("meta")
            if not isinstance(author_meta, dict):
                continue
            author_data = author_meta.get("author")
            if not isinstance(author_data, dict):
                continue
            author = author_data.get("name")
            if isinstance(author, str) and author:
                authors.append(author)

        source_url = f"{NASA_NTRS_URL}/citations/{record_id}"
        documents.append({
            "content": content,
            "metadata": {
                "source": "NASA Technical Reports Server",
                "article_title": title.strip(),
                "authors": authors,
                "source_url": source_url,
                "source_id": str(record_id),
                "source_license": "U.S. Government work; public domain in the United States",
                "license_url": NASA_RIGHTS_URL,
                "rights_scope": "United States",
                "rights_evidence": (
                    "NTRS record marks U.S. Government ownership, no third-party "
                    "material, no contractor/publisher ownership, and public use permitted."
                ),
                "collection_method": "nasa_ntrs_api",
            },
        })
        if len(documents) >= limit:
            break

    warnings = []
    if rejected:
        warnings.append(
            f"NASA NTRS returned {rejected} item(s) without sufficient public-domain "
            "rights evidence; their text was not fetched."
        )
    return documents, warnings


def search_openalex_metadata(
    query: str,
    fetcher: Fetcher,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Find scholarly citations without returning abstracts or article text."""
    query = _validate_query(query)
    if limit < 1:
        raise ValueError("OpenAlex result limit must be at least one.")
    params = urlencode({
        "search": query,
        "per_page": min(limit, 5),
        "select": "id,doi,title,publication_year,authorships,best_oa_location",
    })
    payload = _request_json(fetcher, f"{OPENALEX_API}?{params}")
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise RuntimeError("OpenAlex returned an invalid search result list.")

    candidates = []
    for work in results[:limit]:
        if not isinstance(work, dict):
            continue
        title = work.get("title")
        work_id = work.get("id")
        if not isinstance(title, str) or not title.strip() or not isinstance(work_id, str):
            continue
        authorships = work.get("authorships", [])
        authors = []
        if isinstance(authorships, list):
            for authorship in authorships:
                if not isinstance(authorship, dict):
                    continue
                author = authorship.get("author", {})
                if isinstance(author, dict) and isinstance(author.get("display_name"), str):
                    authors.append(author["display_name"])
        location = work.get("best_oa_location")
        if not isinstance(location, dict):
            location = {}
        doi = work.get("doi")
        landing_page = location.get("landing_page_url")
        if not isinstance(landing_page, str) or not landing_page:
            landing_page = doi if isinstance(doi, str) and doi.startswith("https://") else work_id
        parsed_url = urlparse(landing_page)
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.hostname
            or parsed_url.username
            or parsed_url.password
        ):
            landing_page = work_id
        candidates.append({
            "source": "OpenAlex metadata (CC0)",
            "article_title": title.strip(),
            "authors": authors,
            "source_url": landing_page,
            "source_id": work_id,
            "source_license": "CC0-1.0 (OpenAlex metadata only)",
            "license_url": OPENALEX_LICENSE_URL,
            "work_license": location.get("license") or "unknown",
            "publication_year": work.get("publication_year"),
            "reference_type": "metadata_candidate",
            "note": "Metadata only; the linked work's text was not fetched or used.",
        })
    return candidates


def search_public_sources(
    query: str,
    fetcher: Fetcher,
    wikipedia_limit: int = 2,
    wikidata_limit: int = 5,
    nasa_limit: int = 2,
) -> Dict[str, Any]:
    """Search fixed sources and return ephemeral text plus metadata-only candidates."""
    query = _validate_query(query)
    documents: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    warnings: List[str] = []
    try:
        documents.extend(search_wikipedia(query, fetcher, limit=wikipedia_limit))
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Wikipedia search failed: {exc}")
    try:
        documents.extend(search_wikidata(query, fetcher, limit=wikidata_limit))
    except (OSError, RuntimeError) as exc:
        warnings.append(f"Wikidata search failed: {exc}")
    try:
        nasa_documents, nasa_warnings = search_nasa_ntrs(
            query,
            fetcher,
            limit=nasa_limit,
        )
        documents.extend(nasa_documents)
        warnings.extend(nasa_warnings)
    except (OSError, RuntimeError) as exc:
        warnings.append(f"NASA NTRS search failed: {exc}")
    try:
        candidates.extend(search_openalex_metadata(query, fetcher))
    except (OSError, RuntimeError) as exc:
        warnings.append(f"OpenAlex metadata search failed: {exc}")
    if not documents and not warnings:
        warnings.append("No eligible external text sources matched the research query.")
    return {"documents": documents, "candidates": candidates, "warnings": warnings}
