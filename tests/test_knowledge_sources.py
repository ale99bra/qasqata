import json
from urllib.parse import parse_qs, urlparse

import pytest

from src.knowledge_sources import (
    NASA_NTRS_API,
    WIKIDATA_API,
    WIKIPEDIA_API,
    _ntrs_text_is_public_domain,
    search_nasa_ntrs,
    search_openalex_metadata,
    search_public_sources,
    search_wikidata,
    search_wikipedia,
)


def test_wikidata_search_returns_cc0_structured_data_and_entity_citation():
    class FakeFetcher:
        def get(self, url, **_kwargs):
            assert url.startswith(WIKIDATA_API + "?")
            params = parse_qs(urlparse(url).query)
            if params["action"] == ["wbsearchentities"]:
                return json.dumps({
                    "search": [{
                        "id": "Q123",
                        "label": "Stellar evolution",
                        "description": "change in properties of stars over time",
                    }]
                }).encode()
            assert params["action"] == ["wbgetentities"]
            if "claims" in params.get("props", []):
                return json.dumps({
                    "entities": {
                        "Q123": {
                            "claims": {
                                "P279": [{
                                    "rank": "normal",
                                    "mainsnak": {
                                        "datavalue": {"value": {"id": "Q456"}}
                                    },
                                    "references": [{
                                        "snaks": {
                                            "P854": [{
                                                "datavalue": {
                                                    "value": "https://example.test/source"
                                                }
                                            }]
                                        }
                                    }],
                                }]
                            }
                        }
                    }
                }).encode()
            return json.dumps({
                "entities": {
                    "Q456": {"labels": {"en": {"value": "stellar process"}}}
                }
            }).encode()

    documents = search_wikidata("stellar evolution", FakeFetcher())

    assert documents == [{
        "content": (
            "change in properties of stars over time. "
            "subclass of: stellar process"
        ),
        "metadata": {
            "source": "Wikidata structured data",
            "article_title": "Stellar evolution",
            "source_url": "https://www.wikidata.org/wiki/Q123",
            "source_id": "Q123",
            "source_license": "CC0-1.0",
            "license_url": "https://www.wikidata.org/wiki/Wikidata:Copyright",
            "rights_scope": "Wikidata structured data",
            "collection_method": "wikidata_api",
            "references": ["https://example.test/source"],
        },
    }]


def test_wikidata_search_rejects_empty_or_oversized_queries():
    class UnusedFetcher:
        def get(self, *_args, **_kwargs):
            pytest.fail("invalid queries must not trigger a network request")

    with pytest.raises(ValueError, match="must not be blank"):
        search_wikidata("   ", UnusedFetcher())
    with pytest.raises(ValueError, match="120 characters"):
        search_wikidata("x" * 121, UnusedFetcher())


def test_wikipedia_search_extracts_an_article_title_from_a_question():
    class FakeFetcher:
        def get(self, url, **_kwargs):
            assert url.startswith(WIKIPEDIA_API + "?")
            params = parse_qs(urlparse(url).query)
            assert params["gsrsearch"] == ['intitle:"Resident Evil Requiem"']
            assert params["explaintext"] == ["1"]
            assert "rvlimit" not in params
            return json.dumps({
                "query": {
                    "pages": [{
                        "pageid": 123,
                        "title": "Resident Evil Requiem",
                        "fullurl": "https://en.wikipedia.org/wiki/Resident_Evil_Requiem",
                        "extract": "The game was released on a sourced date.",
                        "revisions": [{
                            "revid": 987,
                            "timestamp": "2026-11-23T12:00:00Z",
                        }],
                    }]
                }
            }).encode()

    documents = search_wikipedia(
        "When was Resident Evil Requiem released?",
        FakeFetcher(),
    )

    assert documents[0]["content"] == "The game was released on a sourced date."
    metadata = documents[0]["metadata"]
    assert metadata["source"] == "Wikipedia"
    assert metadata["article_title"] == "Resident Evil Requiem"
    assert metadata["source_url"] == "https://en.wikipedia.org/wiki/Resident_Evil_Requiem"
    assert metadata["source_revision_id"] == 987
    assert metadata["source_revision_url"].endswith("oldid=987")
    assert metadata["source_license"].startswith("CC BY-SA 4.0")
    assert metadata["license_url"] == "https://creativecommons.org/licenses/by-sa/4.0/"
    assert "action=history" in metadata["source_history_url"]


def test_wikipedia_api_errors_are_reported_instead_of_ignored():
    class ErrorFetcher:
        def get(self, _url, **_kwargs):
            return json.dumps({
                "error": {
                    "code": "invalidparammix",
                    "info": "Revision limit is invalid for a generator search.",
                },
            }).encode()

    with pytest.raises(RuntimeError, match="invalidparammix"):
        search_wikipedia("Resident Evil Requiem", ErrorFetcher())


def test_public_source_search_includes_wikipedia_text(monkeypatch):
    import src.knowledge_sources as sources

    monkeypatch.setattr(
        sources,
        "search_wikipedia",
        lambda *_args, **_kwargs: [{"content": "Wikipedia passage", "metadata": {"source": "Wikipedia"}}],
    )
    monkeypatch.setattr(sources, "search_wikidata", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(sources, "search_nasa_ntrs", lambda *_args, **_kwargs: ([], []))
    monkeypatch.setattr(sources, "search_openalex_metadata", lambda *_args, **_kwargs: [])

    result = search_public_sources("a topic", object())

    assert result["documents"][0]["metadata"]["source"] == "Wikipedia"
    assert result["warnings"] == []
def test_nasa_text_is_fetched_only_with_explicit_government_rights():
    eligible = {
        "id": 42,
        "title": "Public domain report",
        "distribution": "PUBLIC",
        "downloadsAvailable": True,
        "copyright": {
            "belongsToUsGov": True,
            "containsThirdPartyMaterial": False,
            "belongsToContractor": False,
            "belongsToPublisher": False,
            "determinationType": "GOV_PUBLIC_USE_PERMITTED",
        },
        "downloads": [{
            "mimetype": "application/pdf",
            "links": {"fulltext": "/api/citations/42/downloads/42.txt"},
        }],
        "authorAffiliations": [{
            "meta": {"author": {"name": "A. Author"}},
        }],
    }
    ineligible = {
        **eligible,
        "id": 43,
        "title": "Unknown rights report",
        "copyright": {**eligible["copyright"], "belongsToUsGov": False},
        "downloads": [{
            "links": {"fulltext": "/api/citations/43/downloads/43.txt"},
        }],
    }

    class FakeFetcher:
        def __init__(self):
            self.downloads = []

        def get(self, url, **_kwargs):
            if url.startswith(NASA_NTRS_API):
                return json.dumps({"results": [ineligible, eligible]}).encode()
            self.downloads.append(url)
            return b"Report body about stellar evolution."

    fetcher = FakeFetcher()
    documents, warnings = search_nasa_ntrs("stellar evolution", fetcher, limit=1)

    assert len(documents) == 1
    assert "Report body" in documents[0]["content"]
    assert documents[0]["metadata"]["source_license"].startswith("U.S. Government work")
    assert documents[0]["metadata"]["authors"] == ["A. Author"]
    assert fetcher.downloads == [
        "https://ntrs.nasa.gov/api/citations/42/downloads/42.txt"
    ]
    assert warnings


def test_nasa_rights_gate_fails_closed_for_missing_or_third_party_rights():
    assert not _ntrs_text_is_public_domain({})
    assert not _ntrs_text_is_public_domain({
        "copyright": {
            "belongsToUsGov": True,
            "containsThirdPartyMaterial": True,
            "belongsToContractor": False,
            "belongsToPublisher": False,
            "determinationType": "GOV_PUBLIC_USE_PERMITTED",
        },
        "distribution": "PUBLIC",
        "downloadsAvailable": True,
    })


def test_openalex_returns_metadata_only_and_does_not_expose_abstract_text():
    class FakeFetcher:
        def get(self, url, **_kwargs):
            assert url.startswith("https://api.openalex.org/works?")
            return json.dumps({
                "results": [{
                    "id": "https://openalex.org/W123",
                    "doi": "https://doi.org/10.0000/example",
                    "title": "A research paper",
                    "abstract": "This abstract must not be sent as answer evidence.",
                    "publication_year": 2024,
                    "authorships": [{
                        "author": {"display_name": "A. Researcher"}
                    }],
                    "best_oa_location": {
                        "landing_page_url": "https://example.test/paper",
                        "license": "cc-by",
                    },
                }]
            }).encode()

    candidates = search_openalex_metadata("stellar evolution", FakeFetcher())

    assert candidates[0]["article_title"] == "A research paper"
    assert candidates[0]["source_url"] == "https://example.test/paper"
    assert candidates[0]["work_license"] == "cc-by"
    assert "abstract" not in candidates[0]
    assert "content" not in candidates[0]


def test_openalex_malformed_response_raises_clear_source_error():
    class FakeFetcher:
        def get(self, _url, **_kwargs):
            return b"not-json"

    with pytest.raises(RuntimeError, match="malformed JSON"):
        search_openalex_metadata("stellar evolution", FakeFetcher())
