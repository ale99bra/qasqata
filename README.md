# RAG System

A local-first document RAG API. Ollama is the default inference provider; OpenAI
is used only when `LLM_PROVIDER=openai` and `OPENAI_API_KEY` are configured.
An unavailable Ollama backend produces an error and never triggers a paid-API
fallback. Embeddings use the configured Sentence Transformers model locally.

## Setup

1. Create and activate a project virtual environment, then install dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and adjust the Ollama host/model if needed.
3. Pull the default model and start Ollama:

   ```powershell
   ollama pull llama3.1
   ollama serve
   ```

4. Put supported files (`.pdf`, `.txt`, `.md`, `.docx`, `.rtf`) under `documents/`.
   See [documents/README.md](documents/README.md).
5. Start the API from the project root:

   ```powershell
   uvicorn api.main:app --reload
   ```

   Alternatively, run `python api\main.py` to start it without reload.

The first indexing/query operation downloads the embedding model if it is not
already cached locally.

## Tests

Run the test suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

GitHub Actions runs the same test suite on pushes and pull requests.

## Browser interface

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) after starting the API.
Ask questions against `documents/` or a company/topic subfolder; responses show
the answer, model, source file, page when available, similarity score, and
elapsed query time. Folder pickers list existing document folders; custom paths
remain available for new upload destinations.
Answers require cited evidence by default. A separate, unchecked option allows
the selected model to answer from its general knowledge only when no usable
source text is found. Such answers are labeled as unverified and may be
inaccurate or outdated; this is not a reliable confidence check. If OpenAI is
configured, the query is sent to OpenAI and may incur an API charge.
Collected Markdown references also show the source name, article title, and
clickable original URL when those fields are available.
The optional “Search approved public sources” checkbox is off by default. When
enabled, unrelated/weak local matches are discarded and the system searches
Wikipedia, Wikidata, and OpenAlex; for relevant local passages, the LLM judges
whether more evidence is needed. Wikipedia article text is generally available
under CC BY-SA 4.0; the interface provides article, revision-history, and
license links. Page-specific notices, third-party exceptions, and share-alike
obligations may apply. Enabling external research explicitly opts into these
public sources for that query. Query-time results are not saved automatically.
If the first search returns no usable text, the configured model
may make one additional, short query-rewrite call and retry once. The rewritten
query is only used to locate sources; answers still require cited source text.
With `LLM_PROVIDER=openai`, this fallback may incur an additional API charge.
OpenAlex can also return bibliographic metadata as research leads. That
metadata is labeled separately and is never treated as evidence; linked work
text is not fetched, and each work's license may be unknown.
Each query response also states whether external research was fetched, whether
local passages were retrieved, and that rights in local files are not verified
by the system. This is a provenance notice, not a legal-liability waiver.
Upload supported files to a folder under `documents/` and see the indexed chunk
count. The “Populate general knowledge” form accepts comma-separated topics,
article count, and source choices. Wikipedia collection is opt-in and stores
plain text with revision, contributor-history, attribution, and license metadata.
The UI renders sources separately from the answer; terminal/API clients can use
the `answer_with_sources` field. Collection starts in dry-run mode so you can
preview before saving; uncheck the option to write into
`documents/general_knowledge/<topic>/`. Collections use public sources and may
take a little while.

## API

Check the selected backend:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Ask a question (the `docs_path` must be `documents/` or a subdirectory):

```powershell
curl.exe -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"What does this company do?","docs_path":"documents/company_name"}'
```

For a terminal-friendly answer with formatted references, use
`answer_with_sources` from the JSON response:

```powershell
$result = Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" `
  -Method Post -ContentType "application/json" `
  -Body '{"question":"What does this company do?","docs_path":"documents/company_name"}'
$result.answer_with_sources
```

For an explicit per-query public-source search opt-in:

```powershell
curl.exe -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"What is stellar evolution?","docs_path":"documents/general_knowledge","allow_external_research":true}'
```

For an explicit opt-in to a model-only fallback when no usable source text is
found (independent of public-source search):

```powershell
curl.exe -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"What is 2 + 2?","docs_path":"documents/general_knowledge","allow_model_knowledge":true}'
```

The application filters local passages using a similarity relevance gate. If
none are relevant, it searches directly; otherwise, the model may request a
bounded search if local evidence is incomplete. When enabled, Wikipedia text
is included with its article, contributor-history, revision, and license
references; Wikidata uses its CC0 data, and OpenAlex is metadata-only. The
application, not the model, enforces source selection and attribution. If
the initial external search returns no text, the configured model can rewrite
the search query once and retry; it cannot provide answer facts by itself. This
fallback may make an additional API call with the OpenAI provider. Results are
ephemeral for that answer; `/query` never writes them to disk. The separate
`allow_model_knowledge` option permits an unverified answer only if no source
text is available after retrieval and any enabled external search. The
application labels that response as model knowledge and does not add citations.

Upload one or more files using the same multipart `file` field. The optional
`directory` field selects a subdirectory under `documents/`:

```powershell
curl.exe -X POST http://127.0.0.1:8000/upload `
  -F "file=@company_info.pdf" `
  -F "directory=documents/company_name"
```

Collect general-knowledge articles through the API. Dry-run is on by default;
set it to `false` to save files:

```powershell
curl.exe -X POST http://127.0.0.1:8000/collect `
  -H "Content-Type: application/json" `
  -d '{"topics":["stellar evolution"],"num_articles":2,"sources":["wikidata"],"dry_run":true}'
```

Queries return an answer, local source paths/page numbers, external source
metadata and rights information when used, similarity scores, and the selected
model. Answers require citable local or external source text: if no suitable
evidence is available, the system abstains rather than answering from the
model's general knowledge. The UI displays references separately from answer
text, and `/query` also returns `answer_with_sources` for terminal consumers.
The application formats references from retrieved metadata; this does not
independently verify every claim or guarantee legal compliance. Review cited
sources and their terms.

## Populate general knowledge

`populate_general_knowledge.py` defaults to Wikidata:

```powershell
python populate_general_knowledge.py --topic "stellar evolution" --num-articles 3 --dry-run
python populate_general_knowledge.py --topics astronomy,physics --sources wikidata
python populate_general_knowledge.py --topic "stellar evolution" --sources wikipedia --dry-run
```

Wikidata contributes structured entity descriptions and selected statements
under its CC0 data dedication, with entity and statement-reference URLs.

Wikipedia can be explicitly selected for persistent text collection. The
collector saves text-only extracts with the article URL, exact revision ID and
timestamp, revision/history links, attribution, and CC BY-SA 4.0 license link.
Multiple selected sources are collected together and their results are
interleaved as evenly as available within the per-topic document limit; for
example, select both `wikidata` and `wikipedia` to combine structured facts
with narrative passages.
This is not blanket rights clearance: pages can contain third-party material
or page-specific notices, so review those before reuse or redistribution.
Public availability is not itself a content license. GitHub READMEs, arbitrary
URLs, and generic web pages are not saved. Dry-run previews without writing
files; otherwise eligible results are saved atomically with source, title, URL,
rights basis, and date metadata. Existing topic folders are skipped unless
`--append` is specified. When appending, new results are mixed according to the
selected sources; enable append to add Wikipedia content to an existing
Wikidata-only topic folder. Query-time Wikipedia research remains ephemeral
unless the separate collector is explicitly selected.

Example collected document:

```markdown
---
source: "Wikidata structured data"
topic: "stellar_evolution"
date_collected: 2026-11-23
article_title: "Stellar evolution"
source_url: "https://www.wikidata.org/wiki/Q..."
source_license: "CC0-1.0"
license_url: "https://www.wikidata.org/wiki/Wikidata:Copyright"
collection_method: wikidata_api
---

# Stellar evolution

CC0 structured entity description and selected factual statements...
```

For recurring collection, create a Windows Task Scheduler task with
`.venv\Scripts\python.exe` as the program, the script and topic arguments as
parameters, and the project root as the working directory.

Limitations: Wikidata provides structured facts rather than long-form
explanations. Wikipedia's default text license is CC BY-SA 4.0; attribution,
share-alike, and page-specific third-party requirements may apply, and the
collector cannot determine every page's rights.
OpenAlex and Semantic Scholar
can help find bibliographic records, but their APIs do not automatically grant
rights to linked article text. The OpenAlex API data itself is CC0; this applies
to the metadata candidate, not the underlying paper. Previously collected
Wikipedia API Markdown files with an English Wikipedia article URL are indexed
with CC BY-SA attribution, but their exact revisions were not recorded. Other
items with missing or unapproved rights metadata remain on disk but are excluded
from indexing under `documents/general_knowledge/`.

## Provider selection

Keep `LLM_PROVIDER=ollama` (or unset it) to use local Ollama. To explicitly
opt in to OpenAI, set both `LLM_PROVIDER=openai` and `OPENAI_API_KEY`; optionally
set `OPENAI_MODEL`. OpenAI is not used as a fallback if Ollama is unavailable.

## Troubleshooting

- `GET /health` reports the active provider and a backend connection/auth error.
- If Ollama is unavailable, start `ollama serve`, verify `OLLAMA_HOST`, and pull
  the configured model with `ollama pull <model>`.
- Make sure the configured Ollama model name matches a model installed locally.
