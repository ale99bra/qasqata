![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)
![GitHub Actions Tests](https://github.com/ale99bra/qasqata/actions/workflows/tests.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

# Qasqata

**Qasqata** is a local-first retrieval-augmented generation (RAG) application
and HTTP API. It turns a folder of documents into a searchable knowledge base,
retrieves relevant passages, and generates evidence-aware answers using a local
or configured language model.

It works in two ways:

- **Standalone application:** open the included browser interface to upload
  documents, choose a folder, ask questions, and review citations.
- **Backend for another application:** call the FastAPI endpoints from a web
  app, desktop app, script, or service.

Local documents are the default source. External research and OpenAI are
explicit opt-ins and are disabled in the default offline mode. Ollama is the
default model provider; an unavailable Ollama backend produces an error and
does not silently fall back to a paid API.

## Features

- Search PDF, TXT, Markdown, DOCX, and RTF documents.
- Split documents into overlapping chunks and index them with local embeddings.
- Ask natural-language questions through a browser UI or API.
- Cite retrieved files and PDF pages in answers.
- Show source provenance, similarity scores, and query timing.
- Upload files into document folders and rebuild the index incrementally.
- Optionally search approved public sources: Wikipedia, Wikidata, and OpenAlex.
- Optionally collect general-knowledge documents into a topic folder.
- Use Ollama locally or OpenAI as an explicit provider opt-in.

## How it works

1. Documents are split into 500-character chunks with 50-character overlap.
2. The chunks are embedded locally with Sentence Transformers.
3. A query retrieves the most relevant chunks.
4. The selected language model generates an answer from that evidence.
5. The system returns the answer, citations, source metadata, model identity,
   and research status.

By default, answers require usable source evidence and abstain when evidence is
insufficient. Model-only answers and external research must be enabled
explicitly.

`OFFLINE=true` is the default fail-closed setting. It prevents OpenAI client
creation, external research, general-knowledge collection, remote Ollama hosts,
and embedding-model downloads. Run with `OFFLINE=false` only when intentionally
preparing or using those features.

## Architecture

```text
Browser UI / HTTP client
          |
          v
FastAPI application
  /health  /folders  /query  /upload  /collect
          |
          +--> Document parser
          |      PDF / TXT / Markdown / DOCX / RTF
          |
          +--> Chunking + Sentence Transformers embeddings
          |      |
          |      v
          |    FAISS retrieval
          |      |
          |      v
          |    Knowledge cache
          |
          +--> Language model
                 Ollama (default) / OpenAI (explicit opt-in)
          |
          +--> Optional public-source research
                 Wikipedia / Wikidata / OpenAlex
```

The browser interface and external clients share the same FastAPI routes.
Document parsing and retrieval are implemented under `src/`, while API routing
and request validation are implemented under `api/`. Knowledge and embedding
caches are persisted locally under `.cache/`; they are derived artifacts and are
not stored in Git.

## Quick start

After Ollama and the Python environment are ready:

```powershell
uv sync --locked --python 3.14 --extra dev
ollama pull qwen2.5:3b
ollama serve
uv run uvicorn api.main:app --reload
```

Then open [`http://127.0.0.1:8000/`](http://127.0.0.1:8000/) or call
`GET /health`. The detailed setup, API, and provider instructions follow below.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and create a locked environment:

    #### PowerShell

   ```powershell
   uv sync --locked --python 3.14 --extra dev
   ```

    #### Bash

   ```bash
   uv sync --locked --python 3.14 --extra dev
   ```

   The project metadata requires Python 3.11 or newer. CI tests Python 3.11 and
   3.14. **This project requires `>=3.11` — upgrade your interpreter if needed.** `pyproject.toml` plus `uv.lock` is the reproducible dependency source of truth. `requirements.txt` is a generated runtime-only compatibility export for legacy pip users and is checked against `uv.lock` in CI.

2. Copy `.env.example` to `.env` and adjust the Ollama host/model if needed.
   **Typical settings:** `LLM_PROVIDER=ollama`, `OLLAMA_HOST=http://localhost:11434`, `OLLAMA_DEFAULT_MODEL=qwen2.5:3b`.
   See the example below for all available options.
3. Pull the default model and start Ollama:

   ```powershell
   ollama pull qwen2.5:3b
   ollama serve
   ```

4. Put supported files (`.pdf`, `.txt`, `.md`, `.docx`, `.rtf`) under `documents/`.
   See [documents/README.md](documents/README.md).
5. Start the API from the project root:

   ```powershell
   uv run uvicorn api.main:app --reload
   ```

   Alternatively, run `uv run python api/main.py` to start it without reload.

The first online model preparation downloads the embedding model into
`./.cache/huggingface`. Run once with `OFFLINE=false`, then verify the cache
with `OFFLINE=true`. **Warning:** On the second run with `OFFLINE=true`, ensure the
embedding model already exists in `.cache/huggingface/`. Otherwise, you'll need to set `OFFLINE=false` temporarily.

The vector knowledge bank is persisted in `./.cache/knowledge`. On startup, the
system validates source-file hashes, embedding-model name, chunk settings, and
cache format. A valid cache is loaded without re-embedding; changed sources or
configuration cause a full rebuild. The cache is ignored by Git and contains
**derived representations:** vector embeddings from all PDFs/chunks + metadata indices in SQLite format. Never modified except during cache rebuild.

## Tests

Run the test suite from the project root:

#### PowerShell

```powershell
uv run python -m pytest -q
```

#### Bash

```bash
uv run python -m pytest -q
```

GitHub Actions runs the same test suite on pushes and pull requests.

## Retrieval evaluation

Run the curated retrieval benchmark against the configured embedding model:

#### PowerShell

```powershell
.\.venv\Scripts\python.exe evaluate_retrieval.py --k 3
```
#### Bash

```bash
.venv/bin/python evaluate_retrieval.py --k 3
```

The versioned fixture in `tests/fixtures/retrieval_eval.json` contains
multi-sentence documents (including documents that produce multiple chunks),
closely related distractors, multi-document questions, graded relevance, and
unanswerable questions. Legacy cases containing only `relevant_document_ids`
remain supported and are treated as binary relevance. You can point to another
compatible fixture with `--dataset path\to\fixture.json`.

The report includes:

- **Recall@k**: fraction of relevant documents retrieved in the top k.
- **MRR@k**: reciprocal rank of the first relevant document, averaged over
  answerable questions.
- **Precision@k**: relevant results divided by k (even if fewer than k unique
  documents were returned).
- **HitRate@k / Success@k**: fraction of answerable questions with at least one
  relevant result in the top k.
- **NDCG@k**: rank-sensitive gain using grades 0, 1, and 2, with gain
  $2^{grade} - 1$; legacy ID lists use grade 1.
- **No-match accuracy**: fraction of unanswerable questions for which no
  retrieved chunk clears the pipeline's local-evidence similarity threshold.
- **Retrieval latency p50/p95**: nearest-rank percentiles measured around
  retrieval only; embedding-model startup and generation are excluded.

Ranking metrics are macro-averaged over answerable questions. No-match accuracy
is calculated only over unanswerable questions; each group count appears in the
report. The evaluation writes synthetic text files under a Python temporary
directory, creates a fresh in-memory index, and removes those files at the end.
It does not read, overwrite, or index the persistent `documents/` corpus.

To additionally exercise answer generation and citation handling:

#### PowerShell

```powershell
.\.venv\Scripts\python.exe evaluate_retrieval.py --k 3 --with-generation
```

#### Bash

```bash
.venv/bin/python evaluate_retrieval.py --k 3 --with-generation
```

This opt-in mode uses the configured provider and model. Keep Ollama selected
for local-only evaluation. If `LLM_PROVIDER=openai` is explicitly configured,
benchmark prompts and synthetic passages are sent to OpenAI and may incur
charges.

External research and model-only answers are explicitly disabled.
Generation output separates deterministic application checks (abstention when
there is no usable context and whether citation references are rendered) from
heuristics (answer/context token overlap, abstention phrase detection, and
inline URL/citation-marker detection). Token overlap is not proof of factual
grounding, and the configured LLM is not used as a judge.

This small, curated local benchmark is a reproducible diagnostic baseline, not
a quality guarantee, CI threshold, or substitute for evaluation on
representative, rights-cleared application data. It measures retrieval against
the fixture's labels; it does not establish answer correctness, citation
entailment, resistance to every hard negative, production latency, or
generalization to arbitrary topics. Results depend on the embedding model,
chunking, dependencies, and hardware. The first run may download the configured
embedding model if it is not cached.

## Browser interface

Open [`http://127.0.0.1:8000/`](http://127.0.0.1:8000/) after starting the API.

The interface lets you:
- Ask questions against `documents/` or a subfolder; responses show the answer, model, source file, page when available, similarity score, and elapsed query time.
- Navigate folder pickers that list existing document folders; custom paths remain available for new upload destinations.
- Toggle options in the form to enable/disable features like public source search and general knowledge fallback.

#### Default Answering Behavior

By default, **answers require cited evidence** from local or external sources. If no usable source text is found, the system abstains and shows a message explaining that it could not locate sufficient evidence. This is distinct from model-only fallback behavior.

#### Public Sources Search

- The optional **"Search approved public sources"** checkbox is off by default.
- When enabled, unrelated or weak local matches are discarded and the system searches:
  - **Wikipedia** (CC BY-SA 4.0), providing article text, revision history, attribution links, and license information.
  - **Wikidata**, providing structured facts under CC0 data dedication.
  - **OpenAlex**, returning bibliographic metadata as research leads (metadata-only; linked work text is not fetched).
- For relevant local passages, the LLM judges whether more evidence is needed before relying on external sources.
- Query-time results are ephemeral and not saved automatically.

#### General Knowledge Collection

- The **"Populate general knowledge"** form accepts comma-separated public topics (e.g., `stellar evolution`, `astronomy`) and a document limit per topic.
- **Default sources**: Wikidata and Wikipedia. Choose `wikidata` alone to exclude Wikipedia.
- Collected Markdown references show the source name, article title, and clickable original URL when available.
- Collection starts in dry-run mode; uncheck the option to write into `documents/general_knowledge/<topic>/`.
- The UI renders sources separately from answer text; terminal/API clients use the [`answer_with_sources`](#api) field.

#### Important Notices

> ⚠️ **API Charges**: If `LLM_PROVIDER=openai` is configured, queries may be sent to OpenAI and may incur charges. This applies when:
> - The model fallback feature is enabled (see below), or
> - Public source search rewrites a query and the rewrite costs an API call.

> ⚠️ **Unverified Model-Only Answers**: A separate option (explicitly off by default) allows the selected model to answer from its general knowledge when no source text is found. Such answers are labeled as **unverified** and may be inaccurate or outdated. Do not treat the model's confidence as verification.

> ℹ️ **Rights Disclaimer**: The system does not verify rights in local files. This is a provenance notice, not a legal-liability waiver. Review cited sources and their terms before reuse or redistribution. Public availability is not itself a content license. GitHub READMEs, arbitrary URLs, and generic web pages are not saved.

#### File Upload

Upload supported files (`.pdf`, `.txt`, `.md`, `.docx`, `.rtf`) to a folder under `documents/` and see the indexed chunk count in the response.

#### Query Response Structure

The `/query` endpoint returns a JSON object with the following fields:

**Primary answer fields:**
- `answer` — Raw LLM response text
- `answer_with_sources` — Answer formatted as Markdown with inline source citations (e.g., "Text... \n\nSources:\n- (file.pdf:page 1)") for terminal/API consumers
- `provenance_notice` — Legal disclaimer about file rights verification

**Source metadata:**
- `sources` — Array of source objects, each containing:
  - `file_path` — Path to the retrieved document
  - `page` — Page number (for PDFs) or section identifier
  - `similarity_score` — Embedding similarity between query and chunk (0.0 to 1.0+)

**Research flags:**
- `external_research_attempted` — Boolean: Was external research triggered?
- `external_research_used` — Boolean: Did external research provide the answer?
- `model_knowledge_used` — Boolean: Did the model answer from general knowledge only?
- `research_warnings` — Array of warning messages from retrieval/analysis stages

**Performance & identity:**
- `elapsed_ms` — Query duration in milliseconds
- `model_used` — LLM/model name used for generation (e.g., "ollama/qwen2.5:3b")
- `research_candidates` — Metadata array with external research source IDs (Wikipedia/Wikidata/OpenAlex)

A successful response is shaped like this (content varies by retrieved sources):

```json
{
  "answer": "Nuclear fusion combines atomic nuclei.",
  "answer_with_sources": "Nuclear fusion combines atomic nuclei.\n\nSources:\n- (nuclear_fusion.md)",
  "provenance_notice": "The answer is grounded in retrieved local documents.",
  "elapsed_ms": 5455,
  "sources": [
    {
      "file_path": "documents/general_knowledge/nuclear_fusion/article.md",
      "source": "Wikipedia",
      "page": null,
      "similarity_score": 0.702
    }
  ],
  "research_candidates": [],
  "model_used": "ollama/qwen2.5:3b",
  "external_research_attempted": false,
  "external_research_used": false,
  "model_knowledge_used": false,
  "research_warnings": []
}
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serve the browser interface |
| `GET` | `/health` | Report provider and backend health |
| `GET` | `/folders` | List document folders under `documents/` |
| `POST` | `/query` | Retrieve evidence and generate an answer |
| `POST` | `/upload` | Upload and index one or more documents |
| `POST` | `/collect` | Collect general-knowledge sources or preview collection |
| `GET` | `/online-mode` | Report whether the system is offline |

Check the selected backend:

#### PowerShell

```powershell
curl.exe http://127.0.0.1:8000/health
```

#### Bash

```bash
curl http://127.0.0.1:8000/health
```

Ask a question (the `docs_path` must be `documents/` or a subdirectory):

#### PowerShell

```powershell
$body = @{
  question = "What is nuclear fusion?"
  docs_path = "documents/general_knowledge/nuclear_fusion"
  k = 3
} | ConvertTo-Json -Compress

$result = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/query" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
$result.answer_with_sources
```

`Invoke-RestMethod` is the recommended PowerShell method because this native
Windows `curl.exe` (8.23+) can remove JSON double quotes from command-line
arguments in PowerShell, producing invalid JSON such as `{question:What...}`.
If you specifically need `curl.exe`, pipe a JSON string through standard input
instead of using `-d` with inline JSON:

```powershell
'{"question":"What is nuclear fusion?","docs_path":"documents/general_knowledge/nuclear_fusion","k":3}' |
  curl.exe --fail-with-body --silent --show-error `
    -X POST "http://127.0.0.1:8000/query" `
    -H "Content-Type: application/json" `
    --data-binary "@-"
```

#### Bash

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is nuclear fusion?","docs_path":"documents/general_knowledge/nuclear_fusion","k":3}'
```

For a terminal-friendly answer with formatted references, use
`answer_with_sources` from the JSON response:

#### PowerShell

```powershell
$body = @{
  question = "What is nuclear fusion?"
  docs_path = "documents/general_knowledge/nuclear_fusion"
  k = 3
} | ConvertTo-Json -Compress

$result = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/query" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
$result.answer_with_sources
```

#### Bash

```bash
curl -s http://127.0.0.1:8000/query \
  -X POST \
  -H "Content-Type: application/json" \
  -d '{"question":"What is nuclear fusion?","docs_path":"documents/general_knowledge/nuclear_fusion","k":3}' | python3 -m json.tool
# Or with jq:
# curl -s http://127.0.0.1:8000/query \
#   -X POST \
#   -H "Content-Type: application/json" \
#   -d '{"question":"What is nuclear fusion?","docs_path":"documents/general_knowledge/nuclear_fusion","k":3}' | jq '.answer_with_sources'
```

For an explicit per-query public-source search opt-in:

#### PowerShell

```powershell
$body = @{
  question = "What is stellar evolution?"
  docs_path = "documents/general_knowledge/nuclear_fusion"
  allow_external_research = $true
} | ConvertTo-Json -Compress

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/query" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body |
  Select-Object answer, answer_with_sources, external_research_attempted, external_research_used
```

#### Bash

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is stellar evolution?","docs_path":"documents/general_knowledge","allow_external_research":true}'
```

For an explicit opt-in to a model-only fallback when no usable source text is
found (independent of public-source search):

#### PowerShell

```powershell
$body = @{
  question = "What is 2 + 2?"
  docs_path = "documents/general_knowledge"
  allow_model_knowledge = $true
} | ConvertTo-Json -Compress

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/query" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body |
  Select-Object answer, answer_with_sources, model_knowledge_used
```

#### Bash

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is 2 + 2?","docs_path":"documents/general_knowledge","allow_model_knowledge":true}'
```

The application filters local passages using a similarity relevance gate. If
none are relevant, it searches directly; otherwise, the model may request a
bounded search if local evidence is incomplete. When enabled, external search
can use Wikipedia text, Wikidata facts, and OpenAlex metadata. Wikipedia
references include article, contributor-history, revision, and license links;
Wikidata uses CC0 data, and OpenAlex is metadata-only. If the initial external
search returns no text, the configured model can rewrite the search query once
and retry. That call only creates a search query; it does not supply answer
facts, and it may incur an additional OpenAI API charge. Results are ephemeral;
`/query` never writes them to disk.

By default, the application answers only from citable local or external source
text and abstains if no suitable evidence is found. The separate
`allow_model_knowledge` option is **off by default** and permits an unverified
model-only answer only when no source text is available after retrieval and any
enabled external search. Such answers are labeled as not source-verified and
have no citations. Do not treat the model's own confidence as verification.

Upload one or more files using the same multipart `file` field. The optional
`directory` field selects a subdirectory under `documents/`:

#### PowerShell

```powershell
curl.exe -X POST http://127.0.0.1:8000/upload `
  -F "file=@topic/subject_info.pdf" `
  -F "directory=documents/topic/subject_name"
```

#### Bash

```bash
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@topic/subject_info.pdf" \
  -F "directory=documents/topic/subject_name"
```

Collect general-knowledge articles through the API. Dry-run is on by default; 
shows if articles are available for collection.
Set it to `false` to save files:

#### PowerShell

```powershell
$body = @{
  topics = @("stellar evolution")
  num_articles = 2
  sources = @("wikidata", "wikipedia")
  dry_run = $true
} | ConvertTo-Json -Compress

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/collect" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

#### Bash

```bash
curl -X POST http://127.0.0.1:8000/collect \
  -H "Content-Type: application/json" \
  -d '{"topics":["stellar evolution"],"num_articles":2,"sources":["wikidata","wikipedia"],"dry_run":true}'
```

Queries return an answer, local source paths/page numbers, external source
metadata and rights information when used, similarity scores, and the selected
model. With model-knowledge answers disabled (the default), answers require
citable local or external source text and abstain if no suitable evidence is
available. Enabling `allow_model_knowledge` permits a clearly labeled,
uncited model-only answer only when source retrieval provides no usable text.
The UI displays references separately from answer text, and `/query` also
returns `answer_with_sources` for terminal consumers.
The application formats references from retrieved metadata; this does not
independently verify every claim or guarantee legal compliance. Review cited
sources and their terms.

## Populate general knowledge

`populate_general_knowledge.py` defaults to Wikidata and Wikipedia. Use
`--sources wikidata` to exclude Wikipedia:

#### PowerShell

```powershell
python populate_general_knowledge.py --topic "stellar evolution" --num-articles 3
python populate_general_knowledge.py --topics astronomy,physics
python populate_general_knowledge.py --topic "stellar evolution" --sources wikidata
```

#### Bash

```bash
.venv/bin/python populate_general_knowledge.py --topic "stellar evolution" --num-articles 3
.venv/bin/python populate_general_knowledge.py --topics astronomy,physics
.venv/bin/python populate_general_knowledge.py --topic "stellar evolution" --sources wikidata
```

Wikidata contributes structured entity descriptions and selected statements
under its CC0 data dedication, with entity and statement-reference URLs.

Wikipedia is included by default for persistent text collection. The collector
saves text-only extracts with the article URL, exact revision ID and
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

Keep `LLM_PROVIDER=ollama` (or unset it) to use local Ollama. To explicitly opt in to OpenAI, set both `LLM_PROVIDER=openai` and `OPENAI_API_KEY`; optionally set `OPENAI_MODEL`. OpenAI is not used as a fallback if Ollama is unavailable.

### CLI Override Options

You can override the provider via command-line arguments, which take precedence over environment variables:

- `--provider <value>` - Set provider explicitly (e.g., `--provider ollama`)
- `--model <name>` - Set model name for local providers (e.g., `--model qwen3.5:4b`)

Examples:

```powershell
# Use Ollama via CLI flag
python api/main.py --provider ollama

# Use Ollama with specific model (validated at startup)
python api/main.py --provider ollama --model qwen2.5:3b

# Validate model selection
python api/main.py --provider ollama --model nonexistent-model
# Error: Model 'nonexistent-model' not found on Ollama. Available models: [...]

# Invalid provider exits with clear error
python api/main.py --provider invalid
# Error: Unsupported LLM provider 'invalid'. Must be 'ollama' or 'openai'.
```

**Help text:** Run `python api/main.py --help` to see available CLI flags.


## Troubleshooting

- `GET /health` reports the active provider and a backend connection/auth error.
- If Ollama is unavailable, start `ollama serve`, verify `OLLAMA_HOST`, and pull
  the configured model with `ollama pull <model>`.
- Make sure the configured Ollama model name matches a model installed locally.

## Author

**Alessio Branda** - [GitHub Profile](https://github.com/ale99bra)

