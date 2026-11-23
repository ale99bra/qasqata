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

## Browser interface

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) after starting the API.
Ask questions against `documents/` or a company/topic subfolder; responses show
the answer, model, source file, page when available, and similarity score.
Collected Markdown references also show the source name, article title, and
clickable original URL when those fields are available.
Upload supported files to a folder under `documents/` and see the indexed chunk
count. The “Populate general knowledge” form accepts comma-separated topics,
article count, and source choices. It starts in dry-run mode so you can preview
before saving; uncheck the option to write into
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
  -d '{"question":"What does this company do?","docs_path":"documents/acme_corp"}'
```

Upload one or more files using the same multipart `file` field. The optional
`directory` field selects a subdirectory under `documents/`:

```powershell
curl.exe -X POST http://127.0.0.1:8000/upload `
  -F "file=@company_info.pdf" `
  -F "directory=acme_corp"
```

Collect general-knowledge articles through the API. Dry-run is on by default;
set it to `false` to save files:

```powershell
curl.exe -X POST http://127.0.0.1:8000/collect `
  -H "Content-Type: application/json" `
  -d '{"topics":["stellar evolution"],"num_articles":2,"sources":["wikipedia","github","docs"],"dry_run":true}'
```

Queries return an answer, source paths with PDF page numbers when available,
similarity scores, and the selected model. A directory with no supported
documents is still queried using the configured LLM's general knowledge and
returns an empty source list.

## Populate general knowledge

`populate_general_knowledge.py` collects public, attributed reference material
into topic folders under `documents/general_knowledge/`. It tries the enabled
sources in order and continues when one is unavailable. The built-in sources
are the Wikipedia API, GitHub repository README API, the Python tutorial,
custom HTML/PDF URLs, and RSS/Atom feeds. Requests use a descriptive user agent,
are paced per host, and check `robots.txt` for scraped pages and feeds. Standard
library networking is used; PDF extraction uses the project's `pdfplumber`
dependency.

```powershell
python populate_general_knowledge.py --topic "Python basics" --num-articles 2
python populate_general_knowledge.py --topics python,ml,docker --dry-run
python populate_general_knowledge.py --topic "Vector databases" --url https://example.org/guide
python populate_general_knowledge.py --topic python --config sources.json --append --verbose
```

The optional JSON config accepts custom page URLs, direct PDF URLs, and RSS or
Atom feeds:

```json
{
  "urls": ["https://docs.example.org/guide"],
  "pdf_urls": ["https://example.org/whitepaper.pdf"],
  "rss_feeds": ["https://example.org/feed.xml"]
}
```

`--url-file` accepts one HTML URL per line; blank lines and `#` comments are
ignored. Set `--sources` to an ordered comma-separated list such as
`wikipedia,github,web,pdf,rss`. Topic folders with Markdown files are skipped
unless `--append` is specified. `--dry-run` fetches and previews content without
writing files. Output files include YAML frontmatter with attribution and
collection date, use timestamped names, and are written atomically. Content is
truncated at 50,000 characters. Verify source terms and reuse rights before
including collected material in a portfolio or distributing it.

Example collected document:

```markdown
---
source: "Wikipedia API"
topic: "python_basics"
date_collected: 2026-11-23
source_url: "https://en.wikipedia.org/wiki/Python_(programming_language)"
word_count: 1250
collection_method: api_fetch
---

# Python (programming language)

Collected source content...
```

For recurring collection, create a Windows Task Scheduler task with
`.venv\Scripts\python.exe` as the program, the script and topic arguments as
parameters, and the project root as the working directory.

Limitations: collection is sequential and paced, public API quotas still apply,
RSS imports feed summaries rather than full linked articles, and image-only
PDFs need OCR before their text can be indexed. Add a custom URL or a dedicated
collector to support another documentation source.

## Provider selection

Keep `LLM_PROVIDER=ollama` (or unset it) to use local Ollama. To explicitly
opt in to OpenAI, set both `LLM_PROVIDER=openai` and `OPENAI_API_KEY`; optionally
set `OPENAI_MODEL`. OpenAI is not used as a fallback if Ollama is unavailable.

## Troubleshooting

- `GET /health` reports the active provider and a backend connection/auth error.
- If Ollama is unavailable, start `ollama serve`, verify `OLLAMA_HOST`, and pull
  the configured model with `ollama pull <model>`.
- Make sure the configured Ollama model name matches a model installed locally.
