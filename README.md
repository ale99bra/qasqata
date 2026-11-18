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

The first indexing/query operation downloads the embedding model if it is not
already cached locally.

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

Queries return an answer, source paths with PDF page numbers when available,
similarity scores, and the selected model. A directory with no supported
documents is still queried using the configured LLM's general knowledge and
returns an empty source list.

## Provider selection

Keep `LLM_PROVIDER=ollama` (or unset it) to use local Ollama. To explicitly
opt in to OpenAI, set both `LLM_PROVIDER=openai` and `OPENAI_API_KEY`; optionally
set `OPENAI_MODEL`. OpenAI is not used as a fallback if Ollama is unavailable.

## Troubleshooting

- `GET /health` reports the active provider and a backend connection/auth error.
- If Ollama is unavailable, start `ollama serve`, verify `OLLAMA_HOST`, and pull
  the configured model with `ollama pull <model>`.
- Make sure the configured Ollama model name matches a model installed locally.
