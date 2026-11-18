# Documents

Place company materials in a per-company folder, for example
`documents/acme_corp/`. The API currently accepts PDF, TXT, Markdown, DOCX, and RTF
files. PDFs are split by page so retrieval citations can identify the source
page. Files in subfolders are indexed recursively.

You can also place shared material in `documents/general_knowledge/`. The
`/query` endpoint accepts `documents` or a subdirectory as `docs_path`.
