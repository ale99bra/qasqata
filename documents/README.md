# Documents

Place company materials in a per-company folder, for example
`documents/company_name/`. `acme_corp` is only a generic example name, not a
required or special folder; replace it with a clear company name or slug. The
API currently accepts PDF, TXT, Markdown, DOCX, and RTF files. PDFs are split
by page so retrieval citations can identify the source page. Files in
subfolders are indexed recursively.

You can also place shared material in `documents/general_knowledge/`. The
`/query` endpoint accepts `documents` or a subdirectory as `docs_path`.
