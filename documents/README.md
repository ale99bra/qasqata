# Documents

Place company materials in a per-company folder, for example `documents/company_name/`.
The API currently accepts PDF, TXT, Markdown, DOCX, and RTF files.
PDFs are split by page so retrieval citations can identify the source page.
Files in subfolders are indexed recursively.
DOCX paragraphs and table rows are both included in extracted text,
which helps with resumes that use tables for experience or education details.

You can also place shared material in `documents/general_knowledge/`. The
`/query` endpoint accepts `documents` or a subdirectory as `docs_path`.
Wikipedia articles collected through the general-knowledge collector are stored with
article, revision, contributor-history, attribution, and license metadata.
Review page-specific notices and third-party rights before redistribution.
