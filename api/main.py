"""FastAPI application entry point."""

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

if __package__:
    from .routes import router
else:
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from api.routes import router

app = FastAPI(title="RAG System API", version="1.0.0")
app.include_router(router)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the lightweight browser interface."""
    page = Path(__file__).resolve().parent / "static" / "index.html"
    return FileResponse(page)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
