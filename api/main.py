"""FastAPI application entry point."""

from fastapi import FastAPI

from api.routes import router

app = FastAPI(title="RAG System API", version="1.0.0")
app.include_router(router)
