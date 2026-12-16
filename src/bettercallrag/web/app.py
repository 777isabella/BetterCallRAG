"""FastAPI application for BetterCallRAG."""

from fastapi import FastAPI

app = FastAPI(
    title="BetterCallRAG",
    description="Document-centric retrieval-augmented generation for literature reviews.",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "BetterCallRAG",
    }
