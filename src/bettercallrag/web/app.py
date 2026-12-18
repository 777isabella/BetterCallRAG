"""FastAPI application for BetterCallRAG."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from bettercallrag.ingestion.worker import start_worker, stop_worker
from bettercallrag.web.bettercallrag_ui.router import router as ui_router
from bettercallrag.web.graph_kg import router as graph_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    start_worker()   # runs when the app starts
    yield
    stop_worker()    # runs when the app shuts down


app = FastAPI(
    title="BetterCallRAG",
    description="Document-centric retrieval-augmented generation for literature reviews.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "BetterCallRAG",
    }


# BetterCallRAG folder-based UI
app.include_router(ui_router)
app.include_router(graph_router)