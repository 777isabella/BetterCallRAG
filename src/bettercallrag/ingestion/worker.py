from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

import httpx

from bettercallrag.ingestion.mineru_client import MinerUError, parse_file
from bettercallrag.web.bettercallrag_ui.router import GRAPH_BUILD, PARSED, UPLOADS, db

log = logging.getLogger("bettercallrag.worker")

IDLE_SECONDS = float(os.getenv("BCR_WORKER_IDLE_SECONDS", "2"))
RETRY_SECONDS = float(os.getenv("BCR_WORKER_MINERU_RETRY_SECONDS", "15"))

MINERU_TO_STATUS = {"pending": "queued", "running": "parsing"}

_stop = threading.Event()
_thread: threading.Thread | None = None


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _set(did: str, status: str, error: str | None = None, parsed_path: str | None = None) -> None:
    with db() as con:
        con.execute(
            "UPDATE documents SET status=?, error=?, parsed_path=?, status_updated_at=? WHERE id=?",
            (status, error, parsed_path, _now(), did),
        )


def _set_graph(did: str, status: str, error: str | None = None,
               chunks: int | None = None, chunks_done: int | None = None) -> None:
    with db() as con:
        con.execute(
            "UPDATE documents SET status=?, error=?, chunks=?, chunks_done=?, status_updated_at=? WHERE id=?",
            (status, error, chunks, chunks_done, _now(), did),
        )


def _progress(did: str, done: int, total: int) -> None:
    with db() as con:
        con.execute("UPDATE documents SET chunks=?, chunks_done=? WHERE id=?", (total, done, did))


def recover_interrupted() -> None:
    with db() as con:
        parsing = con.execute(
            "UPDATE documents SET status='uploaded', error=NULL, status_updated_at=? "
            "WHERE status IN ('queued','parsing')",
            (_now(),),
        ).rowcount
        graphing = con.execute(
            "UPDATE documents SET status='parsed', error=NULL, chunks_done=NULL, status_updated_at=? "
            "WHERE status='graphing'",
            (_now(),),
        ).rowcount
    if parsing or graphing:
        log.warning("Restarting %d parse(s) and %d graph build(s) interrupted by a restart", parsing, graphing)


def claim_next() -> tuple[str, str, str] | None:
    with db() as con:
        if GRAPH_BUILD:
            row = con.execute(
                "SELECT id, storage_path FROM documents WHERE status='parsed' "
                "ORDER BY created_at, id LIMIT 1"
            ).fetchone()
            if row and con.execute(
                "UPDATE documents SET status='graphing', error=NULL, chunks=NULL, chunks_done=NULL, "
                "status_updated_at=? WHERE id=? AND status='parsed'",
                (_now(), row["id"]),
            ).rowcount:
                return ("graph", row["id"], row["storage_path"])
        row = con.execute(
            "SELECT id, storage_path FROM documents WHERE status='uploaded' "
            "ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        if row and con.execute(
            "UPDATE documents SET status='queued', error=NULL, status_updated_at=? "
            "WHERE id=? AND status='uploaded'",
            (_now(), row["id"]),
        ).rowcount:
            return ("parse", row["id"], row["storage_path"])
    return None


def parse(did: str, storage_path: str) -> None:
    source = UPLOADS / storage_path
    if not source.is_file():
        _set(did, "failed", error="The uploaded file is missing from disk")
        return

    def on_state(mineru_state: str) -> None:
        status = MINERU_TO_STATUS.get(mineru_state)
        if status:
            _set(did, status)

    log.info("Parsing %s", did)
    try:
        middle_json = parse_file(source, PARSED / did, on_state=on_state)
    except httpx.TransportError as exc:
        log.warning("MinerU unreachable while parsing %s: %s", did, exc)
        _set(did, "uploaded", error=f"MinerU is not reachable ({exc}). Will retry automatically.")
        _stop.wait(RETRY_SECONDS)
        return
    except MinerUError as exc:
        log.warning("MinerU failed on %s: %s", did, exc)
        _set(did, "failed", error=str(exc)[:2000])
        return
    except Exception as exc:
        log.exception("Unexpected error while parsing %s", did)
        _set(did, "failed", error=f"Unexpected error: {exc}"[:2000])
        return

    _set(did, "parsed", parsed_path=str(middle_json.relative_to(PARSED)))
    log.info("Parsed %s", did)


def build_graph(did: str) -> None:
    from bettercallrag.graph.build import ServiceDown, build_document

    log.info("Building knowledge graph for %s", did)
    try:
        result = build_document(did, on_progress=lambda done, total: _progress(did, done, total))
    except ServiceDown as exc:
        log.warning("Graph build for %s is waiting: %s", did, exc)
        _set_graph(did, "parsed", error=f"{exc}. Will retry automatically.")
        _stop.wait(RETRY_SECONDS)
        return
    except Exception as exc:
        log.exception("Graph build failed for %s", did)
        _set_graph(did, "failed", error=f"Knowledge graph: {exc}"[:2000])
        return

    note = f"{result['failed']} of {result['chunks']} chunks could not be read by the LLM" if result["failed"] else None
    _set_graph(did, "ready", error=note, chunks=result["chunks"], chunks_done=result["chunks"])
    log.info("Knowledge graph ready for %s: %s", did, result)


def run() -> None:
    log.info("Ingestion worker started (knowledge graph %s)", "on" if GRAPH_BUILD else "off")
    recover_interrupted()
    while not _stop.is_set():
        try:
            job = claim_next()
        except Exception:
            log.exception("Could not read the document catalog")
            job = None
        if job is None:
            _stop.wait(IDLE_SECONDS)
            continue
        kind, did, storage_path = job
        if kind == "graph":
            build_graph(did)
        else:
            parse(did, storage_path)
    log.info("Ingestion worker stopped")


def start_worker() -> None:
    global _thread
    if os.getenv("BCR_INGESTION_WORKER", "1") != "1":
        log.info("Ingestion worker disabled (BCR_INGESTION_WORKER != 1)")
        return
    if _thread and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=run, name="ingestion-worker", daemon=True)
    _thread.start()


def stop_worker() -> None:
    _stop.set()
