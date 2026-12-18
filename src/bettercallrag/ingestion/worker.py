"""Background ingestion worker: takes uploaded documents and sends them to MinerU.

It runs as one thread inside the web app and handles one document at a time:

    uploaded -> queued -> parsing -> parsed
                                  -> failed (with the error message)

Every status it writes comes from something that really happened: "queued" when
MinerU accepted the file but hasn't started, "parsing" when MinerU says it is
running. MinerU reports no percentage, so the worker doesn't invent one.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

import httpx

from bettercallrag.ingestion.mineru_client import MinerUError, parse_file
from bettercallrag.web.bettercallrag_ui.router import PARSED, UPLOADS, db

log = logging.getLogger("bettercallrag.worker")

IDLE_SECONDS = float(os.getenv("BCR_WORKER_IDLE_SECONDS", "2"))
MINERU_DOWN_RETRY_SECONDS = float(os.getenv("BCR_WORKER_MINERU_RETRY_SECONDS", "15"))

# MinerU's own file states -> our document statuses.
MINERU_TO_STATUS = {"pending": "queued", "running": "parsing"}

_stop = threading.Event()
_thread: threading.Thread | None = None


def _now() -> str:
    # Same format SQLite uses for created_at, so the UI can show both the same way.
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _set(did: str, status: str, error: str | None = None, parsed_path: str | None = None) -> None:
    with db() as con:
        con.execute(
            "UPDATE documents SET status=?, error=?, parsed_path=?, status_updated_at=? WHERE id=?",
            (status, error, parsed_path, _now(), did),
        )


def recover_interrupted() -> None:
    """If the app stopped mid-parse, those documents never finished. Start them again."""
    with db() as con:
        count = con.execute(
            "UPDATE documents SET status='uploaded', error=NULL, status_updated_at=? "
            "WHERE status IN ('queued','parsing')",
            (_now(),),
        ).rowcount
    if count:
        log.warning("Re-queued %d document(s) that were interrupted by a restart", count)


def claim_next() -> tuple[str, str] | None:
    """Pick the oldest 'uploaded' document and mark it 'queued' so no one else takes it."""
    with db() as con:
        row = con.execute(
            "SELECT id, storage_path FROM documents WHERE status='uploaded' "
            "ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        claimed = con.execute(
            "UPDATE documents SET status='queued', error=NULL, status_updated_at=? "
            "WHERE id=? AND status='uploaded'",
            (_now(), row["id"]),
        ).rowcount
    return (row["id"], row["storage_path"]) if claimed else None


def process(did: str, storage_path: str) -> None:
    """Parse one document and record the result."""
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
        # MinerU is down or unreachable. That's not the document's fault, so put it
        # back in line and say why it's waiting, instead of marking it failed.
        log.warning("MinerU unreachable while parsing %s: %s", did, exc)
        _set(did, "uploaded", error=f"MinerU is not reachable ({exc}). Will retry automatically.")
        _stop.wait(MINERU_DOWN_RETRY_SECONDS)
        return
    except MinerUError as exc:
        log.warning("MinerU failed on %s: %s", did, exc)
        _set(did, "failed", error=str(exc)[:2000])
        return
    except Exception as exc:  # anything unexpected: record it, keep the worker alive
        log.exception("Unexpected error while parsing %s", did)
        _set(did, "failed", error=f"Unexpected error: {exc}"[:2000])
        return

    _set(did, "parsed", parsed_path=str(middle_json.relative_to(PARSED)))
    log.info("Parsed %s", did)


def run() -> None:
    log.info("Ingestion worker started")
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
        process(*job)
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
