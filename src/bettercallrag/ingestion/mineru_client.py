"""Small client for the MinerU API server (mineru-kit api-server, MinerU 4.x).

How a parse works, in four HTTP calls:
  1. POST /v1/tasks                  -> MinerU creates a task and gives us an upload URL
  2. PUT  <upload URL>               -> we send the file bytes
  3. GET  /v1/tasks/{task_id}        -> we ask "how is it going?" every few seconds
  4. GET  <result_url>               -> when it says "completed", we download a ZIP

MinerU reports a state (pending, running, completed, failed), never a percentage,
so this client only passes the state on. It never invents progress.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable

import httpx

MINERU_URL = os.getenv("BCR_MINERU_URL", "http://mineru:8000").rstrip("/")
POLL_SECONDS = float(os.getenv("BCR_MINERU_POLL_SECONDS", "3"))
TIMEOUT_SECONDS = float(os.getenv("BCR_MINERU_TIMEOUT_SECONDS", "3600"))

# Names MinerU uses for the structured output inside its ZIP (newest first).
MIDDLE_JSON_NAMES = ("middle_json.json", "layout.json")

FINISHED = {"completed", "failed", "canceled"}


class MinerUError(Exception):
    """A parse failed. The message is safe to show in the UI."""


def _error_text(payload: dict | None, fallback: str) -> str:
    """Turn MinerU's {"code": ..., "message": ...} error into one readable line."""
    if not payload:
        return fallback
    error = payload.get("error", payload)
    if isinstance(error, dict):
        code, message = error.get("code"), error.get("message")
        if code and message:
            return f"{message} ({code})"
        return message or code or fallback
    return str(error) or fallback


def _check(response: httpx.Response, what: str) -> dict:
    """Raise a readable MinerUError for any non-2xx reply, else return the JSON body."""
    if response.is_success:
        return response.json() if response.content else {}
    try:
        body = response.json()
    except ValueError:
        body = None
    raise MinerUError(f"MinerU {what} failed: HTTP {response.status_code}: "
                      + _error_text(body, response.text[:300] or "no details"))


def _safe_extract(archive: zipfile.ZipFile, dest: Path) -> None:
    """Unzip without letting a bad entry like '../../x' escape the folder."""
    root = dest.resolve()
    for member in archive.infolist():
        target = (dest / member.filename).resolve()
        if target != root and root not in target.parents:
            raise MinerUError(f"MinerU result contains an unsafe path: {member.filename}")
    archive.extractall(dest)


def parse_file(
    source: Path,
    output_dir: Path,
    on_state: Callable[[str], None] | None = None,
) -> Path:
    """Send one PDF or DOCX to MinerU and unpack the result into output_dir.

    on_state is called with MinerU's own file state each time it changes
    ("pending", "running", "completed"). Returns the path of the middle JSON.
    """
    source = Path(source)
    output_dir = Path(output_dir)
    data = source.read_bytes()
    report = on_state or (lambda state: None)

    with httpx.Client(base_url=MINERU_URL, timeout=httpx.Timeout(60.0, read=300.0)) as client:
        # 1. Create the task. MinerU wants a JSON "manifest" of the files first.
        created = _check(client.post("/v1/tasks", json={
            "files": [{
                "file_name": source.name,
                "bytes": len(data),
                "sha256sum": hashlib.sha256(data).hexdigest(),
            }],
            "output_formats": ["default"],
        }), "task creation")
        task_id = created["task_id"]
        first_file = created["files"][0]
        upload = first_file.get("upload")

        # 2. Upload the bytes to the URL MinerU gave us, with the headers it asked for.
        #    MinerU remembers files by their sha256. If it already has this exact file
        #    (for example from an earlier parse), it reuses it and sends no upload URL.
        if upload:
            _check(client.put(upload["url"], content=data, headers=upload.get("headers", {})), "upload")
        elif first_file.get("status") == "waiting-file":
            client.post(f"/v1/tasks/{task_id}/cancel")
            raise MinerUError("MinerU is waiting for the file but did not return an upload URL")

        # 3. Poll until the file reaches a final state.
        deadline = time.monotonic() + TIMEOUT_SECONDS
        last_state = None
        while True:
            task = _check(client.get(f"/v1/tasks/{task_id}"), "status check")
            file_info = task["files"][0]
            state = file_info["status"]
            if state != last_state:
                report(state)
                last_state = state
            if state in FINISHED:
                break
            if time.monotonic() > deadline:
                client.post(f"/v1/tasks/{task_id}/cancel")
                raise MinerUError(f"MinerU did not finish within {int(TIMEOUT_SECONDS)} seconds")
            time.sleep(POLL_SECONDS)

        if state != "completed":
            raise MinerUError(_error_text(file_info.get("error") or task.get("error"),
                                          f"MinerU finished with status '{state}'"))

        # 4. Download the ZIP. Write to a temporary folder first, then swap it in,
        #    so a half-written result never looks finished.
        tmp_dir = output_dir.with_name(output_dir.name + ".partial")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        zip_path = tmp_dir / "mineru_result.zip"
        with client.stream("GET", file_info["result_url"]) as response:
            if not response.is_success:
                response.read()
                _check(response, "result download")
            with zip_path.open("wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)

    try:
        with zipfile.ZipFile(zip_path) as archive:
            _safe_extract(archive, tmp_dir)
    except zipfile.BadZipFile:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise MinerUError("MinerU returned a result that is not a valid ZIP file")

    name = next((n for n in MIDDLE_JSON_NAMES if (tmp_dir / n).is_file()), None)
    if name is None:
        found = ", ".join(sorted(p.name for p in tmp_dir.iterdir()))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise MinerUError(f"MinerU result has no middle JSON. Files found: {found}")
    json.loads((tmp_dir / name).read_text(encoding="utf-8"))  # fail early if it's broken

    shutil.rmtree(output_dir, ignore_errors=True)
    tmp_dir.rename(output_dir)
    return output_dir / name


if __name__ == "__main__":
    # Manual test:  python -m bettercallrag.ingestion.mineru_client <file> <output folder>
    import sys

    if len(sys.argv) != 3:
        sys.exit("usage: python -m bettercallrag.ingestion.mineru_client <file> <output folder>")
    started = time.monotonic()
    try:
        result = parse_file(Path(sys.argv[1]), Path(sys.argv[2]),
                            on_state=lambda s: print(f"[{time.monotonic() - started:6.1f}s] MinerU state: {s}", flush=True))
    except (MinerUError, httpx.HTTPError) as exc:
        sys.exit(f"FAILED: {exc}")
    print(f"OK: middle JSON saved at {result}")
