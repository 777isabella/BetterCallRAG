"""Folder/document UI starter. Uploads are staged, not parsed or indexed."""
import hashlib, os, shutil, sqlite3, unicodedata, uuid, zipfile, re
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()
ASSETS = Path(__file__).parent / 'assets'
DATA = Path(os.getenv('BCR_UI_DATA_DIR', '/app/data/bettercallrag_ui'))
UPLOADS = Path(os.getenv('BCR_UI_UPLOAD_DIR', '/app/data/documents/bettercallrag_uploads'))
ROOT = 'root'
MAX_BYTES = int(os.getenv('BCR_UI_MAX_UPLOAD_BYTES', str(100 * 1024 * 1024)))
ALLOWED = {'pdf', 'docx'}  # spec: PDF and DOCX only
PARSED = Path(os.getenv('BCR_PARSED_DIR', '/app/data/bettercallrag_parsed'))

# Document lifecycle: uploaded -> queued -> parsing -> parsed | failed
# The stage text is what the UI shows under the status. It only describes what is
# really happening; MinerU gives no percentage, so none is shown.
STAGES = {
    'uploaded': 'Waiting for the ingestion worker',
    'queued': 'Waiting for MinerU to start',
    'parsing': 'MinerU is parsing the document',
    'parsed': 'Parsed by MinerU',
    'graphing': 'Building the knowledge graph',
    'ready': 'Parsed and added to the knowledge graph',
    'failed': 'Failed',
}
BUSY = ('queued', 'parsing', 'graphing')
GRAPH_BUILD = os.getenv('BCR_GRAPH_BUILD', '1') == '1'

# Columns added after UI V1. Existing databases get them through ALTER TABLE,
# so documents you already uploaded are kept and start as 'uploaded'.
NEW_DOCUMENT_COLUMNS = {
    'status': "status TEXT NOT NULL DEFAULT 'uploaded'",
    'error': 'error TEXT',
    'status_updated_at': 'status_updated_at TEXT',
    'parsed_path': 'parsed_path TEXT',
    'chunks': 'chunks INTEGER',
    'chunks_done': 'chunks_done INTEGER',
}

@contextmanager
def db():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA / 'catalog.sqlite3', timeout=15)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    try:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS folders (
            id TEXT PRIMARY KEY, parent_id TEXT REFERENCES folders(id), name TEXT NOT NULL,
            UNIQUE(parent_id,name COLLATE NOCASE));
        INSERT OR IGNORE INTO folders VALUES ('root',NULL,'Main Knowledge Base');
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, folder_id TEXT NOT NULL REFERENCES folders(id),
            name TEXT NOT NULL, size INTEGER NOT NULL, sha256 TEXT NOT NULL,
            storage_path TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(folder_id,sha256));
        ''')
        existing = {row['name'] for row in con.execute('PRAGMA table_info(documents)')}
        for column, ddl in NEW_DOCUMENT_COLUMNS.items():
            if column not in existing:
                con.execute(f'ALTER TABLE documents ADD COLUMN {ddl}')
        con.execute('CREATE INDEX IF NOT EXISTS documents_status ON documents(status)')
        yield con
        con.commit()
    finally:
        con.close()

# ---------- helpers ----------
def require_ui_header(request: Request):
    if request.headers.get('x-bcr-ui') != '1':
        raise HTTPException(403, 'Requests must come from the BetterCallRAG UI')

UI_ONLY = [Depends(require_ui_header)]

def extensions():
    env = {s.strip().lower().lstrip('.') for s in os.getenv('BCR_VERIFIED_EXTENSIONS', '').split(',') if s.strip()}
    return sorted(env & ALLOWED)  # .env can narrow, never widen

def folder_name(name):
    name = name.strip()
    if not name or name in ('.', '..') or any(c in name for c in '/\\\x00'):
        raise HTTPException(400, 'Invalid folder name')
    return name

def display_name(raw: str) -> str:
    name = unicodedata.normalize('NFC', raw).strip()
    name = ''.join(c for c in name if unicodedata.category(c)[0] != 'C')
    if not name or name.startswith('.') or any(c in name for c in '/\\'):
        raise HTTPException(400, 'Invalid filename')
    if len(name.encode('utf-8')) > 200:
        raise HTTPException(400, 'Filename is too long')
    return name

def check_signature(path: Path, ext: str, head: bytes):
    if ext == 'pdf' and b'%PDF-' not in head[:1024]:
        raise HTTPException(415, 'This file is not a valid PDF')
    if ext == 'docx':
        try:
            with zipfile.ZipFile(path) as z:
                ok = 'word/document.xml' in z.namelist()
        except zipfile.BadZipFile:
            ok = False
        if not ok:
            raise HTTPException(415, 'This file is not a valid DOCX (password-protected files are not supported)')

class FolderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    parent_id: str = ROOT

class FolderRename(BaseModel):
    name: str = Field(min_length=1, max_length=100)

# ---------- pages ----------
@router.get('/ui', include_in_schema=False)
@router.get('/ui/', include_in_schema=False)
def ui():
    return FileResponse(ASSETS / 'index.html', headers={'Cache-Control': 'no-cache'})

@router.get('/ui/assets/{name}', include_in_schema=False)
def asset(name: str):
    if name not in {'style.css', 'app.js', 'graph.js'}:
        raise HTTPException(404)
    return FileResponse(ASSETS / name, headers={'Cache-Control': 'no-cache'})

# ---------- read-only API ----------
@router.get('/api/ui/config')
def config():
    return {'verified_extensions': extensions(), 'max_upload_bytes': MAX_BYTES, 'parser': 'MinerU', 'ingestion_connected': False}

@router.get('/api/ui/catalog')
def catalog():
    with db() as con:
        folders = [dict(r) for r in con.execute('SELECT * FROM folders ORDER BY name COLLATE NOCASE')]
        docs = [dict(r) for r in con.execute(
            'SELECT id,folder_id,name,size,created_at,status,error,status_updated_at,chunks,chunks_done '
            'FROM documents ORDER BY created_at DESC,id')]
    for doc in docs:
        error = doc.pop('error')
        stage = STAGES.get(doc['status'], doc['status'])
        if doc['status'] == 'parsed' and GRAPH_BUILD:
            stage = 'Parsed by MinerU, waiting for the knowledge graph builder'
        if doc['status'] == 'graphing' and doc['chunks']:
            stage = f"Building the knowledge graph: chunk {min((doc['chunks_done'] or 0) + 1, doc['chunks'])} of {doc['chunks']}"
        doc.update(stage=stage, active_chunks=[], errors=[error] if error else [])
    return {'folders': folders, 'documents': docs}

# ---------- changing API (needs X-BCR-UI header) ----------
@router.post('/api/ui/folders', status_code=201, dependencies=UI_ONLY)
def create_folder(body: FolderCreate):
    fid = uuid.uuid4().hex
    with db() as con:
        if not con.execute('SELECT 1 FROM folders WHERE id=?', (body.parent_id,)).fetchone():
            raise HTTPException(404, 'Parent folder not found')
        try:
            con.execute('INSERT INTO folders VALUES (?,?,?)', (fid, body.parent_id, folder_name(body.name)))
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'A folder with that name already exists here')
    return {'id': fid}

@router.patch('/api/ui/folders/{fid}', dependencies=UI_ONLY)
def rename_folder(fid: str, body: FolderRename):
    if fid == ROOT: raise HTTPException(400, 'The main folder cannot be renamed')
    with db() as con:
        try:
            cur = con.execute('UPDATE folders SET name=? WHERE id=?', (folder_name(body.name), fid))
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'A folder with that name already exists here')
        if not cur.rowcount: raise HTTPException(404, 'Folder not found')
    return {'ok': True}

@router.delete('/api/ui/folders/{fid}', dependencies=UI_ONLY)
def delete_folder(fid: str):
    if fid == ROOT: raise HTTPException(400, 'The main folder cannot be deleted')
    with db() as con:
        try:
            cur = con.execute('DELETE FROM folders WHERE id=?', (fid,))
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'Only empty folders can be deleted')
        if not cur.rowcount: raise HTTPException(404, 'Folder not found')
    return {'ok': True}

@router.post('/api/ui/uploads', status_code=201, dependencies=UI_ONLY)
async def upload(request: Request, folder_id: str, filename: str):
    name = display_name(filename)
    ext = Path(name).suffix.lower().lstrip('.')
    if ext not in extensions():
        raise HTTPException(415, 'Only PDF and DOCX files are supported')
    with db() as con:
        if not con.execute('SELECT 1 FROM folders WHERE id=?', (folder_id,)).fetchone():
            raise HTTPException(404, 'Folder not found')
    did = uuid.uuid4().hex
    directory = UPLOADS / did
    directory.mkdir(parents=True, exist_ok=False)
    rel_path = f'{did}/source.{ext}'  # disk name never comes from the user
    dest = UPLOADS / rel_path
    digest, size, head, saved = hashlib.sha256(), 0, b'', False
    try:
        with dest.open('xb') as out:
            async for chunk in request.stream():
                if len(head) < 1024:
                    head += chunk[:1024 - len(head)]
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, 'File exceeds upload size limit')
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, 'Empty file')
        check_signature(dest, ext, head)
        try:
            with db() as con:
                con.execute('INSERT INTO documents (id,folder_id,name,size,sha256,storage_path) VALUES (?,?,?,?,?,?)',
                            (did, folder_id, name, size, digest.hexdigest(), rel_path))
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'This file is already in this folder')
        saved = True
        return {'id': did, 'status': 'uploaded', 'stage': STAGES['uploaded']}
    finally:
        if not saved:
            shutil.rmtree(directory, ignore_errors=True)

@router.post('/api/ui/documents/{did}/retry', dependencies=UI_ONLY)
def retry_document(did: str):
    with db() as con:
        row = con.execute('SELECT status, parsed_path FROM documents WHERE id=?', (did,)).fetchone()
        if not row:
            raise HTTPException(404, 'Document not found')
        if row['status'] != 'failed':
            raise HTTPException(409, 'Only failed documents can be retried')
        status = 'parsed' if row['parsed_path'] else 'uploaded'
        con.execute('UPDATE documents SET status=?, error=NULL, status_updated_at=NULL WHERE id=?', (status, did))
    return {'ok': True}

@router.delete('/api/ui/documents/{did}', dependencies=UI_ONLY)
def delete_document(did: str):
    if not re.fullmatch(r'[0-9a-f]{32}', did):
        raise HTTPException(404, 'Document not found')
    with db() as con:
        row = con.execute('SELECT status FROM documents WHERE id=?', (did,)).fetchone()
        if not row:
            raise HTTPException(404, 'Document not found')
        if row['status'] in BUSY:
            raise HTTPException(409, 'This document is still being processed. Delete it after it finishes.')
        try:
            from bettercallrag.graph.graph_store import delete_document_graph
            delete_document_graph(did)
        except Exception as exc:
            raise HTTPException(503, f'Could not remove this document from the knowledge graph ({exc.__class__.__name__}). Is Neo4j running?')
        con.execute('DELETE FROM documents WHERE id=?', (did,))
    shutil.rmtree(UPLOADS / did, ignore_errors=True)
    shutil.rmtree(PARSED / did, ignore_errors=True)
    return {'ok': True}