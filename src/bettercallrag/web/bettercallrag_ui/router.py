"""Folder/document UI starter. Uploads are staged, not parsed or indexed."""
import hashlib
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()
ASSETS = Path(__file__).parent / 'assets'
DATA = Path(os.getenv('BCR_UI_DATA_DIR', '/app/data/bettercallrag_ui'))
UPLOADS = Path(os.getenv('BCR_UI_UPLOAD_DIR', '/app/data/documents/bettercallrag_uploads'))
ROOT = 'root'
MAX_BYTES = int(os.getenv('BCR_UI_MAX_UPLOAD_BYTES', str(100 * 1024 * 1024)))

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
        yield con
        con.commit()
    finally:
        con.close()

class FolderCreate(BaseModel):
    name: str = Field(min_length=1,max_length=100)
    parent_id: str = ROOT

class FolderRename(BaseModel):
    name: str = Field(min_length=1,max_length=100)

def folder_name(name):
    name = name.strip()
    if not name or name in ('.','..') or any(c in name for c in '/\\\x00'):
        raise HTTPException(400,'Invalid folder name')
    return name

def extensions():
    return sorted({s.strip().lower().lstrip('.') for s in os.getenv('BCR_VERIFIED_EXTENSIONS','').split(',') if re.fullmatch(r'\.?[a-zA-Z0-9]+',s.strip())})

@router.get('/ui', include_in_schema=False)
@router.get('/ui/', include_in_schema=False)
def ui():
    return FileResponse(ASSETS / 'index.html')

@router.get('/ui/assets/{name}', include_in_schema=False)
def asset(name: str):
    if name not in {'style.css','app.js'}:
        raise HTTPException(404)
    return FileResponse(ASSETS / name)

@router.get('/api/ui/config')
def config():
    return {'verified_extensions': extensions(), 'max_upload_bytes': MAX_BYTES, 'parser':'MinerU', 'ingestion_connected':False}

@router.get('/api/ui/catalog')
def catalog():
    with db() as con:
        folders = [dict(r) for r in con.execute('SELECT * FROM folders ORDER BY name COLLATE NOCASE')]
        docs = [dict(r) for r in con.execute('SELECT id,folder_id,name,size,created_at FROM documents ORDER BY created_at DESC,id')]
    for doc in docs:
        doc.update(status='Uploaded', stage='Waiting for ingestion integration', chunks=None, active_chunks=[], errors=[])
    return {'folders':folders,'documents':docs}

@router.post('/api/ui/folders',status_code=201)
def create_folder(body: FolderCreate):
    fid=uuid.uuid4().hex
    with db() as con:
        if not con.execute('SELECT 1 FROM folders WHERE id=?',(body.parent_id,)).fetchone():
            raise HTTPException(404,'Parent folder not found')
        try:
            con.execute('INSERT INTO folders VALUES (?,?,?)',(fid,body.parent_id,folder_name(body.name)))
        except sqlite3.IntegrityError:
            raise HTTPException(409,'A folder with that name already exists here')
    return {'id':fid}

@router.patch('/api/ui/folders/{fid}')
def rename_folder(fid: str, body: FolderRename):
    if fid==ROOT: raise HTTPException(400,'The main folder cannot be renamed')
    with db() as con:
        try:
            cur=con.execute('UPDATE folders SET name=? WHERE id=?',(folder_name(body.name),fid))
        except sqlite3.IntegrityError:
            raise HTTPException(409,'A folder with that name already exists here')
        if not cur.rowcount: raise HTTPException(404,'Folder not found')
    return {'ok':True}

@router.delete('/api/ui/folders/{fid}')
def delete_folder(fid: str):
    if fid==ROOT: raise HTTPException(400,'The main folder cannot be deleted')
    with db() as con:
        try:
            cur=con.execute('DELETE FROM folders WHERE id=?',(fid,))
        except sqlite3.IntegrityError:
            raise HTTPException(409,'Only empty folders can be deleted')
        if not cur.rowcount: raise HTTPException(404,'Folder not found')
    return {'ok':True}

@router.post('/api/ui/uploads',status_code=201)
async def upload(request: Request, folder_id: str, filename: str):
    # Raw request body avoids an additional multipart dependency. Only verified
    # extensions are enabled; this is a staging endpoint, not a parsing endpoint.
    filename = filename.strip()
    if not filename or len(filename)>240 or filename in ('.','..') or any(c in filename for c in '/\\\x00'):
        raise HTTPException(400,'Invalid filename')
    if Path(filename).suffix.lower().lstrip('.') not in extensions():
        raise HTTPException(415,'File type has not been enabled after MinerU testing')
    with db() as con:
        if not con.execute('SELECT 1 FROM folders WHERE id=?',(folder_id,)).fetchone():
            raise HTTPException(404,'Folder not found')
    did=uuid.uuid4().hex
    directory=UPLOADS / did
    directory.mkdir(parents=True,exist_ok=False)
    dest=directory / filename
    digest=hashlib.sha256(); size=0
    saved=False
    try:
        with dest.open('xb') as out:
            async for chunk in request.stream():
                size+=len(chunk)
                if size>MAX_BYTES: raise HTTPException(413,'File exceeds upload size limit')
                digest.update(chunk); out.write(chunk)
        if size==0: raise HTTPException(400,'Empty file')
        try:
            with db() as con:
                con.execute('INSERT INTO documents (id,folder_id,name,size,sha256,storage_path) VALUES (?,?,?,?,?,?)', (did,folder_id,filename,size,digest.hexdigest(),str(dest)))
        except sqlite3.IntegrityError:
            raise HTTPException(409,'Duplicate document in this folder, or folder no longer exists')
        saved=True
        return {'id':did,'status':'Uploaded','stage':'Waiting for ingestion integration'}
    finally:
        if not saved:
            dest.unlink(missing_ok=True)
            directory.rmdir()

@router.delete('/api/ui/documents/{did}')
def delete_document(did: str):
    # Only applies to this starter's unindexed, staged uploads.
    with db() as con:
        r=con.execute('SELECT storage_path FROM documents WHERE id=?',(did,)).fetchone()
        if not r: raise HTTPException(404,'Document not found')
        path=Path(r['storage_path'])
        if path.parent != UPLOADS / did:
            raise HTTPException(409,'Unexpected storage path')
        path.unlink(missing_ok=True)
        if path.parent.exists(): path.parent.rmdir()
        con.execute('DELETE FROM documents WHERE id=?',(did,))
    return {'ok':True}
