"""
Knowledge-graph API.

Endpoints (all GET, JSON):
  /api/kg/meta                       node labels, relationship types, folders (with counts)
  /api/kg/overview?limit&labels&rels&folders
  /api/kg/neighbors?id&depth&limit&skip&labels&rels
  /api/kg/search?q&limit&labels&folders
  /api/kg/node?id                    full properties + relations
  /ui/graph-view                     the visualization page (shown inside the Knowledge Graph tab)

Every graph node except Folder carries a folder_id property, so a folder's
graph is simply "all nodes whose folder_id is one of the selected folders".

Chunk nodes are left out unless chunks=1. Documents then link straight to the
entities and keywords found in their chunks.
"""
import functools
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

router = APIRouter()
HTML_PATH = Path(__file__).with_name("graph_view.html")

CAPTION_KEYS = ["name", "title", "display_name"]
MAX_STR = 300
_state = {"driver": None, "id": None}


# ------------------------------------------------------------------ neo4j
def _driver():
    if _state["driver"] is None:
        from neo4j import GraphDatabase
        uri = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
        user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "neo4j"
        pwd = os.getenv("NEO4J_PASSWORD", "")
        _state["driver"] = GraphDatabase.driver(uri, auth=(user, pwd), connection_timeout=5)
    return _state["driver"]


def _run(cypher, **params):
    with _driver().session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
        return [r.data() for r in s.run(cypher, **params)]


def _idf(var):
    """elementId() on Neo4j 5, toString(id()) on Neo4j 4."""
    if _state["id"] is None:
        try:
            _run("RETURN elementId(null) AS x")
            _state["id"] = "elementId({})"
        except Exception:
            _state["id"] = "toString(id({}))"
    return _state["id"].format(var)


def _csv(v):
    return [x for x in (v or "").split(",") if x]


IN_FOLDERS = "(n.folder_id IN $folders OR (n:Folder AND n.id IN $folders))"


def _folders():
    """All folders from the UI catalog, with their full path as the name."""
    from bettercallrag.web.bettercallrag_ui.router import db
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT id, parent_id, name FROM folders")]
    by_id = {r["id"]: r for r in rows}

    def path(fid):
        parts, seen = [], set()
        while fid in by_id and fid not in seen:
            seen.add(fid)
            parts.append(by_id[fid]["name"])
            fid = by_id[fid]["parent_id"]
        parts = parts[:-1] if len(parts) > 1 else parts   # drop "Main Knowledge Base /"
        return " / ".join(reversed(parts))

    return [{"id": r["id"], "parent_id": r["parent_id"], "name": path(r["id"])} for r in rows]


def _with_children(ids):
    """A folder's graph includes its subfolders, like the Documents tab."""
    if not ids:
        return []
    rows = _folders()
    out, todo = [], list(ids)
    while todo:
        fid = todo.pop()
        if fid in out:
            continue
        out.append(fid)
        todo += [r["id"] for r in rows if r["parent_id"] == fid]
    return out


LABEL_OK = "(size($labels) = 0 OR any(l IN labels({v}) WHERE l IN $labels))"
REL_OK = "(size($rels) = 0 OR type({v}) IN $rels)"


def _lok(v):
    return LABEL_OK.format(v=v)


def _rok(v):
    return REL_OK.format(v=v)


def _deg(v, chunks=True):
    if chunks:
        return f"size([({v})-[_r]-(_m) WHERE {_rok('_r')} AND {_lok('_m')} | 1])"
    ok = f"NOT _m:Chunk AND {_rok('_r')} AND {_lok('_m')} RETURN DISTINCT _m"
    return (f"(COUNT {{ MATCH ({v})-[_r]-(_m) WHERE {ok} }}"
            f" + COUNT {{ MATCH ({v})-[:HAS_CHUNK]->(:Chunk)-[_r]->(_m) WHERE {ok} }}"
            f" + COUNT {{ MATCH (_m:Document)-[:HAS_CHUNK]->(:Chunk)-[_r]->({v}) WHERE {ok} }})")


def _show(v, chunks):
    return "true" if chunks else f"NOT {v}:Chunk"


def _next_ids(ids, rels, labels):
    ok = f"NOT m:Chunk AND {_rok('r')} AND {_lok('m')} RETURN {_idf('m')} AS id"
    rows = _run(
        f"""MATCH (c)-[r]-(m) WHERE {_idf('c')} IN $ids AND {ok}
            UNION
            MATCH (c:Document)-[:HAS_CHUNK]->(:Chunk)-[r]->(m) WHERE {_idf('c')} IN $ids AND {ok}
            UNION
            MATCH (m:Document)-[:HAS_CHUNK]->(:Chunk)-[r]->(c) WHERE {_idf('c')} IN $ids AND {ok}""",
        ids=ids, rels=rels, labels=labels)
    return [r["id"] for r in rows]


def _neighbors_without_chunks(id, depth, skip, limit, rels, labels):
    seen, edge = {id}, [id]
    for _ in range(depth):
        edge = [x for x in _next_ids(edge, rels, labels) if x not in seen]
        if not edge:
            break
        seen.update(edge)
    seen.discard(id)
    rows = _run(
        f"""MATCH (n) WHERE {_idf('n')} IN $ids
            WITH n, {_deg('n', False)} AS degree ORDER BY degree DESC, {_idf('n')}
            SKIP $skip LIMIT $limit
            RETURN {_node_ret('n', False)}""",
        ids=list(seen), skip=skip, limit=limit, rels=rels, labels=labels)
    return rows, len(seen)


def _plain(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return str(v)                       # neo4j Date/DateTime/Point etc.


def _short(v):
    v = _plain(v)
    if isinstance(v, str) and len(v) > MAX_STR:
        return v[:MAX_STR] + "…"
    if isinstance(v, list):
        return [_short(x) for x in v[:20]] + (["…"] if len(v) > 20 else [])
    return v


def _caption(props, labels):
    for k in CAPTION_KEYS:
        if props.get(k):
            return str(props[k])
    if "Chunk" in labels:
        pages = props.get("pages") or []
        return "Chunk · p. " + ", ".join(str(p) for p in pages) if pages else "Chunk"
    return labels[0] if labels else "node"


def _display_label(props, labels):
    """Entities are coloured and grouped by their type (Person, Method, ...)."""
    if "Entity" in labels and props.get("type"):
        return str(props["type"]).strip().title()
    return labels[0] if labels else "Node"


def _node(row, full=False):
    props = {k: (_plain(v) if full else _short(v)) for k, v in (row.get("props") or {}).items()
             if not isinstance(v, (bytes, bytearray))}
    labels = row.get("labels") or []
    return {"id": row["id"], "labels": labels, "label": _display_label(props, labels),
            "name": _caption(props, labels), "degree": row.get("degree", 0),
            "props": props}


def _node_ret(v="n", chunks=True):
    return f"{_idf(v)} AS id, labels({v}) AS labels, properties({v}) AS props, {_deg(v, chunks)} AS degree"


def _edges_among(ids, rels, labels, chunks=True):
    if not ids:
        return []
    rows = _run(
        f"""MATCH (a)-[r]->(b)
            WHERE {_idf('a')} IN $ids AND {_idf('b')} IN $ids AND {_rok('r')}
            RETURN {_idf('r')} AS id, {_idf('a')} AS source, {_idf('b')} AS target,
                   type(r) AS type, properties(r) AS props""",
        ids=list(ids), rels=rels, labels=labels)
    if not chunks:
        rows += _run(
            f"""MATCH (a:Document)-[:HAS_CHUNK]->(:Chunk)-[r]->(b)
                WHERE {_idf('a')} IN $ids AND {_idf('b')} IN $ids AND {_rok('r')}
                WITH {_idf('a')} AS source, {_idf('b')} AS target, type(r) AS type, count(*) AS n
                RETURN source + '|' + type + '|' + target AS id, source, target, type,
                       {{chunks: n}} AS props""", ids=list(ids), rels=rels)
    for r in rows:
        r["props"] = {k: _short(v) for k, v in (r["props"] or {}).items()}
    return rows


def _graph(node_rows, rels, labels, chunks=True, **extra):
    nodes = {}
    for r in node_rows:
        if r and r.get("id") and r["id"] not in nodes:
            nodes[r["id"]] = _node(r)
    return {"nodes": list(nodes.values()),
            "edges": _edges_among(nodes.keys(), rels, labels, chunks), **extra}


def _safe(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return wrap


# ------------------------------------------------------------------ routes
@router.get("/ui/graph-view", include_in_schema=False)
def graph_view():
    return FileResponse(HTML_PATH, media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@router.get("/api/kg/meta")
@_safe
def kg_meta(chunks: bool = False):
    labels = _run("MATCH (n) UNWIND labels(n) AS l RETURN l AS name, count(*) AS count "
                  "ORDER BY count DESC")
    rels = _run("MATCH ()-[r]->() RETURN type(r) AS name, count(*) AS count "
                "ORDER BY count DESC")
    counts = {r["folder"]: r["documents"] for r in _run(
        "MATCH (d:Document) RETURN d.folder_id AS folder, count(d) AS documents")}
    folders = sorted(_folders(), key=lambda f: (f["id"] != "root", f["name"].lower()))
    for f in folders:
        f["documents"] = sum(counts.get(fid, 0) for fid in _with_children([f["id"]]))
    total = _run("MATCH (n) RETURN count(n) AS c")[0]["c"]
    if not chunks:
        total -= sum(x["count"] for x in labels if x["name"] == "Chunk")
        labels = [x for x in labels if x["name"] != "Chunk"]
        rels = [x for x in rels if x["name"] != "HAS_CHUNK"]
    return {"labels": labels, "relationships": rels, "folders": folders,
            "total_nodes": total}


@router.get("/api/kg/overview")
@_safe
def kg_overview(limit: int = Query(300, ge=10, le=5000), labels: str = "",
                rels: str = "", folders: str = "", chunks: bool = False):
    L, R = _csv(labels), _csv(rels)
    F = _with_children(_csv(folders))    # selected folders plus their subfolders
    if F:
        rows = _run(
            f"""MATCH (n) WHERE {IN_FOLDERS} AND {_lok('n')} AND {_show('n', chunks)}
                WITH n, {_deg('n', chunks)} AS degree ORDER BY degree DESC LIMIT $limit
                RETURN {_node_ret('n', chunks)}""", folders=F, limit=limit, labels=L, rels=R)
        total = _run(f"MATCH (n) WHERE {IN_FOLDERS} AND {_lok('n')} AND {_show('n', chunks)} RETURN count(n) AS c",
                     folders=F, labels=L)[0]["c"]
        return _graph(rows, R, L, chunks, total=total, mode="folder", folders=folders)

    rows = _run(
        f"""MATCH (n) WHERE {_lok('n')} AND {_show('n', chunks)}
            WITH n, {_deg('n', chunks)} AS degree ORDER BY degree DESC LIMIT $limit
            RETURN {_node_ret('n', chunks)}""", limit=limit, labels=L, rels=R)
    total = _run(f"MATCH (n) WHERE {_lok('n')} AND {_show('n', chunks)} RETURN count(n) AS c", labels=L)[0]["c"]
    return _graph(rows, R, L, chunks, total=total, mode="overview")


@router.get("/api/kg/neighbors")
@_safe
def kg_neighbors(id: str, depth: int = Query(1, ge=1, le=3),
                 limit: int = Query(500, ge=1, le=5000), skip: int = Query(0, ge=0),
                 labels: str = "", rels: str = "", chunks: bool = False):
    L, R = _csv(labels), _csv(rels)
    center = _run(f"MATCH (n) WHERE {_idf('n')} = $id RETURN {_node_ret('n', chunks)}",
                  id=id, labels=L, rels=R)
    if not center:
        raise HTTPException(404, "node not found")
    if not chunks:
        rows, total = _neighbors_without_chunks(id, depth, skip, limit, R, L)
        return _graph(center + rows, R, L, chunks, center=id, total=total, skip=skip,
                      returned=len(rows), has_more=total > skip + len(rows))
    rows = _run(
        f"""MATCH (c) WHERE {_idf('c')} = $id
            MATCH p = (c)-[*1..{int(depth)}]-(n)
            WHERE n <> c AND all(r IN relationships(p) WHERE {_rok('r')})
                  AND all(x IN nodes(p) WHERE x = c OR {_lok('x')})
            WITH DISTINCT n
            WITH n, {_deg('n')} AS degree ORDER BY degree DESC
            WITH collect(n) AS ns_all, count(n) AS total
            UNWIND ns_all[$skip..$end] AS n
            RETURN {_node_ret()}, total""",
        id=id, skip=skip, end=skip + limit, labels=L, rels=R)
    total = rows[0]["total"] if rows else 0
    return _graph(center + rows, R, L, center=id, total=total, skip=skip,
                  returned=len(rows), has_more=skip + len(rows) < total)


@router.get("/api/kg/search")
@_safe
def kg_search(q: str, limit: int = Query(20, ge=1, le=100), labels: str = "",
              folders: str = "", chunks: bool = False):
    L = _csv(labels)
    F = _with_children(_csv(folders))
    scope = f"(size($folders) = 0 OR {IN_FOLDERS}) AND {_show('n', chunks)}"
    q = q.strip()
    if not q:
        return []
    rows = _run(
        f"""MATCH (n) WHERE {_lok('n')} AND {scope} AND any(k IN $keys
                WHERE toLower(toString(n[k])) CONTAINS toLower($q))
            WITH n, {_deg('n', chunks)} AS degree ORDER BY degree DESC LIMIT $limit
            RETURN {_node_ret('n', chunks)}""",
        q=q, keys=CAPTION_KEYS, limit=limit, labels=L, rels=[], folders=F)
    out = [_node(r) for r in rows]
    if len(out) < 5:                     # typo-tolerant fallback
        try:
            from rapidfuzz import fuzz, process
            cand = _run(
                f"""MATCH (n) WHERE {_lok('n')} AND {scope}
                    RETURN {_idf('n')} AS id,
                           coalesce({', '.join('n.' + k for k in CAPTION_KEYS)}) AS name
                    LIMIT 20000""", labels=L, folders=F)
            names = [c["name"] or "" for c in cand]
            seen = {o["id"] for o in out}
            ids = [cand[i]["id"] for _, s, i in
                   process.extract(q, names, scorer=fuzz.WRatio, limit=limit)
                   if s >= 70 and cand[i]["id"] not in seen]
            if ids:
                more = _run(f"MATCH (n) WHERE {_idf('n')} IN $ids RETURN {_node_ret('n', chunks)}",
                            ids=ids, labels=[], rels=[])
                order = {i: k for k, i in enumerate(ids)}
                out += sorted((_node(r) for r in more), key=lambda x: order[x["id"]])
        except ImportError:
            pass
    for o in out:
        o.pop("props", None)
    return out[:limit]


@router.get("/api/kg/resolve")
@_safe
def kg_resolve(key: str):
    """Map an app key (document id, chunk id, entity key) to the graph node id."""
    rows = _run(f"""MATCH (n) WHERE n.id = $k OR n.key = $k
                    RETURN {_idf('n')} AS id LIMIT 1""", k=key)
    if not rows:
        raise HTTPException(404, "node not found")
    return {"id": rows[0]["id"]}


@router.get("/api/kg/node")
@_safe
def kg_node(id: str, chunks: bool = False):
    rows = _run(f"MATCH (n) WHERE {_idf('n')} = $id RETURN {_node_ret('n', chunks)}",
                id=id, labels=[], rels=[])
    if not rows:
        raise HTTPException(404, "node not found")
    node = _node(rows[0], full=True)
    rels = _run(
        f"""MATCH (n)-[r]-(m) WHERE {_idf('n')} = $id
            RETURN coalesce(r.label, type(r)) AS type,
                   CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS dir,
                   {_idf('m')} AS id, labels(m) AS labels, properties(m) AS props
            LIMIT 500""", id=id)
    if not chunks:
        rels = [r for r in rels if "Chunk" not in (r["labels"] or [])]
        rels += _run(
            f"""MATCH (n:Document)-[:HAS_CHUNK]->(:Chunk)-[r]->(m) WHERE {_idf('n')} = $id
                RETURN DISTINCT type(r) AS type, 'out' AS dir, {_idf('m')} AS id,
                       labels(m) AS labels, properties(m) AS props
                LIMIT 1000
                UNION ALL
                MATCH (m:Document)-[:HAS_CHUNK]->(:Chunk)-[r]->(n) WHERE {_idf('n')} = $id
                RETURN DISTINCT type(r) AS type, 'in' AS dir, {_idf('m')} AS id,
                       labels(m) AS labels, properties(m) AS props""", id=id)
    node["relations"] = sorted((
        {"type": r["type"], "dir": r["dir"], "id": r["id"],
         "label": _display_label(r["props"] or {}, r["labels"] or []),
         "name": _caption(r["props"] or {}, r["labels"] or [])} for r in rels),
        key=lambda r: (r["type"], r["name"].lower()))
    return node
