"""KG_EXPAND_V1: keyword graph expansion for evidence search and cited answers.

Query -> match query phrases to (:Keyword) nodes -> follow HAS_KEYWORD to the
publications / presentations / grants -> fetch those records' chunks from Qdrant
(with the SAME filters as the main search) -> add them to the candidate pool
BEFORE the BGE reranker.

It only adds candidates. The reranker, rerank_keep and entity dedup still decide
what is returned and cited, and every filter (department, year, type, people,
grant status, ...) is applied to the extra chunks in Qdrant.

Settings (KG_EXPAND_*, independent of other settings):
  KG_EXPAND_ENABLED              true/false, default true
  KG_EXPAND_POOL_MULT            extra candidates = ceil(final N * this), default 0.5
  KG_EXPAND_MAX_CHUNKS           hard cap on extra candidates, default 50
  KG_EXPAND_MAX_WORKS            max linked records considered, default 40
  KG_EXPAND_MAX_KEYWORD_RECORDS  skip keywords on more records than this
                                 (too common to be useful), default 300
  KG_EXPAND_WORK_ID_PROPERTY     work-node property equal to Qdrant entity_id, default id
"""
from __future__ import annotations

import math, os, re, sys

from neo4j import GraphDatabase

ENABLED = os.getenv("KG_EXPAND_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
POOL_MULT = float(os.getenv("KG_EXPAND_POOL_MULT", "0.5"))
MAX_CHUNKS = int(os.getenv("KG_EXPAND_MAX_CHUNKS", "50"))
MAX_WORKS = int(os.getenv("KG_EXPAND_MAX_WORKS", "40"))
MAX_KW_RECORDS = int(os.getenv("KG_EXPAND_MAX_KEYWORD_RECORDS", "300"))
SINGLE_MAX = int(os.getenv("KG_EXPAND_SINGLE_WORD_MAX_RECORDS", "15"))
WORK_ID = os.getenv("KG_EXPAND_WORK_ID_PROPERTY", "id").strip()
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", WORK_ID):
    raise RuntimeError("KG_EXPAND_WORK_ID_PROPERTY must be a plain property name")
DB = os.getenv("NEO4J_DATABASE", "neo4j")

# Must stay identical to normalize() in enrichment/keywords.py (Keyword.norm).
GENERIC = {
    "study", "studies", "research", "analysis", "results", "result", "method",
    "methods", "approach", "paper", "article", "data", "model", "models",
    "framework", "system", "systems", "application", "applications", "review",
    "experiment", "experiments", "performance", "evaluation", "development",
    "investigation", "technique", "techniques", "process", "findings",
    "university", "students", "project", "program", "proposal", "conference",
}
GENERIC_NORM = {re.sub(r"[^a-z0-9]", "", g) for g in GENERIC}
KEEP_S = ("ss", "us", "is", "ics", "ys", "as", "os", "sis")
STOP = {
    "a", "an", "the", "and", "or", "of", "in", "on", "for", "to", "with", "by", "at",
    "from", "about", "who", "what", "which", "how", "is", "are", "was", "were", "does",
    "do", "did", "has", "have", "their", "his", "her", "its", "any", "all", "some",
    "work", "works", "working", "faculty", "professor", "utrgv", "list", "find", "show",
    "me", "please", "related", "using", "use", "based", "recent", "past",
}


def _singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(KEEP_S) and len(word) > 3:
        return word[:-1]
    return word


def normalize(term):
    name = re.sub(r"\s+", " ", str(term or "")).strip(" .,;:-–—'\"()[]{}")
    words = name.lower().split()
    if not words or len(words) > 5 or not (3 <= len(name) <= 60):
        return None
    if not re.search(r"[a-zA-Z]{3}", name):
        return None
    words[-1] = _singular(words[-1])
    norm = re.sub(r"[^a-z0-9]", "", " ".join(words))
    if len(norm) < 3 or norm in GENERIC_NORM:
        return None
    return norm


def query_norms(query, max_n=4):
    """Normalized 1-4 word phrases of the query that could equal a Keyword.norm."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query or "")
    norms = {}
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[0].lower() in STOP or gram[-1].lower() in STOP:
                continue
            key = normalize(" ".join(gram))
            if key:
                norms[key] = max(norms.get(key, 0), n)   # longer phrase wins
    return norms


_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://neo4j:7687"),
            auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]))
    return _driver


def query_spans(query, max_n=4):
    """Candidate phrases with token spans: [{norm, words, start, end}]."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query or "")
    out = {}
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[0].lower() in STOP or gram[-1].lower() in STOP:
                continue
            key = normalize(" ".join(gram))
            if key and (key not in out or n > out[key]["words"]):
                out[key] = {"norm": key, "words": n, "start": i, "end": i + n}
    return list(out.values())


def longest_matches(spans, existing):
    """LONGEST_MATCH_V1: keep only keyword matches not inside a longer matched phrase.
    'volatile organic compounds' suppresses 'compounds'; 'infrastructure inspection'
    suppresses 'infrastructure'."""
    hits = sorted((s for s in spans if s["norm"] in existing),
                  key=lambda s: (-s["words"], s["start"]))
    kept = []
    for s in hits:
        if not any(k["start"] <= s["start"] and s["end"] <= k["end"] for k in kept):
            kept.append(s)
    return kept


def linked_works(query):
    """entity_id -> {score, keywords} for records tagged with keywords in the query."""
    spans = query_spans(query)
    if not spans:
        return {}, []
    drv = _get_driver()
    found, _, _ = drv.execute_query(
        "UNWIND $norms AS n MATCH (k:Keyword {norm: n}) RETURN k.norm AS norm",
        norms=[s["norm"] for s in spans], database_=DB)
    terms = longest_matches(spans, {r["norm"] for r in found})
    if not terms:
        return {}, []
    rows, _, _ = drv.execute_query(f"""
        UNWIND $terms AS t
        MATCH (k:Keyword {{norm: t.norm}})
        WHERE coalesce(k.records, 0) <= $max_rec
          AND (t.words > 1 OR coalesce(k.records, 0) <= $single_max)
        MATCH (w)-[h:HAS_KEYWORD {{source:'llm'}}]->(k)
        WHERE w.{WORK_ID} IS NOT NULL
        WITH w, k, h,
             (1.0 / log(2.0 + coalesce(k.records, 1)))
             * (1.0 + 0.25 * (t.words - 1))
             * CASE h.level WHEN 'low' THEN 1.0 ELSE 0.7 END AS s
        WITH w, sum(s) AS score, collect(DISTINCT k.name) AS kws
        RETURN w.{WORK_ID} AS eid, score, kws
        ORDER BY score DESC LIMIT $lim
        """, terms=[{"norm": t["norm"], "words": t["words"]} for t in terms],
        max_rec=MAX_KW_RECORDS, single_max=SINGLE_MAX, lim=MAX_WORKS, database_=DB)
    works = {r["eid"]: {"score": r["score"], "keywords": r["kws"]} for r in rows}
    matched = sorted({k for r in rows for k in r["kws"]})
    return works, matched

    
def _with_ids(flt, ids):
    """Copy the caller's filter and require entity_id in ids."""
    out = {k: list(v) if isinstance(v, list) else v for k, v in (flt or {}).items()}
    out["must"] = list(out.get("must") or []) + [
        {"key": "entity_id", "match": {"any": list(ids)}}]
    return out


def expand_candidates(query, flt, final_n, hybrid, existing_ids):
    """Extra Qdrant points reached through the keyword graph, plus stats."""
    if not ENABLED:
        return [], {"enabled": False}
    n_extra = min(MAX_CHUNKS, max(1, math.ceil(final_n * POOL_MULT)))
    try:
        works, matched = linked_works(query)
    except Exception as exc:                       # graph down -> search still works
        print(f"[kg-expand] skipped: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return [], {"enabled": True, "error": type(exc).__name__}
    stats = {"enabled": True, "keywords": matched[:10], "works": len(works), "added": 0}
    if not works:
        return [], stats
    pts = hybrid(query, k=n_extra * 2, prefetch=n_extra * 4, flt=_with_ids(flt, works))
    extra = []
    for p in pts:
        pid = str(p.get("id"))
        if pid in existing_ids:
            continue
        eid = (p.get("payload") or {}).get("entity_id")
        p["graph_keywords"] = works.get(eid, {}).get("keywords", [])
        extra.append(p)
        existing_ids.add(pid)
        if len(extra) >= n_extra:
            break
    stats["added"] = len(extra)
    return extra, stats
