"""Evidence keywords for the research graph (LightRAG-style, two levels).

Two kinds of expertise terms live side by side and are never mixed:

  STATED  (existing, from Digital Measures profiles - untouched here)
      (:Person)-[:INTERESTED_IN]-(:Topic)

  DEMONSTRATED  (this module, AI-extracted from abstracts / funded-grant text)
      (work:Publication|Presentation|Grant)-[:HAS_KEYWORD {source:'llm', level, rank,
                                                           model, prompt, hinted}]->(:Keyword)
      (:Person)-[:WORKS_ON {works, weight, last_year, entity_ids, derived:true}]->(:Keyword)

  BRIDGES between them
      (:Keyword)-[:SAME_AS]->(:Topic)                 same normalized term
      (:Keyword)-[:CO_OCCURS {works}]->(:Keyword)     appear together in >= N works

How the graph is used:
  * Hints in:  each work's people come from AUTHORED / PRESENTED / INVESTIGATOR_ON edges;
    their profile Topics are passed to the LLM as vocabulary hints, so evidence
    keywords reuse existing Topic wording instead of creating near-duplicates.
  * People:    WORKS_ON is derived from those same graph edges (not from Qdrant),
    weighted down for works shared by many people.
  * Bridges:   SAME_AS separates stated-only, demonstrated-only and confirmed (both)
    expertise; CO_OCCURS links related terms.

All settings use the KG_KEYWORD_* prefix (independent of AREA_* / CHAT_*):
  KG_KEYWORD_MODEL          required, llama-swap model name
  KG_KEYWORD_URL            default http://llama-swap:8080/v1/chat/completions
  KG_KEYWORD_EXTRA_BODY     JSON merged into the request, e.g. {"reasoning_effort":"none"}
  KG_KEYWORD_MAX_TOKENS     default 1500
  KG_KEYWORD_TIMEOUT        seconds, default 120
  KG_KEYWORD_WORKERS        parallel LLM calls, default 2
  KG_KEYWORD_MIN_TEXT_CHARS minimum abstract/grant text length, default 200
  KG_KEYWORD_MAX_HIGH       default 5
  KG_KEYWORD_MAX_LOW        default 10
  KG_KEYWORD_MAX_HINTS      profile topics passed as hints, default 15
  KG_KEYWORD_SHARED_FREE    works with <= this many people count fully, default 3
  KG_KEYWORD_COOCCUR_MIN    min shared works for CO_OCCURS, default 3
  KG_KEYWORD_FAIL_LOG       default /tmp/kg_keyword_failures.jsonl
  KG_KEYWORD_WORK_ID_PROPERTY  Neo4j work-node property matching Qdrant entity_id

Usage (inside user_app):
  python -m research_portfolio.enrich.keywords --department maie            # dry run, 5 samples
  python -m research_portfolio.enrich.keywords --department maie --apply    # write
  python -m research_portfolio.enrich.keywords --rebuild-only --apply       # derived links only
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib import request

import requests

from research_portfolio.retrieval import search as R
from research_portfolio.matching.faculty_match import driver


def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        sys.exit(f"{name} must be an integer")


PROMPT_VERSION = "kg-kw-v2"
TYPES = ("publication", "presentation", "grant")
PERSON_RELS = "AUTHORED|PRESENTED|INVESTIGATOR_ON"
DB = os.getenv("NEO4J_DATABASE", "neo4j")

URL = os.getenv("KG_KEYWORD_URL", "http://llama-swap:8080/v1/chat/completions")
MODEL = os.getenv("KG_KEYWORD_MODEL", "").strip()
try:
    EXTRA_BODY = json.loads(os.getenv("KG_KEYWORD_EXTRA_BODY") or "{}")
except json.JSONDecodeError as exc:
    sys.exit(f"KG_KEYWORD_EXTRA_BODY is not valid JSON: {exc}")
MAX_TOKENS = _env_int("KG_KEYWORD_MAX_TOKENS", 1500)
TIMEOUT = float(os.getenv("KG_KEYWORD_TIMEOUT", "120"))
WORKERS = _env_int("KG_KEYWORD_WORKERS", 2)
MIN_TEXT = _env_int("KG_KEYWORD_MIN_TEXT_CHARS", 200)
MAX_HIGH = _env_int("KG_KEYWORD_MAX_HIGH", 5)
MAX_LOW = _env_int("KG_KEYWORD_MAX_LOW", 10)
MAX_HINTS = _env_int("KG_KEYWORD_MAX_HINTS", 15)
SHARED_FREE = max(1, _env_int("KG_KEYWORD_SHARED_FREE", 3))
COOCCUR_MIN = max(2, _env_int("KG_KEYWORD_COOCCUR_MIN", 3))
FAIL_LOG = os.getenv("KG_KEYWORD_FAIL_LOG", "/tmp/kg_keyword_failures.jsonl")
# Neo4j property on Publication/Presentation/Grant nodes that holds Qdrant's entity_id.
WORK_ID = os.getenv("KG_KEYWORD_WORK_ID_PROPERTY", "entity_id").strip()
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", WORK_ID):
    sys.exit("KG_KEYWORD_WORK_ID_PROPERTY must be a plain property name")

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


# --------------------------------------------------------------------------- text
def _singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(KEEP_S) and len(word) > 3:
        return word[:-1]
    return word


def normalize(term):
    """(norm_key, display_name) or (None, None). Case, hyphens, spaces and a trailing
    plural are ignored: 'Nano-materials' == 'nanomaterial'. Used for Keyword and Topic."""
    name = re.sub(r"\s+", " ", str(term or "")).strip(" .,;:-–—'\"()[]{}")
    words = name.lower().split()
    if not words or len(words) > 5 or not (3 <= len(name) <= 60):
        return None, None
    if not re.search(r"[a-zA-Z]{3}", name):
        return None, None
    words[-1] = _singular(words[-1])
    norm = re.sub(r"[^a-z0-9]", "", " ".join(words))
    if len(norm) < 3 or norm in GENERIC_NORM:
        return None, None
    return norm, name


def _find_json(text):
    """Last complete JSON object with keyword lists (skips draft templates in reasoning)."""
    dec, found, i = json.JSONDecoder(), None, (text or "").find("{")
    while i >= 0:
        try:
            obj, end = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and (isinstance(obj.get("low_level"), list)
                                          or isinstance(obj.get("high_level"), list)):
                found = obj
                i = text.find("{", i + end)
                continue
        except ValueError:
            pass
        i = text.find("{", i + 1)
    if found is None:
        raise ValueError("no keyword JSON found")
    return found


def parse_keywords(obj, hint_names):
    """Normalize, dedupe, rank. Terms matching a hint take the hint's exact wording."""
    hints = {}
    for h in hint_names:
        n, name = normalize(h)
        if n:
            hints.setdefault(n, name)
    out, seen = [], set()
    for level, cap in (("high", MAX_HIGH), ("low", MAX_LOW)):
        rank = 0
        for raw in (obj.get(f"{level}_level") or [])[: cap * 2]:
            norm, name = normalize(raw)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            rank += 1
            out.append({"norm": norm, "name": hints.get(norm, name), "level": level,
                        "rank": rank, "hinted": norm in hints})
            if rank >= cap:
                break
    return out


def build_prompt(record):
    hints = record.get("hints") or []
    hint_block = ""
    if hints:
        hint_block = (
            "Profile topics of the people on this record (vocabulary hints): "
            + "; ".join(hints) + ".\nIf a keyword means the same thing as a hint, use the "
            "hint's exact wording. Never output a hint the text does not support.\n\n")
    return (
        "Extract keywords from this research record for a research knowledge graph.\n"
        'Return one JSON object only: {"high_level":["theme"],"low_level":["specific term"]}.\n'
        f"high_level: 2-{MAX_HIGH} broad research themes or fields the work belongs to.\n"
        f"low_level: 3-{MAX_LOW} specific methods, materials, technologies, organisms, "
        "populations, diseases, places or named systems that appear in the text.\n"
        "Rules: noun phrases of 1-4 words; spell out acronyms (e.g. 'unmanned aerial "
        "vehicle', not 'UAV'); no person names, institutions or funders; no generic "
        "words such as study, analysis, results, method, approach, data, model.\n\n"
        + hint_block
        + f"Title: {record['title']}\nType: {record['chunk_type']}\nText: {record['text'][:6000]}"
    )


# --------------------------------------------------------------------------- LLM
def extract(record):
    body = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You extract research keywords. Return one JSON object only."},
            {"role": "user", "content": build_prompt(record)},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        **EXTRA_BODY,
    }).encode("utf-8")
    req = request.Request(URL, data=body, method="POST",
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    try:
        obj = _find_json(content)
    except ValueError:
        try:
            obj = _find_json(reasoning)
        except ValueError:
            raise ValueError(f"no keyword JSON (finish_reason={choice.get('finish_reason')}, "
                             f"content={content[:120]!r})")
    kws = parse_keywords(obj, record.get("hints") or [])
    if not kws:
        raise ValueError("model returned no usable keywords")
    return kws


# --------------------------------------------------------------------------- data
def load_records(department=None, allow_title_only=False):
    """One record per publication / presentation / funded grant, text from Qdrant."""
    must = [{"key": "chunk_type", "match": {"any": list(TYPES)}}]
    if department:
        must.append({"key": "department_slugs", "match": {"any": [department]}})
    fields = ["entity_id", "chunk_type", "title", "abstract", "text", "year", "status"]
    url = f"{R.QDRANT}/collections/{R.COLL}/points/scroll"
    by, offset = {}, None
    while True:
        body = {"filter": {"must": must}, "limit": 512, "with_vector": False,
                "with_payload": {"include": fields}}
        if offset is not None:
            body["offset"] = offset
        res = requests.post(url, json=body, timeout=120)
        res.raise_for_status()
        result = res.json()["result"]
        for p in result["points"]:
            q = p.get("payload") or {}
            eid = q.get("entity_id")
            if not eid:
                continue
            if q.get("chunk_type") == "grant" and str(q.get("status", "")).lower() != "funded":
                continue
            r = by.setdefault(eid, {"entity_id": eid, "chunk_type": q.get("chunk_type"),
                                    "title": "", "abstract": "", "texts": [],
                                    "year": q.get("year")})
            r["title"] = r["title"] or (q.get("title") or "")
            r["abstract"] = r["abstract"] or (q.get("abstract") or "")
            if q.get("text"):
                r["texts"].append(q["text"])
        offset = result.get("next_page_offset")
        if offset is None:
            break

    records, stats = [], Counter()
    for r in by.values():
        if len(r["abstract"]) >= MIN_TEXT:
            r["text"], r["source"] = r["abstract"], "abstract"
        elif r["chunk_type"] == "grant" and sum(map(len, r["texts"])) >= MIN_TEXT:
            r["text"], r["source"] = "\n".join(dict.fromkeys(r["texts"])), "grant_text"
        elif allow_title_only and len(r["title"]) >= 20:
            r["text"], r["source"] = r["title"], "title_only"
        else:
            stats[f"{r['chunk_type']}: skipped (no abstract)"] += 1
            continue
        r["hash"] = hashlib.sha1(
            f"{PROMPT_VERSION}|{MODEL}|{r['title']}|{r['text']}".encode()).hexdigest()
        stats[f"{r['chunk_type']}: {r['source']}"] += 1
        records.append(r)
    return records, stats


def graph_context(d, entity_ids):
    """entity_id -> work node id, labels, kw_hash, linked people and their profile Topics."""
    found, ids = {}, list(entity_ids)
    for i in range(0, len(ids), 1000):
        rows, _, _ = d.execute_query(f"""
            MATCH (w) WHERE (w:Publication OR w:Presentation OR w:Grant)
              AND w.{WORK_ID} IN $ids
            OPTIONAL MATCH (w)-[:{PERSON_RELS}]-(p:Person)
            OPTIONAL MATCH (p)-[:INTERESTED_IN]-(t:Topic)
            RETURN w.{WORK_ID} AS eid, elementId(w) AS wid, labels(w) AS labels,
                   w.kw_hash AS kw_hash, count(DISTINCT p) AS people,
                   [x IN collect(DISTINCT coalesce(t['name'], t['display_name'], t['title']))
                    WHERE x IS NOT NULL] AS topics
            """, ids=ids[i:i + 1000], database_=DB)
        for r in rows:
            found[r["eid"]] = {"wid": r["wid"], "labels": tuple(r["labels"]),
                               "kw_hash": r["kw_hash"], "people": r["people"],
                               "topics": r["topics"][:MAX_HINTS]}
    return found


# --------------------------------------------------------------------------- writes
def ensure_schema(d):
    d.execute_query("CREATE CONSTRAINT keyword_norm IF NOT EXISTS "
                    "FOR (k:Keyword) REQUIRE k.norm IS UNIQUE", database_=DB)


def _write_tx(tx, wid, record, kws):
    tx.run("MATCH (w)-[old:HAS_KEYWORD {source:'llm'}]->() "
           "WHERE elementId(w) = $wid DELETE old", wid=wid)
    tx.run("""
        MATCH (w) WHERE elementId(w) = $wid
        SET w.kw_hash = $hash, w.kw_prompt = $prompt, w.kw_model = $model,
            w.kw_source = $source, w.kw_year = $year, w.kw_at = toString(datetime())
        WITH w
        UNWIND $kws AS kw
        MERGE (k:Keyword {norm: kw.norm})
          ON CREATE SET k.name = kw.name, k.source = 'llm', k.created_at = toString(datetime())
        MERGE (w)-[r:HAS_KEYWORD {source: 'llm'}]->(k)
        SET r.level = kw.level, r.rank = kw.rank, r.hinted = kw.hinted,
            r.model = $model, r.prompt = $prompt
    """, wid=wid, hash=record["hash"], prompt=PROMPT_VERSION, model=MODEL,
           source=record["source"],
           year=record["year"] if isinstance(record["year"], int) else None, kws=kws)


def write_record(d, wid, record, kws):
    with d.session(database=DB) as s:
        s.execute_write(_write_tx, wid, record, kws)


def rebuild(d):
    """Recompute all derived structure from HAS_KEYWORD + existing graph edges."""
    with d.session(database=DB) as s:
        # 1. Person-[:WORKS_ON]->Keyword via AUTHORED / PRESENTED / INVESTIGATOR_ON
        s.run("MATCH (:Person)-[r:WORKS_ON]->(:Keyword) CALL (r) { DELETE r } "
              "IN TRANSACTIONS OF 10000 ROWS").consume()
        pids = s.run(f"""
            MATCH (w) WHERE w.kw_hash IS NOT NULL
            MATCH (w)-[:{PERSON_RELS}]-(p:Person)
            RETURN collect(DISTINCT p.person_id) AS ids""").single()["ids"]
        for i in range(0, len(pids), 200):
            s.run(f"""
                MATCH (p:Person) WHERE p.person_id IN $batch
                MATCH (p)-[:{PERSON_RELS}]-(w) WHERE w.kw_hash IS NOT NULL
                WITH DISTINCT p, w
                CALL (w) {{ MATCH (w)-[:{PERSON_RELS}]-(x:Person)
                           RETURN count(DISTINCT x) AS n }}
                MATCH (w)-[:HAS_KEYWORD {{source:'llm'}}]->(k:Keyword)
                WITH p, k, count(w) AS works,
                     sum(CASE WHEN n <= $free THEN 1.0 ELSE sqrt(toFloat($free) / n) END) AS weight,
                     max(w.kw_year) AS last_year,
                     collect(w.{WORK_ID})[..20] AS sample
                MERGE (p)-[r:WORKS_ON]->(k)
                SET r.works = works, r.weight = round(weight, 3), r.last_year = last_year,
                    r.entity_ids = sample, r.derived = true
                """, batch=pids[i:i + 200], free=SHARED_FREE).consume()

        # 2. Keyword stats; drop orphans
        s.run("""
            MATCH (k:Keyword)
            OPTIONAL MATCH (w)-[h:HAS_KEYWORD {source:'llm'}]->(k)
            WITH k, count(h) AS n, sum(CASE h.level WHEN 'high' THEN 1 ELSE 0 END) AS hi
            OPTIONAL MATCH (p:Person)-[:WORKS_ON]->(k)
            WITH k, n, hi, count(DISTINCT p) AS people
            SET k.records = n, k.people = people,
                k.level = CASE WHEN n > 0 AND hi * 2 >= n THEN 'high' ELSE 'low' END
        """).consume()
        s.run("MATCH (k:Keyword) WHERE k.records = 0 DETACH DELETE k").consume()

        # 3. Keyword-[:SAME_AS]->Topic (demonstrated <-> stated bridge)
        s.run("MATCH (:Keyword)-[r:SAME_AS]->(:Topic) DELETE r").consume()
        topics = s.run("MATCH (t:Topic) RETURN elementId(t) AS tid, "
                       "coalesce(t['name'], t['display_name'], t['title']) AS name").data()
        rows = [{"tid": t["tid"], "norm": normalize(t["name"])[0]} for t in topics]
        rows = [r for r in rows if r["norm"]]
        s.run("""
            UNWIND $rows AS row
            MATCH (k:Keyword {norm: row.norm})
            MATCH (t:Topic) WHERE elementId(t) = row.tid
            MERGE (k)-[:SAME_AS]->(t)
        """, rows=rows).consume()

        # 4. Keyword-[:CO_OCCURS]->Keyword
        s.run("MATCH (:Keyword)-[r:CO_OCCURS]->(:Keyword) CALL (r) { DELETE r } "
              "IN TRANSACTIONS OF 10000 ROWS").consume()
        s.run("""
            MATCH (w)-[:HAS_KEYWORD {source:'llm'}]->(a:Keyword),
                  (w)-[:HAS_KEYWORD {source:'llm'}]->(b:Keyword)
            WHERE a.norm < b.norm
            WITH a, b, count(DISTINCT w) AS works WHERE works >= $min
            MERGE (a)-[r:CO_OCCURS]->(b) SET r.works = works
        """, min=COOCCUR_MIN).consume()

        # Summary
        k = s.run("MATCH (k:Keyword) RETURN count(k) AS n, "
                  "sum(CASE k.level WHEN 'high' THEN 1 ELSE 0 END) AS hi").single()
        c = lambda q: s.run(q).single()["c"]
        works_on = c("MATCH (:Person)-[r:WORKS_ON]->() RETURN count(r) AS c")
        same_as = c("MATCH (:Keyword)-[r:SAME_AS]->() RETURN count(r) AS c")
        cooc = c("MATCH (:Keyword)-[r:CO_OCCURS]->() RETURN count(r) AS c")
        st = s.run("""
            MATCH (p:Person)-[:INTERESTED_IN]-(t:Topic)
            RETURN count(*) AS stated,
                   sum(CASE WHEN EXISTS { (p)-[:WORKS_ON]->(:Keyword)-[:SAME_AS]->(t) }
                       THEN 1 ELSE 0 END) AS confirmed""").single()
    print(f"\nRebuilt derived graph:\n"
          f"  Keyword nodes            {k['n']} ({k['hi']} high-level)\n"
          f"  Person-WORKS_ON          {works_on}\n"
          f"  Keyword-SAME_AS->Topic   {same_as}\n"
          f"  Keyword-CO_OCCURS        {cooc}\n"
          f"  Stated interests confirmed by evidence: {st['confirmed']}/{st['stated']}")


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--department", help="department slug, e.g. maie (default: all)")
    ap.add_argument("--apply", action="store_true", help="write to Neo4j (default: dry run)")
    ap.add_argument("--limit", type=int, help="max records sent to the LLM (dry-run default 5)")
    ap.add_argument("--force", action="store_true", help="re-extract unchanged records")
    ap.add_argument("--allow-title-only", action="store_true",
                    help="also use publications/presentations that only have a title")
    ap.add_argument("--rebuild-only", action="store_true",
                    help="only rebuild WORKS_ON, SAME_AS, CO_OCCURS and keyword stats")
    a = ap.parse_args(argv)

    if a.rebuild_only:
        if not a.apply:
            sys.exit("--rebuild-only writes to Neo4j; add --apply")
        with driver() as d:
            rebuild(d)
        return
    if not MODEL:
        sys.exit("KG_KEYWORD_MODEL is not set (llama-swap model name, e.g. chat-ollama)")

    print(f"Model: {MODEL}  url: {URL}  extra_body: {EXTRA_BODY}  prompt: {PROMPT_VERSION}")
    records, stats = load_records(a.department, a.allow_title_only)
    print(f"\nRecords with usable text ({a.department or 'all departments'}): {len(records)}")
    for k, v in sorted(stats.items()):
        print(f"  {k:40} {v}")

    with driver() as d:
        ctx = graph_context(d, (r["entity_id"] for r in records))
    labels = Counter(ctx[r["entity_id"]]["labels"] for r in records if r["entity_id"] in ctx)
    missing = [r for r in records if r["entity_id"] not in ctx]
    print(f"\nMatched in Neo4j by {WORK_ID}: {len(records) - len(missing)}/{len(records)}")
    for lab, n in labels.most_common():
        print(f"  {':'.join(lab):40} {n}")
    if missing:
        print(f"  not in Neo4j (skipped): {len(missing)}  e.g. {missing[0]['entity_id']}")
    linked = [r for r in records if r["entity_id"] in ctx]
    no_people = sum(1 for r in linked if ctx[r["entity_id"]]["people"] == 0)
    with_hints = sum(1 for r in linked if ctx[r["entity_id"]]["topics"])
    print(f"  with no linked Person: {no_people}   with profile-topic hints: {with_hints}")

    for r in linked:
        r["hints"] = ctx[r["entity_id"]]["topics"]
    todo = [r for r in linked if a.force or ctx[r["entity_id"]]["kw_hash"] != r["hash"]]
    print(f"Already up to date (skipped): {len(linked) - len(todo)}\nTo extract: {len(todo)}")

    limit = a.limit if a.limit is not None else (None if a.apply else 5)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        if a.apply:
            with driver() as d:
                rebuild(d)
        return

    ok = failed = 0
    t0 = time.time()
    d = driver() if a.apply else None
    try:
        if d:
            ensure_schema(d)
        with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool, \
                open(FAIL_LOG, "a", encoding="utf-8") as flog:
            futures = {pool.submit(extract, r): r for r in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                r = futures[fut]
                try:
                    kws = fut.result()
                    if d:
                        write_record(d, ctx[r["entity_id"]]["wid"], r, kws)
                    else:
                        fmt = lambda lv: [k["name"] + (" *" if k["hinted"] else "")
                                          for k in kws if k["level"] == lv]
                        print(f"\n[{r['chunk_type']}/{r['source']}] {r['title'][:90]}")
                        print(f"  hints: {r['hints'][:8]}")
                        print(f"  high:  {fmt('high')}\n  low:   {fmt('low')}")
                    ok += 1
                except Exception as exc:
                    failed += 1
                    flog.write(json.dumps({"entity_id": r["entity_id"], "title": r["title"][:120],
                                           "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                    print(f"  FAILED {r['entity_id']}: {type(exc).__name__}: {exc}", flush=True)
                if a.apply and i % 25 == 0:
                    rate = i / max(1e-6, time.time() - t0)
                    print(f"  {i}/{len(todo)} done, {failed} failed, "
                          f"~{(len(todo) - i) / max(rate, 1e-6) / 60:.0f} min left", flush=True)
        print(f"\nExtracted {ok}, failed {failed}" + (f" (see {FAIL_LOG})" if failed else ""))
        if d:
            rebuild(d)
        else:
            print("(* = matched a profile Topic hint)\nDry run: nothing written. Add --apply to write.")
    finally:
        if d:
            d.close()


if __name__ == "__main__":
    main()
