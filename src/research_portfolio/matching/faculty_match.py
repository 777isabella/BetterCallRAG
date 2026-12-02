"""Auditable multi-signal faculty and team matching for Research Portfolio."""
from __future__ import annotations
import itertools, json, math, os, re
from urllib import request
from collections import defaultdict
from datetime import datetime
from neo4j import GraphDatabase
from research_portfolio.retrieval import search as R

CURRENT_YEAR=datetime.now().year
INDIVIDUAL_WEIGHTS={"technical":.45,"grant_relevance":.25,"recency":.15,"evidence_strength":.15}  # legacy, unused
# RELEVANCE_GATED_V1: score = relevance * (base + r*recency + e*evidence)
#   relevance = t*technical + g*grant_relevance   (topic match only)
def _pair(name, default):
    try:
        a, b = (max(0.0, float(x)) for x in os.getenv(name, default).split(","))
        return a, b
    except ValueError:
        print(f"Invalid {name}; using {default}", flush=True)
        return tuple(float(x) for x in default.split(","))
_t, _g = _pair("FACULTY_RELEVANCE_WEIGHTS", "0.65,0.35")
RELEVANCE_WEIGHTS = {"technical": _t / ((_t + _g) or 1), "grant_relevance": _g / ((_t + _g) or 1)}
_r, _e = _pair("FACULTY_MODIFIER_WEIGHTS", "0.10,0.10")
_r, _e = min(_r, 0.5), min(_e, 0.5)
MODIFIER_WEIGHTS = {"base": max(0.0, 1.0 - _r - _e), "recency": _r, "evidence_strength": _e}
# TEAM_PRESETS_V1: one team algorithm, three weight presets.
# Env order: member_quality,coverage,complementarity,collaboration
# (normalized to sum to 1.0, so team scores stay on a 0-1 scale).
TEAM_SIGNAL_ORDER=("member_quality","coverage","complementarity","collaboration")
TEAM_PRESET_DEFAULTS={
    "technical":     "0.45,0.35,0.15,0.05",
    "balanced":      "0.30,0.30,0.20,0.20",
    "collaborative": "0.20,0.20,0.15,0.45",
}
def _load_team_weights(name,default):
    raw=os.getenv(f"TEAM_WEIGHTS_{name.upper()}","").strip() or default
    try:
        vals=[max(0.0,float(x)) for x in raw.split(",")]
        if len(vals)!=4 or sum(vals)<=0: raise ValueError(raw)
    except ValueError:
        print(f"Invalid TEAM_WEIGHTS_{name.upper()}={raw!r}; using {default}",flush=True)
        vals=[float(x) for x in default.split(",")]
    total=sum(vals)
    return {k:round(v/total,6) for k,v in zip(TEAM_SIGNAL_ORDER,vals)}
TEAM_PRESETS={n:_load_team_weights(n,d) for n,d in TEAM_PRESET_DEFAULTS.items()}
TEAM_WEIGHTS=TEAM_PRESETS["balanced"]  # backward compatibility
COLLAB_MIN_RELEVANCE=max(0.0,min(1.0,float(os.getenv("TEAM_COLLAB_MIN_RELEVANCE","0.30"))))
AUTO_SIZE_PENALTY=float(os.getenv("TEAM_AUTO_SIZE_PENALTY","0.015"))
# Minimum score for a member to count as covering ("leading") an area.
TEAM_AREA_MIN_SCORE=max(0.0,min(1.0,float(os.getenv("TEAM_AREA_MIN_SCORE","0.25"))))
TEAM_COVERAGE_GATE=max(0.0,min(1.0,float(os.getenv("TEAM_COVERAGE_GATE","0.8"))))
TEAM_AREA_MIN_REL=max(0.0,min(1.0,float(os.getenv("TEAM_AREA_MIN_REL","0.50"))))

STATUS_WEIGHT={"funded":1.0,"currently under review":.65,"not funded":.35}
STOP=set("a an and are as at be by for from grant in into is of on or that the this to with research project program development applications using use new advanced related through".split())
PHRASES=("additive manufacturing","advanced manufacturing","materials characterization","nondestructive evaluation","machine learning","artificial intelligence","computer vision","supply chain","queueing theory","border security","workforce development","engineering education","renewable energy","energy systems","robotics and automation","process safety","digital manufacturing","cybersecurity","data analytics","healthcare","simulation modeling")

def driver():
    return GraphDatabase.driver(os.getenv("NEO4J_URI","bolt://neo4j:7687"),auth=(os.environ["NEO4J_USERNAME"],os.environ["NEO4J_PASSWORD"]))
def clamp(x): return max(0.0,min(1.0,float(x)))
def pscore(p): return float(p.get("rerank_score") if p.get("rerank_score") is not None else p.get("score",0))
def normalize_rerank(x):
    # Cross-encoder scores vary sharply by query. Log transform preserves ordering without treating 0.05 as zero.
    x=max(0.0,float(x)); return clamp(math.log1p(20*x)/math.log(21))
# SHARED_RECORD_V1: a record shared by many people is weak evidence for each.
SHARED_RECORD_FREE = max(1, int(os.getenv("FACULTY_SHARED_RECORD_FREE", "3")))
MIN_EVIDENCE = max(1, int(os.getenv("FACULTY_MIN_EVIDENCE", "3")))
def share(p):
    """1.0 for records with <= SHARED_RECORD_FREE people; sqrt decay beyond."""
    n = len(set(p.get("payload", {}).get("person_ids") or [])) or 1
    return 1.0 if n <= SHARED_RECORD_FREE else math.sqrt(SHARED_RECORD_FREE / n)
def confidence(n_records):
    """0.6 with one matching record, rising linearly to 1.0 at MIN_EVIDENCE."""
    return 0.6 + 0.4 * min(n_records, MIN_EVIDENCE) / MIN_EVIDENCE
def entity_key(p): return p.get("payload",{}).get("entity_id") or str(p.get("id"))
def serial(p):
    q=p.get("payload",{})
    return {"point_id":str(p.get("id")),"entity_id":q.get("entity_id"),"chunk_type":q.get("chunk_type"),"title":q.get("title") or q.get("display_name"),"year":q.get("year"),"status":q.get("status"),"sponsor":q.get("sponsor"),"text":q.get("text"),"score":pscore(p),"departments":q.get("department_slugs",[])}

def extract_areas_legacy(text,max_areas=8):
    t=re.sub(r"[^a-zA-Z0-9+/# -]+"," ",text.lower()); areas=[]
    for phrase in PHRASES:
        if phrase in t: areas.append(phrase.title())
    tokens=[x for x in re.findall(r"[a-zA-Z][a-zA-Z0-9+/#-]+",t) if len(x)>3 and x not in STOP]
    counts=defaultdict(int)
    for n in (3,2):
        for i in range(len(tokens)-n+1):
            phrase=" ".join(tokens[i:i+n]); counts[phrase]+=1
    for phrase,_ in sorted(counts.items(),key=lambda x:(-x[1],-len(x[0]))):
        title=phrase.title()
        if all(phrase not in a.lower() and a.lower() not in phrase for a in areas): areas.append(title)
        if len(areas)>=max_areas: break
    if not areas:
        areas=[x.title() for x in tokens[:max_areas]]
    return areas[:max_areas]

PLACEHOLDER_NAMES = {"...", "display name", "area", "area name", "name",
                     "research area", "field", "example", "string"}


def _valid_area_name(name):
    """AREA_VALIDATION_V1: reject template placeholders like '...' or 'display name'."""
    n = name.strip().strip(".").strip()
    return (len(re.findall(r"[A-Za-z]", n)) >= 3
            and name.strip().casefold() not in PLACEHOLDER_NAMES
            and "..." not in name)


def _find_areas_json(content):
    """Return the LAST JSON object with a usable "areas" list.

    Reasoning models often draft a template ({"name":"..."}) before the final
    answer, so the last object with at least one real area name wins.
    """
    decoder = json.JSONDecoder()
    found = None
    index = content.find("{")
    while index >= 0:
        try:
            obj, end = decoder.raw_decode(content[index:])
            if (isinstance(obj, dict) and isinstance(obj.get("areas"), list)
                    and any(isinstance(x, dict) and _valid_area_name(str(x.get("name", "")))
                            for x in obj["areas"])):
                found = obj
                index = content.find("{", index + end)
                continue
        except ValueError:
            pass
        index = content.find("{", index + 1)
    if found is None:
        raise ValueError("no complete JSON object with valid areas found")
    return found


def _clean_query(q):
    """Strip boolean syntax: cross-encoders and BM25 treat OR/AND as literal words."""
    q = re.sub(r"\b(OR|AND|NOT)\b", " ", q)
    q = re.sub(r"[()\"']", " ", q).replace(",", " ")
    return " ".join(q.split())


FULL_QUERY_MAX_WORDS = int(os.getenv("FACULTY_FULL_QUERY_MAX_WORDS", "25"))
AREA_MAX_TOKENS = int(os.getenv("AREA_MAX_TOKENS", "4000"))


def _area_prompt(text, max_areas, short=False):
    """AREA_PROMPT_V4: the original concise prompt plus two one-line rules.
    The long V3 prompt made reasoning models run out of tokens before the JSON."""
    if short:
        return ("List the research fields needed for this request as JSON only: "
                '{"areas":[{"name":"field","search_query":"field synonyms","weight":1}]}. '
                f"Max {max_areas} areas. Request: " + text[:1500])
    return (
        f"Extract the minimum set of distinct, non-overlapping research "
        f"capabilities required by the request. Return 1 to {max_areas} areas; "
        f"prefer 2-4 for a short request. Each area must be a subject-matter field "
        f"needing a different expert; do not split one field into sub-topics and do "
        f"not use generic activities (e.g. research and evaluation, outreach). "
        f"Name each area with 1-3 words and a single concept; never join two fields "
        f"with 'and'. Name areas by the request's research topic (the problem, "
        f"population or technology, e.g. elder abuse, financial fraud), not by an "
        f"academic discipline or department name (e.g. social work, behavioral science). "
        f"Return one JSON object only, no prose: "
        '{"areas":[{"name":"display name",'
        '"search_query":"plain keywords, no OR/AND","weight":0.0}]}. '
        "Weights must be nonnegative and reflect importance. "
        "Request: " + text
    )


def _call_area_llm(prompt, max_areas):
    url = os.getenv("CHAT_URL", "http://llama-swap:8080/v1/chat/completions")
    model = os.getenv("CHAT_MODEL", "chat-vllm")
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system",
             "content": "Extract research capabilities. Return one complete JSON object only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": AREA_MAX_TOKENS,
        **json.loads(os.getenv("AREA_EXTRA_BODY", "{}")),
    }).encode("utf-8")
    req = request.Request(url, data=body, headers={"Content-Type": "application/json"},
                          method="POST")
    with request.urlopen(req, timeout=float(os.getenv("CHAT_TIMEOUT", "120"))) as response:
        data = json.loads(response.read().decode("utf-8"))

    choice = data["choices"][0]
    message = choice["message"]
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning") or message.get("reasoning_content") or "").strip()
    try:
        parsed = _find_areas_json(content)
    except ValueError:
        try:
            parsed = _find_areas_json(reasoning)
        except ValueError:
            raise ValueError(
                f"no valid areas (finish_reason={choice.get('finish_reason')}, "
                f"content={content[:150]!r}, reasoning_tail={reasoning[-150:]!r})")

    areas, seen = [], set()
    for item in parsed["areas"][:max_areas]:
        name = str(item.get("name", "")).strip()
        if not _valid_area_name(name) or name.casefold() in seen:
            continue
        query = _clean_query(str(item.get("search_query", "")))
        if not re.search(r"[A-Za-z]{3}", query):
            query = name
        seen.add(name.casefold())
        try:
            weight = max(0.0, float(item.get("weight", 0.0)))
        except (TypeError, ValueError):
            weight = 0.0
        areas.append({"name": name, "search_query": query, "weight": weight})
    if not areas:
        raise ValueError("no valid research areas")
    total = sum(a["weight"] for a in areas)
    if total <= 0:
        for a in areas:
            a["weight"] = 1.0
        total = float(len(areas))
    for a in areas:
        a["weight"] = round(a["weight"] / total, 6)
    return areas


def extract_areas(text, max_areas=6):
    """Extract weighted research areas with the chat model via llama-swap.

    Tries the main prompt, then one short retry, then a phrase fallback.
    """
    max_areas = max(1, min(6, int(max_areas)))
    last = None
    for short in (False, True):
        try:
            return _call_area_llm(_area_prompt(text, max_areas, short), max_areas)
        except Exception as exc:
            last = exc
            print(f"Area extraction {'retry' if not short else 'fallback'}:",
                  type(exc).__name__, exc, flush=True)

    # AREA_FALLBACK_V3: known phrases only; never use a long request as an area name.
    t = text.lower()
    found = [p.title() for p in PHRASES if p in t][:max_areas]
    if not found:
        raw = " ".join(text.split())
        if len(raw) <= 60 and len(raw.split()) <= 6 and _valid_area_name(raw):
            found = [raw]
        else:
            raise ValueError("Could not identify research areas from this request; "
                             "the area model did not return valid output.") from last
    weight = round(1.0 / len(found), 6)
    return [{"name": a, "search_query": a, "weight": weight, "fallback": True} for a in found]


def member_ids(department=None):
    with driver() as d:
        rows,_,_=d.execute_query("""
          MATCH (p:Person)-[:MEMBER_OF]->(dep:Department)
          WITH p,collect(DISTINCT dep.slug) AS departments
          RETURN p.person_id AS id,p.display_name AS name,departments
        """,database_=os.getenv("NEO4J_DATABASE","neo4j"))
    return {r["id"]:{"name":r["name"],"departments":r["departments"]} for r in rows}

FACULTY_POOL_CHUNKS = int(os.getenv(
    "FACULTY_POOL_CHUNKS", str(max(80, 4 * int(os.getenv("RERANK_CANDIDATES", "20"))))))


def _rerank_queries(name):
    """Split compound area names so each concept is scored on its own:
    'Law Enforcement and Public Safety' -> ['Law Enforcement and Public Safety',
    'Law Enforcement', 'Public Safety']. A point keeps its best score."""
    parts = [p.strip() for p in re.split(r"\s+(?:and|&)\s+|,\s*|/", name or "") if p.strip()]
    queries = [name] if name else []
    if len(parts) > 1:
        queries += [p for p in parts if len(p) >= 4]
    return queries


def relevant_points(query,department=None,candidates=None,rerank_query=None):
    """FACULTY_POOL_V1 + RERANK_QUERY_V1.

    Faculty scoring needs a much larger chunk pool than answer retrieval: it ranks
    up to 50 people, so 20 chunks left whole fields (e.g. criminal justice) out.
    Retrieve with the keyword-rich query, then score with the short area name
    (and each part of a compound name), keeping each point's best score.
    """
    pool=int(candidates or FACULTY_POOL_CHUNKS)
    flt=R.build_filter(types=["bio","interests","publication","grant","presentation"])
    pts=R.hybrid(query,k=pool,prefetch=2*pool,flt=flt)
    if not pts:
        return []
    best={}
    for rq in (_rerank_queries(rerank_query) or [query]):
        for p in R.rerank(rq,[dict(x) for x in pts],top_n=len(pts)):
            key=str(p.get("id"))
            if key not in best or pscore(p)>pscore(best[key]):
                best[key]=p
    return sorted(best.values(),key=pscore,reverse=True)

def collaboration_matrix(ids):
    if not ids:return {}
    with driver() as d:
        rows,_,_=d.execute_query("""
          MATCH (a:Person)-[ra:AUTHORED|INVESTIGATOR_ON|PRESENTED]->(x)<-[rb:AUTHORED|INVESTIGATOR_ON|PRESENTED]-(b:Person)
          WHERE a.person_id IN $ids AND b.person_id IN $ids AND a.person_id < b.person_id
          RETURN a.person_id AS a,b.person_id AS b,
                 count(DISTINCT CASE WHEN x:Grant AND toLower(coalesce(x.status,''))='funded' THEN x END) AS funded_grants,
                 count(DISTINCT CASE WHEN x:Grant THEN x END) AS grants,
                 count(DISTINCT CASE WHEN x:Publication THEN x END) AS publications,
                 count(DISTINCT CASE WHEN x:Presentation THEN x END) AS presentations
        """,ids=ids,database_=os.getenv("NEO4J_DATABASE","neo4j"))
    out={}
    for r in rows:
        value=0
        if r["funded_grants"]: value=max(value,1.0)
        elif r["grants"]: value=max(value,.85)
        if r["publications"]: value=max(value,.65)
        if r["presentations"]: value=max(value,.30)
        out[(r["a"],r["b"]) ]={"score":value,**dict(r)}
    return out

def score_faculty(
    query,
    department=None,
    areas=None,
    top_n=20,
    points=None,
    allowed_person_ids=None,
    rerank_query=None,
    ):

    members = member_ids()

    if allowed_person_ids is not None:
        allowed = set(allowed_person_ids)
        members = {
            pid: info
            for pid, info in members.items()
            if pid in allowed
        }

    pts = points if points is not None else relevant_points(query, rerank_query=rerank_query)
    by = defaultdict(dict)

    for p in pts:
        for pid in p.get("payload",{}).get("person_ids",[]):
            if pid in members:
                k=entity_key(p)
                if k not in by[pid] or pscore(p)>pscore(by[pid][k]):by[pid][k]=p
        if p.get("payload",{}).get("entity_type")=="person":
            pid=p["payload"].get("person_id")
            if pid in members:by[pid][entity_key(p)]=p
    result=[]
    for pid,entities in by.items():
        ev=sorted(entities.values(),key=pscore,reverse=True); research=[p for p in ev if p["payload"].get("chunk_type") in ("publication","grant","presentation")]; profile=[p for p in ev if p["payload"].get("chunk_type") in ("bio","interests")]; grants=[p for p in ev if p["payload"].get("chunk_type")=="grant"]
        tech=clamp(.8*(sum(normalize_rerank(pscore(x))*share(x) for x in research[:4])/max(1,min(4,len(research))))+.2*(max([normalize_rerank(pscore(x)) for x in profile] or [0])))
        grant_scores=[]
        for g in grants[:5]: grant_scores.append(normalize_rerank(pscore(g))*share(g)*STATUS_WEIGHT.get(str(g["payload"].get("status","")).lower(),.5))
        grant=clamp((max(grant_scores) if grant_scores else 0)+.08*max(0,len(grant_scores)-1))
        relevant_years=[x["payload"].get("year") for x in ev[:8] if isinstance(x["payload"].get("year"),int)]
        recency=sum(1.0 if CURRENT_YEAR-y<=2 else .85 if CURRENT_YEAR-y<=5 else .65 if CURRENT_YEAR-y<=8 else .4 if CURRENT_YEAR-y<=12 else .2 for y in relevant_years)/max(1,len(relevant_years))
        diversity=len({x["payload"].get("chunk_type") for x in ev[:8]}); evidence=clamp(.15*min(len(ev),5)+.12*min(diversity,3)+.10*sum(bool(x["payload"].get("abstract")) for x in ev[:5]))
       
        signals = {
            "technical": tech,
            "grant_relevance": grant,
            "recency": recency,
            "evidence_strength": evidence,
        }

        # Only records the reranker found relevant count toward confidence.
        n_relevant = sum(1 for x in ev if normalize_rerank(pscore(x)) >= 0.3)
        relevance = clamp(sum(signals[n] * w for n, w in RELEVANCE_WEIGHTS.items())
                          * confidence(n_relevant))
        modifier = (MODIFIER_WEIGHTS["base"]
                    + MODIFIER_WEIGHTS["recency"] * recency
                    + MODIFIER_WEIGHTS["evidence_strength"] * evidence)
        total = clamp(relevance * modifier)

        result.append({
            "person_id": pid,
            "name": members[pid]["name"],
            "departments": members[pid]["departments"],
            "score": round(total, 4),
            "relevance": round(relevance, 4),
            "signals": {
                name: round(value, 4)
                for name, value in signals.items()
            },
            "evidence": [
                serial(point)
                for point in ev[:int(os.getenv("RERANK_CANDIDATES", "20"))]
            ],
        })

    return sorted(result,key=lambda x:x["score"],reverse=True)[:top_n]

def _relative(member, area_name, area_best):
    """Member's area score relative to the best available UTRGV candidate (0-1)."""
    best = area_best.get(area_name, 0.0)
    if best <= 0:
        return 0.0
    return clamp(member.get("area_scores", {}).get(area_name, 0.0) / best)


def _area_leads(team, areas, area_best):
    """Assign each area to the team member who covers it best.

    An area counts as led only if the lead clears both the absolute floor and
    the relative floor; otherwise the area is uncovered (lead = None).
    """
    leads = {}
    for area in areas:
        name = area["name"]
        lead = max(team, key=lambda m: m.get("area_scores", {}).get(name, 0.0))
        raw = lead.get("area_scores", {}).get(name, 0.0)
        if raw >= TEAM_AREA_MIN_SCORE and _relative(lead, name, area_best) >= TEAM_AREA_MIN_REL:
            leads[name] = lead["person_id"]
        else:
            leads[name] = None
    return leads


def _member_quality(team, areas, area_best):
    """TEAM_SCORING_V2: mean of each member's strongest *relative* area strength.

    Relative = score / best available UTRGV score in that area, so the top swarm
    expert counts as 1.0 even if swarm scores are low overall. Averaging (rather
    than top-weighting) stops two experts in the same area from inflating quality.
    """
    if not areas:
        return clamp(sum(m["score"] for m in team) / len(team))
    return clamp(sum(
        max(_relative(m, a["name"], area_best) for a in areas)
        for m in team
    ) / len(team))


def _complementarity(team, leads):
    """Share of members who lead at least one requested area (non-redundancy).

    1.0 = every member is the go-to person for a different area;
    each member who duplicates someone else's expertise lowers it.
    """
    leaders = {pid for pid in leads.values() if pid}
    return clamp(sum(1 for m in team if m["person_id"] in leaders) / len(team))


def team_score(team, areas, collab, area_best=None):
    """Calculate the unified 0-1 score for one faculty team."""
    if area_best is None:
        area_best = {a["name"]: max(m.get("area_scores", {}).get(a["name"], 0.0) for m in team)
                     for a in areas}
    leads = _area_leads(team, areas, area_best)

    # Displayed per-area coverage stays absolute (honest signal of match strength).
    coverage = {
        a["name"]: max(m.get("area_scores", {}).get(a["name"], 0.0) for m in team)
        for a in areas
    }
    # Scored coverage is relative to the best UTRGV can field, and only counts led areas.
    coverage_score = sum(
        a["weight"] * (max(_relative(m, a["name"], area_best) for m in team)
                       if leads[a["name"]] else 0.0)
        for a in areas
    )
    quality = _member_quality(team, areas, area_best)

    pairs = list(itertools.combinations(team, 2))
    pair_scores = [
        collab.get(tuple(sorted((l["person_id"], r["person_id"]))), {"score": 0.0})["score"]
        for l, r in pairs
    ]
    if not pairs:
        collaboration = 0.0
    else:
        connected = sum(1 for x in pair_scores if x > 0)
        collaboration = clamp(0.65 * sum(pair_scores) / len(pairs) + 0.35 * connected / len(pairs))

    signals = {
        "coverage": clamp(coverage_score),
        "member_quality": quality,
        "collaboration": collaboration,
        "complementarity": _complementarity(team, leads),
    }
    # COVERAGE_GATE_V1: a team that leaves requested areas uncovered cannot score
    # high just because its members are strong and have worked together.
    covered = sum(a["weight"] for a in areas if leads[a["name"]]) if areas else 1.0
    gate = (1 - TEAM_COVERAGE_GATE) + TEAM_COVERAGE_GATE * covered
    signals["areas_covered"] = round(covered, 4)
    scores = {
        preset: clamp(gate * sum(signals[name] * weight for name, weight in weights.items()))
        for preset, weights in TEAM_PRESETS.items()
    }
    return scores, signals, coverage


# KG_MATCH_V1: demonstrated-expertise boost from (:Person)-[:WORKS_ON]->(:Keyword)
KG_MATCH_ENABLED = os.getenv("KG_MATCH_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
KG_MATCH_WEIGHT = max(0.0, min(1.0, float(os.getenv("KG_MATCH_WEIGHT", "0.3"))))
KG_MATCH_SCALE = max(0.05, float(os.getenv("KG_MATCH_SCALE", "1.0")))
KG_MATCH_MAX_KEYWORD_PEOPLE = int(os.getenv("KG_MATCH_MAX_KEYWORD_PEOPLE", "100"))
KG_MATCH_SINGLE_WORD_MAX_PEOPLE = int(os.getenv("KG_MATCH_SINGLE_WORD_MAX_PEOPLE", "25"))


def _kg_area_boost(areas, pids, area_scores):
    """Boost area_scores[pid][area] in place. Returns {pid: {area: evidence}}."""
    evidence = {}
    pids = [p for p in pids if p]
    if not KG_MATCH_ENABLED or KG_MATCH_WEIGHT <= 0 or not areas or not pids:
        return evidence
    try:
        from research_portfolio.retrieval.graph_expand import longest_matches, query_spans
        db = os.getenv("NEO4J_DATABASE", "neo4j")
        with driver() as d:
            for area in areas:
                # Longest-match within each source text, so 'compounds' never
                # matches when 'volatile organic compounds' does.
                terms = {}
                for text in (area.get("name", ""), area.get("search_query", "")):
                    spans = query_spans(text)
                    if not spans:
                        continue
                    found, _, _ = d.execute_query(
                        "UNWIND $n AS n MATCH (k:Keyword {norm:n}) RETURN k.norm AS norm",
                        n=[s["norm"] for s in spans], database_=db)
                    for s in longest_matches(spans, {r["norm"] for r in found}):
                        terms[s["norm"]] = max(terms.get(s["norm"], 0), s["words"])
                if not terms:
                    continue
                rows, _, _ = d.execute_query("""
                    UNWIND $terms AS t
                    MATCH (k:Keyword {norm: t.norm})
                    WHERE coalesce(k.people, 0) <= $max_people
                      AND (t.words > 1 OR coalesce(k.people, 0) <= $single_max)
                    MATCH (p:Person)-[r:WORKS_ON]->(k)
                    WHERE p.person_id IN $pids
                    WITH p, k, r, t, 1.0 / log(2.0 + coalesce(k.people, 1)) AS idf
                    WITH p, sum(coalesce(r.weight, 1.0) * idf * (1.0 + 0.25 * (t.words - 1))) AS raw,
                         sum(r.works) AS works,
                         collect(k.name) AS kws
                    RETURN p.person_id AS pid, raw, works, kws[..8] AS kws
                    """, terms=[{"norm": n, "words": w} for n, w in terms.items()],
                    pids=pids, max_people=KG_MATCH_MAX_KEYWORD_PEOPLE,
                    single_max=KG_MATCH_SINGLE_WORD_MAX_PEOPLE, database_=db)
                name = area["name"]
                for r in rows:
                    kw = 1.0 - math.exp(-float(r["raw"] or 0.0) / KG_MATCH_SCALE)
                    base = float(area_scores[r["pid"]].get(name, 0.0))
                    new = base + KG_MATCH_WEIGHT * kw * (1.0 - base)
                    area_scores[r["pid"]][name] = round(new, 4)
                    evidence.setdefault(r["pid"], {})[name] = {
                        "keywords": r["kws"], "works": r["works"],
                        "keyword_score": round(kw, 4),
                        "base": round(base, 4), "boost": round(new - base, 4)}
    except Exception as exc:  # graph unavailable -> unchanged retrieval scores
        print(f"[kg-match] skipped: {type(exc).__name__}: {exc}", flush=True)
    return evidence


def rank_individuals(query, department=None, top_people=50, allowed_person_ids=None,
                     areas=None, max_areas=None, area_top_faculty=None):
    """SHARED_INDIVIDUAL_RANKING_V1: the one individual ranking used by both
    Rank faculty and Faculty & Team Match.

    overall_score = max(best single-area score, full-request score).
    Returns (areas, faculty_sorted, pool_ids).
    """
    max_areas = max(1, min(int(max_areas or os.getenv("FACULTY_MATCH_MAX_AREAS", "6")), 6))
    area_top_faculty = max(1, min(int(area_top_faculty or os.getenv("FACULTY_MATCH_AREA_TOP_FACULTY", "50")), 50))
    top_people = max(1, min(int(top_people), 50))
    if areas is None:
        areas = extract_areas(query, max_areas=max_areas)

    # Overall fit to the full request.
    overall = score_faculty(query=query, department=department, allowed_person_ids=allowed_person_ids,
                            top_n=max(area_top_faculty, top_people))
    # LONG_REQUEST_V1: a long NOFO-style request is a poor reranker query, so its
    # full-request score is noise. Use it only for short requests.
    use_full = len(query.split()) <= FULL_QUERY_MAX_WORDS
    overall_scores = {f["person_id"]: f["score"] for f in overall} if use_full else {}
    profiles = {f["person_id"]: f for f in overall}
    best_profile = {f["person_id"]: f for f in overall}

    # Independent top-N ranking for each extracted area.
    area_rankings = []
    area_scores = defaultdict(dict)
    for area in areas:
        ranked = score_faculty(query=area["search_query"], rerank_query=area["name"], allowed_person_ids=allowed_person_ids,
                               department=department,
                               top_n=max(area_top_faculty, top_people))
        area_rankings.append(ranked)
        for f in ranked:
            profiles.setdefault(f["person_id"], f)
            current = best_profile.get(f["person_id"])
            if current is None or f["score"] > current["score"]:
                best_profile[f["person_id"]] = f
            area_scores[f["person_id"]][area["name"]] = f["score"]

    # Round-robin pool so every area contributes its best faculty.
    lists = area_rankings + [overall]
    pool, seen = [], set()
    for i in range(max((len(x) for x in lists), default=0)):
        for ranked in lists:
            if i < len(ranked) and ranked[i]["person_id"] not in seen:
                seen.add(ranked[i]["person_id"])
                pool.append(ranked[i]["person_id"])

    kw_evidence = _kg_area_boost(areas, pool[:top_people], area_scores)  # KG_MATCH_V1
    faculty = []
    for pid in pool[:top_people]:
        scores = {x["name"]: area_scores[pid].get(x["name"], 0.0)
                  for x in areas}
        best = max([overall_scores.get(pid, 0.0), *scores.values()]) if (scores or use_full) \
            else 0.0
        # OVERALL_FIT_V2: someone missing from the full-query top-N is "not ranked",
        # not 0. Overall fit = max(full-query score, area-weighted score), so a strong
        # single-area expert is not buried below weak generalists.
        weighted = sum(a["weight"] * scores[a["name"]] for a in areas)
        # OVERALL_FIT_V4: shown overall fit = max(best single-area score, full-request score).
        overall_fit = round(clamp(best), 4)
        faculty.append({
            **best_profile[pid],
            "full_query_score": overall_scores.get(pid, 0.0),
            "area_weighted_score": round(weighted, 4),
            "overall_score": overall_fit,
            "area_scores": scores,
            "best_fit": round(best, 4),
            "score": round(best, 4),
        })
    faculty.sort(key=lambda x: (x["overall_score"], x["best_fit"]), reverse=True)
    for f in faculty:  # KG_MATCH_V1
        f["keyword_evidence"] = kw_evidence.get(f["person_id"], {})
    return areas, faculty, pool


def recommend(
    query,
    department=None,
    team_size="auto",
    top_people=12,
    top_teams=3,
):
    """
    Recommend one faculty member or a team using:
    - one unified overall faculty score;
    - independent faculty rankings for every extracted area;
    - weighted coverage and concentration-based complementarity.
    """
    max_areas = int(
        os.getenv("FACULTY_MATCH_MAX_AREAS", "6")
    )
    area_top_faculty = int(
        os.getenv("FACULTY_MATCH_AREA_TOP_FACULTY", "50")
    )

    max_areas = max(1, min(max_areas, 6))
    area_top_faculty = max(
        1,
        min(area_top_faculty, 50),
    )
    top_people = max(1, min(int(top_people), 50))
    top_teams = max(1, min(int(top_teams), 5))

    areas, faculty, pool = rank_individuals(
        query, department=department, top_people=top_people,
        max_areas=max_areas, area_top_faculty=area_top_faculty,
    )

    area_best = {
        a["name"]: max((f["area_scores"].get(a["name"], 0.0) for f in faculty), default=0.0)
        for a in areas
    }

    team_pool_size = max(1, int(os.getenv("FACULTY_MATCH_TEAM_POOL", "20")))
    team_ids = set(pool[:top_people][:team_pool_size])
    team_faculty = [f for f in faculty if f["person_id"] in team_ids]

    collab = collaboration_matrix([
        candidate["person_id"]
        for candidate in team_faculty
    ])

    maximum_size = min(6, len(team_faculty))

    if team_size == "auto":
        sizes = range(1, maximum_size + 1)
    else:
        requested_size = int(team_size)

        if requested_size < 1 or requested_size > 6:
            raise ValueError(
                "team_size must be auto or 1-6"
            )

        sizes = [requested_size]

    teams = []

    for size in sizes:
        if size > maximum_size:
            continue

        for combo in itertools.combinations(
            team_faculty,
            size,
        ):
            scores, signals, coverage = team_score(combo, areas, collab, area_best)
            penalty = (size - 1) * AUTO_SIZE_PENALTY if team_size == "auto" else 0.0
            covered_weight = sum(
                area["weight"] for area in areas
                if coverage[area["name"]] >= 0.55
            )
            min_relevance = min(m.get("best_fit", m["score"]) for m in combo)
            teams.append({
                "scores": {p: round(v, 4) for p, v in scores.items()},
                "selection_scores": {p: round(v - penalty, 4) for p, v in scores.items()},
                "score": round(scores["balanced"], 4),
                "selection_score": round(scores["balanced"] - penalty, 4),
                "min_relevance": round(min_relevance, 4),
                "signals": {n: round(v, 4) for n, v in signals.items()},
                "coverage": {n: round(v, 4) for n, v in coverage.items()},
                "members": [
                    {
                        "person_id": m["person_id"],
                        "name": m["name"],
                        "score": m["score"],
                        "area_scores": m["area_scores"],
                    }
                    for m in combo
                ],
                "size": size,
                "coverage_threshold": round(covered_weight, 4),
            })

    teams.sort(
        key=lambda team: (
            team["selection_score"],
            team["coverage_threshold"],
        ),
        reverse=True,
    )

    chosen = teams[:top_teams]

    def top_unique(key, count=top_teams, pool=None):
        ranked = sorted(
            teams if pool is None else pool,
            key=key,
            reverse=True,
        )

        output = []
        seen = set()

        for team in ranked:
            ids = tuple(sorted(
                member["person_id"]
                for member in team["members"]
            ))

            if ids in seen:
                continue

            seen.add(ids)
            output.append(team)

            if len(output) >= count:
                break

        return output

    def preset_view(team, preset):
        return {**team, "preset": preset,
                # Shown score = ranking score (includes the small auto-size penalty),
                # so cards are always displayed in descending order.
                "score": team["selection_scores"][preset],
                "raw_score": team["scores"][preset],
                "selection_score": team["selection_scores"][preset]}

    categories = {}
    for preset in TEAM_PRESETS:
        candidates = teams
        if preset == "collaborative":
            # Quality floor: do not let low-relevance frequent co-authors win.
            candidates = [t for t in teams if t["min_relevance"] >= COLLAB_MIN_RELEVANCE] or teams
        ranked = top_unique(
            lambda team, p=preset: (
                team["selection_scores"][p],
                team["signals"]["coverage"],
            ),
            pool=candidates,
        )
        categories[preset] = [preset_view(t, preset) for t in ranked]

    edges = []

    for (left, right), value in collab.items():
        if value["score"]:
            edges.append({
                "source": left,
                "target": right,
                **value,
            })

    return {
        "query": query,
        "scope": "UTRGV",
        "areas": areas,
        "weights": {
            "individual": {"relevance": RELEVANCE_WEIGHTS, "modifier": MODIFIER_WEIGHTS},
            "team": TEAM_WEIGHTS,
            "team_presets": TEAM_PRESETS,
            "collab_min_relevance": COLLAB_MIN_RELEVANCE,
        },
        "faculty": faculty,
        "teams": chosen,
        "team_categories": categories,
        # Areas where no UTRGV candidate reached TEAM_AREA_MIN_SCORE.
        "unfilled_areas": [
            {"name": a["name"], "weight": a["weight"],
             "best_score": round(area_best.get(a["name"], 0.0), 4)}
            for a in areas if area_best.get(a["name"], 0.0) < TEAM_AREA_MIN_SCORE
        ],
        "collaboration_edges": edges,
    }
