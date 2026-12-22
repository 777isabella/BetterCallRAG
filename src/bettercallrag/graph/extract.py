import json
import os
import re

import httpx

URL = os.getenv('KG_LLM_URL') or os.getenv('CHAT_URL') or 'http://llama-swap:8080/v1/chat/completions'
MODEL = os.getenv('KG_LLM_MODEL') or os.getenv('CHAT_MODEL') or ''
EXTRA_BODY = json.loads(os.getenv('KG_LLM_EXTRA_BODY') or '{"reasoning_effort": "none"}')
MAX_TOKENS = int(os.getenv('KG_LLM_MAX_TOKENS', '2000'))
TIMEOUT = float(os.getenv('KG_LLM_TIMEOUT', '300'))
PROMPT_VERSION = 'bcr-kg-v1'

ENTITY_TYPES = ('person', 'organization', 'place', 'concept', 'method', 'dataset',
                'technology', 'material', 'event', 'metric')
MAX_ENTITIES, MAX_RELATIONS, MAX_HIGH, MAX_LOW = 15, 15, 5, 10

GENERIC = {
    "study", "studies", "research", "analysis", "results", "result", "method",
    "methods", "approach", "paper", "article", "data", "model", "models",
    "framework", "system", "systems", "application", "applications", "review",
    "experiment", "experiments", "performance", "evaluation", "development",
    "investigation", "technique", "techniques", "process", "findings",
    "project", "program", "proposal", "conference",
}
GENERIC_NORM = {re.sub(r"[^a-z0-9]", "", g) for g in GENERIC}
KEEP_S = ("ss", "us", "is", "ics", "ys", "as", "os", "sis")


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
        return None, None
    if not re.search(r"[a-zA-Z]{3}", name):
        return None, None
    words[-1] = _singular(words[-1])
    norm = re.sub(r"[^a-z0-9]", "", " ".join(words))
    if len(norm) < 3 or norm in GENERIC_NORM:
        return None, None
    return norm, name


def _repair(text):
    text = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
    return re.sub(r',\s*([}\]])', r'\1', text)


def _scan_json(text):
    dec, found, i = json.JSONDecoder(strict=False), None, (text or "").find("{")
    while i >= 0:
        try:
            obj, end = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and any(isinstance(obj.get(k), list) for k in
                                             ("entities", "relationships", "high_level", "low_level")):
                found = obj
                i = text.find("{", i + end)
                continue
        except ValueError:
            pass
        i = text.find("{", i + 1)
    return found


def _find_json(text):
    found = _scan_json(text)
    if found is None:
        found = _scan_json(_repair(text or ""))
    if found is None:
        raise ValueError("no JSON object found in the model's answer")
    return found


def build_prompt(text, title=None, section=None):
    context = ''
    if title:
        context += f'Document title: {title}\n'
    if section:
        context += f'Section: {section}\n'
    return (
        'Build a knowledge graph from this passage of a document.\n'
        'Return one JSON object only, in this exact shape:\n'
        '{"entities":[{"name":"","type":"","description":""}],'
        '"relationships":[{"source":"","target":"","label":"","description":"","keywords":[""]}],'
        '"high_level":[""],"low_level":[""]}\n\n'
        f'entities: up to {MAX_ENTITIES} important things the passage talks about. '
        f'type is one of: {", ".join(ENTITY_TYPES)}. '
        'name is the full name as written (spell out an acronym and keep it in the description). '
        'description is one sentence, based only on the passage.\n'
        f'relationships: up to {MAX_RELATIONS} links between two of those entities that the passage states. '
        'source and target must be entity names from your list. label is 1-4 lowercase words '
        '(e.g. "reduces", "measured with"). keywords are 1-3 words that describe the link.\n'
        f'high_level: 2-{MAX_HIGH} broad themes or fields of the passage.\n'
        f'low_level: 3-{MAX_LOW} specific methods, materials, technologies, datasets, places or named systems in it.\n'
        'Rules: use only what the passage says; noun phrases of 1-4 words for keywords; '
        'no generic words such as study, analysis, results, method, approach, data, model; '
        'skip citations, figure numbers and page furniture.\n\n'
        + context + 'Passage:\n' + text[:6000]
    )


def _clean_name(value):
    name = re.sub(r"\s+", " ", str(value or "")).strip(" .,;:'\"()[]{}")
    return name if 2 <= len(name) <= 80 and re.search(r"[A-Za-z]", name) else None


def parse_answer(obj):
    entities, by_name = [], {}
    for e in (obj.get('entities') or [])[:MAX_ENTITIES * 2]:
        if not isinstance(e, dict):
            continue
        name = _clean_name(e.get('name'))
        if not name or name.lower() in by_name:
            continue
        etype = str(e.get('type') or '').strip().lower()
        entity = {'name': name, 'type': etype if etype in ENTITY_TYPES else 'concept',
                  'description': str(e.get('description') or '').strip()[:500]}
        by_name[name.lower()] = entity
        entities.append(entity)
        if len(entities) >= MAX_ENTITIES:
            break

    relationships, seen = [], set()
    for r in (obj.get('relationships') or [])[:MAX_RELATIONS * 2]:
        if not isinstance(r, dict):
            continue
        source, target = _clean_name(r.get('source')), _clean_name(r.get('target'))
        label = re.sub(r"\s+", " ", str(r.get('label') or 'related to')).strip().lower()[:40]
        if not source or not target or source.lower() == target.lower():
            continue
        if source.lower() not in by_name or target.lower() not in by_name:
            continue
        key = (source.lower(), target.lower(), label)
        if key in seen:
            continue
        seen.add(key)
        keywords = r.get('keywords') or []
        if isinstance(keywords, str):
            keywords = [keywords]
        relationships.append({
            'source': by_name[source.lower()]['name'], 'target': by_name[target.lower()]['name'],
            'label': label, 'description': str(r.get('description') or '').strip()[:500],
            'keywords': [str(k).strip() for k in keywords if str(k).strip()][:3]})
        if len(relationships) >= MAX_RELATIONS:
            break

    keywords, kseen = [], set()
    for level, cap in (('high', MAX_HIGH), ('low', MAX_LOW)):
        rank = 0
        for raw in (obj.get(f'{level}_level') or [])[:cap * 2]:
            norm, name = normalize(raw)
            if not norm or norm in kseen:
                continue
            kseen.add(norm)
            rank += 1
            keywords.append({'norm': norm, 'name': name, 'level': level, 'rank': rank})
            if rank >= cap:
                break
    return {'entities': entities, 'relationships': relationships, 'keywords': keywords}


def extract(text, title=None, section=None):
    if not MODEL:
        raise RuntimeError('Set KG_LLM_MODEL or CHAT_MODEL to the llama-swap model name')
    body = {
        'model': MODEL,
        'messages': [
            {'role': 'system', 'content': 'You extract knowledge graphs. Return one JSON object only.'},
            {'role': 'user', 'content': build_prompt(text, title, section)},
        ],
        'temperature': 0,
        'max_tokens': MAX_TOKENS,
        **EXTRA_BODY,
    }
    response = httpx.post(URL, json=body, timeout=TIMEOUT)
    response.raise_for_status()
    choice = response.json()['choices'][0]
    msg = choice.get('message') or {}
    content = msg.get('content') or ''
    reasoning = msg.get('reasoning') or msg.get('reasoning_content') or ''
    try:
        obj = _find_json(content)
    except ValueError:
        try:
            obj = _find_json(reasoning)
        except ValueError:
            raise ValueError(f'no JSON in answer (finish_reason={choice.get("finish_reason")}, '
                             f'content={content[:120]!r})')
    return parse_answer(obj)
