import argparse
import os
import re
import sys
import time
from collections import Counter
from functools import lru_cache

import httpx
from neo4j.exceptions import ServiceUnavailable

from bettercallrag.indexing.chunker import build_retrieval_chunks
from bettercallrag.ingestion.mineru_parser import parse_mineru_json
from bettercallrag.web.bettercallrag_ui.router import PARSED, db

TOKENIZER = os.getenv('KG_TOKENIZER', 'mixedbread-ai/mxbai-embed-large-v1')
SKIP_EXTRACTION = {'equation'}
MIN_WORDS = 3


class ServiceDown(Exception):
    pass


class _Ids:
    def __init__(self, ids):
        self.ids = ids


class WordTokenizer:
    def encode(self, text):
        return _Ids(re.findall(r"\w+|[^\w\s]", text))


@lru_cache(maxsize=1)
def load_tokenizer():
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_pretrained(TOKENIZER), TOKENIZER
    except Exception as exc:
        return WordTokenizer(), f'stand-in word counter (could not load {TOKENIZER}: {exc.__class__.__name__})'


def load_document(document_id):
    with db() as con:
        row = con.execute(
            'SELECT d.id, d.name, d.folder_id, d.status, d.parsed_path, f.name AS folder_name '
            'FROM documents d JOIN folders f ON f.id = d.folder_id WHERE d.id = ?',
            (document_id,)).fetchone()
    if row is None:
        raise LookupError(f'No document with id {document_id}. Run: python -m bettercallrag.graph.build list')
    if not row['parsed_path']:
        raise LookupError(f'{row["name"]} is not parsed yet (status: {row["status"]}).')
    return dict(row)


def list_documents():
    with db() as con:
        rows = con.execute(
            'SELECT d.id, d.name, d.status, f.name AS folder FROM documents d '
            'JOIN folders f ON f.id = d.folder_id ORDER BY f.name, d.name').fetchall()
    for r in rows:
        print(f'{r["id"]}  {r["status"]:<8}  {r["folder"]} / {r["name"]}')


def make_chunks(row):
    document, elements = parse_mineru_json(PARSED / row['parsed_path'])
    tokenizer, tokenizer_name = load_tokenizer()
    chunks = build_retrieval_chunks(document, elements, tokenizer)
    return document, elements, chunks, tokenizer_name


def section_of(chunk):
    if chunk.section_heading and chunk.section_number:
        return f'{chunk.section_number} {chunk.section_heading}'
    return chunk.section_heading


def build_document(document_id, limit=0, on_progress=None, say=lambda text: None):
    from bettercallrag.graph import extract, graph_store

    row = load_document(document_id)
    document, elements, chunks, tokenizer_name = make_chunks(row)
    pages = document.metadata.get('page_count') or max((p for c in chunks for p in c.page_numbers), default=None)
    say(f'Document: {row["folder_name"]} / {row["name"]}')
    say(f'Title:    {document.title or "(none found)"}')
    say(f'Pages:    {pages}   Elements: {len(elements)}   Tokenizer: {tokenizer_name}')
    say(f'Chunks:   {len(chunks)}  {dict(Counter(c.chunk_type.value for c in chunks))}')

    todo = chunks[:limit] if limit else chunks
    say(f'\nExtracting with {extract.MODEL} ({len(todo)} of {len(chunks)} chunks)...')
    started, results, tried, failed = time.monotonic(), [], 0, 0
    for i, c in enumerate(todo, 1):
        if on_progress:
            on_progress(i - 1, len(todo))
        item = {'id': c.chunk_id, 'pages': c.page_numbers, 'chunk_type': c.chunk_type.value,
                'section': section_of(c), 'text': c.text,
                'entities': [], 'relationships': [], 'keywords': []}
        if c.chunk_type.value in SKIP_EXTRACTION or len(c.text.split()) < MIN_WORDS:
            say(f'chunk {i}/{len(todo)}: {c.chunk_type.value}, kept without extraction')
        else:
            tried += 1
            t0 = time.monotonic()
            try:
                item.update(extract.extract(c.text, document.title, section_of(c)))
                say(f'chunk {i}/{len(todo)}: {len(item["entities"])} entities, '
                    f'{len(item["relationships"])} relationships, {len(item["keywords"])} keywords '
                    f'({time.monotonic() - t0:.1f} s)')
            except httpx.TransportError as exc:
                raise ServiceDown(f'The LLM is not reachable ({exc})') from exc
            except Exception as exc:
                failed += 1
                say(f'chunk {i}/{len(todo)}: FAILED {exc.__class__.__name__}: {str(exc)[:200]}')
        results.append(item)

    if tried and failed == tried:
        raise RuntimeError('Every chunk failed in the LLM step, so nothing was saved')

    try:
        counts = graph_store.save_document_graph(
            row['folder_id'], row['folder_name'],
            {'id': row['id'], 'name': row['name'], 'title': document.title, 'doi': document.doi, 'pages': pages},
            results)
    except ServiceUnavailable as exc:
        raise ServiceDown(f'Neo4j is not reachable ({exc})') from exc
    if on_progress:
        on_progress(len(todo), len(todo))
    say(f'\nSaved to Neo4j in {time.monotonic() - started:.0f} s: {counts}'
        + (f'  ({failed} chunks failed and have no entities)' if failed else ''))
    return {'chunks': len(todo), 'failed': failed, **counts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('document_id', help='catalog document id, or "list"')
    parser.add_argument('--chunks-only', action='store_true', help='parse and chunk, then stop')
    parser.add_argument('--limit', type=int, default=0, help='only send the first N chunks to the LLM')
    args = parser.parse_args()

    if args.document_id == 'list':
        list_documents()
        return

    try:
        if args.chunks_only:
            row = load_document(args.document_id)
            document, elements, chunks, tokenizer_name = make_chunks(row)
            print(f'Document: {row["folder_name"]} / {row["name"]}')
            print(f'Title:    {document.title or "(none found)"}')
            print(f'Elements: {len(elements)}   Tokenizer: {tokenizer_name}')
            print(f'Elements by type: {dict(Counter(e.element_type.value for e in elements))}')
            print(f'Chunks:   {len(chunks)}  {dict(Counter(c.chunk_type.value for c in chunks))}')
            for c in chunks[:3]:
                text = ' '.join(c.text.split())
                print(f'\n--- {c.chunk_id}  {c.chunk_type.value}  p. {c.page_numbers}  section: {section_of(c)}')
                print(text[:300] + ('...' if len(text) > 300 else ''))
            return
        build_document(args.document_id, args.limit, say=lambda text: print(text, flush=True))
    except (LookupError, ServiceDown, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
