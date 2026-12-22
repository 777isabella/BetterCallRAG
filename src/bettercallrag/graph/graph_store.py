import json
import os
import re
import sys
from functools import lru_cache

from neo4j import GraphDatabase

DATABASE = os.getenv('NEO4J_DATABASE', 'neo4j')
COOCCUR_MIN = max(2, int(os.getenv('KG_COOCCUR_MIN', '2')))
MAX_DESCRIPTIONS = 5


@lru_cache(maxsize=1)
def driver():
    d = GraphDatabase.driver(
        os.getenv('NEO4J_URI', 'bolt://neo4j:7687'),
        auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']),
        connection_timeout=5,
        max_transaction_retry_time=5,
        notifications_min_severity='OFF',
    )
    ensure_schema(d)
    return d


def ensure_schema(d):
    for label, prop in (('Folder', 'id'), ('Document', 'id'), ('Chunk', 'id'),
                        ('Entity', 'key'), ('Keyword', 'key')):
        d.execute_query(
            f'CREATE CONSTRAINT {label.lower()}_{prop} IF NOT EXISTS '
            f'FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE',
            database_=DATABASE,
        )


def entity_key(folder_id: str, name: str) -> str:
    clean = re.sub(r"\s+", " ", name).strip().lower()
    return f'{folder_id}|{clean}'


def keyword_key(folder_id: str, norm: str) -> str:
    return f'{folder_id}|{norm}'


def _rebuild_cooccurs(tx, folder_id):
    tx.run('MATCH (a:Keyword {folder_id: $folder})-[r:CO_OCCURS]->() DELETE r', folder=folder_id)
    tx.run('''
        MATCH (c:Chunk {folder_id: $folder})-[:HAS_KEYWORD]->(a:Keyword),
              (c)-[:HAS_KEYWORD]->(b:Keyword)
        WHERE a.key < b.key
        WITH a, b, count(DISTINCT c) AS chunks WHERE chunks >= $min
        MERGE (a)-[r:CO_OCCURS]->(b) SET r.chunks = chunks
    ''', folder=folder_id, min=COOCCUR_MIN)
    tx.run('''
        MATCH (k:Keyword {folder_id: $folder})
        SET k.chunks = COUNT { (k)<-[:HAS_KEYWORD]-() }
    ''', folder=folder_id)


def _delete_document(tx, document_id):
    row = tx.run('MATCH (d:Document {id: $doc}) RETURN d.folder_id AS folder',
                 doc=document_id).single()
    tx.run('''
        MATCH (:Document {id: $doc})-[:HAS_CHUNK]->(c:Chunk)
        WITH collect(c.id) AS ids
        MATCH ()-[x:RELATED_TO]->() WHERE any(i IN x.chunk_ids WHERE i IN ids)
        SET x.chunk_ids = [i IN x.chunk_ids WHERE NOT i IN ids]
        SET x.weight = size(x.chunk_ids)
        WITH x WHERE x.weight = 0
        DELETE x
    ''', doc=document_id)
    tx.run('''
        MATCH (d:Document {id: $doc})
        OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
        OPTIONAL MATCH (c)-[:MENTIONS|HAS_KEYWORD]->(x)
        WITH d, collect(DISTINCT c) AS chunks, collect(DISTINCT x) AS linked
        FOREACH (c IN chunks | DETACH DELETE c)
        DETACH DELETE d
        WITH linked
        UNWIND linked AS x
        WITH x WHERE NOT (x)<-[:MENTIONS|HAS_KEYWORD]-()
        DETACH DELETE x
    ''', doc=document_id)
    tx.run('MATCH (f:Folder) WHERE NOT (f)-[:CONTAINS]->() DELETE f')
    return row['folder'] if row else None


def delete_document_graph(document_id: str):
    def work(tx):
        folder = _delete_document(tx, document_id)
        if folder:
            _rebuild_cooccurs(tx, folder)

    with driver().session(database=DATABASE) as s:
        s.execute_write(work)


def save_document_graph(folder_id: str, folder_name: str, document: dict, chunks: list[dict]):
    chunk_rows, entity_rows, relation_rows, keyword_rows = [], [], [], []
    for c in chunks:
        chunk_rows.append({'id': c['id'], 'pages': c.get('pages') or [],
                           'chunk_type': c.get('chunk_type'), 'section': c.get('section'),
                           'text': c.get('text') or ''})
        for e in c.get('entities') or []:
            entity_rows.append({'key': entity_key(folder_id, e['name']), 'name': e['name'],
                                'type': e['type'], 'description': e.get('description') or '',
                                'chunk_id': c['id']})
        for r in c.get('relationships') or []:
            relation_rows.append({'source': entity_key(folder_id, r['source']),
                                  'target': entity_key(folder_id, r['target']),
                                  'label': r['label'], 'description': r.get('description') or '',
                                  'keywords': r.get('keywords') or [], 'chunk_id': c['id']})
        for k in c.get('keywords') or []:
            keyword_rows.append({'key': keyword_key(folder_id, k['norm']), 'name': k['name'],
                                 'level': k['level'], 'rank': k['rank'], 'chunk_id': c['id']})

    def work(tx):
        _delete_document(tx, document['id'])
        tx.run('''
            MERGE (f:Folder {id: $folder}) SET f.name = $folder_name
            CREATE (d:Document {id: $doc.id})
            SET d.name = $doc.name, d.title = $doc.title, d.doi = $doc.doi,
                d.pages = $doc.pages, d.folder_id = $folder, d.chunks = $n
            MERGE (f)-[:CONTAINS]->(d)
        ''', folder=folder_id, folder_name=folder_name, doc=document, n=len(chunk_rows))
        tx.run('''
            MATCH (d:Document {id: $doc})
            UNWIND $rows AS ch
            MERGE (c:Chunk {id: ch.id})
            SET c.document_id = $doc, c.folder_id = $folder, c.pages = ch.pages,
                c.chunk_type = ch.chunk_type, c.section = ch.section, c.text = ch.text
            MERGE (d)-[:HAS_CHUNK]->(c)
        ''', doc=document['id'], folder=folder_id, rows=chunk_rows)
        tx.run('''
            UNWIND $rows AS e
            MATCH (c:Chunk {id: e.chunk_id})
            MERGE (n:Entity {key: e.key})
            ON CREATE SET n.name = e.name, n.type = e.type, n.folder_id = $folder,
                          n.description = e.description, n.descriptions = []
            SET n.descriptions = CASE
                WHEN e.description = '' OR e.description IN n.descriptions
                     OR size(n.descriptions) >= $max THEN n.descriptions
                ELSE n.descriptions + e.description END
            MERGE (c)-[:MENTIONS]->(n)
        ''', rows=entity_rows, folder=folder_id, max=MAX_DESCRIPTIONS)
        tx.run('''
            UNWIND $rows AS r
            MATCH (a:Entity {key: r.source}), (b:Entity {key: r.target})
            MERGE (a)-[x:RELATED_TO {label: r.label}]->(b)
            ON CREATE SET x.description = r.description, x.keywords = r.keywords,
                          x.chunk_ids = [], x.weight = 0
            SET x.chunk_ids = CASE WHEN r.chunk_id IN x.chunk_ids THEN x.chunk_ids
                                   ELSE x.chunk_ids + r.chunk_id END
            SET x.weight = size(x.chunk_ids)
        ''', rows=relation_rows)
        tx.run('''
            UNWIND $rows AS k
            MATCH (c:Chunk {id: k.chunk_id})
            MERGE (n:Keyword {key: k.key})
            ON CREATE SET n.name = k.name, n.folder_id = $folder, n.level = k.level
            SET n.level = CASE WHEN k.level = 'high' THEN 'high' ELSE n.level END
            MERGE (c)-[h:HAS_KEYWORD]->(n) SET h.level = k.level, h.rank = k.rank
        ''', rows=keyword_rows, folder=folder_id)
        _rebuild_cooccurs(tx, folder_id)

    with driver().session(database=DATABASE) as s:
        s.execute_write(work)
    return {'chunks': len(chunk_rows),
            'entities': len({e['key'] for e in entity_rows}),
            'relationships': len({(r['source'], r['label'], r['target']) for r in relation_rows}),
            'keywords': len({k['key'] for k in keyword_rows})}


def folder_summary(folder_id: str) -> dict:
    records, _, _ = driver().execute_query('''
        MATCH (n) WHERE n.folder_id = $folder
        RETURN labels(n)[0] AS label, count(*) AS count ORDER BY label
    ''', folder=folder_id, database_=DATABASE)
    return {r['label']: r['count'] for r in records}


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('show', 'clear'):
        sys.exit('usage: python -m bettercallrag.graph.graph_store show <folder_id> | clear <document_id>')
    command, target = sys.argv[1], sys.argv[2]
    if command == 'show':
        print(json.dumps(folder_summary(target), indent=2))
    else:
        delete_document_graph(target)
        print('Deleted', target)
