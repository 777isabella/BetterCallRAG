"""Save and read the folder-scoped knowledge graph in Neo4j.

Graph layout (each folder has its own graph):

    (:Folder {id, name})
        -[:CONTAINS]->  (:Document {id, name, folder_id})
        -[:HAS_CHUNK]-> (:Chunk {id, document_id, folder_id, pages})
        -[:MENTIONS]->  (:Entity {key, folder_id, name, type})

    (:Entity)-[:RELATED_TO {label, chunk_ids}]->(:Entity)

An Entity is unique per folder: "Solar power" in Energy and "Solar power" in
Economics are two different nodes, so the folders never mix.

Manual use (inside the user_app container):
    python -m bettercallrag.graph.graph_store show  <folder_id>
    python -m bettercallrag.graph.graph_store clear <document_id>
"""

import json
import os
import re
import sys
from functools import lru_cache

from neo4j import GraphDatabase

DATABASE = os.getenv('NEO4J_DATABASE', 'neo4j')


@lru_cache(maxsize=1)
def driver():
    """One shared Neo4j connection for the whole app."""
    d = GraphDatabase.driver(
        os.getenv('NEO4J_URI', 'bolt://neo4j:7687'),
        auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']),
        connection_timeout=5,          # fail fast if Neo4j is down,
        max_transaction_retry_time=5,  # so the UI shows an error quickly
    )
    ensure_schema(d)
    return d


def ensure_schema(d):
    """Unique IDs, so saving the same thing twice updates it instead of copying it."""
    for label, prop in (('Folder', 'id'), ('Document', 'id'),
                        ('Chunk', 'id'), ('Entity', 'key')):
        d.execute_query(
            f'CREATE CONSTRAINT {label.lower()}_{prop} IF NOT EXISTS '
            f'FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE',
            database_=DATABASE,
        )


def entity_key(folder_id: str, entity_type: str, name: str) -> str:
    """'Solar  Power' and 'solar power' become the same entity in one folder."""
    clean = re.sub(r'\s+', ' ', name).strip().lower()
    return f'{folder_id}|{entity_type.strip().lower()}|{clean}'


# ---------------------------------------------------------------- writing
def delete_document_graph(document_id: str):
    """Remove a document, its chunks, and entities nothing else mentions."""
    def work(tx):
        tx.run('''
            MATCH (d:Document {id: $doc})
            OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
            OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
            WITH d, collect(DISTINCT c) AS chunks, collect(DISTINCT e) AS ents
            FOREACH (c IN chunks | DETACH DELETE c)
            DETACH DELETE d
            WITH ents
            UNWIND ents AS e
            WITH e WHERE NOT (e)<-[:MENTIONS]-()
            DETACH DELETE e
        ''', doc=document_id)
        # A folder with no documents left has nothing to show.
        tx.run('MATCH (f:Folder) WHERE NOT (f)-[:CONTAINS]->() DELETE f')

    with driver().session(database=DATABASE) as s:
        s.execute_write(work)


def save_document_graph(folder_id, folder_name, document_id, document_name,
                        chunks, entities, relations):
    """Replace one document's part of its folder's graph.

    chunks:    [{'id': 'chk_1', 'pages': [1, 2]}]
    entities:  [{'name': 'Solar power', 'type': 'concept', 'chunk_id': 'chk_1'}]
    relations: [{'source': 'Solar power', 'source_type': 'concept',
                 'target': 'Texas', 'target_type': 'place',
                 'label': 'studied in', 'chunk_id': 'chk_1'}]
    """
    delete_document_graph(document_id)  # re-running replaces, never duplicates

    ents = [{
        'key': entity_key(folder_id, e['type'], e['name']),
        'name': e['name'].strip(), 'type': e['type'].strip().lower(),
        'chunk_id': e['chunk_id'],
    } for e in entities if e.get('name', '').strip()]

    rels = [{
        'source': entity_key(folder_id, r['source_type'], r['source']),
        'target': entity_key(folder_id, r['target_type'], r['target']),
        'label': r['label'].strip(), 'chunk_id': r['chunk_id'],
    } for r in relations]

    def work(tx):
        tx.run('''
            MERGE (f:Folder {id: $folder}) SET f.name = $folder_name
            MERGE (d:Document {id: $doc})
            SET d.name = $doc_name, d.folder_id = $folder
            MERGE (f)-[:CONTAINS]->(d)
        ''', folder=folder_id, folder_name=folder_name,
             doc=document_id, doc_name=document_name)

        tx.run('''
            MATCH (d:Document {id: $doc})
            UNWIND $chunks AS ch
            MERGE (c:Chunk {id: ch.id})
            SET c.document_id = $doc, c.folder_id = $folder, c.pages = ch.pages
            MERGE (d)-[:HAS_CHUNK]->(c)
        ''', doc=document_id, folder=folder_id, chunks=chunks)

        tx.run('''
            UNWIND $ents AS e
            MATCH (c:Chunk {id: e.chunk_id})
            MERGE (n:Entity {key: e.key})
            ON CREATE SET n.name = e.name, n.type = e.type, n.folder_id = $folder
            MERGE (c)-[:MENTIONS]->(n)
        ''', ents=ents, folder=folder_id)

        tx.run('''
            UNWIND $rels AS r
            MATCH (a:Entity {key: r.source}), (b:Entity {key: r.target})
            MERGE (a)-[x:RELATED_TO {label: r.label}]->(b)
            SET x.chunk_ids = CASE
                WHEN r.chunk_id IN coalesce(x.chunk_ids, []) THEN x.chunk_ids
                ELSE coalesce(x.chunk_ids, []) + r.chunk_id END
        ''', rels=rels)

    with driver().session(database=DATABASE) as s:
        s.execute_write(work)


# ---------------------------------------------------------------- reading
def folder_graph(folder_id: str, limit: int = 300) -> dict:
    """Nodes and edges for the UI: documents, entities, and their links."""
    records, _, _ = driver().execute_query('''
        MATCH (:Folder {id: $folder})-[:CONTAINS]->(d:Document)
              -[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(e:Entity)
        WITH e, collect(DISTINCT d) AS docs, count(*) AS weight
        ORDER BY weight DESC LIMIT $limit
        RETURN e, docs, weight
    ''', folder=folder_id, limit=limit, database_=DATABASE)

    nodes, edges, keys = {}, [], set()
    for rec in records:
        e = rec['e']
        keys.add(e['key'])
        nodes[e['key']] = {'id': e['key'], 'label': e['name'],
                           'type': e['type'], 'weight': rec['weight']}
        for d in rec['docs']:
            nodes.setdefault(d['id'], {'id': d['id'], 'label': d['name'],
                                       'type': 'document', 'weight': 1})
            edges.append({'source': d['id'], 'target': e['key'],
                          'label': 'mentions'})

    rel_records, _, _ = driver().execute_query('''
        MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
        WHERE a.key IN $keys AND b.key IN $keys
        RETURN a.key AS source, b.key AS target, r.label AS label
    ''', keys=list(keys), database_=DATABASE)
    edges += [dict(r) for r in rel_records]

    return {'nodes': list(nodes.values()), 'edges': edges}


# ---------------------------------------------------------------- manual use
if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('show', 'clear'):
        sys.exit(__doc__)
    command, target = sys.argv[1], sys.argv[2]
    if command == 'show':
        print(json.dumps(folder_graph(target), indent=2))
    else:
        delete_document_graph(target)
        print('Deleted', target)
