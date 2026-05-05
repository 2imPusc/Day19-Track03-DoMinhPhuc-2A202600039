"""Đẩy triples đã trích xuất vào Neo4j.

Đọc tất cả file data/triples/*.json (trừ _all.json), gộp triples, normalize entity nhẹ,
push vào Neo4j với schema:

  (:Entity {name})-[:RELATION {type, source_page}]->(:Entity {name})

Lệnh chạy:
  - Trước khi chạy lần đầu: đảm bảo docker compose up -d (Neo4j healthy).
  - python -m src.graph_builder              # giữ data cũ, MERGE thêm
  - python -m src.graph_builder --reset      # xóa toàn bộ rồi push lại
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
TRIPLES_DIR = ROOT / "data" / "triples"


def normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip()


def normalize_relation(rel: str) -> str:
    """Make relation a clean Cypher-friendly UPPER_SNAKE_CASE label."""
    r = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel)).strip("_").upper()
    return r or "RELATED_TO"


def load_all_triples() -> list[dict]:
    """Returns list of {s, r, o, source_page} from all per-page JSON files."""
    files = [f for f in TRIPLES_DIR.glob("*.json") if f.name != "_all.json"]
    triples: list[dict] = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        page = data.get("page", f.stem)
        for t in data.get("triples", []):
            s = normalize_entity(t.get("s", ""))
            r = normalize_relation(t.get("r", ""))
            o = normalize_entity(t.get("o", ""))
            if s and r and o:
                triples.append({"s": s, "r": r, "o": o, "source_page": page})
    return triples


def dedupe_global(triples: list[dict]) -> list[dict]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict] = []
    for t in triples:
        key = (t["s"].lower(), t["r"], t["o"].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def reset_graph(driver) -> None:
    with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
        s.run("MATCH (n) DETACH DELETE n")


def ensure_constraints(driver) -> None:
    with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
        s.run("CREATE CONSTRAINT entity_name IF NOT EXISTS "
              "FOR (e:Entity) REQUIRE e.name IS UNIQUE")


def push_triples(driver, triples: list[dict], batch_size: int = 500) -> None:
    cypher = """
    UNWIND $batch AS row
    MERGE (s:Entity {name: row.s})
    MERGE (o:Entity {name: row.o})
    MERGE (s)-[r:RELATION {type: row.r}]->(o)
    ON CREATE SET r.source_pages = [row.source_page]
    ON MATCH SET r.source_pages =
        CASE WHEN row.source_page IN r.source_pages
             THEN r.source_pages
             ELSE r.source_pages + row.source_page END
    """
    db = os.getenv("NEO4J_DATABASE", "neo4j")
    with driver.session(database=db) as s:
        for i in tqdm(range(0, len(triples), batch_size), desc="Pushing batches"):
            batch = triples[i:i + batch_size]
            s.run(cypher, batch=batch)


def graph_stats(driver) -> dict:
    db = os.getenv("NEO4J_DATABASE", "neo4j")
    with driver.session(database=db) as s:
        n_nodes = s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        n_rels = s.run("MATCH ()-[r:RELATION]->() RETURN count(r) AS c").single()["c"]
        top_hubs = s.run(
            "MATCH (e:Entity) "
            "RETURN e.name AS name, "
            "  size([(e)--() | 1]) AS degree "
            "ORDER BY degree DESC LIMIT 10"
        ).data()
        top_relations = s.run(
            "MATCH ()-[r:RELATION]->() "
            "RETURN r.type AS rel, count(*) AS c "
            "ORDER BY c DESC LIMIT 10"
        ).data()
    return {
        "n_nodes": n_nodes,
        "n_relationships": n_rels,
        "top_hubs": top_hubs,
        "top_relations": top_relations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Wipe graph before pushing")
    args = parser.parse_args()

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    pwd = os.getenv("NEO4J_PASSWORD", "graphrag123")

    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    driver.verify_connectivity()
    print(f"Connected: {uri}")

    triples = load_all_triples()
    print(f"Loaded {len(triples)} triples from {TRIPLES_DIR}")
    triples = dedupe_global(triples)
    print(f"After global dedupe: {len(triples)} triples")

    if args.reset:
        print("Resetting graph (DETACH DELETE all)...")
        reset_graph(driver)

    ensure_constraints(driver)
    push_triples(driver, triples)

    stats = graph_stats(driver)
    print(f"\n=== GRAPH STATS ===")
    print(f"Nodes (Entity): {stats['n_nodes']}")
    print(f"Relationships:  {stats['n_relationships']}")
    print(f"\nTop 10 hubs by degree:")
    for h in stats["top_hubs"]:
        print(f"  {h['degree']:>4}  {h['name']}")
    print(f"\nTop 10 relations:")
    for r in stats["top_relations"]:
        print(f"  {r['c']:>4}  {r['rel']}")

    driver.close()
    print("\nDone. Open Neo4j Browser (http://localhost:7474) to explore.")
    print("  Quick cypher: MATCH (e:Entity {name: 'Porsche 911'})-[r]-(n) RETURN e, r, n LIMIT 50")


if __name__ == "__main__":
    main()
