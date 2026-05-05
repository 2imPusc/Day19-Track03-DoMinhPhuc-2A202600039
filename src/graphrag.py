"""GraphRAG: trả lời câu hỏi bằng 2-hop traversal trên Neo4j.

Pipeline:
  1. Trích entity chính trong câu hỏi (1 LLM call nhỏ).
  2. Match entity vào graph: exact → case-insensitive → fuzzy contains.
  3. Lấy subgraph 1-2 hops từ entity đó (Cypher path query).
  4. Textualize subgraph thành các dòng "(s) -[r]-> (o)".
  5. Gọi LLM với context + question → answer.

Track tokens (input/output) và latency cho mỗi câu để phục vụ benchmark.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from openai import OpenAI

load_dotenv()


ENTITY_EXTRACT_PROMPT = """Extract the most important named entities from the question.

Rules:
- Prefer CONCRETE PROPER NOUNS only: specific brand names, product names, person names, place names (e.g., "Porsche", "Ferdinand Porsche", "Le Mans", "Volkswagen Group").
- SKIP abstract / descriptive / generic words: "competitors", "supercar", "title", "members", "engineers", "history", "brand", "models", "cars", "company".
- For comparative or aggregate questions ("competitors of X", "members of X family", "engineers at X"), the entity to extract is X — NOT the comparison/aggregate word.
- Use canonical full names (e.g., "Porsche 911" not "the 911").
- Return AT MOST 3 entities. Skip stop words.

Return strict JSON: {"entities": ["entity1", "entity2"]}

Examples:
Q: "Who founded Porsche?" → {"entities": ["Porsche"]}
Q: "Who are Porsche's main supercar competitors?" → {"entities": ["Porsche"]}
Q: "Name notable engineers in Porsche's racing history." → {"entities": ["Porsche"]}
Q: "List members of the Porsche-Piëch family." → {"entities": ["Porsche-Piëch family", "Porsche"]}
Q: "Compare the Porsche 911 to the Ferrari F40." → {"entities": ["Porsche 911", "Ferrari F40"]}
Q: "How many Le Mans wins did the 919 Hybrid achieve?" → {"entities": ["Porsche 919 Hybrid", "24 Hours of Le Mans"]}"""

ANSWER_PROMPT = """You are a knowledge assistant. Use the graph context below to answer the question.

The context is a list of factual triples extracted from a knowledge base. Reason over them to find the answer — multiple triples may need to be combined.

Only say "I don't have enough information in the knowledge graph to answer that." if NONE of the triples are relevant. If the context contains partial information, give the partial answer (do not refuse).

Be concise (1-3 sentences). Do NOT invent facts beyond the context.

Graph context (triples in subject-relation-object form):
{context}

Question: {question}

Answer:"""


@dataclass
class GraphRAGResult:
    question: str
    answer: str
    matched_entities: list[str]
    n_context_triples: int
    tokens_input: int
    tokens_output: int
    latency_s: float
    context: str


class GraphRAG:
    def __init__(
        self,
        driver: Driver,
        openai_client: OpenAI,
        answer_model: str | None = None,
        extract_model: str | None = None,
        max_context_triples: int = 200,
    ):
        self.driver = driver
        self.client = openai_client
        self.answer_model = answer_model or os.getenv("OPENAI_ANSWER_MODEL", "gpt-4o-mini")
        self.extract_model = extract_model or os.getenv("OPENAI_EXTRACT_MODEL", "gpt-4o-mini")
        self.max_context_triples = max_context_triples
        self.db = os.getenv("NEO4J_DATABASE", "neo4j")

    # ------------- Step 1: extract entities from question -------------
    def extract_entities(self, question: str) -> tuple[list[str], int, int]:
        resp = self.client.chat.completions.create(
            model=self.extract_model,
            messages=[
                {"role": "system", "content": ENTITY_EXTRACT_PROMPT},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        content = resp.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
            ents = data.get("entities", []) if isinstance(data, dict) else []
        except json.JSONDecodeError:
            ents = []
        return ents, resp.usage.prompt_tokens, resp.usage.completion_tokens

    # ------------- Step 2: match entity to graph node -------------
    def find_node(self, name: str) -> str | None:
        with self.driver.session(database=self.db) as s:
            row = s.run(
                "MATCH (e:Entity {name: $name}) RETURN e.name AS n", name=name
            ).single()
            if row:
                return row["n"]

            row = s.run(
                "MATCH (e:Entity) WHERE toLower(e.name) = toLower($name) "
                "RETURN e.name AS n LIMIT 1",
                name=name,
            ).single()
            if row:
                return row["n"]

            row = s.run(
                "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($name) "
                "RETURN e.name AS n, size([(e)--() | 1]) AS deg "
                "ORDER BY deg DESC LIMIT 1",
                name=name,
            ).single()
            return row["n"] if row else None

    # ------------- Step 3: 2-hop subgraph (1-hop priority, then fill 2-hop) -------------
    def get_subgraph(self, entity: str) -> list[dict]:
        cypher_1hop = (
            "MATCH (start:Entity {name: $name})-[r:RELATION]-(other:Entity) "
            "RETURN DISTINCT startNode(r).name AS s, r.type AS r, endNode(r).name AS o"
        )
        cypher_2hop = (
            "MATCH (start:Entity {name: $name})-[:RELATION]-(:Entity)-[r:RELATION]-(other:Entity) "
            "WHERE other <> start "
            "RETURN DISTINCT startNode(r).name AS s, r.type AS r, endNode(r).name AS o"
        )
        with self.driver.session(database=self.db) as s:
            hop1 = s.run(cypher_1hop, name=entity).data()
            hop1_keys = {(t["s"], t["r"], t["o"]) for t in hop1}

            remaining = max(0, self.max_context_triples - len(hop1))
            hop2: list[dict] = []
            if remaining > 0:
                hop2_all = s.run(cypher_2hop, name=entity).data()
                for t in hop2_all:
                    key = (t["s"], t["r"], t["o"])
                    if key in hop1_keys:
                        continue
                    hop2.append(t)
                    if len(hop2) >= remaining:
                        break

        # Cap 1-hop too if it alone exceeds budget (rare for non-hub entities)
        return hop1[: self.max_context_triples] + hop2

    # ------------- Step 4: textualize -------------
    @staticmethod
    def textualize(triples: list[dict]) -> str:
        if not triples:
            return "(no relevant triples found in graph)"
        lines = [f"({t['s']}) -[{t['r']}]-> ({t['o']})" for t in triples]
        return "\n".join(lines)

    # ------------- Step 5: generate answer -------------
    def answer(self, question: str) -> GraphRAGResult:
        t0 = time.perf_counter()
        total_in = total_out = 0

        # Step 1: extract
        entities, in1, out1 = self.extract_entities(question)
        total_in += in1
        total_out += out1

        # Step 2: match each entity → graph nodes
        matched: list[str] = []
        for e in entities:
            node = self.find_node(e)
            if node and node not in matched:
                matched.append(node)

        # Step 3: collect 2-hop subgraph from all matched (dedupe triples)
        all_triples: list[dict] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for node in matched:
            for t in self.get_subgraph(node):
                key = (t["s"], t["r"], t["o"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_triples.append(t)

        # Step 4: textualize
        context = self.textualize(all_triples)

        # Step 5: generate answer
        resp = self.client.chat.completions.create(
            model=self.answer_model,
            messages=[
                {"role": "user", "content": ANSWER_PROMPT.format(context=context, question=question)},
            ],
            temperature=0,
        )
        answer = (resp.choices[0].message.content or "").strip()
        total_in += resp.usage.prompt_tokens
        total_out += resp.usage.completion_tokens

        return GraphRAGResult(
            question=question,
            answer=answer,
            matched_entities=matched,
            n_context_triples=len(all_triples),
            tokens_input=total_in,
            tokens_output=total_out,
            latency_s=round(time.perf_counter() - t0, 2),
            context=context,
        )


def _connect() -> tuple[Driver, OpenAI]:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set")
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "graphrag123")),
    )
    driver.verify_connectivity()
    return driver, OpenAI()


def main() -> None:
    """Quick interactive smoke test: python -m src.graphrag 'Who founded Porsche?'"""
    import sys

    driver, client = _connect()
    rag = GraphRAG(driver, client)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "Who founded Porsche?"

    result = rag.answer(question)
    print(f"Q: {result.question}")
    print(f"Matched entities: {result.matched_entities}")
    print(f"Context triples: {result.n_context_triples}")
    print(f"Tokens: {result.tokens_input} in / {result.tokens_output} out")
    print(f"Latency: {result.latency_s}s")
    print(f"\n--- ANSWER ---\n{result.answer}")
    if "--show-context" in sys.argv:
        print(f"\n--- CONTEXT ---\n{result.context}")
    driver.close()


if __name__ == "__main__":
    main()
