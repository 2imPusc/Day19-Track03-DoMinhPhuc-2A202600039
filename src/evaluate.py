"""Benchmark runner: chạy 20 câu hỏi qua Flat RAG và GraphRAG, lưu CSV để so sánh.

Output:
  benchmark/results.csv   — bảng so sánh chi tiết (cho deliverable mục 3)
  benchmark/results.json  — dump full kèm context (debug)

Auto-grade dùng `expected_keywords` (rough hit/miss).
Final correctness phải đánh giá thủ công cho hallucination.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI
from tqdm import tqdm

from src.flat_rag import FlatRAG
from src.graphrag import GraphRAG

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "benchmark" / "questions.json"
RESULTS_CSV = ROOT / "benchmark" / "results.csv"
RESULTS_JSON = ROOT / "benchmark" / "results.json"


def keyword_hit(answer: str, keywords: list[str]) -> bool:
    """Rough auto-grade: at least 1 expected keyword (case-insensitive substring) appears in answer."""
    if not keywords:
        return False
    a = answer.lower()
    return any(k.lower() in a for k in keywords)


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set")

    questions_data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    questions = questions_data["questions"]
    print(f"Loaded {len(questions)} questions from {QUESTIONS_FILE}")

    # Set up clients
    client = OpenAI()
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "graphrag123")),
    )
    driver.verify_connectivity()

    flat = FlatRAG(client)
    graph = GraphRAG(driver, client)

    rows: list[dict] = []
    sums = {
        "flat_in": 0, "flat_out": 0, "flat_lat": 0.0, "flat_hits": 0,
        "graph_in": 0, "graph_out": 0, "graph_lat": 0.0, "graph_hits": 0,
    }

    for q in tqdm(questions, desc="Benchmark"):
        qid = q["id"]
        question = q["question"]
        keywords = q.get("expected_keywords", [])

        try:
            f_res = flat.answer(question)
        except Exception as e:
            tqdm.write(f"  [Q{qid}] flat_rag error: {e}")
            continue
        try:
            g_res = graph.answer(question)
        except Exception as e:
            tqdm.write(f"  [Q{qid}] graphrag error: {e}")
            continue

        f_hit = keyword_hit(f_res.answer, keywords)
        g_hit = keyword_hit(g_res.answer, keywords)

        sums["flat_in"] += f_res.tokens_input
        sums["flat_out"] += f_res.tokens_output
        sums["flat_lat"] += f_res.latency_s
        sums["flat_hits"] += int(f_hit)

        sums["graph_in"] += g_res.tokens_input
        sums["graph_out"] += g_res.tokens_output
        sums["graph_lat"] += g_res.latency_s
        sums["graph_hits"] += int(g_hit)

        rows.append({
            "id": qid,
            "type": q["type"],
            "question": question,
            "expected": q["expected"],
            "expected_keywords": "|".join(keywords),
            "flat_answer": f_res.answer,
            "flat_keyword_hit": "Y" if f_hit else "N",
            "flat_tokens_in": f_res.tokens_input,
            "flat_tokens_out": f_res.tokens_output,
            "flat_latency_s": f_res.latency_s,
            "flat_sources": "|".join(f_res.sources),
            "graph_answer": g_res.answer,
            "graph_keyword_hit": "Y" if g_hit else "N",
            "graph_matched_entities": "|".join(g_res.matched_entities),
            "graph_n_context_triples": g_res.n_context_triples,
            "graph_tokens_in": g_res.tokens_input,
            "graph_tokens_out": g_res.tokens_output,
            "graph_latency_s": g_res.latency_s,
            "manual_flat_correct": "",
            "manual_graph_correct": "",
            "manual_notes": "",
        })

        tqdm.write(
            f"  Q{qid:>2} [{q['type']:>11}]  Flat:{('Y' if f_hit else 'N')}  Graph:{('Y' if g_hit else 'N')}"
        )

    # Save CSV
    if rows:
        with RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Save JSON (full debug)
    full_dump = {
        "metadata": questions_data.get("metadata", {}),
        "summary": {
            "n_questions": len(rows),
            "flat_keyword_hits": sums["flat_hits"],
            "graph_keyword_hits": sums["graph_hits"],
            "flat_total_tokens": sums["flat_in"] + sums["flat_out"],
            "graph_total_tokens": sums["graph_in"] + sums["graph_out"],
            "flat_avg_latency_s": round(sums["flat_lat"] / len(rows), 2) if rows else 0,
            "graph_avg_latency_s": round(sums["graph_lat"] / len(rows), 2) if rows else 0,
        },
        "rows": rows,
    }
    RESULTS_JSON.write_text(json.dumps(full_dump, indent=2, ensure_ascii=False), encoding="utf-8")

    n = len(rows) or 1
    print(f"\n=== BENCHMARK SUMMARY (n={n}) ===")
    print(f"{'':<28}{'Flat RAG':>12}{'GraphRAG':>12}")
    print(f"{'Keyword-hit accuracy':<28}{sums['flat_hits']:>10}/{n}{sums['graph_hits']:>10}/{n}")
    print(f"{'Total input tokens':<28}{sums['flat_in']:>12,}{sums['graph_in']:>12,}")
    print(f"{'Total output tokens':<28}{sums['flat_out']:>12,}{sums['graph_out']:>12,}")
    print(f"{'Avg latency (s)':<28}{sums['flat_lat']/n:>12.2f}{sums['graph_lat']/n:>12.2f}")

    print(f"\nResults CSV: {RESULTS_CSV}")
    print(f"Full dump:   {RESULTS_JSON}")
    print(f"\nNext: open the CSV, fill columns manual_flat_correct/graph_correct/notes,")
    print(f"      then analyze cases where Flat hallucinates but Graph is correct.")

    driver.close()


if __name__ == "__main__":
    main()
