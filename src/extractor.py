"""Trích xuất triples (subject, relation, object) từ text Wikipedia bằng OpenAI LLM.

Đọc data/raw/*.txt, chunk theo paragraph (~2500 chars), gọi LLM mỗi chunk,
aggregate + dedupe per-page, lưu data/triples/{slug}.json. Tổng hợp vào
data/triples/_all.json kèm thống kê token + time + cost (cho deliverable cuối).

Chunks trong cùng 1 page chạy concurrent (semaphore mặc định 8) để tăng tốc 5-7×
so với serial. Pages chạy tuần tự để progress bar dễ đọc và cache an toàn.

Resume-safe: nếu file output đã tồn tại sẽ skip page đó.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TRIPLES_DIR = ROOT / "data" / "triples"
META_FILE = ROOT / "data" / "raw_meta.json"
ALL_TRIPLES_FILE = TRIPLES_DIR / "_all.json"

CHUNK_CHARS = 2500
CHUNK_OVERLAP = 200
CONCURRENT_REQUESTS = 8

# Pricing gpt-4o-mini (USD/1M tokens)
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60

SYSTEM_PROMPT = """You are an information extraction system. Read the passage and extract factual triples (subject, relation, object).

Rules:
- The article's main entity is provided. Most triples should involve it as the subject.
- Use canonical full names (e.g., "Ferdinand Porsche", not "he"; "Porsche 911", not "the 911").
- Relation: UPPER_SNAKE_CASE verb phrase. Prefer common ones: FOUNDED_BY, DESIGNED_BY, MANUFACTURED_BY, SUCCESSOR_OF, PREDECESSOR_OF, EMPLOYED_BY, MEMBER_OF, OWNED_BY, ACQUIRED, BASED_IN, INTRODUCED_IN, RACED_AT, WON, COMPETED_AGAINST, FATHER_OF, SON_OF, CEO_OF, POWERED_BY.
- Skip vague claims, opinions, and pure trivia.
- Each chunk usually yields 5-15 triples — do NOT overproduce.
- Output strict JSON only: {"triples": [{"s": "...", "r": "...", "o": "..."}, ...]}.

Example:
Passage: "The Porsche 911 is a sports car designed by Ferdinand Alexander Porsche and produced by Porsche AG since 1964. It succeeded the Porsche 356 and was powered by a flat-six engine."
Output:
{"triples": [
  {"s": "Porsche 911", "r": "DESIGNED_BY", "o": "Ferdinand Alexander Porsche"},
  {"s": "Porsche 911", "r": "MANUFACTURED_BY", "o": "Porsche AG"},
  {"s": "Porsche 911", "r": "INTRODUCED_IN", "o": "1964"},
  {"s": "Porsche 911", "r": "SUCCESSOR_OF", "o": "Porsche 356"},
  {"s": "Porsche 911", "r": "POWERED_BY", "o": "flat-six engine"}
]}"""


def chunk_text(text: str, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_chars:
            current = (current + "\n\n" + p) if current else p
        else:
            if current:
                chunks.append(current)
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars - overlap):
                    chunks.append(p[i:i + max_chars])
                current = ""
            else:
                current = p
    if current:
        chunks.append(current)
    return chunks


def normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip()


def dedupe(triples: list[dict]) -> list[dict]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict] = []
    for t in triples:
        s = normalize_entity(t.get("s", ""))
        r = normalize_entity(t.get("r", ""))
        o = normalize_entity(t.get("o", ""))
        if not s or not r or not o:
            continue
        key = (s.lower(), r.lower(), o.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({"s": s, "r": r, "o": o})
    return out


async def extract_chunk_async(
    client: AsyncOpenAI,
    model: str,
    chunk: str,
    page_title: str,
    sem: asyncio.Semaphore,
) -> tuple[list[dict], dict]:
    user_msg = f"Article main entity: {page_title}\n\nPassage:\n{chunk}"
    last_err: Exception | None = None

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0,
                )
                content = resp.choices[0].message.content or "{}"
                data = json.loads(content)
                triples = data.get("triples", []) if isinstance(data, dict) else []
                usage = {
                    "input": resp.usage.prompt_tokens,
                    "output": resp.usage.completion_tokens,
                }
                return triples, usage
            except Exception as e:
                last_err = e
                await asyncio.sleep(2 ** attempt)

    tqdm.write(f"  [error] chunk failed for {page_title}: {last_err}")
    return [], {"input": 0, "output": 0}


async def extract_page_async(
    client: AsyncOpenAI,
    model: str,
    page_title: str,
    raw_path: Path,
    sem: asyncio.Semaphore,
) -> dict:
    text = raw_path.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    t0 = time.perf_counter()
    tasks = [extract_chunk_async(client, model, c, page_title, sem) for c in chunks]
    results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - t0

    all_triples: list[dict] = []
    total_in = total_out = 0
    for triples, usage in results:
        all_triples.extend(triples)
        total_in += usage["input"]
        total_out += usage["output"]

    deduped = dedupe(all_triples)
    return {
        "page": page_title,
        "n_chunks": len(chunks),
        "n_triples_raw": len(all_triples),
        "n_triples_deduped": len(deduped),
        "tokens_input": total_in,
        "tokens_output": total_out,
        "elapsed_s": round(elapsed, 2),
        "triples": deduped,
    }


async def amain() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set in .env — copy .env.example to .env and fill it.")

    TRIPLES_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    model = os.getenv("OPENAI_EXTRACT_MODEL", "gpt-4o-mini")
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENT_REQUESTS)

    print(f"Extracting from {len(meta)} pages with model={model}")
    print(f"Chunk size: {CHUNK_CHARS} chars, overlap: {CHUNK_OVERLAP}")
    print(f"Concurrency: {CONCURRENT_REQUESTS} chunks parallel per page")
    print(f"Output: {TRIPLES_DIR}\n")

    g_in = g_out = 0
    g_time = 0.0
    g_triples = 0
    pages_summary: list[dict] = []
    pbar = tqdm(meta.items(), desc="Pages", total=len(meta))

    for page_title, info in pbar:
        slug = Path(info["file"]).stem
        out_path = TRIPLES_DIR / f"{slug}.json"

        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            g_in += cached.get("tokens_input", 0)
            g_out += cached.get("tokens_output", 0)
            g_time += cached.get("elapsed_s", 0)
            g_triples += cached.get("n_triples_deduped", 0)
            pages_summary.append({k: v for k, v in cached.items() if k != "triples"})
            continue

        raw_path = ROOT / info["file"]
        if not raw_path.exists():
            tqdm.write(f"  [skip] missing raw file: {raw_path}")
            continue

        result = await extract_page_async(client, model, page_title, raw_path, sem)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        g_in += result["tokens_input"]
        g_out += result["tokens_output"]
        g_time += result["elapsed_s"]
        g_triples += result["n_triples_deduped"]
        pages_summary.append({k: v for k, v in result.items() if k != "triples"})

        tqdm.write(
            f"  {page_title}: {result['n_triples_deduped']} triples "
            f"({result['n_chunks']} chunks, {result['elapsed_s']:.1f}s, "
            f"{result['tokens_input']+result['tokens_output']} tokens)"
        )

    cost = g_in * PRICE_INPUT_PER_M / 1e6 + g_out * PRICE_OUTPUT_PER_M / 1e6

    summary = {
        "model": model,
        "n_pages": len(pages_summary),
        "concurrency": CONCURRENT_REQUESTS,
        "total_triples_deduped": g_triples,
        "total_input_tokens": g_in,
        "total_output_tokens": g_out,
        "total_elapsed_s": round(g_time, 1),
        "estimated_cost_usd": round(cost, 4),
        "price_assumption": f"${PRICE_INPUT_PER_M}/M input + ${PRICE_OUTPUT_PER_M}/M output ({model})",
        "pages": pages_summary,
    }
    ALL_TRIPLES_FILE.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== SUMMARY ===")
    print(f"Pages processed: {len(pages_summary)}")
    print(f"Total triples (deduped per page): {g_triples}")
    print(f"Tokens: {g_in:,} input + {g_out:,} output")
    print(f"Time: {g_time:.1f}s ({g_time/60:.1f} min)")
    print(f"Estimated cost: ${cost:.4f}")
    print(f"\nSummary: {ALL_TRIPLES_FILE}")


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
