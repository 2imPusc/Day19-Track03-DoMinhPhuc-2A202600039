"""Flat RAG baseline với ChromaDB.

Build phase:
  - Đọc data/raw/*.txt, chunk ~1500 chars (overlap 200).
  - Embed bằng OpenAI text-embedding-3-small.
  - Lưu vào ChromaDB persistent (./chroma_db/).

Query phase:
  - Embed câu hỏi, top-k similarity search (k=5).
  - Stuff context + question → LLM → answer.

Track tokens + latency tương đương GraphRAG để so sánh apples-to-apples.

Lệnh chạy:
  python -m src.flat_rag --build           # Build vector store (1 lần đầu)
  python -m src.flat_rag "Who founded Porsche?"   # Query
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "wiki_porsche"

CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200
TOP_K = 5

ANSWER_PROMPT = """You are a knowledge assistant. Use ONLY the retrieved passages below to answer the question.

If the passages do not contain the answer, say "I don't have enough information in the retrieved passages to answer that."
Do NOT invent facts. Be concise (1-3 sentences).

Retrieved passages:
{context}

Question: {question}

Answer:"""


@dataclass
class FlatRAGResult:
    question: str
    answer: str
    n_context_chunks: int
    tokens_input: int
    tokens_output: int
    latency_s: float
    context: str
    sources: list[str]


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


def get_collection():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set")
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedder = OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
    )
    return chroma.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedder)


def build_index(reset: bool = False) -> None:
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            chroma.delete_collection(COLLECTION_NAME)
            print("Existing collection deleted.")
        except Exception:
            pass

    collection = get_collection()
    files = sorted(RAW_DIR.glob("*.txt"))
    print(f"Indexing {len(files)} pages into ChromaDB ({CHROMA_DIR})")

    n_chunks_total = 0
    for f in tqdm(files, desc="Pages"):
        text = f.read_text(encoding="utf-8")
        page = f.stem
        chunks = chunk_text(text)
        ids = [f"{page}__chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"page": page, "chunk_idx": i} for i in range(len(chunks))]
        if chunks:
            collection.add(ids=ids, documents=chunks, metadatas=metadatas)
            n_chunks_total += len(chunks)

    print(f"Indexed {n_chunks_total} chunks total.")
    print(f"Collection size: {collection.count()}")


class FlatRAG:
    def __init__(self, openai_client: OpenAI, answer_model: str | None = None, top_k: int = TOP_K):
        self.client = openai_client
        self.answer_model = answer_model or os.getenv("OPENAI_ANSWER_MODEL", "gpt-4o-mini")
        self.collection = get_collection()
        self.top_k = top_k

    def retrieve(self, question: str) -> tuple[list[str], list[str]]:
        res = self.collection.query(query_texts=[question], n_results=self.top_k)
        docs = res.get("documents", [[]])[0] or []
        metas = res.get("metadatas", [[]])[0] or []
        sources = [m.get("page", "?") for m in metas]
        return docs, sources

    def answer(self, question: str) -> FlatRAGResult:
        t0 = time.perf_counter()

        docs, sources = self.retrieve(question)
        context = "\n\n---\n\n".join(
            f"[from: {src}]\n{doc}" for doc, src in zip(docs, sources)
        ) if docs else "(no passages retrieved)"

        resp = self.client.chat.completions.create(
            model=self.answer_model,
            messages=[
                {"role": "user", "content": ANSWER_PROMPT.format(context=context, question=question)},
            ],
            temperature=0,
        )
        answer = (resp.choices[0].message.content or "").strip()

        return FlatRAGResult(
            question=question,
            answer=answer,
            n_context_chunks=len(docs),
            tokens_input=resp.usage.prompt_tokens,
            tokens_output=resp.usage.completion_tokens,
            latency_s=round(time.perf_counter() - t0, 2),
            context=context,
            sources=sources,
        )


def main() -> None:
    args = sys.argv[1:]
    if "--build" in args:
        reset = "--reset" in args
        build_index(reset=reset)
        return

    if not args:
        print("Usage:")
        print("  python -m src.flat_rag --build [--reset]    # Build vector store")
        print("  python -m src.flat_rag 'your question?'     # Query")
        return

    question = " ".join(a for a in args if not a.startswith("--"))
    rag = FlatRAG(OpenAI())
    result = rag.answer(question)

    print(f"Q: {result.question}")
    print(f"Sources: {result.sources}")
    print(f"Tokens: {result.tokens_input} in / {result.tokens_output} out")
    print(f"Latency: {result.latency_s}s")
    print(f"\n--- ANSWER ---\n{result.answer}")
    if "--show-context" in args:
        print(f"\n--- CONTEXT ---\n{result.context}")


if __name__ == "__main__":
    main()
