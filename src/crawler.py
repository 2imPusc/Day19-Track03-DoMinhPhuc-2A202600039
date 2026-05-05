"""Wikipedia BFS crawler.

Đọc seed pages từ config/seed_pages.json, fetch nội dung qua wikipedia-api,
mở rộng theo internal links đến max_depth, lưu .txt vào data/raw/.
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from pathlib import Path

import wikipediaapi
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config" / "seed_pages.json"
RAW_DIR = ROOT / "data" / "raw"
META_FILE = ROOT / "data" / "raw_meta.json"


def slugify(title: str) -> str:
    s = re.sub(r"[^\w\s-]", "", title).strip().lower()
    return re.sub(r"[-\s]+", "_", s)


def load_config() -> dict:
    with CONFIG_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_seeds(config: dict) -> list[str]:
    seeds: list[str] = []
    for group in config["seeds"].values():
        seeds.extend(group)
    return seeds


def crawl(config: dict) -> dict:
    user_agent = os.getenv("WIKI_USER_AGENT", "GraphRAG-Lab/1.0")
    lang = config.get("lang", os.getenv("WIKI_LANG", "en"))
    max_depth = config.get("max_depth", 1)
    max_pages = config.get("max_pages", 60)
    keywords_lower = [k.lower() for k in config.get("depth1_keywords", [])]

    def keep_link(title: str) -> bool:
        # No keywords configured → keep everything (preserves old behavior).
        if not keywords_lower:
            return True
        t = title.lower()
        return any(k in t for k in keywords_lower)

    wiki = wikipediaapi.Wikipedia(user_agent=user_agent, language=lang)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    visited: set[str] = set()
    meta: dict[str, dict] = {}
    queue: deque[tuple[str, int]] = deque((s, 0) for s in collect_seeds(config))

    n_filtered = 0
    n_queued = 0

    pbar = tqdm(total=max_pages, desc="Crawling")
    while queue and len(visited) < max_pages:
        title, depth = queue.popleft()
        if title in visited:
            continue

        page = wiki.page(title)
        if not page.exists():
            tqdm.write(f"  [skip] not found: {title}")
            continue

        canonical = page.title
        if canonical in visited:
            continue
        visited.add(canonical)

        out_path = RAW_DIR / f"{slugify(canonical)}.txt"
        out_path.write_text(page.text, encoding="utf-8")
        meta[canonical] = {
            "url": page.fullurl,
            "depth": depth,
            "file": str(out_path.relative_to(ROOT)),
            "n_chars": len(page.text),
        }
        pbar.update(1)

        if depth < max_depth:
            for linked_title in page.links.keys():
                if not keep_link(linked_title):
                    n_filtered += 1
                    continue
                if linked_title not in visited and len(visited) + len(queue) < max_pages * 2:
                    queue.append((linked_title, depth + 1))
                    n_queued += 1

    pbar.close()
    if keywords_lower:
        tqdm.write(f"\nLink filter: kept {n_queued}, dropped {n_filtered} ({n_filtered/(n_queued+n_filtered)*100:.0f}% noise filtered)")
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    config = load_config()
    print(f"Topic: {config['topic']}")
    print(f"Seeds: {sum(len(v) for v in config['seeds'].values())}, "
          f"max_depth={config.get('max_depth')}, max_pages={config.get('max_pages')}")
    meta = crawl(config)
    print(f"\nDone. Crawled {len(meta)} pages.")
    print(f"Raw text: {RAW_DIR}")
    print(f"Metadata: {META_FILE}")


if __name__ == "__main__":
    main()
