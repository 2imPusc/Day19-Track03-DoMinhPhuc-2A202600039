# Lab Day 19 — GraphRAG với Porsche Supercars Network

Pipeline GraphRAG end-to-end: crawl Wikipedia → trích xuất triples bằng LLM → push vào Neo4j → truy vấn 2-hop → so sánh với Flat RAG (ChromaDB).

**Tech stack:** Python 3.11 · OpenAI API · Neo4j 5 (Docker) · ChromaDB · Wikipedia API

## Cấu trúc thư mục

```text
.
├── config/seed_pages.json     # Danh sách trang Wikipedia cần crawl
├── data/
│   ├── raw/                   # Text Wikipedia thô
│   ├── processed/             # Đã chunk/clean
│   └── triples/               # Triples JSON sau extraction
├── src/
│   ├── crawler.py             # Wikipedia BFS crawler
│   ├── extractor.py           # LLM trích triples
│   ├── graph_builder.py       # Đẩy triples vào Neo4j
│   ├── graphrag.py            # Pipeline GraphRAG (2-hop query)
│   ├── flat_rag.py            # Baseline Flat RAG với ChromaDB
│   └── evaluate.py            # Benchmark 20 câu hỏi
├── benchmark/
│   ├── questions.json         # 20 câu hỏi benchmark
│   └── results.csv            # Kết quả run
├── reports/
│   └── screenshots/           # Ảnh đồ thị Neo4j
├── docker-compose.yml         # Neo4j container
├── requirements.txt
└── .env.example
```

## Setup nhanh

### 1. Tạo venv & cài dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Cấu hình env

```powershell
Copy-Item .env.example .env
# Mở .env, dán OPENAI_API_KEY của bạn
```

### 3. Khởi động Neo4j

```powershell
docker compose up -d
# Đợi ~20s, mở http://localhost:7474
# Đăng nhập: neo4j / graphrag123
```

### 4. Pipeline thực thi

```powershell
python -m src.crawler        # Crawl ~30 trang Wikipedia → data/raw/
python -m src.extractor      # LLM trích triples → data/triples/
python -m src.graph_builder  # Push triples vào Neo4j
python -m src.flat_rag       # Build ChromaDB baseline
python -m src.evaluate       # Chạy 20 câu benchmark, xuất CSV
```

## Chủ đề data

**Porsche Supercars Network** — chọn vì giàu liên kết đa bước:

- **Family tree**: Ferdinand Porsche → Ferry Porsche → Ferdinand Piëch → Wolfgang Porsche
- **Ownership chéo**: Porsche SE ⇄ Volkswagen Group ⇄ Porsche AG
- **Lineage siêu xe**: 917 → 959 → Carrera GT → 918 Spyder → Mission X
- **Racing heritage**: chiến thắng Le Mans qua các đời (917, 956, 962, 919 Hybrid)

Đổi chủ đề chỉ cần sửa `config/seed_pages.json`.
