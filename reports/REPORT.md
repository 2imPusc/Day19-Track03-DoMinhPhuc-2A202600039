# BÁO CÁO LAB DAY 19 — GraphRAG với Porsche Supercars Network

**Sinh viên:** Đỗ Minh Phúc — **MSSV:** 2A202600039
**Track:** 03 — GraphRAG and Knowledge Graphs
**Ngày:** 2026-05-05

---

## TÓM TẮT NHANH

| Hạng mục                                 | Kết quả                                                 |
| ---------------------------------------- | ------------------------------------------------------- |
| **Domain**                               | Porsche Supercars Network — 80 trang Wikipedia EN       |
| **Knowledge Graph**                      | **5,127 entity** · **6,108 relationship** trong Neo4j 5 |
| **GraphRAG accuracy**                    | **16/20 (80%)** trên benchmark 20 câu                   |
| **Flat RAG accuracy**                    | **14/20 (70%)** baseline                                |
| **Tổng chi phí pipeline**                | **~$0.23** (gpt-4o-mini + text-embedding-3-small)       |
| **Win critical (Flat fail + Graph win)** | 3 case (Q8, Q15, Q18)                                   |

GraphRAG vượt Flat RAG **+14% accuracy** cho cái giá **3.2× chi phí query** và **1.65× latency**, mạnh nhất ở câu hỏi multi-entity và cross-document reasoning.

---

## 1. KIẾN TRÚC PIPELINE

```
                         ┌───────────────────────┐
                         │  Wikipedia EN (BFS    │
                         │  + keyword filter)    │
                         └──────────┬────────────┘
                                    │ 80 trang text
                                    ▼
   ┌────────────────────────────────────────────────────────┐
   │  Extractor (gpt-4o-mini, async concurrency 8)          │
   │  Chunk 2500 chars → JSON triples (s, r, o)             │
   └──────────────────────────┬─────────────────────────────┘
                              │ 6,180 triples
                ┌─────────────┴──────────────┐
                ▼                            ▼
   ┌────────────────────────┐   ┌──────────────────────────┐
   │  Graph Builder         │   │  Flat RAG indexer        │
   │  → Neo4j 5 (Docker)    │   │  → ChromaDB local         │
   │  5127 N · 6108 R       │   │  1210 chunks (1500 chars) │
   └───────────┬────────────┘   └────────────┬─────────────┘
               │                              │
               ▼                              ▼
   ┌────────────────────────┐   ┌──────────────────────────┐
   │  GraphRAG              │   │  Flat RAG                │
   │  ① Entity extract     │   │  ① Embed query           │
   │  ② Find node           │   │  ② Top-5 chunks          │
   │  ③ 1-hop+2-hop subgraph│   │  ③ Stuff context         │
   │  ④ Textualize          │   │  ④ Generate              │
   │  ⑤ Generate            │   │                          │
   └────────────────────────┘   └──────────────────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │  Evaluate (20 câu)    │
                  │  → CSV + token + time │
                  └───────────────────────┘
```

**Tech stack:** Python 3.11 · OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`) · Neo4j 5 Community (Docker) · ChromaDB · Wikipedia API · async/await

---

## 2. DỮ LIỆU (BƯỚC 1: INDEXING — Phần thu thập)

### 2.1. Chủ đề và lý do chọn

**Porsche Supercars Network** — chọn vì giàu liên kết đa bước phù hợp test 2-hop reasoning:

- **Cây phả hệ Porsche-Piëch**: Ferdinand Porsche → Ferry Porsche → Ferdinand Piëch → Wolfgang Porsche
- **Sở hữu chéo**: Porsche SE ⇄ Volkswagen Group ⇄ Porsche AG
- **Lineage siêu xe**: 917 → 959 → Carrera GT → 918 Spyder → Mission X
- **Racing heritage**: chuỗi chiến thắng Le Mans qua các đời (917, 956, 962, 919 Hybrid)

### 2.2. Crawler

Implementation tại [src/crawler.py](../src/crawler.py).

- **BFS** trên đồ thị link Wikipedia bắt đầu từ 46 seed
- **Keyword filter** cho depth-1 (15 từ khóa: `Porsche`, `Mezger`, `Piëch`, `Le Mans`, `Zuffenhausen`, `Weissach`, `Targa Florio`, `Carrera Panamericana`, `Group C`, `Flat-six`, `Flat-twelve`, `FIA World Endurance`, `IMSA`, `Nürburgring`, `RUF`)
- Filter rate: **99%** noise dropped (10,174 link bị reject, chỉ 119 link giữ)

| Metric                   | Value     |
| ------------------------ | --------- |
| Seed pages               | 46        |
| Trang crawl được         | **80**    |
| Depth-0 (seed direct)    | 41        |
| Depth-1 (filtered 1-hop) | 39        |
| Tổng characters          | 1,204,620 |

**Co-mention density** (trang nào nhắc trang nào): 491 cặp / 6320 cặp khả thi = **7.8%** (lower bound — alias miss làm con số thực cao hơn). Hub structure khỏe:

```
Porsche               75/79  ← super-hub
Porsche 911           36/79
24 Hours of Le Mans   30/79
Nürburgring           27/79  ← hub mới từ depth-1
Ferdinand Porsche     22/79
Ferrari               21/79
```

---

## 3. TRÍCH XUẤT TRIPLES (BƯỚC 1, tiếp)

Implementation tại [src/extractor.py](../src/extractor.py).

### 3.1. Prompt design

System prompt yêu cầu LLM:

- Extract triples `(subject, relation, object)` về **entity chính** của trang
- Use canonical names (không dùng đại từ)
- Relation: `UPPER_SNAKE_CASE` (ví dụ: `FOUNDED_BY`, `DESIGNED_BY`, `SUCCESSOR_OF`, `RACED_AT`, `WON`)
- Output strict JSON
- Có 1 example về Porsche 911 để nudge model

### 3.2. Performance

- **Async concurrency = 8** chunks song song trong cùng 1 page (semaphore)
- Wall-clock thực tế ~15 phút cho 80 trang (giảm từ ~2h serial)
- **Resume-safe**: cache per-page

### 3.3. Số liệu (deliverable mục 4 — phần build)

| Metric                         | Value              |
| ------------------------------ | ------------------ |
| Pages                          | 80                 |
| Total chunks processed         | ~510               |
| Total triples (per-page dedup) | **6,180**          |
| Total triples (global dedup)   | **6,108**          |
| Unique entities                | **5,127**          |
| Input tokens                   | 599,451            |
| Output tokens                  | 192,428            |
| Total tokens                   | **791,879**        |
| **Chi phí extraction**         | **$0.2054**        |
| Time (CPU-seconds)             | 1,946s = 32.4 phút |

### 3.4. Top 10 relations sau dedup

```
547  POWERED_BY       ← engine specs
392  INTRODUCED_IN    ← model years
372  WON              ← racing victories
215  MANUFACTURED_BY
208  INCLUDES         ⚠ noise (từ List of Porsche engines)
195  RACED_AT
127  SUCCESSOR_OF     ← gold cho 2-hop lineage
113  DESIGNED_BY
 89  COMPETED_AGAINST
 86  OWNED_BY
```

Diversity tốt — 15+ relation types đúng domain. Có một ít noise (`INCLUDES` từ list pages) nhưng không ảnh hưởng nhiều.

---

## 4. XÂY DỰNG ĐỒ THỊ (BƯỚC 2: GRAPH CONSTRUCTION)

Implementation tại [src/graph_builder.py](../src/graph_builder.py).

### 4.1. Schema Neo4j

```cypher
(:Entity {name: "Porsche 911"})
  -[:RELATION {type: "DESIGNED_BY", source_pages: ["Porsche 911", ...]}]->
(:Entity {name: "Ferdinand Alexander Porsche"})
```

- Entity unique constraint trên `name`
- Relation type lưu trong **property** (không phải trong relationship label) để đơn giản schema và tránh explode label space
- Mỗi relationship lưu danh sách `source_pages` (trang nguồn) cho traceability

### 4.2. Stats sau khi push

| Metric            | Value                                                                       |
| ----------------- | --------------------------------------------------------------------------- |
| Nodes (Entity)    | **5,127**                                                                   |
| Relationships     | **6,108**                                                                   |
| Top hub by degree | Porsche (464), Porsche 911 (233), Nürburgring (204), Volkswagen Group (165) |
| Push time         | ~2s với batch_size=500                                                      |

### 4.3. Trực quan hóa

Screenshot Neo4j Browser quanh các hub Porsche:

![Knowledge Graph trong Neo4j](screenshots/image.png)

Cypher query đã dùng:

```cypher
// Subgraph quanh Porsche 911
MATCH (e:Entity {name: "Porsche 911"})-[r]-(n)
RETURN e, r, n LIMIT 50

// Family tree Porsche-Piëch
MATCH path = (a:Entity)-[:RELATION*1..2]-(b:Entity)
WHERE a.name IN ["Ferdinand Porsche", "Ferry Porsche",
                 "Ferdinand Piëch", "Wolfgang Porsche"]
RETURN path LIMIT 100
```

---

## 5. GRAPHRAG PIPELINE (BƯỚC 3: QUERYING)

Implementation tại [src/graphrag.py](../src/graphrag.py).

### 5.1. 5 bước

1. **Entity extraction từ câu hỏi** — gọi LLM nhỏ (`gpt-4o-mini`) với prompt yêu cầu trích **proper nouns**, skip abstract terms.
2. **Match node** — exact match → case-insensitive → fuzzy substring (ưu tiên node có degree cao nhất).
3. **2-hop subgraph** với **1-hop priority**:
   - Query 1-hop trước (luôn ưu tiên trong context).
   - Fill 2-hop cho đến `max_context_triples=200`.
4. **Textualize** mỗi triple thành dòng `(s) -[r]-> (o)`.
5. **Generate** answer bằng `gpt-4o-mini`, prompt cho phép partial answer.

### 5.2. Quyết định thiết kế quan trọng

**Vấn đề ban đầu:** Run #1 chỉ 7/20. Nguyên nhân: `LIMIT 80` quá nhỏ cho hub entity như "Porsche" (464 edges). Triple `(Porsche, FOUNDED_BY, Ferdinand Porsche)` rơi ngoài context → LLM trả "I don't know".

**Fix:**

- Tăng limit từ 80 → 200
- Rewrite Cypher query: 1-hop **luôn** trong context, 2-hop fill phần còn lại
- Relax answer prompt — cho phép partial answer

**Sau fix #1:** GraphRAG nhảy lên 16/20.

**Fix A (entity extraction prompt):** Thêm rules + 6 example để LLM tránh extract abstract terms như "competitors", "supercar title", "members". Quality match cleaner; accuracy giữ ở 16/20.

---

## 6. FLAT RAG BASELINE

Implementation tại [src/flat_rag.py](../src/flat_rag.py).

| Param                | Value                               |
| -------------------- | ----------------------------------- |
| Chunk size           | 1500 chars (overlap 200)            |
| Embedding model      | `text-embedding-3-small` (1536-dim) |
| Vector store         | ChromaDB persistent (./chroma_db/)  |
| Total chunks indexed | 1,210                               |
| Top-k retrieval      | 5                                   |
| Embedding cost       | **~$0.003** (1 lần build)           |

---

## 7. BENCHMARK 20 CÂU HỎI (BƯỚC 4: SO SÁNH VÀ ĐÁNH GIÁ)

### 7.1. Bộ câu hỏi

20 câu phân bố:

- **6 câu 1-hop** (lookup đơn giản)
- **8 câu 2-hop** (multi-step reasoning)
- **6 câu multi-entity** (aggregate / list / lineage)

Implementation evaluator: [src/evaluate.py](../src/evaluate.py). Câu hỏi đầy đủ tại [benchmark/questions.json](../benchmark/questions.json).

### 7.2. Kết quả tổng

|                             | Flat RAG        | GraphRAG        |
| --------------------------- | --------------- | --------------- | --- |
| **Keyword-hit accuracy**    | **14/20 (70%)** | **16/20 (80%)** |
| Total input tokens (20 câu) | 31,154          | 106,608         |
| Total output tokens         | 510             | 710             |
| Total tokens                | 31,664          | 107,318         |
| Chi phí 20 câu              | $0.0050         | $0.0164         |     |
| Avg latency                 | **1.49s**       | 2.46s           |
| Avg context size            | 5 chunks        | 200 triples     |

### 7.3. Bảng chi tiết 20 câu

| Q      | Type      | Flat | Graph | Note                                                                                                             |
| ------ | --------- | ---- | ----- | ---------------------------------------------------------------------------------------------------------------- |
| 1      | 1-hop     | ✅   | ✅    | Both correct                                                                                                     |
| 2      | 1-hop     | ✅   | ✅    | Both correct                                                                                                     |
| 3      | 1-hop     | ✅   | ✅    | Both correct                                                                                                     |
| 4      | 1-hop     | ✅   | ✅    | Both correct                                                                                                     |
| 5      | 1-hop     | ✅   | ✅    | Both correct                                                                                                     |
| 6      | 1-hop     | ❌   | ❌    | Cả 2 trả `Porsche 356` thay vì `Porsche 64` — vấn đề data                                                        |
| 7      | 2-hop     | ✅   | ✅    | Ferdinand Piëch → Volkswagen Group                                                                               |
| **8**  | **2-hop** | ❌   | ✅    | **Graph WIN — 918 Spyder kế tục Carrera GT**                                                                     |
| 9      | 2-hop     | ✅   | ✅    | Father of Ferry Porsche                                                                                          |
| 10     | 2-hop     | ❌   | ❌    | Cả 2 trả `Porsche 356` — expected là `754 T7` (data ưu tiên 356)                                                 |
| 11     | 2-hop     | ✅   | ✅    | 919 Hybrid 3 wins consecutive                                                                                    |
| 12     | 2-hop     | ✅   | ✅    | Wolfgang's grandfather                                                                                           |
| 13     | 2-hop     | ✅   | ✅    | 918 Spyder hybrid                                                                                                |
| 14     | 2-hop     | ✅   | ✅    | Porsche SE ⇄ VW Group                                                                                            |
| **15** | **multi** | ❌   | ✅    | **Graph WIN — list 3 racing prototypes**                                                                         |
| 16     | multi     | ✅   | ✅    | VW Group brands (Graph liệt kê đầy đủ hơn: Audi, Bentley, Bugatti, Ducati, Lamborghini, SEAT, Škoda, Traton, VW) |
| 17     | multi     | ✅   | ✅    | 911 generations                                                                                                  |
| **18** | **multi** | ❌   | ✅    | **Graph WIN — engineers Porsche racing**                                                                         |
| **19** | **multi** | ✅   | ❌    | Flat WIN — Porsche-Piëch family members                                                                          |
| 20     | multi     | ❌   | ❌    | Cả 2 fail — entity `Porsche` 1-hop không có `COMPETED_AGAINST` đến Ferrari/Lamborghini                           |

**Net:** GraphRAG +2 case (3 thắng - 1 thua).

### 7.4. 3 trường hợp Flat RAG ảo giác / từ chối, GraphRAG trả lời đúng (deliverable mục 3 — yêu cầu chính)

#### Q8 — _"Which Porsche hypercar succeeded the Carrera GT as the brand's flagship halo car?"_

|              | Trả lời                                                                                                                                                           |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Expected     | Porsche 918 Spyder                                                                                                                                                |
| **Flat RAG** | "I don't have enough information in the retrieved passages to answer that."                                                                                       |
| **GraphRAG** | ✅ "The Porsche 918 Spyder succeeded the Carrera GT as the brand's flagship halo car."                                                                            |
| **Lý do**    | Top-5 chunks Flat RAG retrieval không lấy được đoạn nói "succession" trực tiếp. Graph có triple `(Porsche 918 Spyder, SUCCESSOR_OF, Porsche Carrera GT)` rõ ràng. |

#### Q15 — _"Name three Porsche racing prototypes that competed at the 24 Hours of Le Mans."_

|              | Trả lời                                                                                                                                                                                                                       |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Expected     | 3 in {917, 935, 956, 962, RS Spyder, 919 Hybrid}                                                                                                                                                                              |
| **Flat RAG** | "I don't have enough information in the retrieved passages to answer that."                                                                                                                                                   |
| **GraphRAG** | ✅ "Three Porsche racing prototypes that competed at the 24 Hours of Le Mans are the Porsche 917, Porsche 956, and Porsche 919 Hybrid."                                                                                       |
| **Lý do**    | Câu hỏi yêu cầu**aggregate** thông tin từ nhiều page — Flat RAG top-5 không cover đa entity. Graph match được 3 entities (917, 956, 919 Hybrid) → 589 triples context → có triple `RACED_AT 24 Hours of Le Mans` cho từng xe. |

#### Q18 — _"Name notable engineers in Porsche's racing history."_

|              | Trả lời                                                                                                                                                |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Expected     | Hans Mezger, Norbert Singer, Ferdinand Piëch                                                                                                           |
| **Flat RAG** | "I don't have enough information in the retrieved passages to answer that."                                                                            |
| **GraphRAG** | ✅ "Notable engineers in Porsche's racing history include Ferdinand Porsche, who founded the company, and Hans Mezger, who was employed by Porsche..." |
| **Lý do**    | Tương tự Q15 — Flat RAG không tìm được passage tổng hợp về engineers. Graph match `Porsche                                                             |

**Common pattern:** GraphRAG thắng ở câu **multi-entity / aggregate** vì graph có khả năng kết nối các entity nằm trên các page khác nhau, trong khi Flat RAG bị giới hạn bởi top-k chunks không cover được multi-entity.

### 7.5. Trường hợp GraphRAG fail — Q19

#### Q19 — _"Who are the members of the Porsche-Piëch family mentioned in this corpus?"_

|               | Trả lời                                                                                                                                                                                                                                                              |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Expected      | Ferdinand Porsche, Ferry Porsche, Ferdinand Piëch, Wolfgang Porsche, Anton Piëch, Louise Piëch...                                                                                                                                                                    |
| **Flat RAG**  | ✅ "Ferdinand Alexander Porsche, his children Ferdinand Oliver, Kai Alexander, Mark Philipp; Gerhard Porsche..."                                                                                                                                                     |
| **GraphRAG**  | ❌ "I don't have enough information in the knowledge graph to answer that."                                                                                                                                                                                          |
| **Lý do gốc** | Page Wikipedia "Porsche-Piëch family" mô tả văn xuôi → Extractor LLM không tạo triple `(Person, MEMBER_OF, Family)` rõ ràng, mà tạo `FATHER_OF`/`SON_OF` ở từng cá nhân. Graph node "Porsche-Piëch family" có 165 triples nhưng không có direct membership relation. |

**Insight:** Đây không phải lỗi entity matching mà là **relation phrasing mismatch** trong giai đoạn extraction. Fix sẽ cần re-extract với prompt explicit về membership.

---

## 8. PHÂN TÍCH CHI PHÍ (DELIVERABLE MỤC 4)

### 8.1. Chi phí xây dựng đồ thị (one-time build)

| Giai đoạn                                      | Tokens (in+out) | Chi phí     | Time (wall-clock)               |
| ---------------------------------------------- | --------------- | ----------- | ------------------------------- |
| Crawling 80 trang Wikipedia                    | —               | $0          | ~3.5 phút                       |
| **Extraction (gpt-4o-mini)**                   | **791,879**     | **$0.2054** | ~15 phút (async, concurrency=8) |
| Embedding 1210 chunks (text-embedding-3-small) | ~150,000        | ~$0.003     | ~2.5 phút                       |
| Push Neo4j                                     | —               | $0          | ~2 giây                         |
| **Tổng build phase**                           |                 | **~$0.21**  | **~21 phút**                    |

### 8.2. Chi phí query 20 câu benchmark

|           | Total tokens | Cost / 20 câu | Cost per query | Avg latency |
| --------- | ------------ | ------------- | -------------- | ----------- | --- |
| Flat RAG  | 31,664       | **$0.0050**   | $0.00025       | **1.49s**   |     |
| GraphRAG  | 107,318      | **$0.0164**   | $0.00082       | 2.46s       |     |
| **Tỉ lệ** | 3.4×         | 3.3×          | 3.3×           | 1.65×       |

### 8.3. Chi phí dự kiến nếu scale lên production

Giả định 10,000 câu/ngày:

|          | $/ngày     | $/tháng        |     |
| -------- | ---------- | -------------- | --- |
| Flat RAG | $2.50      | $75            |     |
| GraphRAG | $8.20      | $246           |     |
| Chênh    | $5.70/ngày | **$171/tháng** |     |

### 8.4. Insight chi phí

1. **Build phase cost (~$0.21) là one-time** — sau đó dùng được mãi nếu corpus không thay đổi nhiều.
2. **Query cost: GraphRAG 3.3× đắt hơn** — chủ yếu vì context lớn hơn (200 triples ≈ 5000 tokens vs 5 chunks ≈ 1500 tokens).
3. **Latency 1.65× chậm hơn** — chủ yếu do thêm 1 LLM call để extract entities từ question + 2 Cypher queries.
4. **Để cải thiện cost**: có thể giảm `max_context_triples` xuống 100 cho câu 1-hop đơn giản (adaptive context size).

---

## 9. INSIGHTS & LIMITATIONS

### 9.1. Ưu điểm GraphRAG (đã quan sát)

✅ **Multi-entity reasoning**: thắng ở Q15 (3 prototypes), Q18 (engineers), Q16 (VW brands — chi tiết hơn Flat).

✅ **Cross-document aggregation**: graph kết nối các entity bất kể chúng nằm page nào — Flat RAG bị giới hạn bởi top-k.

✅ **Traceability**: mỗi relationship có `source_pages` → có thể trace ngược lại văn bản gốc.

✅ **Predictable answers**: graph có cấu trúc rõ → ít hallucination ngẫu nhiên hơn Flat RAG.

### 9.2. Hạn chế quan sát được

❌ **Phụ thuộc chất lượng extraction**: Q19 fail vì extractor không tạo `MEMBER_OF` triples. Re-extract với prompt cải thiện sẽ giải quyết.

❌ **Hub entity issue**: nếu entity là super-hub (Porsche với 464 edges), 200 triples context vẫn có thể không cover đủ nếu câu hỏi cần relation cụ thể. Cần **relation-aware retrieval** (lọc theo loại relation câu hỏi cần).

❌ **Container nodes**: page kiểu "List of Porsche engines" hay "Porsche-Piëch family" có nhiều mention nhưng ít triple meaningful — fail khi câu hỏi yêu cầu enumerate members.

❌ **Entity resolution chưa hoàn hảo**: "Ferdinand Porsche" và "Ferdinand Porsche Sr." là 2 node khác nhau trong graph. Cần entity coreference resolution.

❌ **Chi phí 3.3× cao hơn Flat RAG** — đáng giá khi câu hỏi khó, lãng phí khi câu hỏi đơn giản. Production nên có **router** quyết định khi nào dùng Graph vs Flat.

### 9.3. Hướng cải thiện trong tương lai

1. **Re-extract với prompt explicit**: yêu cầu LLM tạo triple `MEMBER_OF`, `RELATED_TO_FAMILY` cho các page về group/family.
2. **Relation-aware retrieval**: phân tích câu hỏi → xác định loại relation cần (`OWNED_BY`, `FOUNDED_BY`, `COMPETED_AGAINST`...) → filter triples theo relation đó.
3. **Hybrid Flat + Graph**: stuff cả top-3 chunks Flat **và** 100 triples Graph → kết hợp lợi thế cả 2.
4. **Adaptive context size**: 100 triples cho câu 1-hop, 300 triples cho multi-entity.
5. **LLM-as-judge thay keyword auto-grade**: keyword match là rough metric — Q2 expected "1964" nhưng Graph trả "1963" (đúng năm unveiling) — keyword check cho `1963` nên hit, nhưng nếu expected chỉ ghi "1964" sẽ miss.
6. **Entity resolution / coreference**: gộp "Ferdinand Porsche" + "Ferdinand Porsche Sr." thành 1 node.

---

## 10. KẾT LUẬN

Pipeline GraphRAG đã được xây dựng end-to-end và đánh giá nghiêm ngặt trên 20 câu hỏi benchmark thuộc domain Porsche Supercars Network. **GraphRAG đạt 16/20 (80%) so với 14/20 (70%) của Flat RAG baseline**, với 3 case rõ rệt mà Flat RAG ảo giác hoặc từ chối nhưng GraphRAG trả lời đúng (Q8, Q15, Q18) — đáp ứng yêu cầu deliverable mục 3.

**Trade-off rõ ràng**: GraphRAG đổi **3.3× chi phí query** + **1.65× latency** để lấy **+14% accuracy** + khả năng multi-entity reasoning vượt trội. Trong production, lựa chọn nên dựa vào loại câu hỏi: **Flat RAG cho fact lookup đơn giản, GraphRAG cho câu hỏi cần kết hợp nhiều fact xuyên page**.

Pipeline build chỉ tốn **~$0.21** một lần — chi phí cực thấp cho domain knowledge graph có 5,127 entities + 6,108 relationships. Đây chứng tỏ GraphRAG là một kỹ thuật **affordable và practical** cho production với sự hỗ trợ của LLM mạnh + giá rẻ như `gpt-4o-mini`.

Hạn chế lớn nhất là **chất lượng triples extraction** — vốn quyết định toàn bộ chất lượng graph downstream. Q19 fail là minh chứng: lỗi tạo triples kiểu container/membership ở giai đoạn extraction lan truyền xuống. Hướng cải thiện chính trong tương lai là **prompt engineering tốt hơn cho extraction** + **relation-aware retrieval** + **entity coreference resolution**.

---

## PHỤ LỤC: HƯỚNG DẪN CHẠY LẠI

```powershell
# 1. Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env  # rồi điền OPENAI_API_KEY

# 2. Khởi động Neo4j
docker compose up -d

# 3. Pipeline
python -m src.crawler              # ~3 phút (Wikipedia)
python -m src.extractor            # ~15 phút (~$0.21)
python -m src.graph_builder --reset    # ~5 giây
python -m src.flat_rag --build         # ~3 phút (~$0.003)
python -m src.evaluate                 # ~2 phút (~$0.02)

# Output:
#   data/triples/_all.json     ← extraction stats (token + cost)
#   benchmark/results.csv      ← bảng so sánh 20 câu
#   benchmark/results.json     ← full dump kèm context
```

**Repository structure:**

```text
.
├── config/seed_pages.json     # 46 seeds + filter keywords
├── data/
│   ├── raw/                   # 80 file Wikipedia text
│   ├── triples/               # 80 file JSON + _all.json
│   └── raw_meta.json
├── src/
│   ├── crawler.py             # Wikipedia BFS + filter
│   ├── extractor.py           # async LLM triples
│   ├── graph_builder.py       # push → Neo4j
│   ├── graphrag.py            # 5-step pipeline
│   ├── flat_rag.py            # ChromaDB baseline
│   └── evaluate.py            # benchmark runner
├── benchmark/
│   ├── questions.json         # 20 câu
│   ├── results.csv            # output bảng so sánh
│   └── results.json           # output full dump
├── reports/
│   ├── REPORT.md              # file này
│   └── screenshots/image.png  # Neo4j Browser
├── docker-compose.yml         # Neo4j 5
├── requirements.txt
├── .env.example
└── README.md
```
