# AgentRAG Operations Dashboard (Phase 8)

- **Model tested:** `allam-2-7b` | **Queries:** `8`
- **E2E Latency:** p50 = `23.696s`, p95 = `37.438s`
- **Tokens / Query (no retry):** `3053.9` | **Error Rate:** `0.0`
- **Peak Process RSS:** `637.11 MB` (query) / `787.27 MB` (200 KB ingest)

## Per-Node Latency
| node         |   p50_s |   p95_s |
|:-------------|--------:|--------:|
| hyde_rewrite |   0.518 |   0.612 |
| retrieve     |   0.714 |   1.305 |
| grade        |   8.438 |  15.557 |
| generate     |   8.493 |  18.698 |
| self_reflect |   4.5   |  16.189 |

## Ingestion Time & Memory by Document Size
|   size_kb |   chunks |   ingest_time_s |   rss_after_mb |   rss_delta_mb |
|----------:|---------:|----------------:|---------------:|---------------:|
|         1 |        3 |          8.1278 |         630.42 |         113.31 |
|        10 |       23 |          0.078  |         681.8  |          51.38 |
|        50 |      115 |          0.3296 |         754.28 |          72.48 |
|       200 |      458 |          1.4039 |         787.27 |          32.98 |

## Concurrency (Locust — 15s runs, Groq Free Tier)
|   concurrent_users |   requests |   failures |   failure_rate |   p50_ms |   p95_ms |   rps |
|-------------------:|-----------:|-----------:|---------------:|---------:|---------:|------:|
|                  5 |          1 |          0 |              0 |     3202 |     3202 |  0.31 |
|                 10 |          2 |          2 |              1 |     6788 |     6788 |  0.29 |
|                 20 |         25 |         25 |              1 |     8700 |     8766 |  1.71 |

## Hugging Face Spaces Free CPU Tier Notes
- Free tier provides **2 vCPU, 16 GB RAM** (ephemeral disk unless persistent storage is attached).
- Peak measured RSS (`~787 MB`) fits comfortably inside 16 GB RAM, and `all-MiniLM-L6-v2` + ChromaDB ingest 200 KB (458 chunks) in `1.40s` after cold model load (`8.13s`).
- **Real bottleneck:** Groq free-tier TPM (`6,000–8,000 TPM`), NOT HF CPU — at 10–20 concurrent users, Groq returns `429 Too Many Requests` (`100%` failure rate without queueing/caching).
