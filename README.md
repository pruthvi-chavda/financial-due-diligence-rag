# Financial Due Diligence RAG

A local-first RAG service for querying corporate financial filings (SEC 10-K reports and annual/quarterly statements) with table-preserving PDF parsing, hybrid Qdrant search, CPU reranking, XML prompt fencing, 4-tier LLM failover, and Ragas evaluation.

### Why Standard RAG Fails on Financial Filings
* Plain PDF loaders (`PyPDFLoader`) flatten multi-column balance sheets, breaking the link between numbers, fiscal years, and units (`₹ crore`, `$ million`).
* Pure dense embeddings miss exact accounting terms, tickers, and period labels (`EBIT`, `FY26`, `Standalone` vs. `Consolidated`).
* Unbounded retrieval without relevance gates or prompt isolation causes confident hallucinations and leaves the pipeline open to prompt injection.

---

## Architecture

### Ingestion (`src/ingestion.py` -> `src/vectorstore.py`)
```text
data/raw/<filing>.pdf
  └─▶ Docling + RapidOCR (table structure enabled, cached in data/processed/)
        ├─ Narrative: Markdown header + recursive split (1000 chars / 150 overlap)
        └─ Tables: 2–3 sentence Groq summary (gpt-oss-20b) stored alongside raw Markdown table
  └─▶ Qdrant Hybrid Collection ("financial_docs") with deterministic UUIDv5 IDs
        ├─ Dense : Ollama nomic-embed-text (768-dim Cosine)
        └─ Sparse: FastEmbed Qdrant/bm25
```

### Query Path (`src/guardrails.py` -> `src/retriever.py` -> `src/rag_chain.py`)
```text
User Query (+ optional source_file filter)
  1. Input Guardrail   ──▶ Blocks len < 3, greetings, and injection regexes (0 LLM tokens)
  2. Hybrid Search     ──▶ Qdrant Dense + BM25 (initial_k=15, metadata.source_file filter)
  3. Rerank            ──▶ BAAI/bge-reranker-base on CPU (top_n=5)
  4. Confidence Gate   ──▶ Refuses if empty or top rerank score < 0.05
  5. Synthesis         ──▶ XML-escaped <context><source id="N"> + <user_query> fencing
  6. 4-Tier Failover   ──▶ groq/gpt-oss-120b -> groq/gpt-oss-20b -> ollama/qwen3.5:4b -> ollama/llama3.2:3b
  7. Response          ──▶ Cited answer ([Source N]), scores, active model + LangSmith trace
```

---

## Ragas Evaluation

Run via `eval/run_ragas.py` against `eval/test_dataset.json` (5 scoped queries across TCS FY26 and NVIDIA FY26 10-K). The script passes full untruncated `page_content` chunks from `retrieve_documents()` so the judge grades against complete tables, not truncated UI previews.

* **Judge setup:** `openai/gpt-oss-20b` on Groq (`temperature=0`, `max_tokens=4096`, `reasoning_effort="low"`, `strictness=1` for Groq's `n=1` limit), Ollama `nomic-embed-text`, sequential (`max_workers=1`) with TPM cooldowns.

| # | Scoped Query (`source_file` filtered) | Faithfulness | Answer Relevancy | Context Precision (No Ref) |
|---|---|---|---|---|
| 1 | TCS consolidated revenue from operations & EBIT margin (FY26) | `1.000` | `0.979` | `0.756` |
| 2 | TCS consolidated YoY revenue growth % (FY26 vs FY25) | `1.000` | `0.960` | `1.000` |
| 3 | NVIDIA total revenue & Data Center revenue (FY26) | `1.000` | `0.989` | `0.750` |
| 4 | Architecture driving NVIDIA Data Center growth (FY26) | `1.000` | `0.946` | `1.000` |
| 5 | % of NVIDIA total revenue from customers outside the US (FY26) | `1.000` | `0.982` | `0.833` |
| **Avg** | **5-Query Reference-Free Smoke Benchmark** | **`1.000`** | **`0.971`** | **`0.868`** |

**Evaluation Caveats:**
* Small 5-query single-document smoke suite, not a full enterprise accuracy audit.
* Reference-free metrics verify grounding against retrieved chunks (`1.000` Faithfulness), not upstream OCR errors or missing footnotes (`ContextRecall` / `FactualCorrectness` require ground-truth answers).
* Evaluating `gpt-oss` generations with `gpt-oss-20b` (`strictness=1`) carries same-family judge bias and does not yet measure abstention rates on unanswerable queries.

---

## Sample Filings

PDFs are gitignored. Place them in `data/raw/` before indexing:

| Filing | Filename | Source |
|---|---|---|
| **NVIDIA FY26 Form 10-K** | `nvidia_10k_fy26.pdf` | [Google Drive PDF](https://drive.google.com/file/d/1q6aHque39_2MM78gzqYEhqSg1nw3VNQE/view?usp=sharing) |
| **TCS FY26 Financial Results** | `tcs_fy26_financials.pdf` | Local file in `data/raw/` or upload via UI/API |

---

## Local Setup

**Prerequisites:** Python 3.11+, Docker Desktop, [Ollama](https://ollama.com/), and a Groq API key.

```bash

python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

```

Start Qdrant and pull local Ollama models:

```bash

# Windows PowerShell (named volume avoids NTFS mount issues)
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 `
  -v qdrant_storage:/qdrant/storage qdrant/qdrant

ollama pull nomic-embed-text
ollama pull qwen3.5:4b
ollama pull llama3.2:3b

```

Create `.env` in the project root: example .env is provided in the repo


Ingest, index, and launch:

```bash

python -m src.ingestion          # Parse PDFs, summarize tables, write chunks JSON
python -m src.vectorstore        # Upsert dense + BM25 vectors into Qdrant

uvicorn api.main:app --reload --port 8000   # API + Swagger at http://localhost:8000/docs
streamlit run ui/app.py                     # UI at http://localhost:8501

#test rag chain

python -m src.rag_chain

# Ragas benchmark

python -m eval.run_ragas

```

---

## Project Layout & Stack

```text
financial-due-diligence-rag/
├── api/main.py             # FastAPI endpoints (/query, /ingest, /documents, /health)
├── ui/app.py               # Streamlit client
├── src/
│   ├── config.py           # Env settings & 4-tier model router
│   ├── ingestion.py        # Docling OCR parser, table summarizer & chunker
│   ├── vectorstore.py      # Qdrant hybrid collection & UUIDv5 upserts
│   ├── retriever.py        # Hybrid search + CPU Cross-Encoder reranking
│   ├── guardrails.py       # Pre-retrieval filters & post-retrieval threshold
│   ├── rag_chain.py        # XML fencing, failover & synthesis pipeline
│   └── schemas.py          # Pydantic v2 contracts
├── eval/                   # test_dataset.json, run_ragas.py, ragas_results.json
└── requirements.txt
```

| Layer | Stack |
|---|---|
| Parsing | Docling, RapidOCR |
| Vector Store | Qdrant (Hybrid Cosine + FastEmbed `Qdrant/bm25`) |
| Embeddings & Rerank | Ollama `nomic-embed-text`, `BAAI/bge-reranker-base` |
| LLMs | Groq (`gpt-oss-120b`, `gpt-oss-20b`), Ollama (`qwen3.5:4b`, `llama3.2:3b`) |
| API, UI & Eval | FastAPI, Pydantic v2, Streamlit, Ragas, LangSmith |

---

## Known Limitations

* **Local-Only Dependencies:** Query embeddings require local Ollama, and `bge-reranker-base` loads PyTorch on CPU (~1.5–2 GB RAM). Cloud deployment needs hosted embeddings, an `ENABLE_OLLAMA_FALLBACK=false` toggle, Qdrant Cloud, and an ONNX reranker (FlashRank).
* **Table-Footnote Split:** Separating tables from narrative text can detach accounting footnotes; Parent-Child chunking is needed to keep surrounding context intact.
* **Single-Pass Retrieval:** Multi-company comparisons and ratio calculations currently rely on manual `source_file` filtering rather than dynamic self-querying routing and a Python calculator tool.
* **Benchmark Scope:** Needs human-verified ground-truth references and unanswerable adversarial queries to track `ContextRecall`, `FactualCorrectness`, and False Answer Rate.