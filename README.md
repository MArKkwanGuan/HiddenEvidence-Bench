# FAISS Cell Type + Gene RAG Search

A FAISS-based retrieval pipeline for Cell Type + Gene literature search, supporting multi-channel retrieval (semantic, BM25, lexical co-occurrence, fulltext co-occurrence), evidence reranking, and automated caching.

---

## Features

- **Multi-channel retrieval**: Semantic (FAISS) + BM25 + Lexical co-occurrence + Fulltext co-occurrence
- **Cross-paragraph keyword retrieval**: Paper-level fulltext retrieval concatenates all chunks of the same paper, solving the problem where keywords are scattered across different paragraphs
- **Entity standardization**: Cell type synonym expansion, gene alias expansion, unified normalization of Greek letters / case / hyphens / slashes
- **Evidence extraction**: Automatically extracts the best evidence span where cell type and genes co-occur, with three-level proximity scoring (same sentence / neighboring sentences / distant within chunk)
- **Evidence reranking**: Comprehensive scoring based on gene coverage, cell-gene distance, context, title similarity, and section quality weight
- **API embedding & reranking**: Supports calling embedding and reranker models via OpenAI-compatible API
- **Automatic caching**: BM25 index, inverted indices, normalized texts, and paper fulltexts are automatically serialized to local disk; subsequent loads start in seconds
- **Parallel loading**: FAISS index and Parquet data are loaded via parallel I/O; text normalization runs across CPU cores
- **Target PMCID diagnostics**: Supports hit diagnostics for a specified PMCID, outputting full-corpus matching details

---

## Architecture

```
Input (cell_type, genes, tissue?, species?)
    |
    v
Step 1: Input parsing
    |
    v
Step 2: Entity standardization (cell synonyms, gene alias expansion, text normalization)
    |
    v
Step 3: Strict retrieval ─────────────────────────────────────┐
    |                                                         |
    ├─ Semantic (FAISS) ── strict / relaxed filter            |
    ├─ BM25 (inverted-index accelerated)                      |
    ├─ Lexical co-occurrence (inverted-index filter)          |
    └─ Fulltext co-occurrence (paper-level index)             |
    |                                                         |
    v                                                         |
Reciprocal Rank Fusion (RRF) merges multi-channel results     |
    |                                                         |
    v                                                         |
Step 4: Evidence reranking (evidence span extraction + reranker)
    |                                                         |
    v                                                         |
Step 5: Fallback retrieval (relaxes criteria if results < N)  |
    |                                                         |
    v                                                         |
Step 6: Output diagnosis (exact/strong/partial/weak/negative) |
```

---

## Requirements

```
faiss-cpu  # or faiss-gpu
numpy
pandas
pyarrow
openai
```

Install:

```bash
pip install faiss-cpu numpy pandas pyarrow openai
```

---

## Quick Start

### 1. Prepare Data

You need to prepare two files (not included in this repo):

- `faiss.index` — FAISS vector index built from your document embeddings
- `records.parquet` — Document metadata table with columns:
  - `record_id`, `pmcid`, `pmid`, `text`, `paper_id`, `paper_title`, `doi`, `section`

Place them under a `dataset/` directory or specify paths via CLI.

### 2. Set API Environment (optional)

```bash
export LLM_BASE_URL="https://your-api-endpoint/v1/"
export LLM_MODEL="qwen3-embedding:8b"
export LLM_RERANKER_MODEL="qwen3-reranker:8b"
```

### 3. Run a Single Query

```bash
python faiss_rag_search.py \
  --index_path dataset/faiss.index \
  --records_path dataset/records.parquet \
  --cell_type "macrophages" \
  --genes "TNFα,TGFβ,PDGF" \
  --output result.json
```

### 4. Run Built-in Test Queries

```bash
python faiss_rag_search.py \
  --index_path dataset/faiss.index \
  --records_path dataset/records.parquet \
  --run_tests \
  --log_path test_queries_log.jsonl
```

### 5. Fast Mode

Use smaller candidate pools and skip heavy reranking for faster search:

```bash
python faiss_rag_search.py ... --fast_mode
```

### 6. Disable Reranker

```bash
python faiss_rag_search.py ... --no_reranker
```

---

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--index_path` | `dataset/faiss.index` | Path to FAISS index file |
| `--records_path` | `dataset/records.parquet` | Path to records parquet |
| `--cell_type` | None | Cell type to search |
| `--genes` | None | Comma-separated gene list |
| `--tissue` | None | Optional tissue filter |
| `--species` | None | Optional species filter |
| `--top_k` | 500 | FAISS top-K retrieval |
| `--final_k` | 20 | Number of final results |
| `--embedding_model` | `qwen3-embedding:8b` | Embedding model name |
| `--reranker_model` | `qwen3-reranker:8b` | Reranker model name |
| `--base_url` | `https://uni-api.cstcloud.cn/v1/` | API base URL |
| `--no_reranker` | False | Disable reranker |
| `--fast_mode` | False | Smaller pools, faster search |
| `--fallback_threshold` | 1 | Trigger fallback if results < N |
| `--target_pmcid` | None | Diagnostic target PMCID |
| `--output` | None | Output JSON file path |
| `--run_tests` | False | Run all 17 test queries |
| `--log_path` | `test_queries_log.jsonl` | Test log path |

---

## Programmatic Usage

```python
from faiss_rag_search import FAISSNagWorkflow, APIEmbeddingModel, APIReranker

embedding_model = APIEmbeddingModel(
    base_url="https://your-api-endpoint/v1/",
    model_name="qwen3-embedding:8b",
)

reranker = APIReranker(
    base_url="https://your-api-endpoint/v1/",
    model_name="qwen3-reranker:8b",
)

workflow = FAISSNagWorkflow(
    index_path="dataset/faiss.index",
    records_path="dataset/records.parquet",
    embedding_model=embedding_model,
    reranker=reranker,
    top_k=500,
    final_k=20,
)

results = workflow.search(
    cell_type="macrophages",
    genes=["TNFα", "TGFβ", "PDGF"],
    tissue="lung",
    species="human",
)

for r in results["results"]:
    print(f"Rank {r['rank']}: {r['paper_title']}")
    print(f"  Status: {r['status']}, Confidence: {r['confidence']}")
    print(f"  Evidence: {r['evidence_sentence'][:200]}...")
```

---

## Output Format

```json
{
  "query": {
    "cell_type": "macrophages",
    "genes": ["TNFα", "TGFβ", "PDGF"],
    "tissue": "lung",
    "species": "human"
  },
  "results": [
    {
      "rank": 1,
      "paper_id": "...",
      "paper_title": "...",
      "pmcid": "PMC1234567",
      "matched_genes": ["TNFα", "TGFβ"],
      "evidence_sentence": "Macrophages express TNFα and TGFβ in the lung tissue...",
      "confidence": 0.85,
      "status": "strong_hit",
      "reason": "cell type and multiple target genes co-occur in the same evidence span",
      "gene_coverage": 0.67,
      "evidence_level": 3,
      "evidence_polarity": "positive",
      "retrieval_sources": ["semantic", "bm25", "lexical"],
      "composite_score": 0.92
    }
  ]
}
```

---

## Performance Optimizations

| Optimization | Description |
|-------------|-------------|
| **Parallel I/O** | FAISS index & Parquet data loaded simultaneously via `ThreadPoolExecutor` |
| **Inverted Index** | Token-level inverted index for BM25, lexical, and fulltext retrieval — skips full scans |
| **Multi-process Normalization** | Text normalization runs across CPU cores on first load |
| **Pickle Caching** | BM25, inverted indices, normalized docs, and paper fulltexts cached to `.rag_cache/`; auto-invalidated on `records.parquet` mtime change |
| **Early Termination** | Lexical & fulltext retrieval stop once `max_hits` is reached |

---

## Customization

### Gene Aliases

Edit the `GENE_ALIASES` dict in the source:

```python
GENE_ALIASES = {
    "YourGene": ["YourGene", "YG", "ALIAS1"],
    ...
}
```

### Cell Synonyms

Edit the `CELL_SYNONYMS` dict in the source:

```python
CELL_SYNONYMS = {
    "your cell type": ["synonym1", "synonym2"],
    ...
}
```

### Evidence Terms

Adjust `POSITIVE_EVIDENCE_TERMS` and `NEGATIVE_EVIDENCE_TERMS` to match your domain.

---

## License

MIT
