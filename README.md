# paperrag: local RAG over arXiv papers on small language models

Everything runs locally with open-source models: arXiv API → PyMuPDF parsing → `nomic-embed-text`
embeddings (Ollama) → SQLite (vectors + FTS5 keyword index) → hybrid search with Reciprocal Rank Fusion → cross-encoder rerank
→ `qwen3.5:4b` (Ollama) writes an answer with citations.

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- About 8 GB of free RAM for the default 4B model (no GPU needed)

## Setup
```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

## Use
```bash
python main.py crawl --max 300   # download papers (~3 s each, arXiv rate limit)
python main.py ingest            # parse, chunk and embed new papers
python main.py ask "What distillation methods are used to train small language models?"
python main.py chat              # interactive questions
python main.py stats             # what's indexed
```
Re-running `crawl` and `ingest` only processes new papers. Papers and the index are stored in `data/`.

## Configuration
Topic, chunk sizes and retrieval settings are in `paperrag/config.py`.
Models and the Ollama address can be overridden with environment variables:

| Variable | Default |
|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` |
| `PAPERRAG_LLM_MODEL` | `qwen3.5:4b` |
| `PAPERRAG_EMBED_MODEL` | `nomic-embed-text` |
| `PAPERRAG_LLM_CONTEXT` | `8192` |
| `PAPERRAG_RERANK` | `1` (set `0` to turn reranking off) |
| `PAPERRAG_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `PAPERRAG_RERANK_CANDIDATES` | `20` |

`ask` and `chat` also accept `--no-rerank`, `--rerank-model NAME` and `--rerank-candidates N`,
which override the variables above for that run.

If you change the embedding model, delete `data/papers.db` and re-run `ingest`, since old and new vectors can't be compared.

## Layout
| File | Role |
|---|---|
| `paperrag/crawl.py` | arXiv API search + PDF download, metadata into SQLite |
| `paperrag/ingest.py` | section-aware chunking (skips references), embeddings |
| `paperrag/retrieve.py` | vector + BM25 search, Reciprocal Rank Fusion, cross-encoder rerank, per-paper cap |
| `paperrag/answer.py` | grounded prompt, streamed answer with `[n]` citations |
