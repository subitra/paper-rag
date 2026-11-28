"""Hybrid retrieval: vector similarity + BM25 keyword search, fused with Reciprocal Rank Fusion,
then optionally reranked with a cross-encoder."""
import re
import sys
from functools import lru_cache

import numpy as np

from . import config
from .db import connect, load_embeddings
from .ollama import embed


def _fts_query(question: str) -> str:
    # Quote each term so punctuation in the question can't break FTS5 syntax.
    terms = [t for t in re.findall(r"[A-Za-z0-9\-]{3,}", question)]
    return " OR ".join(f'"{t}"' for t in terms)


@lru_cache(maxsize=1)
def _reranker():
    """Load the cross-encoder once per process (chat mode reuses it). None if unavailable."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("[rerank] sentence-transformers not installed; using RRF order only.", file=sys.stderr)
        return None
    return CrossEncoder(config.RERANK_MODEL)


def _rerank(question: str, rows: list[dict]) -> list[dict]:
    model = _reranker() if config.RERANK else None
    if model is None or not rows:
        return rows
    pairs = [(question, f"{r['title']}. {r['section']}\n{r['text']}") for r in rows]
    scores = model.predict(pairs, show_progress_bar=False)
    for r, s in zip(rows, scores):
        r["rerank_score"] = float(s)
    return sorted(rows, key=lambda r: r["rerank_score"], reverse=True)


def search(question: str, k: int = config.FINAL_CHUNKS) -> list[dict]:
    conn = connect()
    ids, mat = load_embeddings(conn)
    if len(ids) == 0:
        raise SystemExit("The index is empty. Run `python main.py crawl` and `python main.py ingest` first.")

    # Vector ranking
    q = np.asarray(embed([question], kind="query")[0], dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-9
    scores = mat @ q
    vec_rank = ids[np.argsort(-scores)[: config.VECTOR_CANDIDATES]].tolist()

    # Keyword ranking (bm25: lower is better in SQLite)
    kw_rank = []
    fts = _fts_query(question)
    if fts:
        kw_rank = [r[0] for r in conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (fts, config.KEYWORD_CANDIDATES),
        )]

    # Reciprocal Rank Fusion
    fused: dict[int, float] = {}
    for ranking in (vec_rank, kw_rank):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)

    # Fetch the top fused candidates (wider pool when reranking)
    pool = config.RERANK_CANDIDATES if config.RERANK else len(fused)
    candidates = []
    for cid in sorted(fused, key=fused.get, reverse=True)[: max(pool, k)]:
        row = conn.execute(
            "SELECT c.id, c.arxiv_id, c.section, c.page, c.text, p.title, p.published "
            "FROM chunks c JOIN papers p USING (arxiv_id) WHERE c.id = ?", (cid,)
        ).fetchone()
        candidates.append({**dict(row), "score": fused[cid]})

    candidates = _rerank(question, candidates)

    # Take the best chunks, capping how many come from any one paper
    results, per_paper = [], {}
    for row in candidates:
        if per_paper.get(row["arxiv_id"], 0) >= config.MAX_CHUNKS_PER_PAPER:
            continue
        per_paper[row["arxiv_id"]] = per_paper.get(row["arxiv_id"], 0) + 1
        results.append(row)
        if len(results) >= k:
            break
    return results
