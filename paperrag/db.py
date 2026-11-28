"""SQLite storage: paper metadata, chunk text (with FTS5 keyword index), and embeddings."""
import sqlite3

import numpy as np

from .config import DATA_DIR, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id   TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    authors    TEXT,
    published  TEXT,
    categories TEXT,
    abstract   TEXT,
    pdf_path   TEXT,
    ingested   INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    arxiv_id  TEXT NOT NULL REFERENCES papers(arxiv_id),
    section   TEXT,
    page      INTEGER,
    text      TEXT NOT NULL,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(arxiv_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, section, content='chunks', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, section) VALUES (new.id, new.text, new.section);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, section) VALUES ('delete', old.id, old.text, old.section);
END;
"""


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def to_blob(vec) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def load_embeddings(conn):
    """Return (chunk_ids, normalized matrix) for every embedded chunk."""
    rows = conn.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL").fetchall()
    if not rows:
        return np.array([], dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return ids, mat
