"""Parse PDFs into section-aware chunks, embed them locally, and store them."""
import re

import pymupdf

from . import config
from .db import connect, to_blob
from .ollama import embed

# Matches headings like "1 Introduction", "3.2 Training Setup", "IV. RESULTS", "Abstract".
HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+[A-Z][A-Za-z0-9 ,:&\-()/]{2,80}"
    r"|Abstract|Introduction|Related Work|Conclusions?|Discussion|Limitations)$"
)
STOP_SECTIONS = re.compile(r"^(?:\d+\.?\s+)?(references|bibliography|acknowledg(e)?ments?)$", re.I)


def parse_pdf(path: str) -> list[tuple[str, int, str]]:
    """Return [(section, page, paragraph_text)], stopping at the references."""
    out, section = [], "Front matter"
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            for block in page.get_text("blocks"):
                text = " ".join(block[4].split())
                if len(text) < 3:
                    continue
                if STOP_SECTIONS.match(text):
                    return out
                if len(text) < 90 and HEADING_RE.match(text):
                    section = text
                    continue
                out.append((section, page_no, text))
    return out


def chunk(paragraphs, size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP_WORDS):
    """Group paragraphs into ~size-word chunks that never cross a section boundary."""
    chunks, words, cur_section, cur_page = [], [], None, None

    def flush():
        if len(words) > 30:
            chunks.append((cur_section, cur_page, " ".join(words)))

    for section, page, text in paragraphs:
        if section != cur_section:
            flush()
            words, cur_section, cur_page = [], section, page
        if not words:
            cur_page = page
        words.extend(text.split())
        while len(words) >= size:
            chunks.append((cur_section, cur_page, " ".join(words[:size])))
            words, cur_page = words[size - overlap:], page
    flush()
    return chunks


def ingest() -> None:
    conn = connect()
    papers = conn.execute("SELECT arxiv_id, title, abstract, pdf_path FROM papers WHERE ingested = 0").fetchall()
    print(f"Ingesting {len(papers)} papers...")

    for i, p in enumerate(papers, start=1):
        try:
            pieces = [("Abstract", 1, p["abstract"])] + chunk(parse_pdf(p["pdf_path"]))
        except Exception as e:
            print(f"  ! could not parse {p['arxiv_id']}: {e}")
            continue

        # Prefix the title so every chunk carries its paper's context into the embedding.
        texts = [f"{p['title']} | {sec}\n{txt}" for sec, _, txt in pieces]
        vectors = []
        for start in range(0, len(texts), config.EMBED_BATCH):
            vectors.extend(embed(texts[start:start + config.EMBED_BATCH]))

        conn.execute("DELETE FROM chunks WHERE arxiv_id = ?", (p["arxiv_id"],))
        conn.executemany(
            "INSERT INTO chunks (arxiv_id, section, page, text, embedding) VALUES (?, ?, ?, ?, ?)",
            [(p["arxiv_id"], sec, pg, txt, to_blob(v)) for (sec, pg, txt), v in zip(pieces, vectors)],
        )
        conn.execute("UPDATE papers SET ingested = 1 WHERE arxiv_id = ?", (p["arxiv_id"],))
        conn.commit()
        print(f"  [{i}/{len(papers)}] {p['arxiv_id']}: {len(pieces)} chunks")

    print("Ingest done.")
