"""Fetch paper metadata and PDFs from the official arXiv API (rate limited)."""
import time

import arxiv
import requests

from . import config
from .db import connect


def crawl(query: str = config.ARXIV_QUERY, max_papers: int = config.MAX_PAPERS) -> None:
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    conn = connect()
    client = arxiv.Client(page_size=100, delay_seconds=config.ARXIV_DELAY_SECONDS, num_retries=5)
    search = arxiv.Search(
        query=query, max_results=max_papers, sort_by=arxiv.SortCriterion.SubmittedDate
    )

    new, skipped = 0, 0
    for result in client.results(search):
        arxiv_id = result.get_short_id().split("v")[0]
        if conn.execute("SELECT 1 FROM papers WHERE arxiv_id = ?", (arxiv_id,)).fetchone():
            skipped += 1
            continue

        filename = f"{arxiv_id.replace('/', '_')}.pdf"
        try:
            pdf_url = result.pdf_url or f"https://arxiv.org/pdf/{arxiv_id}"
            resp = requests.get(pdf_url, timeout=120, headers={"User-Agent": "paperrag/0.1 (local research tool)"})
            resp.raise_for_status()
            (config.PDF_DIR / filename).write_bytes(resp.content)
        except Exception as e:  # network hiccups shouldn't kill the whole crawl
            print(f"  ! PDF download failed for {arxiv_id}: {e}")
            continue

        conn.execute(
            "INSERT INTO papers (arxiv_id, title, authors, published, categories, abstract, pdf_path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                arxiv_id,
                " ".join(result.title.split()),
                ", ".join(a.name for a in result.authors),
                result.published.date().isoformat(),
                ",".join(result.categories),
                " ".join(result.summary.split()),
                str(config.PDF_DIR / filename),
            ),
        )
        conn.commit()
        new += 1
        print(f"  + [{new}] {arxiv_id}  {result.title[:80]}")
        time.sleep(config.ARXIV_DELAY_SECONDS)  # be polite on PDF downloads too

    print(f"Crawl done: {new} new papers, {skipped} already in the database.")
