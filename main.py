"""CLI entry point.

    python main.py crawl [--max 300] [--query "..."]
    python main.py ingest
    python main.py ask "How are small language models distilled from larger ones?"
    python main.py chat [--no-rerank] [--rerank-model NAME] [--rerank-candidates N]
    python main.py stats
"""
import argparse

from paperrag import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Local RAG over arXiv papers on small language models")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_crawl = sub.add_parser("crawl", help="download papers from arXiv")
    p_crawl.add_argument("--max", type=int, default=config.MAX_PAPERS)
    p_crawl.add_argument("--query", default=config.ARXIV_QUERY)

    sub.add_parser("ingest", help="parse, chunk and embed downloaded papers")

    rerank = argparse.ArgumentParser(add_help=False)
    rerank.add_argument("--no-rerank", action="store_true", help="rank by RRF only, skip the cross-encoder")
    rerank.add_argument("--rerank-model", default=config.RERANK_MODEL, help="cross-encoder model name")
    rerank.add_argument("--rerank-candidates", type=int, default=config.RERANK_CANDIDATES,
                        help="how many fused chunks the cross-encoder re-scores")

    p_ask = sub.add_parser("ask", help="ask one question", parents=[rerank])
    p_ask.add_argument("question")

    sub.add_parser("chat", help="ask questions interactively", parents=[rerank])
    sub.add_parser("stats", help="show what is indexed")

    args = parser.parse_args()

    if args.cmd in ("ask", "chat"):
        if args.rerank_candidates < 1:
            parser.error("--rerank-candidates must be at least 1")
        config.RERANK = config.RERANK and not args.no_rerank
        config.RERANK_MODEL = args.rerank_model
        config.RERANK_CANDIDATES = args.rerank_candidates

    if args.cmd == "crawl":
        from paperrag.crawl import crawl
        crawl(args.query, args.max)
    elif args.cmd == "ingest":
        from paperrag.ingest import ingest
        ingest()
    elif args.cmd == "ask":
        from paperrag.answer import ask
        ask(args.question)
    elif args.cmd == "chat":
        from paperrag.answer import ask
        print("Ask about small language models (blank line to quit).")
        while q := input("\n> ").strip():
            ask(q)
    elif args.cmd == "stats":
        from paperrag.db import connect
        conn = connect()
        papers = conn.execute("SELECT COUNT(*), SUM(ingested) FROM papers").fetchone()
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(f"Papers: {papers[0]} downloaded, {papers[1] or 0} ingested. Chunks: {chunks}.")


if __name__ == "__main__":
    main()
