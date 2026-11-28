"""Build a grounded prompt from retrieved chunks and stream a cited answer from the local LLM."""
import sys

from .ollama import chat_stream
from .retrieve import search

SYSTEM = """You are a research assistant answering questions about academic papers on small language models.
Answer ONLY from the numbered sources provided. Cite sources inline like [1] or [2][4] after each claim.
If the sources do not contain the answer, say so plainly instead of guessing.
Be concise and specific: name methods, models, datasets and numbers when the sources give them."""


def ask(question: str, show_sources: bool = True) -> None:
    hits = search(question)

    context = "\n\n".join(
        f"[{i}] {h['title']} (arXiv:{h['arxiv_id']}, {h['published'][:4]}) — {h['section']}, p.{h['page']}\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    prompt = f"Sources:\n{context}\n\nQuestion: {question}"

    for token in chat_stream(SYSTEM, prompt):
        sys.stdout.write(token)
        sys.stdout.flush()
    print("\n")

    if show_sources:
        print("Sources:")
        for i, h in enumerate(hits, start=1):
            print(f"  [{i}] {h['title'][:90]}")
            print(f"      https://arxiv.org/abs/{h['arxiv_id']}  ·  {h['section'][:50]}, p.{h['page']}")
