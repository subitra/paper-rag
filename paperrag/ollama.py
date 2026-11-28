"""Minimal client for the local Ollama server (embeddings + chat)."""
import json

import requests

from .config import EMBED_MODEL, LLM_CONTEXT, LLM_MODEL, OLLAMA_URL


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    # nomic-embed-text expects task prefixes for best retrieval quality.
    prefix = "search_query: " if kind == "query" else "search_document: "
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [prefix + t for t in texts], "truncate": True},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def chat_stream(system: str, user: str):
    """Yield the answer token by token."""
    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
            "think": False,
            "options": {"num_ctx": LLM_CONTEXT, "temperature": 0.2},
        },
        stream=True,
        timeout=900,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            yield msg.get("message", {}).get("content", "")
            if msg.get("done"):
                break
