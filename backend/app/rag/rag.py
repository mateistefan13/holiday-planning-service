"""RAG: bundled Wikivoyage corpus, chunking, embeddings, and retrieval with citations."""

from __future__ import annotations

import json
import os
import re

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from backend.app.config.settings import get_settings


# ---- corpus (load + chunk) ----

def load_corpus(path: str | None = None) -> list[dict]:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def iter_chunks(corpus: list[dict], chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    chunks: list[dict] = []
    idx = 0
    for doc in corpus:
        destination = doc["destination"]
        url = doc["url"]
        for section in doc["sections"]:
            heading = section["heading"]
            text = section["text"].replace("\n", " ").strip()
            if not text:
                continue
            if len(text) <= chunk_size:
                chunks.append(
                    {
                        "id": f"{_slug(destination)}-{idx}",
                        "destination": destination,
                        "heading": heading,
                        "url": url,
                        "text": text,
                    }
                )
                idx += 1
                continue
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunks.append(
                    {
                        "id": f"{_slug(destination)}-{idx}",
                        "destination": destination,
                        "heading": heading,
                        "url": url,
                        "text": text[start:end],
                    }
                )
                idx += 1
                if end == len(text):
                    break
                start = end - overlap
    return chunks


# ---- embeddings ----

class LocalEmbedder:
    def __init__(self):
        self._model = ONNXMiniLM_L6_V2()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._model(texts)]


# ---- vector store ----

class VectorStore:
    def __init__(self, embedder, path: str | None = None, collection_name: str = "wikivoyage"):
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=path) if path else chromadb.Client()
        self._collection = self._client.get_or_create_collection(collection_name)

    def add(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {"destination": c["destination"], "heading": c["heading"], "url": c["url"]}
            for c in chunks
        ]
        embeddings = self._embedder.embed(documents)
        self._collection.add(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

    def query(self, query: str, destination: str = "", k: int = 4) -> list[dict]:
        query_embedding = self._embedder.embed([query])[0]
        where = {"destination": destination} if destination else None
        result = self._collection.query(
            query_embeddings=[query_embedding], n_results=k, where=where
        )
        ids = result.get("ids") or [[]]
        documents = result.get("documents") or [[]]
        metadatas = result.get("metadatas") or [[]]
        out: list[dict] = []
        for i, chunk_id in enumerate(ids[0]):
            meta = (metadatas[0][i]) or {} if i < len(metadatas[0]) else {}
            out.append(
                {
                    "id": chunk_id,
                    "text": documents[0][i],
                    "destination": meta.get("destination", ""),
                    "heading": meta.get("heading", ""),
                    "url": meta.get("url", ""),
                }
            )
        return out

    def count(self) -> int:
        return self._collection.count()


# ---- retrieval ----

_ALIASES = {
    "nyc": "New York City",
    "new york": "New York City",
    "newyork": "New York City",
}

_store: VectorStore | None = None
_destinations: list[str] | None = None


def _known_destinations() -> list[str]:
    global _destinations
    if _destinations is None:
        _destinations = [doc["destination"] for doc in load_corpus()]
    return _destinations


def _canonicalize(name: str) -> str:
    key = (name or "").strip().lower()
    if not key:
        return ""
    if key in _ALIASES:
        return _ALIASES[key]
    for destination in _known_destinations():
        if destination.lower() == key:
            return destination
    return ""


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        settings = get_settings()
        store = VectorStore(
            LocalEmbedder(), path=settings.rag_index_dir, collection_name="wikivoyage"
        )
        if store.count() == 0:
            store.add(iter_chunks(load_corpus()))
        _store = store
    return _store


def retrieve(query: str, destination: str = "") -> dict:
    canonical = _canonicalize(destination)
    if destination and not canonical:
        return {
            "found": False,
            "destination_filter": destination,
            "chunks": [],
            "citations": [],
            "note": "unknown destination",
        }

    chunks = _get_store().query(query, destination=canonical, k=4)

    citations: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk["destination"] not in seen:
            seen.add(chunk["destination"])
            citations.append(f"Wikivoyage - {chunk['destination']} ({chunk['url']})")

    return {
        "found": bool(chunks),
        "destination_filter": canonical,
        "chunks": chunks,
        "citations": citations,
    }
