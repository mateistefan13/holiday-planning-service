"""RAG tests: chunking, metadata filtering, retrieval, citations, abstention."""

import hashlib
import math
import re

from backend.app.rag import rag


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts):
        vecs = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                vector[h] += 1.0
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vecs.append([x / norm for x in vector])
        return vecs


def test_iter_chunks_chunks_long_text():
    docs = [
        {
            "destination": "X",
            "url": "u",
            "sections": [{"heading": "H", "text": "a" * 1500}],
        }
    ]
    chunks = rag.iter_chunks(docs, chunk_size=600, overlap=100)
    assert len(chunks) == 3
    assert all(c["destination"] == "X" for c in chunks)


def test_iter_chunks_keeps_metadata():
    docs = [
        {
            "destination": "Bangkok",
            "url": "https://en.wikivoyage.org/wiki/Bangkok",
            "sections": [{"heading": "Stay safe", "text": "scam advice"}],
        }
    ]
    chunks = rag.iter_chunks(docs)
    assert chunks[0]["destination"] == "Bangkok"
    assert chunks[0]["heading"] == "Stay safe"


def test_store_metadata_filter_no_leakage():
    s = rag.VectorStore(HashEmbedder(), collection_name="test_filter")
    s.add(
        [
            {"id": "b1", "destination": "Bangkok", "heading": "Stay safe", "url": "u", "text": "common scams and traffic in Bangkok"},
            {"id": "t1", "destination": "Tokyo", "heading": "Stay safe", "url": "u", "text": "common scams and traffic in Tokyo"},
        ]
    )
    results = s.query("scams", destination="Bangkok", k=5)
    assert results
    assert all(r["destination"] == "Bangkok" for r in results)


def test_store_retrieves_overlapping_chunk():
    s = rag.VectorStore(HashEmbedder(), collection_name="test_retr")
    s.add(
        [
            {"id": "l1", "destination": "London", "heading": "By plane", "url": "u", "text": "The Heathrow Express runs to Paddington."},
            {"id": "r1", "destination": "Rome", "heading": "See", "url": "u", "text": "The Colosseum is in central Rome."},
        ]
    )
    results = s.query("Heathrow Express to Paddington", destination="London", k=2)
    assert results[0]["id"] == "l1"


def test_retriever_citations_and_filter(monkeypatch):
    s = rag.VectorStore(HashEmbedder(), collection_name="test_retr2")
    s.add(
        [
            {
                "id": "b1",
                "destination": "Bangkok",
                "heading": "Stay safe",
                "url": "https://en.wikivoyage.org/wiki/Bangkok",
                "text": "scam advice in Bangkok",
            }
        ]
    )
    monkeypatch.setattr(rag, "_store", s)
    result = rag.retrieve("safety advice", destination="Bangkok")
    assert result["found"] is True
    assert result["destination_filter"] == "Bangkok"
    assert result["citations"] == ["Wikivoyage - Bangkok (https://en.wikivoyage.org/wiki/Bangkok)"]
    assert all(c["destination"] == "Bangkok" for c in result["chunks"])


def test_retriever_unknown_destination():
    result = rag.retrieve("safety", destination="Atlantis")
    assert result["found"] is False
    assert "unknown destination" in result["note"]


def test_retriever_alias(monkeypatch):
    s = rag.VectorStore(HashEmbedder(), collection_name="test_alias")
    s.add([{"id": "n1", "destination": "New York City", "heading": "", "url": "u", "text": "things to do"}])
    monkeypatch.setattr(rag, "_store", s)
    result = rag.retrieve("things", destination="NYC")
    assert result["destination_filter"] == "New York City"
