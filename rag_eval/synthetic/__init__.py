"""Synthetic corpus and in-memory multi-stage retriever."""
from pathlib import Path
from rag_eval.synthetic.corpus import SYNTHETIC_CORPUS, CorpusDocument
from rag_eval.synthetic.in_memory_retriever import InMemoryRetriever

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures.jsonl"

__all__ = [
    "SYNTHETIC_CORPUS",
    "CorpusDocument",
    "InMemoryRetriever",
    "FIXTURES_PATH",
]
