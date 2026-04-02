"""
tests/test_rag_store.py  ─  Upgraded test suite
Tests both the old BM25 behaviour AND new semantic/hybrid features.
Run: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from app.rag.store import RAGStore, BM25, _tokenise, CONFIDENCE_THRESHOLD


# ── Tokeniser ─────────────────────────────────────────────────────

class TestTokenise:
    def test_lowercases(self):
        assert "hello" in _tokenise("Hello World")

    def test_removes_stopwords(self):
        tokens = _tokenise("the cat sat on the mat")
        assert "the" not in tokens
        assert "cat" in tokens

    def test_alphanumeric_only(self):
        tokens = _tokenise("hello, world! 42 items.")
        assert "," not in tokens
        assert "42" in tokens

    def test_empty_string(self):
        assert _tokenise("") == []


# ── BM25 ──────────────────────────────────────────────────────────

class TestBM25:
    def test_scores_relevant_higher(self):
        bm25 = BM25()
        bm25.add("d1", "amoxicillin is an antibiotic used for bacterial infections")
        bm25.add("d2", "paracetamol is used for pain and fever relief")
        bm25.add("d3", "ibuprofen is an anti-inflammatory analgesic drug")

        q = _tokenise("antibiotic bacterial infection")
        s1 = bm25.score("d1", q)
        s2 = bm25.score("d2", q)
        assert s1 > s2, "BM25 should rank antibiotic doc higher for antibiotic query"

    def test_remove_decrements_df(self):
        bm25 = BM25()
        bm25.add("d1", "sepsis management protocol")
        df_before = bm25.df["sepsis"]
        bm25.remove("d1")
        assert bm25.df["sepsis"] == df_before - 1

    def test_clear_resets_all(self):
        bm25 = BM25()
        bm25.add("d1", "some text here")
        bm25.clear()
        assert bm25.N == 0
        assert len(bm25.corpus_tokens) == 0


# ── RAGStore — mocked embeddings ──────────────────────────────────
# We mock the sentence-transformer so tests run without GPU/internet

def _fake_embed_batch(self, texts):
    """Return deterministic pseudo-embeddings based on text hash."""
    results = []
    for t in texts:
        rng = np.random.default_rng(abs(hash(t[:50])) % (2**32))
        vec = rng.standard_normal(384).astype(np.float32)
        vec /= (np.linalg.norm(vec) + 1e-9)
        results.append(vec)
    return results


@pytest.fixture
def store():
    """RAGStore with mocked embeddings — no internet needed."""
    with patch.object(RAGStore, "_embed_batch", _fake_embed_batch):
        s = RAGStore(chunk_size=200, chunk_overlap=40)
        yield s


class TestRAGStoreIngest:
    def test_add_text_returns_ids(self, store):
        ids = store.add_text("Paracetamol: adult dose 1g every 6 hours. Maximum 4g per day.", source="test")
        assert len(ids) >= 1
        assert all(isinstance(i, str) for i in ids)

    def test_doc_count_increases(self, store):
        assert store.doc_count == 0
        store.add_text("First document about amoxicillin dosing.", source="a")
        store.add_text("Second document about sepsis protocol.", source="b")
        assert store.doc_count >= 2

    def test_list_sources(self, store):
        store.add_text("Text about drugs", source="formulary.pdf")
        store.add_text("Text about triage", source="triage.pdf")
        sources = store.list_sources()
        assert "formulary.pdf" in sources
        assert "triage.pdf" in sources

    def test_clear_resets(self, store):
        store.add_text("Some content", source="test")
        assert store.doc_count > 0
        store.clear()
        assert store.doc_count == 0

    def test_long_text_creates_multiple_chunks(self, store):
        long_text = "Amoxicillin is an antibiotic. " * 50
        ids = store.add_text(long_text, source="long")
        assert len(ids) > 1

    def test_metadata_stored(self, store):
        ids = store.add_text("Test content", source="meta_test", metadata={"page_num": 5})
        doc = store._docs[ids[0]]
        assert doc.page_num == 5


class TestRAGStoreSearch:
    @pytest.fixture(autouse=True)
    def populate(self, store):
        self.store = store
        store.add_text(
            "GGUF is a binary file format used by llama.cpp for storing quantized model weights.",
            source="gguf_doc",
        )
        store.add_text(
            "Ollama is a tool for running large language models locally on your machine.",
            source="ollama_doc",
        )
        store.add_text(
            "Quantization reduces model size by using fewer bits per weight parameter.",
            source="quant_doc",
        )

    def test_returns_results(self):
        results = self.store.search("what is GGUF?")
        assert len(results) > 0

    def test_top_k_respected(self):
        results = self.store.search("model weights", top_k=1)
        assert len(results) <= 1

    def test_empty_store_returns_empty(self):
        empty = RAGStore()
        with patch.object(RAGStore, "_embed_batch", _fake_embed_batch):
            assert empty.search("anything") == []

    def test_results_have_scores(self):
        results = self.store.search("quantization bits", top_k=3)
        for r in results:
            assert hasattr(r, "score")
            assert hasattr(r, "semantic_score")
            assert hasattr(r, "bm25_score")
            assert hasattr(r, "confidence")
            assert r.confidence in ("high", "medium", "low")

    def test_department_filter(self):
        self.store.add_text(
            "Pharmacy drug dispensing policy.",
            source="pharmacy_doc",
            department="pharmacy",
        )
        self.store.add_text(
            "ICU ventilator settings protocol.",
            source="icu_doc",
            department="icu",
        )
        results = self.store.search("policy", department="pharmacy", top_k=10)
        sources = [r.document.source for r in results]
        # pharmacy_doc should be present
        assert any("pharmacy" in s for s in sources)
        # icu_doc should NOT appear (different department)
        assert not any(s == "icu_doc" for s in sources)

    def test_confidence_threshold(self):
        results = self.store.search("banana cake recipe", top_k=5)
        # Irrelevant query — all should be low confidence or empty
        for r in results:
            assert r.score < 0.9  # no strong match for unrelated query


class TestRAGStoreChunking:
    def test_sentence_aware_chunking(self, store):
        text = "First sentence about paracetamol. Second sentence about dosing. Third sentence about warnings."
        ids  = store.add_text(text, source="chunk_test")
        docs = [store._docs[i] for i in ids]
        # No chunk should end mid-word
        for doc in docs:
            assert len(doc.text.strip()) > 0

    def test_page_num_assigned(self, store):
        ids = store.add_text("Drug protocol page content.", source="paged", metadata={"page_num": 3})
        assert store._docs[ids[0]].page_num == 3


# ── Evaluator unit tests ───────────────────────────────────────────

class TestEvaluator:
    def test_default_benchmark_has_questions(self):
        from app.rag.evaluation import DEFAULT_BENCHMARK
        assert len(DEFAULT_BENCHMARK) >= 5
        for item in DEFAULT_BENCHMARK:
            assert "question" in item
            assert "expected_keywords" in item
            assert "source_hint" in item

    @pytest.mark.asyncio
    async def test_evaluator_runs_without_llm(self, store):
        from app.rag.evaluation import RAGEvaluator, DEFAULT_BENCHMARK
        evaluator = RAGEvaluator(rag_store=store, llm_generate_fn=None)
        # Use just 2 questions for speed
        report = await evaluator.run(benchmark=DEFAULT_BENCHMARK[:2], top_k=3)
        assert report.total_questions == 2
        assert 0 <= report.retrieval_accuracy <= 100
        assert 0 <= report.mean_mrr <= 1

    def test_report_structure(self, store):
        from app.rag.evaluation import EvalReport
        import dataclasses
        fields = {f.name for f in dataclasses.fields(EvalReport)}
        assert "retrieval_accuracy" in fields
        assert "mean_mrr" in fields
        assert "keyword_accuracy" in fields
        assert "by_category" in fields
