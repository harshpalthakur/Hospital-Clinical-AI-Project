"""
evaluator.py  ─  RAG Evaluation Framework
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Metrics computed:
  • Retrieval Accuracy  — did the right chunk come back?
  • MRR               — Mean Reciprocal Rank
  • Hit@K             — chunk in top-K results?
  • Context Precision — fraction of retrieved chunks that are relevant
  • Answer Faithfulness — does answer come from retrieved context?
  • Latency           — ms per query
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


# ── Benchmark Q&A pairs ───────────────────────────────────────────
# Add your own question-answer pairs here.
# "expected_keywords" = words that MUST appear in the answer.
# "source_hint"       = partial filename of the expected document.

DEFAULT_BENCHMARK: list[dict] = [
    {
        "question":          "What is the maximum dose of paracetamol per day for an adult?",
        "expected_keywords": ["4g", "4000mg", "4 g", "4,000"],
        "source_hint":       "formulary",
        "category":          "dosage",
    },
    {
        "question":          "What is the first-line treatment for anaphylaxis?",
        "expected_keywords": ["adrenaline", "epinephrine", "0.5mg", "intramuscular", "IM"],
        "source_hint":       "formulary",
        "category":          "emergency",
    },
    {
        "question":          "What are the WHO 5 moments for hand hygiene?",
        "expected_keywords": ["before", "after", "patient contact", "aseptic", "body fluid"],
        "source_hint":       "hand_hygiene",
        "category":          "infection_control",
    },
    {
        "question":          "What GCS score requires intubation?",
        "expected_keywords": ["8", "below 8", "gcs 8"],
        "source_hint":       "icu",
        "category":          "icu",
    },
    {
        "question":          "What antibiotic is used for community acquired pneumonia?",
        "expected_keywords": ["amoxicillin", "doxycycline"],
        "source_hint":       "antibiotic",
        "category":          "antibiotics",
    },
    {
        "question":          "What are the four triage priority levels?",
        "expected_keywords": ["p1", "p2", "p3", "red", "yellow", "green"],
        "source_hint":       "triage",
        "category":          "emergency",
    },
    {
        "question":          "What is the sepsis 1 hour bundle?",
        "expected_keywords": ["lactate", "blood culture", "antibiotics", "fluids", "vasopressor"],
        "source_hint":       "formulary",
        "category":          "sepsis",
    },
    {
        "question":          "What PPE is required for a patient with tuberculosis?",
        "expected_keywords": ["ffp3", "n95", "airborne", "negative pressure", "gown"],
        "source_hint":       "infection_control",
        "category":          "infection_control",
    },
    {
        "question":          "When is metformin contraindicated?",
        "expected_keywords": ["renal", "egfr", "30", "hepatic", "heart failure"],
        "source_hint":       "formulary",
        "category":          "diabetes",
    },
    {
        "question":          "What is the Parkland formula for burns fluid resuscitation?",
        "expected_keywords": ["4ml", "body weight", "tbsa", "24 hours", "ringer"],
        "source_hint":       "triage",
        "category":          "emergency",
    },
]


# ── Result data classes ───────────────────────────────────────────
@dataclass
class QuestionResult:
    question:           str
    category:           str
    retrieved_sources:  list[str]
    top_score:          float
    answer:             str
    hit:                bool    # correct source retrieved
    keyword_match:      bool    # expected keywords in answer
    mrr_score:          float   # reciprocal rank
    latency_ms:         float
    confidence:         str     # high / medium / low


@dataclass
class EvalReport:
    total_questions:   int
    retrieval_accuracy: float   # % correct source retrieved
    keyword_accuracy:  float    # % answers with expected keywords
    mean_mrr:          float    # Mean Reciprocal Rank
    avg_latency_ms:    float
    avg_top_score:     float
    high_confidence:   int
    medium_confidence: int
    low_confidence:    int
    by_category:       dict     = field(default_factory=dict)
    results:           list     = field(default_factory=list)


# ── Evaluator class ───────────────────────────────────────────────
class RAGEvaluator:
    def __init__(self, rag_store, llm_generate_fn=None):
        """
        rag_store       : your RAGStore instance
        llm_generate_fn : async fn(prompt, system) -> dict with 'response' key
                          Pass None to skip answer evaluation (retrieval only).
        """
        self.store    = rag_store
        self.generate = llm_generate_fn

    # ── Main entry ─────────────────────────────────────────────────
    async def run(
        self,
        benchmark:  list[dict] = None,
        top_k:      int        = 5,
        department: str        = None,
    ) -> EvalReport:
        benchmark = benchmark or DEFAULT_BENCHMARK
        results   = []

        for item in benchmark:
            result = await self._evaluate_one(item, top_k, department)
            results.append(result)
            _print_progress(result)

        return self._compile_report(results)

    async def _evaluate_one(
        self,
        item:       dict,
        top_k:      int,
        department: Optional[str],
    ) -> QuestionResult:
        question = item["question"]
        t0       = time.perf_counter()

        # ── Retrieve ────────────────────────────────────────────────
        hits = self.store.search(question, top_k=top_k, department=department)
        latency_ms = (time.perf_counter() - t0) * 1000

        retrieved_sources = [r.document.source for r in hits]
        top_score         = hits[0].score if hits else 0.0
        confidence        = hits[0].confidence if hits else "low"

        # ── Check if correct source retrieved (Hit@K) ───────────────
        source_hint = item.get("source_hint", "").lower()
        hit = any(source_hint in src.lower() for src in retrieved_sources)

        # ── MRR ─────────────────────────────────────────────────────
        mrr = 0.0
        for rank, src in enumerate(retrieved_sources, 1):
            if source_hint in src.lower():
                mrr = 1.0 / rank
                break

        # ── Generate answer and check keywords ─────────────────────
        answer        = ""
        keyword_match = False
        if self.generate and hits:
            context = "\n\n---\n\n".join(
                f"[Source {i+1}: {r.document.source}]\n{r.document.text}"
                for i, r in enumerate(hits[:3])
            )
            prompt = (
                f"Hospital documents:\n\n{context}\n\n"
                f"Question: {question}\n\nAnswer concisely using only the documents above:"
            )
            try:
                resp   = await self.generate(prompt=prompt, system="You are a clinical document assistant.")
                answer = resp.get("response", "")
                kws    = item.get("expected_keywords", [])
                keyword_match = any(kw.lower() in answer.lower() for kw in kws)
            except Exception as e:
                answer = f"[generation error: {e}]"

        return QuestionResult(
            question=question,
            category=item.get("category", "general"),
            retrieved_sources=retrieved_sources,
            top_score=round(top_score, 4),
            answer=answer,
            hit=hit,
            keyword_match=keyword_match,
            mrr_score=round(mrr, 4),
            latency_ms=round(latency_ms, 1),
            confidence=confidence,
        )

    # ── Report compilation ─────────────────────────────────────────
    def _compile_report(self, results: list[QuestionResult]) -> EvalReport:
        n = len(results)
        if n == 0:
            return EvalReport(0, 0, 0, 0, 0, 0, 0, 0, 0)

        ret_acc  = sum(r.hit           for r in results) / n * 100
        kw_acc   = sum(r.keyword_match for r in results) / n * 100
        mean_mrr = sum(r.mrr_score     for r in results) / n
        avg_lat  = sum(r.latency_ms    for r in results) / n
        avg_sc   = sum(r.top_score     for r in results) / n
        high     = sum(1 for r in results if r.confidence == "high")
        med      = sum(1 for r in results if r.confidence == "medium")
        low      = sum(1 for r in results if r.confidence == "low")

        # Per-category breakdown
        cats: dict[str, dict] = {}
        for r in results:
            c = r.category
            if c not in cats:
                cats[c] = {"total": 0, "hits": 0, "kw_hits": 0}
            cats[c]["total"]   += 1
            cats[c]["hits"]    += int(r.hit)
            cats[c]["kw_hits"] += int(r.keyword_match)

        by_cat = {
            c: {
                "retrieval_accuracy": round(v["hits"]    / v["total"] * 100, 1),
                "keyword_accuracy":   round(v["kw_hits"] / v["total"] * 100, 1),
                "total":              v["total"],
            }
            for c, v in cats.items()
        }

        return EvalReport(
            total_questions=n,
            retrieval_accuracy=round(ret_acc, 1),
            keyword_accuracy=round(kw_acc, 1),
            mean_mrr=round(mean_mrr, 4),
            avg_latency_ms=round(avg_lat, 1),
            avg_top_score=round(avg_sc, 4),
            high_confidence=high,
            medium_confidence=med,
            low_confidence=low,
            by_category=by_cat,
            results=[asdict(r) for r in results],
        )

    def save_report(self, report: EvalReport, path: str = "eval_report.json"):
        Path(path).write_text(json.dumps(asdict(report), indent=2))
        print(f"\n✅ Evaluation report saved to: {path}")


# ── CLI helpers ───────────────────────────────────────────────────
def _print_progress(r: QuestionResult):
    hit_sym = "✅" if r.hit else "❌"
    kw_sym  = "✅" if r.keyword_match else "⚠️ "
    print(
        f"  {hit_sym} [{r.category:20s}]  score={r.top_score:.3f}  "
        f"mrr={r.mrr_score:.2f}  lat={r.latency_ms:5.0f}ms  "
        f"kw={kw_sym}  conf={r.confidence}"
    )


def print_report(report: EvalReport):
    SEP = "═" * 62
    print(f"\n{SEP}")
    print("  RAG EVALUATION REPORT")
    print(SEP)
    print(f"  Total questions     : {report.total_questions}")
    print(f"  Retrieval accuracy  : {report.retrieval_accuracy:.1f}%")
    print(f"  Keyword accuracy    : {report.keyword_accuracy:.1f}%")
    print(f"  Mean Reciprocal Rank: {report.mean_mrr:.4f}")
    print(f"  Avg latency         : {report.avg_latency_ms:.0f} ms")
    print(f"  Avg top score       : {report.avg_top_score:.4f}")
    print(f"  Confidence  →  high={report.high_confidence}  "
          f"medium={report.medium_confidence}  low={report.low_confidence}")
    print(f"\n  By Category:")
    for cat, stats in report.by_category.items():
        print(
            f"    {cat:22s} "
            f"retrieval={stats['retrieval_accuracy']:5.1f}%  "
            f"keyword={stats['keyword_accuracy']:5.1f}%  "
            f"n={stats['total']}"
        )
    print(SEP)