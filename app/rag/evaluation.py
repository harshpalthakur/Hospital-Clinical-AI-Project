"""
evaluation.py
-------------
RAG evaluation helpers for retrieval and answer-quality benchmarking.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


DEFAULT_BENCHMARK: list[dict] = [
    {
        "question": "What is the maximum dose of paracetamol per day for an adult?",
        "expected_keywords": ["4g", "4000mg", "4 g", "4,000"],
        "source_hint": "formulary",
        "category": "dosage",
    },
    {
        "question": "What is the first-line treatment for anaphylaxis?",
        "expected_keywords": ["adrenaline", "epinephrine", "0.5mg", "intramuscular", "IM"],
        "source_hint": "formulary",
        "category": "emergency",
    },
    {
        "question": "What are the WHO 5 moments for hand hygiene?",
        "expected_keywords": ["before", "after", "patient contact", "aseptic", "body fluid"],
        "source_hint": "hand_hygiene",
        "category": "infection_control",
    },
    {
        "question": "What GCS score requires intubation?",
        "expected_keywords": ["8", "below 8", "gcs 8"],
        "source_hint": "icu",
        "category": "icu",
    },
    {
        "question": "What antibiotic is used for community acquired pneumonia?",
        "expected_keywords": ["amoxicillin", "doxycycline"],
        "source_hint": "antibiotic",
        "category": "antibiotics",
    },
    {
        "question": "What are the four triage priority levels?",
        "expected_keywords": ["p1", "p2", "p3", "red", "yellow", "green"],
        "source_hint": "triage",
        "category": "emergency",
    },
    {
        "question": "What is the sepsis 1 hour bundle?",
        "expected_keywords": ["lactate", "blood culture", "antibiotics", "fluids", "vasopressor"],
        "source_hint": "formulary",
        "category": "sepsis",
    },
    {
        "question": "What PPE is required for a patient with tuberculosis?",
        "expected_keywords": ["ffp3", "n95", "airborne", "negative pressure", "gown"],
        "source_hint": "infection_control",
        "category": "infection_control",
    },
    {
        "question": "When is metformin contraindicated?",
        "expected_keywords": ["renal", "egfr", "30", "hepatic", "heart failure"],
        "source_hint": "formulary",
        "category": "diabetes",
    },
    {
        "question": "What is the Parkland formula for burns fluid resuscitation?",
        "expected_keywords": ["4ml", "body weight", "tbsa", "24 hours", "ringer"],
        "source_hint": "triage",
        "category": "emergency",
    },
]


@dataclass
class QuestionResult:
    question: str
    category: str
    retrieved_sources: list[str]
    top_score: float
    answer: str
    hit: bool
    keyword_match: bool
    mrr_score: float
    latency_ms: float
    confidence: str


@dataclass
class EvalReport:
    total_questions: int
    retrieval_accuracy: float
    keyword_accuracy: float
    mean_mrr: float
    avg_latency_ms: float
    avg_top_score: float
    high_confidence: int
    medium_confidence: int
    low_confidence: int
    by_category: dict = field(default_factory=dict)
    results: list = field(default_factory=list)


class RAGEvaluator:
    def __init__(self, rag_store, llm_generate_fn=None):
        self.store = rag_store
        self.generate = llm_generate_fn

    async def run(
        self,
        benchmark: list[dict] = None,
        top_k: int = 5,
        department: str = None,
    ) -> EvalReport:
        benchmark = benchmark or DEFAULT_BENCHMARK
        results = []

        for item in benchmark:
            result = await self._evaluate_one(item, top_k, department)
            results.append(result)
            _print_progress(result)

        return self._compile_report(results)

    async def _evaluate_one(
        self,
        item: dict,
        top_k: int,
        department: Optional[str],
    ) -> QuestionResult:
        question = item["question"]
        t0 = time.perf_counter()

        hits = self.store.search(question, top_k=top_k, department=department)
        latency_ms = (time.perf_counter() - t0) * 1000

        retrieved_sources = [r.document.source for r in hits]
        top_score = hits[0].score if hits else 0.0
        confidence = hits[0].confidence if hits else "low"

        source_hint = item.get("source_hint", "").lower()
        hit = any(source_hint in source.lower() for source in retrieved_sources)

        mrr = 0.0
        for rank, source in enumerate(retrieved_sources, 1):
            if source_hint in source.lower():
                mrr = 1.0 / rank
                break

        answer = ""
        keyword_match = False
        if self.generate and hits:
            context = "\n\n---\n\n".join(
                f"[Source {i + 1}: {result.document.source}]\n{result.document.text}"
                for i, result in enumerate(hits[:3])
            )
            prompt = (
                f"Hospital documents:\n\n{context}\n\n"
                f"Question: {question}\n\nAnswer concisely using only the documents above:"
            )
            try:
                response = await self.generate(
                    prompt=prompt,
                    system="You are a clinical document assistant.",
                )
                answer = response.get("response", "")
                keyword_match = any(
                    keyword.lower() in answer.lower()
                    for keyword in item.get("expected_keywords", [])
                )
            except Exception as exc:
                answer = f"[generation error: {exc}]"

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

    def _compile_report(self, results: list[QuestionResult]) -> EvalReport:
        total = len(results)
        if total == 0:
            return EvalReport(0, 0, 0, 0, 0, 0, 0, 0, 0)

        retrieval_accuracy = sum(result.hit for result in results) / total * 100
        keyword_accuracy = sum(result.keyword_match for result in results) / total * 100
        mean_mrr = sum(result.mrr_score for result in results) / total
        avg_latency_ms = sum(result.latency_ms for result in results) / total
        avg_top_score = sum(result.top_score for result in results) / total
        high_confidence = sum(1 for result in results if result.confidence == "high")
        medium_confidence = sum(1 for result in results if result.confidence == "medium")
        low_confidence = sum(1 for result in results if result.confidence == "low")

        by_category: dict[str, dict] = {}
        for result in results:
            stats = by_category.setdefault(
                result.category,
                {"total": 0, "hits": 0, "kw_hits": 0},
            )
            stats["total"] += 1
            stats["hits"] += int(result.hit)
            stats["kw_hits"] += int(result.keyword_match)

        category_summary = {
            category: {
                "retrieval_accuracy": round(values["hits"] / values["total"] * 100, 1),
                "keyword_accuracy": round(values["kw_hits"] / values["total"] * 100, 1),
                "total": values["total"],
            }
            for category, values in by_category.items()
        }

        return EvalReport(
            total_questions=total,
            retrieval_accuracy=round(retrieval_accuracy, 1),
            keyword_accuracy=round(keyword_accuracy, 1),
            mean_mrr=round(mean_mrr, 4),
            avg_latency_ms=round(avg_latency_ms, 1),
            avg_top_score=round(avg_top_score, 4),
            high_confidence=high_confidence,
            medium_confidence=medium_confidence,
            low_confidence=low_confidence,
            by_category=category_summary,
            results=[asdict(result) for result in results],
        )

    def save_report(self, report: EvalReport, path: str = "eval_report.json"):
        Path(path).write_text(json.dumps(asdict(report), indent=2))
        print(f"\nEvaluation report saved to: {path}")


def _print_progress(result: QuestionResult):
    hit_symbol = "OK" if result.hit else "MISS"
    keyword_symbol = "OK" if result.keyword_match else "WARN"
    print(
        f"  {hit_symbol:4s} [{result.category:20s}] "
        f"score={result.top_score:.3f}  "
        f"mrr={result.mrr_score:.2f}  "
        f"lat={result.latency_ms:5.0f}ms  "
        f"kw={keyword_symbol:4s}  "
        f"conf={result.confidence}"
    )


def print_report(report: EvalReport):
    separator = "=" * 62
    print(f"\n{separator}")
    print("  RAG EVALUATION REPORT")
    print(separator)
    print(f"  Total questions     : {report.total_questions}")
    print(f"  Retrieval accuracy  : {report.retrieval_accuracy:.1f}%")
    print(f"  Keyword accuracy    : {report.keyword_accuracy:.1f}%")
    print(f"  Mean Reciprocal Rank: {report.mean_mrr:.4f}")
    print(f"  Avg latency         : {report.avg_latency_ms:.0f} ms")
    print(f"  Avg top score       : {report.avg_top_score:.4f}")
    print(
        "  Confidence          : "
        f"high={report.high_confidence}  "
        f"medium={report.medium_confidence}  "
        f"low={report.low_confidence}"
    )
    print("\n  By Category:")
    for category, stats in report.by_category.items():
        print(
            f"    {category:22s} "
            f"retrieval={stats['retrieval_accuracy']:5.1f}%  "
            f"keyword={stats['keyword_accuracy']:5.1f}%  "
            f"n={stats['total']}"
        )
    print(separator)
