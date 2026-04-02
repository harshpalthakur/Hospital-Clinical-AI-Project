#!/usr/bin/env python3
"""
scripts/evaluate_rag.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Standalone script to benchmark your RAG pipeline.
Loads your documents, runs 10 clinical questions,
prints metrics and saves a JSON report.

Usage:
  # Retrieval-only (no LLM needed, fast)
  python scripts/evaluate_rag.py

  # Full evaluation (LLM must be running)
  python scripts/evaluate_rag.py --with-llm

  # Save report to file
  python scripts/evaluate_rag.py --output results/eval_report.json

  # Test with custom questions
  python scripts/evaluate_rag.py --questions my_questions.json
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


async def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG pipeline accuracy and latency."
    )
    parser.add_argument(
        "--with-llm", action="store_true",
        help="Also evaluate answer quality (requires Ollama running)",
    )
    parser.add_argument(
        "--output", type=str, default="eval_report.json",
        help="Path to save JSON report",
    )
    parser.add_argument(
        "--questions", type=str, default=None,
        help="Path to custom questions JSON file",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of chunks to retrieve per question",
    )
    args = parser.parse_args()

    print("\n" + "═" * 62)
    print("  Hospital AI — RAG Evaluation Benchmark")
    print("═" * 62)

    # ── Initialise RAG store ────────────────────────────────────────
    print("\n  Loading database and building index…")
    from app.db.database      import init_db
    from app.rag.store        import rag_store
    from app.rag.evaluation   import RAGEvaluator, print_report, DEFAULT_BENCHMARK

    init_db()
    rag_store.load_from_db()

    if rag_store.doc_count == 0:
        print("\n  ❌ No documents in store. Upload documents first via the web UI.")
        print("     Then re-run this script.\n")
        sys.exit(1)

    print(f"\n  ✅ Store ready — {rag_store.doc_count} chunks indexed")

    # ── Load custom questions if provided ──────────────────────────
    benchmark = DEFAULT_BENCHMARK
    if args.questions:
        with open(args.questions) as f:
            benchmark = json.load(f)
        print(f"  📋 Loaded {len(benchmark)} custom questions from {args.questions}")
    else:
        print(f"  📋 Using {len(benchmark)} built-in benchmark questions")

    # ── LLM function ───────────────────────────────────────────────
    llm_fn = None
    if args.with_llm:
        from app.llm_client import generate
        llm_fn = generate
        print("  🤖 LLM answer evaluation: ENABLED")
    else:
        print("  ⚡ Retrieval-only mode (fast) — pass --with-llm for answer evaluation")

    # ── Run evaluation ─────────────────────────────────────────────
    print(f"\n  Running {len(benchmark)} questions (top_k={args.top_k})…\n")
    evaluator = RAGEvaluator(rag_store=rag_store, llm_generate_fn=llm_fn)
    report    = await evaluator.run(benchmark=benchmark, top_k=args.top_k)

    # ── Print report ───────────────────────────────────────────────
    print_report(report)

    # ── Interpretation ─────────────────────────────────────────────
    print("\n  Interpretation:")
    ra = report.retrieval_accuracy
    if ra >= 80:
        print(f"  ✅ Retrieval Accuracy {ra:.0f}% — Excellent. Ready for demo.")
    elif ra >= 60:
        print(f"  ⚠️  Retrieval Accuracy {ra:.0f}% — Good. Upload more documents to improve.")
    else:
        print(f"  ❌ Retrieval Accuracy {ra:.0f}% — Low. Check documents are uploaded and correctly tagged.")

    mrr = report.mean_mrr
    if mrr >= 0.7:
        print(f"  ✅ MRR {mrr:.3f} — Correct chunk appearing near top of results.")
    elif mrr >= 0.4:
        print(f"  ⚠️  MRR {mrr:.3f} — Correct chunk found but not always at rank 1.")
    else:
        print(f"  ❌ MRR {mrr:.3f} — Correct chunk often missing from top results.")

    lat = report.avg_latency_ms
    if lat < 200:
        print(f"  ✅ Avg latency {lat:.0f}ms — Fast retrieval.")
    elif lat < 500:
        print(f"  ⚠️  Avg latency {lat:.0f}ms — Acceptable. Consider GPU for production.")
    else:
        print(f"  ❌ Avg latency {lat:.0f}ms — Slow. FAISS index may not be warmed up.")

    # ── Save report ────────────────────────────────────────────────
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    evaluator.save_report(report, args.output)

    # ── README badge values ────────────────────────────────────────
    print(f"\n  📊 GitHub README badges:")
    print(f"     Retrieval Accuracy : {report.retrieval_accuracy:.0f}%")
    print(f"     MRR                : {report.mean_mrr:.3f}")
    print(f"     Avg Latency        : {report.avg_latency_ms:.0f}ms")
    print(f"     Benchmark size     : {report.total_questions} questions")
    print()


if __name__ == "__main__":
    asyncio.run(main())
