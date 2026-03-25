#!/usr/bin/env python3
"""
benchmark.py
------------
Compare response quality and speed across different Ollama models / quant levels.

Runs a fixed set of prompts against each model, measures:
  - Tokens per second
  - Response latency
  - Rough quality score (response length as a proxy â not a real metric,
    but shows the model is actually responding coherently)

Usage:
  # Benchmark all models you have pulled
  python scripts/benchmark.py

  # Benchmark specific models
  python scripts/benchmark.py --models mistral phi3 llama3.2

  # Save results to JSON
  python scripts/benchmark.py --output results/benchmark.json

Requires Ollama to be running: ollama serve
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import requests
except ImportError:
    print("[ERROR] requests not installed. Run: pip install requests")
    sys.exit(1)


# --------------------------------------------------------------------------- #
#  Benchmark prompts                                                           #
# --------------------------------------------------------------------------- #

PROMPTS = [
    {
        "name":     "factual_short",
        "prompt":   "What is the capital of France? Answer in one word.",
        "expected": "paris",
    },
    {
        "name":     "reasoning",
        "prompt":   "If a model runs at 10 tokens/sec and a response is 200 tokens, how many seconds does it take? Show your working.",
        "expected": "20",
    },
    {
        "name":     "code_generation",
        "prompt":   "Write a Python function that takes a list of numbers and returns their average. Include a docstring.",
        "expected": "def",
    },
    {
        "name":     "summarisation",
        "prompt":   (
            "Summarise the following in two sentences: "
            "GGUF is a binary file format for storing large language model weights. "
            "It was created by the llama.cpp project as a replacement for GGML. "
            "GGUF supports quantization, which reduces model size and memory usage "
            "at the cost of slight quality degradation."
        ),
        "expected": "gguf",
    },
    {
        "name":     "instruction_following",
        "prompt":   "List exactly 3 benefits of running LLMs locally. Format as a numbered list.",
        "expected": "1.",
    },
]


# --------------------------------------------------------------------------- #
#  Runner                                                                      #
# --------------------------------------------------------------------------- #

def get_available_models(base_url: str) -> list[str]:
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception as e:
        print(f"[ERROR] Cannot reach Ollama at {base_url}: {e}")
        sys.exit(1)


def run_prompt(model: str, prompt: str, base_url: str) -> dict:
    payload = {
        "model":  model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 256, "temperature": 0.1},
    }
    start = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        elapsed = time.perf_counter() - start
        data    = resp.json()
        return {
            "success":     True,
            "response":    data.get("response", ""),
            "latency_s":   round(elapsed, 2),
            "prompt_tok":  data.get("prompt_eval_count", 0),
            "resp_tok":    data.get("eval_count", 0),
            "tok_per_sec": round(
                data.get("eval_count", 0) / max(elapsed, 0.001), 1
            ),
        }
    except Exception as exc:
        return {
            "success":     False,
            "error":       str(exc),
            "latency_s":   0,
            "prompt_tok":  0,
            "resp_tok":    0,
            "tok_per_sec": 0,
        }


def score_response(response: str, expected_substring: str) -> int:
    """Simple heuristic: 1 if expected substring present, else 0."""
    return 1 if expected_substring.lower() in response.lower() else 0


# --------------------------------------------------------------------------- #
#  Pretty printing                                                             #
# --------------------------------------------------------------------------- #

def print_separator(char="â", width=72):
    print(char * width)


def print_model_result(model: str, results: list[dict]):
    print_separator()
    print(f"  Model: {model}")
    print_separator()

    passed  = sum(r["passed"]      for r in results)
    avg_tps = sum(r["tok_per_sec"] for r in results) / max(len(results), 1)
    avg_lat = sum(r["latency_s"]   for r in results) / max(len(results), 1)

    for r in results:
        status = "â" if r["passed"] else "â"
        tps    = f"{r['tok_per_sec']:5.1f} tok/s" if r["success"] else "FAILED"
        print(
            f"  {status} {r['name']:<25} {r['latency_s']:5.1f}s   {tps}"
        )

    print_separator("Â·")
    print(
        f"  Passed: {passed}/{len(results)}   "
        f"Avg latency: {avg_lat:.1f}s   "
        f"Avg speed: {avg_tps:.1f} tok/s"
    )
    print()


def print_summary_table(all_results: dict[str, list[dict]]):
    print_separator("â")
    print("  BENCHMARK SUMMARY")
    print_separator("â")

    header = f"  {'Model':<30} {'Pass':>5} {'Avg lat':>9} {'Avg tok/s':>10}"
    print(header)
    print_separator("â")

    for model, results in all_results.items():
        passed  = sum(r["passed"] for r in results)
        avg_lat = sum(r["latency_s"] for r in results) / max(len(results), 1)
        avg_tps = sum(r["tok_per_sec"] for r in results) / max(len(results), 1)
        bar     = "â" * int(avg_tps / 5)   # rough visual bar
        print(
            f"  {model:<30} {passed:>2}/{len(results):<2} "
            f"{avg_lat:>7.1f}s  {avg_tps:>7.1f}  {bar}"
        )

    print_separator("â")


# --------------------------------------------------------------------------- #
#  Entry point                                                                 #
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Ollama models on quality, speed, and latency.",
    )
    parser.add_argument(
        "--models", nargs="+",
        help="Model names to benchmark (default: all pulled models)",
    )
    parser.add_argument(
        "--base-url", default="http://localhost:11434",
        help="Ollama base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Save JSON results to this path",
    )
    args = parser.parse_args()

    # ââ Get models âââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    available = get_available_models(args.base_url)
    if not available:
        print("[ERROR] No models pulled. Run: ollama pull mistral")
        sys.exit(1)

    models = args.models if args.models else available
    unknown = [m for m in models if not any(m in a for a in available)]
    if unknown:
        print(f"[WARN] These models are not pulled: {unknown}")
        models = [m for m in models if m not in unknown]

    print(f"\n{'='*72}")
    print(f"  Local LLM Benchmark")
    print(f"  Models  : {', '.join(models)}")
    print(f"  Prompts : {len(PROMPTS)}")
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*72}\n")

    # ââ Run ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    all_results: dict[str, list[dict]] = {}

    for model in models:
        model_results = []
        for p in PROMPTS:
            print(f"  Running [{model}] {p['name']}â¦", end=" ", flush=True)
            run = run_prompt(model, p["prompt"], args.base_url)
            run["name"]   = p["name"]
            run["passed"] = score_response(run.get("response", ""), p["expected"])
            model_results.append(run)
            print(f"{'OK' if run['success'] else 'FAILED'}  {run['latency_s']}s")

        all_results[model] = model_results
        print_model_result(model, model_results)

    print_summary_table(all_results)

    # ââ Save âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": datetime.now().isoformat(),
            "ollama_url": args.base_url,
            "results": {
                model: [
                    {k: v for k, v in r.items() if k != "response"}
                    for r in results
                ]
                for model, results in all_results.items()
            },
        }
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
