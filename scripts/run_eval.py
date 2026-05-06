"""CLI entry point: python scripts/run_eval.py --model gemini-3.1-flash-lite-preview [--difficulty easy]"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()

from codejudge.benchmark.schema import Problem
from codejudge.eval.runner import EvalRunner


def load_problems(difficulty: str | None = None) -> list[Problem]:
    path = Path(__file__).parent.parent / "codejudge" / "benchmark" / "problems.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    problems = [Problem(**p) for p in raw]
    if difficulty:
        problems = [p for p in problems if p.difficulty == difficulty]
    return problems


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run codejudge evaluation")
    parser.add_argument("--model", default="gemini-3.1-flash-lite-preview", help="Gemini model name")
    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default=None,
        help="Filter problems by difficulty",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Max concurrent problems (default: 1 — respects 5 RPM free-tier limit)",
    )
    args = parser.parse_args()

    problems = load_problems(args.difficulty)
    label = args.difficulty or "all"
    print(f"Evaluating {len(problems)} {label} problems  |  model: {args.model}\n")

    runner = EvalRunner()
    results = await runner.run(args.model, problems, max_concurrent=args.concurrency)

    if not results:
        print("No results.")
        return

    avg_exec = sum(r.execution_score for r in results) / len(results)
    avg_test = sum(r.test_pass_rate for r in results) / len(results)
    avg_qual = sum(r.quality_score for r in results) / len(results)
    avg_corr = sum(r.correctness_score for r in results) / len(results)
    avg_comp = sum(r.composite_score for r in results) / len(results)
    non_zero = sum(1 for r in results if r.composite_score > 0)

    print("\n" + "=" * 58)
    print(f"  SUMMARY — {args.model}")
    print("=" * 58)
    print(f"  Problems evaluated : {len(results)}")
    print(f"  Non-zero composite : {non_zero}/{len(results)}")
    print(f"  Avg execution      : {avg_exec:.3f}")
    print(f"  Avg test pass rate : {avg_test:.3f}")
    print(f"  Avg quality        : {avg_qual:.1f} / 100")
    print(f"  Avg correctness    : {avg_corr:.1f} / 100")
    print(f"  Avg composite      : {avg_comp:.3f}")
    print("=" * 58)


if __name__ == "__main__":
    asyncio.run(main())
