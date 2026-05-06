from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from codejudge.benchmark.schema import EvalResult

_PROBLEMS_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "problems.json"


class RegressionReport(BaseModel):
    per_dimension_delta: dict[str, float]
    problems_regressed: list[str]
    problems_improved: list[str]
    category_breakdown: dict[str, dict[str, dict[str, float]]]


def load_run(path: str | Path) -> list[EvalResult]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalResult(**r) for r in data]


def compare_runs(run_a: list[EvalResult], run_b: list[EvalResult]) -> RegressionReport:
    a_map = {r.problem_id: r for r in run_a}
    b_map = {r.problem_id: r for r in run_b}
    common = set(a_map) & set(b_map)

    dimensions = ["execution_score", "test_pass_rate", "quality_score", "correctness_score", "composite_score"]
    per_dimension_delta: dict[str, float] = {}
    for dim in dimensions:
        a_vals = [getattr(a_map[pid], dim) for pid in common]
        b_vals = [getattr(b_map[pid], dim) for pid in common]
        if dim in ("quality_score", "correctness_score"):
            a_vals = [v / 100 for v in a_vals]
            b_vals = [v / 100 for v in b_vals]
        n = len(common)
        per_dimension_delta[dim] = (sum(b_vals) - sum(a_vals)) / n if n else 0.0

    problems_regressed = sorted(
        pid for pid in common
        if b_map[pid].composite_score - a_map[pid].composite_score < -0.1
    )
    problems_improved = sorted(
        pid for pid in common
        if b_map[pid].composite_score - a_map[pid].composite_score > 0.1
    )

    difficulty_map = _load_difficulty_map()
    category_breakdown: dict[str, dict[str, dict[str, float]]] = {}
    for label, run in [("baseline", run_a), ("candidate", run_b)]:
        by_diff: dict[str, list[EvalResult]] = {"easy": [], "medium": [], "hard": []}
        for r in run:
            d = difficulty_map.get(r.problem_id, "unknown")
            if d in by_diff:
                by_diff[d].append(r)
        category_breakdown[label] = {}
        for diff, results in by_diff.items():
            if results:
                n = len(results)
                category_breakdown[label][diff] = {
                    "avg_execution": sum(r.execution_score for r in results) / n,
                    "avg_test_pass": sum(r.test_pass_rate for r in results) / n,
                    "avg_quality": sum(r.quality_score for r in results) / n,
                    "avg_correctness": sum(r.correctness_score for r in results) / n,
                    "avg_composite": sum(r.composite_score for r in results) / n,
                    "count": float(n),
                }

    return RegressionReport(
        per_dimension_delta=per_dimension_delta,
        problems_regressed=problems_regressed,
        problems_improved=problems_improved,
        category_breakdown=category_breakdown,
    )


def _load_difficulty_map() -> dict[str, str]:
    raw = json.loads(_PROBLEMS_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p["difficulty"] for p in raw}
