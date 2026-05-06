from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path

from google.api_core.exceptions import ResourceExhausted

from codejudge.agent.code_gen import CodeGenAgent
from codejudge.benchmark.schema import EvalResult, Problem
from codejudge.eval.sandbox import Sandbox
from codejudge.eval.scorers.correctness import CorrectnessScorer
from codejudge.eval.scorers.execution import ExecutionScorer
from codejudge.eval.scorers.quality import QualityScorer
from codejudge.eval.scorers.test_pass import TestPassScorer

_RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

# Minimum seconds between consecutive LLM calls (5 RPM free tier → 1 call/12s).
# Using 16s gives ~3.75 calls/min, safely under the limit.
_LLM_CALL_INTERVAL = 16.0
_llm_lock = asyncio.Lock()
_last_llm_time: float = 0.0


async def _llm_call(make_coro, max_retries: int = 6):
    """Rate-limit + exponential-backoff wrapper for every LLM call.

    `make_coro` must be a zero-argument callable that returns a fresh coroutine
    each time it is called — coroutines cannot be re-awaited on retry.
    """
    global _last_llm_time
    async with _llm_lock:
        now = asyncio.get_event_loop().time()
        gap = _LLM_CALL_INTERVAL - (now - _last_llm_time)
        if gap > 0:
            await asyncio.sleep(gap)
        _last_llm_time = asyncio.get_event_loop().time()

    wait = 20.0
    for attempt in range(max_retries):
        try:
            return await make_coro()
        except ResourceExhausted as exc:
            if attempt == max_retries - 1:
                raise
            m = re.search(r"retry in (\d+)", str(exc))
            sleep_for = int(m.group(1)) + 3 if m else wait
            print(f"  [429] rate limited — sleeping {sleep_for}s (attempt {attempt + 1})")
            await asyncio.sleep(sleep_for)
            wait = min(wait * 2, 120)


class EvalRunner:
    def __init__(self) -> None:
        self._sandbox = Sandbox()
        self._ex_scorer = ExecutionScorer()

    async def run(
        self,
        model_name: str,
        problems: list[Problem],
        max_concurrent: int = 3,
    ) -> list[EvalResult]:
        agent = CodeGenAgent(model_name=model_name)
        tp_scorer = TestPassScorer()
        q_scorer = QualityScorer(model_name=model_name)
        c_scorer = CorrectnessScorer(model_name=model_name)

        semaphore = asyncio.Semaphore(max_concurrent)
        total = len(problems)
        results: list[EvalResult] = []

        async def eval_one(idx: int, problem: Problem) -> None:
            async with semaphore:
                result = await self._eval_problem(
                    idx, total, problem, model_name,
                    agent, tp_scorer, q_scorer, c_scorer,
                )
                results.append(result)
                await asyncio.sleep(1)

        await asyncio.gather(*[eval_one(i + 1, p) for i, p in enumerate(problems)])

        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_model = model_name.replace("/", "_").replace(":", "_").replace(".", "-")
        output_path = _RESULTS_DIR / f"{safe_model}_{timestamp}.json"
        output_path.write_text(
            json.dumps([r.model_dump(mode="json") for r in results], indent=2),
            encoding="utf-8",
        )
        print(f"\nResults saved: {output_path}")
        return results

    async def _eval_problem(
        self,
        idx: int,
        total: int,
        problem: Problem,
        model_name: str,
        agent: CodeGenAgent,
        tp_scorer: TestPassScorer,
        q_scorer: QualityScorer,
        c_scorer: CorrectnessScorer,
    ) -> EvalResult:
        error_message = ""
        generated_code = ""

        try:
            generated_code = await _llm_call(lambda: agent.generate(problem))
        except Exception as exc:
            error_message = f"generation_failed: {exc}"

        if not generated_code:
            _print_progress(idx, total, problem.id, 0.0, 0.0, 0, 0, 0.0)
            return EvalResult(
                problem_id=problem.id,
                model_name=model_name,
                generated_code="",
                execution_score=0.0,
                test_pass_rate=0.0,
                quality_score=0.0,
                correctness_score=0.0,
                composite_score=0.0,
                judge_reasoning={},
                error_message=error_message or "empty_generated_code",
            )

        first_test = problem.hidden_tests[0].test_code if problem.hidden_tests else ""
        sandbox_result = self._sandbox.execute(generated_code, first_test)
        exec_score = self._ex_scorer.score(sandbox_result)

        if exec_score < 1.0:
            if sandbox_result.timed_out:
                error_ctx = "TimeoutError: your solution exceeded the time limit. Optimize it."
            elif sandbox_result.stderr:
                error_ctx = sandbox_result.stderr[:500]
            else:
                error_ctx = "AssertionError: your solution returned wrong output."
            try:
                repaired = await _llm_call(lambda: agent.repair(problem, generated_code, error_ctx))
                if repaired:
                    repair_result = self._sandbox.execute(repaired, first_test)
                    repair_exec = self._ex_scorer.score(repair_result)
                    if repair_exec >= exec_score:
                        print(f"  [repair] {problem.id}: exec {exec_score:.1f} → {repair_exec:.1f}")
                        generated_code = repaired
                        sandbox_result = repair_result
                        exec_score = repair_exec
            except Exception:
                pass

        test_pass = await tp_scorer.score(generated_code, problem.hidden_tests)

        quality, quality_reason = await _llm_call(lambda: q_scorer.score(problem, generated_code))
        correctness, correctness_reason = await _llm_call(lambda: c_scorer.score(problem, generated_code))

        composite = (
            0.3 * exec_score
            + 0.3 * test_pass
            + 0.2 * (quality / 100)
            + 0.2 * (correctness / 100)
        )

        _print_progress(idx, total, problem.id, exec_score, test_pass, quality, correctness, composite)

        return EvalResult(
            problem_id=problem.id,
            model_name=model_name,
            generated_code=generated_code,
            execution_score=exec_score,
            test_pass_rate=test_pass,
            quality_score=float(quality),
            correctness_score=float(correctness),
            composite_score=composite,
            judge_reasoning={
                "quality": quality_reason,
                "correctness": correctness_reason,
            },
            error_message="" if sandbox_result.success else sandbox_result.stderr[:300],
        )


def _print_progress(
    idx: int, total: int, problem_id: str,
    exec_score: float, test_pass: float,
    quality: int, correctness: int, composite: float,
) -> None:
    n_tests = 5
    passed = round(test_pass * n_tests)
    print(
        f"Problem {idx:3d}/{total} — {problem_id:<15} — "
        f"exec:{exec_score:.1f}  tests:{passed}/{n_tests}  "
        f"quality:{quality:3d}  correct:{correctness:3d}  composite:{composite:.3f}"
    )
