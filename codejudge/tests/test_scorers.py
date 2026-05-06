from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codejudge.benchmark.schema import Example, HiddenTest, Problem
from codejudge.eval.sandbox import SandboxResult
from codejudge.eval.scorers.correctness import CorrectnessScorer
from codejudge.eval.scorers.execution import ExecutionScorer
from codejudge.eval.scorers.quality import QualityScorer
from codejudge.eval.scorers.test_pass import TestPassScorer


def _problem() -> Problem:
    return Problem(
        id="t001",
        title="Sum",
        description="Return sum of list.",
        difficulty="easy",
        examples=[Example(input="[1,2]", output="3")],
        hidden_tests=[HiddenTest(test_code="assert solution([1,2]) == 3")],
        reference_solution="def solution(n): return sum(n)",
    )


def _make_result(error_type, success=None):
    if success is None:
        success = error_type == "none"
    return SandboxResult(
        success=success,
        stdout="",
        stderr="",
        exit_code=0 if success else 1,
        timed_out=error_type == "timeout",
        error_type=error_type,
    )


# ── ExecutionScorer ──────────────────────────────────────────────────────────

class TestExecutionScorer:
    def setup_method(self):
        self.scorer = ExecutionScorer()

    def test_success_returns_1(self):
        assert self.scorer.score(_make_result("none")) == 1.0

    def test_wrong_output_returns_0_5(self):
        assert self.scorer.score(_make_result("wrong_output")) == 0.5

    def test_syntax_error_returns_0(self):
        assert self.scorer.score(_make_result("syntax")) == 0.0

    def test_runtime_error_returns_0(self):
        assert self.scorer.score(_make_result("runtime")) == 0.0

    def test_timeout_returns_0(self):
        assert self.scorer.score(_make_result("timeout")) == 0.0


# ── TestPassScorer ────────────────────────────────────────────────────────────

class TestTestPassScorer:
    def _make_tests(self, n: int) -> list[HiddenTest]:
        return [HiddenTest(test_code=f"assert True  # test {i}") for i in range(n)]

    async def test_all_pass(self):
        scorer = TestPassScorer()
        with patch.object(scorer._sandbox, "execute", return_value=_make_result("none")):
            rate = await scorer.score("def solution(): pass", self._make_tests(5))
        assert rate == 1.0

    async def test_all_fail(self):
        scorer = TestPassScorer()
        with patch.object(scorer._sandbox, "execute", return_value=_make_result("wrong_output")):
            rate = await scorer.score("def solution(): pass", self._make_tests(5))
        assert rate == 0.0

    async def test_partial_pass(self):
        scorer = TestPassScorer()
        results = [_make_result("none"), _make_result("wrong_output")] * 2 + [_make_result("none")]
        with patch.object(scorer._sandbox, "execute", side_effect=results):
            rate = await scorer.score("def solution(): pass", self._make_tests(5))
        assert rate == pytest.approx(3 / 5)

    async def test_empty_tests_returns_0(self):
        scorer = TestPassScorer()
        rate = await scorer.score("def solution(): pass", [])
        assert rate == 0.0

    async def test_sandbox_exception_counts_as_fail(self):
        scorer = TestPassScorer()
        with patch.object(scorer._sandbox, "execute", side_effect=RuntimeError("boom")):
            rate = await scorer.score("def solution(): pass", self._make_tests(3))
        assert rate == 0.0


# ── QualityScorer (structured output) ────────────────────────────────────────

class TestQualityScorer:
    def _make_scorer(self, score: int, reasoning: str) -> QualityScorer:
        scorer = QualityScorer.__new__(QualityScorer)
        scorer._llm = MagicMock(ainvoke=AsyncMock(
            return_value=MagicMock(score=score, reasoning=reasoning)
        ))
        return scorer

    async def test_returns_score_and_reasoning(self):
        scorer = self._make_scorer(85, "Clean code with good edge case handling.")
        score, reason = await scorer.score(_problem(), "def solution(n): return sum(n)")
        assert score == 85
        assert "edge case" in reason

    async def test_score_clamped_above_100(self):
        scorer = self._make_scorer(110, "Excellent.")
        score, _ = await scorer.score(_problem(), "def solution(n): return sum(n)")
        assert score == 100

    async def test_score_clamped_below_0(self):
        scorer = self._make_scorer(-10, "Terrible.")
        score, _ = await scorer.score(_problem(), "def solution(n): return 0")
        assert score == 0


# ── CorrectnessScorer (structured output) ────────────────────────────────────

class TestCorrectnessScorer:
    def _make_scorer(self, score: int, reasoning: str) -> CorrectnessScorer:
        scorer = CorrectnessScorer.__new__(CorrectnessScorer)
        scorer._llm = MagicMock(ainvoke=AsyncMock(
            return_value=MagicMock(score=score, reasoning=reasoning)
        ))
        return scorer

    async def test_returns_score_and_reasoning(self):
        scorer = self._make_scorer(95, "Functionally identical to reference.")
        score, reason = await scorer.score(_problem(), "def solution(n): return sum(n)")
        assert score == 95
        assert "reference" in reason

    async def test_score_clamped_above_100(self):
        scorer = self._make_scorer(105, "Perfect match.")
        score, _ = await scorer.score(_problem(), "def solution(n): return sum(n)")
        assert score == 100

    async def test_zero_score_preserved(self):
        scorer = self._make_scorer(0, "Completely wrong.")
        score, reason = await scorer.score(_problem(), "def solution(n): return 999")
        assert score == 0
        assert "wrong" in reason
