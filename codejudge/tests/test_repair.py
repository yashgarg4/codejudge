from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codejudge.agent.code_gen import CodeGenAgent
from codejudge.agent.prompts import repair_prompt
from codejudge.benchmark.schema import Example, HiddenTest, Problem
from codejudge.eval.sandbox import SandboxResult


# ── helpers ───────────────────────────────────────────────────────────────────

def _problem() -> Problem:
    return Problem(
        id="test_001",
        title="Sum List",
        description="Return the sum of a list of integers.",
        difficulty="easy",
        examples=[Example(input="[1, 2, 3]", output="6")],
        hidden_tests=[HiddenTest(test_code="assert solution([1, 2, 3]) == 6")],
        reference_solution="def solution(nums): return sum(nums)",
    )


def _sandbox_result(error_type: str, stderr: str = "", timed_out: bool = False) -> SandboxResult:
    return SandboxResult(
        success=error_type == "none",
        stdout="",
        stderr=stderr,
        exit_code=0 if error_type == "none" else 1,
        timed_out=timed_out,
        error_type=error_type,
    )


async def _passthrough_llm_call(make_coro, **kwargs):
    return await make_coro()


# ── repair_prompt ─────────────────────────────────────────────────────────────

class TestRepairPrompt:
    def test_contains_problem_title(self):
        prompt = repair_prompt(_problem(), "def solution(x): return x", "AssertionError")
        assert "Sum List" in prompt

    def test_contains_problem_description(self):
        prompt = repair_prompt(_problem(), "def solution(x): return x", "AssertionError")
        assert "Return the sum" in prompt

    def test_contains_bad_code(self):
        bad = "def solution(x): return x * 2"
        prompt = repair_prompt(_problem(), bad, "AssertionError")
        assert bad in prompt

    def test_contains_error_message(self):
        error = "AssertionError: assert 999 == 6"
        prompt = repair_prompt(_problem(), "def solution(x): pass", error)
        assert error in prompt


# ── CodeGenAgent.repair ───────────────────────────────────────────────────────

class TestCodeGenAgentRepair:
    async def test_returns_extracted_code_on_valid_fence(self):
        agent = CodeGenAgent.__new__(CodeGenAgent)
        agent._llm = MagicMock()
        agent._llm.ainvoke = AsyncMock(
            return_value=MagicMock(content="```python\ndef solution(nums):\n    return sum(nums)\n```")
        )
        result = await agent.repair(_problem(), "def solution(x): return x", "AssertionError")
        assert "def solution" in result
        assert "sum(nums)" in result

    async def test_returns_empty_string_when_no_code_fence(self):
        agent = CodeGenAgent.__new__(CodeGenAgent)
        agent._llm = MagicMock()
        agent._llm.ainvoke = AsyncMock(
            return_value=MagicMock(content="Sorry, I cannot fix this problem.")
        )
        result = await agent.repair(_problem(), "def solution(x): return x", "error")
        assert result == ""


# ── Runner repair decision logic ──────────────────────────────────────────────

class TestRunnerRepairStep:
    def _make_runner(self):
        from codejudge.eval.runner import EvalRunner
        return EvalRunner()

    def _make_scorers(self, exec_score=1.0, test_pass=1.0, quality=90, correctness=90):
        tp = MagicMock()
        tp.score = AsyncMock(return_value=test_pass)
        q = MagicMock()
        q.score = AsyncMock(return_value=(quality, "Good."))
        c = MagicMock()
        c.score = AsyncMock(return_value=(correctness, "Correct."))
        return tp, q, c

    async def test_repair_used_when_exec_score_improves(self):
        runner = self._make_runner()
        problem = _problem()

        agent = MagicMock()
        agent.generate = AsyncMock(return_value="def solution(nums): return 999")
        agent.repair = AsyncMock(return_value="def solution(nums): return sum(nums)")

        runner._sandbox.execute = MagicMock(side_effect=[
            _sandbox_result("wrong_output", stderr="AssertionError: assert 999 == 6"),
            _sandbox_result("none"),
        ])
        tp, q, c = self._make_scorers()

        with patch("codejudge.eval.runner._llm_call", new=_passthrough_llm_call):
            result = await runner._eval_problem(1, 1, problem, "test-model", agent, tp, q, c)

        assert result.execution_score == 1.0
        assert "sum(nums)" in result.generated_code

    async def test_original_kept_when_repair_makes_it_worse(self):
        runner = self._make_runner()
        problem = _problem()

        agent = MagicMock()
        agent.generate = AsyncMock(return_value="def solution(nums): return 999")
        agent.repair = AsyncMock(return_value="def solution(nums): pass")

        runner._sandbox.execute = MagicMock(side_effect=[
            _sandbox_result("wrong_output", stderr="AssertionError"),
            _sandbox_result("runtime", stderr="TypeError: unsupported operand"),
        ])
        tp, q, c = self._make_scorers(exec_score=0.5, test_pass=0.0, quality=40, correctness=40)

        with patch("codejudge.eval.runner._llm_call", new=_passthrough_llm_call):
            result = await runner._eval_problem(1, 1, problem, "test-model", agent, tp, q, c)

        assert result.execution_score == 0.5
        assert result.generated_code == "def solution(nums): return 999"

    async def test_repair_not_attempted_when_execution_succeeds(self):
        runner = self._make_runner()
        problem = _problem()

        agent = MagicMock()
        agent.generate = AsyncMock(return_value="def solution(nums): return sum(nums)")
        agent.repair = AsyncMock(return_value="")

        runner._sandbox.execute = MagicMock(return_value=_sandbox_result("none"))
        tp, q, c = self._make_scorers()

        with patch("codejudge.eval.runner._llm_call", new=_passthrough_llm_call):
            await runner._eval_problem(1, 1, problem, "test-model", agent, tp, q, c)

        agent.repair.assert_not_called()

    async def test_repair_exception_is_non_fatal(self):
        runner = self._make_runner()
        problem = _problem()

        agent = MagicMock()
        agent.generate = AsyncMock(return_value="def solution(nums): return 999")
        agent.repair = AsyncMock(side_effect=RuntimeError("LLM exploded"))

        runner._sandbox.execute = MagicMock(
            return_value=_sandbox_result("wrong_output", stderr="AssertionError")
        )
        tp, q, c = self._make_scorers(exec_score=0.5, test_pass=0.0, quality=40, correctness=40)

        with patch("codejudge.eval.runner._llm_call", new=_passthrough_llm_call):
            result = await runner._eval_problem(1, 1, problem, "test-model", agent, tp, q, c)

        assert result.execution_score == 0.5

    async def test_timeout_error_context_is_descriptive(self):
        runner = self._make_runner()
        problem = _problem()

        captured_error_ctx: list[str] = []

        agent = MagicMock()
        agent.generate = AsyncMock(return_value="def solution(nums):\n    while True: pass")

        async def capture_repair(prob, bad_code, error_msg):
            captured_error_ctx.append(error_msg)
            return ""

        agent.repair = capture_repair

        runner._sandbox.execute = MagicMock(
            return_value=_sandbox_result("timeout", timed_out=True)
        )
        tp, q, c = self._make_scorers(exec_score=0.0, test_pass=0.0, quality=20, correctness=10)

        with patch("codejudge.eval.runner._llm_call", new=_passthrough_llm_call):
            await runner._eval_problem(1, 1, problem, "test-model", agent, tp, q, c)

        assert len(captured_error_ctx) == 1
        assert "TimeoutError" in captured_error_ctx[0] or "time limit" in captured_error_ctx[0]
