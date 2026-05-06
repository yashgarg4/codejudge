from __future__ import annotations

from codejudge.benchmark.schema import HiddenTest
from codejudge.eval.sandbox import Sandbox


class TestPassScorer:
    def __init__(self) -> None:
        self._sandbox = Sandbox()

    async def score(self, generated_code: str, hidden_tests: list[HiddenTest]) -> float:
        if not hidden_tests:
            return 0.0
        passed = 0
        for test in hidden_tests:
            try:
                result = self._sandbox.execute(generated_code, test.test_code)
                if result.success:
                    passed += 1
            except Exception:
                pass
        return passed / len(hidden_tests)
