from codejudge.eval.sandbox import SandboxResult


class ExecutionScorer:
    def score(self, result: SandboxResult) -> float:
        if result.success:
            return 1.0
        if result.error_type == "wrong_output":
            return 0.5
        return 0.0  # syntax, runtime, timeout
