import pytest
from codejudge.eval.sandbox import DockerSandbox


@pytest.fixture(scope="module")
def sandbox():
    return DockerSandbox()


def test_correct_code_passes(sandbox):
    code = "def solution(nums):\n    return sum(nums)"
    test = "assert solution([1, 2, 3]) == 6"
    r = sandbox.execute(code, test)
    assert r.success
    assert r.error_type == "none"
    assert r.exit_code == 0
    assert not r.timed_out


def test_syntax_error_caught(sandbox):
    code = "def solution(\n    this is not valid python"
    test = "assert solution() is not None"
    r = sandbox.execute(code, test)
    assert not r.success
    assert r.error_type == "syntax"
    assert r.exit_code != 0
    assert not r.timed_out


def test_runtime_error_caught(sandbox):
    code = "def solution(x):\n    return 1 // x"
    test = "assert solution(0) == 0"
    r = sandbox.execute(code, test)
    assert not r.success
    assert r.error_type == "runtime"
    assert r.exit_code != 0
    assert not r.timed_out


def test_infinite_loop_times_out(sandbox):
    code = "def solution():\n    while True:\n        pass"
    test = "solution()"
    r = sandbox.execute(code, test, timeout=5)
    assert not r.success
    assert r.timed_out
    assert r.error_type == "timeout"


def test_wrong_output_caught(sandbox):
    code = "def solution(nums):\n    return 999"
    test = "assert solution([1, 2, 3]) == 6"
    r = sandbox.execute(code, test)
    assert not r.success
    assert r.error_type == "wrong_output"
    assert r.exit_code != 0
    assert not r.timed_out
