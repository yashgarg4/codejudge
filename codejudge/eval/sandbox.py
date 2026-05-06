from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class SandboxResult(BaseModel):
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    error_type: Literal["none", "syntax", "runtime", "timeout", "wrong_output"]


def _classify_error(stderr: str) -> Literal["syntax", "runtime", "wrong_output"]:
    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return "syntax"
    if "AssertionError" in stderr:
        return "wrong_output"
    return "runtime"


class Sandbox:
    """Executes untrusted code in an isolated subprocess with a hard timeout."""

    def execute(self, code: str, test_code: str, timeout: int = 10) -> SandboxResult:
        script = f"{code}\n\n{test_code}\n"

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        )
        try:
            tmp.write(script)
            tmp.flush()
            tmp.close()

            try:
                proc = subprocess.run(
                    [sys.executable, tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode == 0:
                    return SandboxResult(
                        success=True,
                        stdout=proc.stdout,
                        stderr=proc.stderr,
                        exit_code=0,
                        timed_out=False,
                        error_type="none",
                    )
                return SandboxResult(
                    success=False,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    exit_code=proc.returncode,
                    timed_out=False,
                    error_type=_classify_error(proc.stderr),
                )

            except subprocess.TimeoutExpired as exc:
                return SandboxResult(
                    success=False,
                    stdout=exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "",
                    stderr=exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "",
                    exit_code=-1,
                    timed_out=True,
                    error_type="timeout",
                )
        finally:
            Path(tmp.name).unlink(missing_ok=True)


# Alias kept so future phases can swap in DockerSandbox without import changes
DockerSandbox = Sandbox
