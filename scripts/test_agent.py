"""Run the code generation agent on 3 easy problems and print results."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow running from repo root or scripts/ directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import json
from codejudge.agent.code_gen import CodeGenAgent
from codejudge.benchmark.schema import Problem

HARDCODED_IDS = ["easy_001", "easy_002", "easy_003"]


def load_problems() -> list[Problem]:
    problems_path = Path(__file__).parent.parent / "codejudge" / "benchmark" / "problems.json"
    raw = json.loads(problems_path.read_text())
    return [Problem(**p) for p in raw if p["id"] in HARDCODED_IDS]


async def main() -> None:
    problems = load_problems()
    agent = CodeGenAgent()

    for problem in problems:
        print(f"\n{'='*60}")
        print(f"Problem: {problem.title} ({problem.id})")
        print(f"{'='*60}")
        code = await agent.generate(problem)
        if code:
            print(code)
        else:
            print("[ERROR] Agent returned empty code — retry failed.")
        await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(main())
