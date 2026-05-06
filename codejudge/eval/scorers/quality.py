from __future__ import annotations

from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from codejudge.benchmark.schema import Problem


class _ScoreOutput(BaseModel):
    score: int
    reasoning: str


_PROMPT = """\
You are a code quality judge. Evaluate the Python function below on a 0-100 scale.

Criteria (25 pts each):
1. Readability and clean variable naming
2. Correct edge case handling (empty input, negatives, zero, etc.)
3. Algorithmic efficiency
4. Absence of unnecessary complexity or redundant code

Problem: {description}

Code:
```python
{code}
```"""


class QualityScorer:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite-preview") -> None:
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)
        self._llm = llm.with_structured_output(_ScoreOutput)

    async def score(self, problem: Problem, generated_code: str) -> tuple[int, str]:
        prompt = _PROMPT.format(
            description=problem.description,
            code=generated_code,
        )
        response: _ScoreOutput = await self._llm.ainvoke([HumanMessage(content=prompt)])
        return min(max(response.score, 0), 100), response.reasoning
