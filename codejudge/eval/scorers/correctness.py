from __future__ import annotations

from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from codejudge.benchmark.schema import Problem


class _ScoreOutput(BaseModel):
    score: int
    reasoning: str


_PROMPT = """\
You are a code correctness judge. Compare the submitted solution to the reference solution for the problem below.

Problem: {description}

Reference solution:
```python
{reference}
```

Submitted solution:
```python
{code}
```

Score the submitted solution from 0-100 based on how correctly it solves the problem compared to the reference.
100 = functionally identical or equally correct, 0 = completely wrong or empty."""


class CorrectnessScorer:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite-preview") -> None:
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)
        self._llm = llm.with_structured_output(_ScoreOutput)

    async def score(self, problem: Problem, generated_code: str) -> tuple[int, str]:
        prompt = _PROMPT.format(
            description=problem.description,
            reference=problem.reference_solution,
            code=generated_code,
        )
        response: _ScoreOutput = await self._llm.ainvoke([HumanMessage(content=prompt)])
        return min(max(response.score, 0), 100), response.reasoning
