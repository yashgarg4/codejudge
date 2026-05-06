from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Example(BaseModel):
    input: str
    output: str


class HiddenTest(BaseModel):
    test_code: str


class Problem(BaseModel):
    id: str
    title: str
    description: str
    difficulty: Literal["easy", "medium", "hard"]
    examples: list[Example]
    hidden_tests: list[HiddenTest]
    reference_solution: str


class EvalResult(BaseModel):
    problem_id: str
    model_name: str
    generated_code: str
    execution_score: float = Field(ge=0.0, le=1.0)
    test_pass_rate: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=100.0)
    correctness_score: float = Field(ge=0.0, le=100.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    judge_reasoning: dict[str, str] = Field(default_factory=dict)
    error_message: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
