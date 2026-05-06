from __future__ import annotations

import asyncio
import re
from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from codejudge.agent.prompts import SYSTEM_PROMPT, RETRY_PROMPT, task_prompt, repair_prompt
from codejudge.benchmark.schema import Problem


_CODE_FENCE_RE = re.compile(r"```python\s*(.*?)```", re.DOTALL)


class CodeGenState(TypedDict):
    problem_id: str
    task: str
    generated_code: str
    error: str
    attempts: int


def _extract_code(text: str) -> str | None:
    match = _CODE_FENCE_RE.search(text)
    if not match:
        return None
    code = match.group(1).strip()
    return code if code else None


def _build_graph(llm: ChatGoogleGenerativeAI) -> StateGraph:
    async def generate_node(state: CodeGenState) -> CodeGenState:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=state["task"]),
        ]
        response = await llm.ainvoke(messages)
        code = _extract_code(response.content)
        if code:
            return {**state, "generated_code": code, "error": ""}
        return {**state, "generated_code": "", "error": "no_code_fence", "attempts": state["attempts"] + 1}

    async def retry_node(state: CodeGenState) -> CodeGenState:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=state["task"]),
            HumanMessage(content=RETRY_PROMPT),
        ]
        response = await llm.ainvoke(messages)
        code = _extract_code(response.content)
        if code:
            return {**state, "generated_code": code, "error": ""}
        return {**state, "generated_code": "", "error": "retry_failed"}

    def route_after_generate(state: CodeGenState) -> str:
        if state["error"] == "no_code_fence" and state["attempts"] <= 1:
            return "retry"
        return END

    graph = StateGraph(CodeGenState)
    graph.add_node("generate", generate_node)
    graph.add_node("retry", retry_node)
    graph.set_entry_point("generate")
    graph.add_conditional_edges("generate", route_after_generate, {"retry": "retry", END: END})
    graph.add_edge("retry", END)
    return graph.compile()


class CodeGenAgent:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite-preview"):
        self._llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
        self._graph = _build_graph(self._llm)

    async def generate(self, problem: Problem) -> str:
        initial_state: CodeGenState = {
            "problem_id": problem.id,
            "task": task_prompt(problem),
            "generated_code": "",
            "error": "",
            "attempts": 0,
        }
        result = await self._graph.ainvoke(initial_state)
        return result["generated_code"]

    async def repair(self, problem: Problem, bad_code: str, error_message: str) -> str:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=repair_prompt(problem, bad_code, error_message)),
        ]
        response = await self._llm.ainvoke(messages)
        return _extract_code(response.content) or ""
