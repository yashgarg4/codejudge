from codejudge.benchmark.schema import Problem

SYSTEM_PROMPT = """You are an expert Python programmer. Your task is to solve coding problems.

Rules you MUST follow:
1. Return ONLY the function body inside a ```python ... ``` code fence — nothing else.
2. No explanation, no prose, no comments outside the function.
3. The function must be named `solution` exactly.
4. Handle all edge cases (empty inputs, negatives, zero, etc.).
5. Write clean, readable code with good variable names.
6. Do NOT import anything outside the function unless it is from the standard library.
7. Do NOT print anything — only return values.

Example of correct output format:
```python
def solution(nums: list) -> int:
    if not nums:
        return 0
    return sum(nums)
```"""


def task_prompt(problem: Problem) -> str:
    examples_text = "\n".join(
        f"  Input: {ex.input}\n  Output: {ex.output}"
        for ex in problem.examples
    )
    return f"""Problem: {problem.title}

{problem.description}

Examples:
{examples_text}

Write the `solution` function now. Output ONLY the ```python ... ``` code fence."""


RETRY_PROMPT = """Your previous response did not contain a valid ```python ... ``` code block.

You MUST respond with ONLY this exact format — nothing before or after:

```python
def solution(...):
    # your implementation here
```

No explanations. No text. Just the code fence."""


def repair_prompt(problem: "Problem", bad_code: str, error_message: str) -> str:
    return f"""Your previous solution for the problem below failed. Fix it.

Problem: {problem.title}
{problem.description}

Your solution:
```python
{bad_code}
```

Error output:
```
{error_message}
```

Return ONLY the corrected ```python ... ``` code fence. Nothing else."""
