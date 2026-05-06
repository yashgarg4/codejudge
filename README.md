# CodeJudge — LLM Code Evaluation Framework

A quality framework for evaluating how well Large Language Models (LLMs) solve coding problems. CodeJudge generates Python solutions via a LangGraph agent, executes them in a sandboxed environment, and scores them across four independent dimensions. Results are visualized in an interactive Streamlit dashboard with regression tracking.

---

## What It Does

Given a benchmark of coding problems (easy / medium / hard), CodeJudge:

1. Prompts a Gemini LLM to generate a `solution()` function
2. Executes the generated code against hidden test cases in an isolated subprocess
3. If execution fails, feeds the error back to the agent for a **self-repair attempt**
4. Scores the result across **4 dimensions**: execution success, test pass rate, code quality, and correctness
5. Saves timestamped JSON result files to `results/`
6. Provides a **Streamlit dashboard** for visualizing scores, comparing runs, and drilling into individual problems

---

## What I Built & Why

Most LLM code evaluation is binary — pass or fail. That's not enough. A solution that crashes with a `SyntaxError` is meaningfully different from one that runs but produces wrong output, which is different again from one that times out on a large input. And two solutions that both pass all tests aren't equal if one is O(n²) and the other is O(n log n).

I built CodeJudge to explore what a richer, multi-dimensional evaluation framework looks like. The core question: can we measure not just *whether* an LLM solves a problem, but *how well* — across execution reliability, test coverage, code quality, and semantic correctness — and track how those dimensions change across model versions?

The second question that drove the design: can a model fix its own mistakes? The self-repair loop feeds the actual sandbox error back to the agent for one corrective attempt. Tracking repair success rates across problems and difficulty levels tells you something about a model's reasoning ability that a first-attempt pass rate doesn't.

Beyond the evaluation logic, I wanted to build something that a real team could use — not just a script that prints scores, but a tool with a proper dashboard for regression tracking, a clean CLI for automation, and enough test coverage to change confidently.

---

## Key Technical Challenges

### 1. Rate-limiting async LLM calls without serializing everything

The Gemini free tier allows 5 RPM. With `asyncio.gather()` running multiple problems concurrently, calls fire simultaneously and hit the limit instantly. A naive `asyncio.sleep(12)` between calls would block the entire event loop.

The solution is a global `asyncio.Lock` that serializes only the *timing check*, not the call itself:

```python
async with _llm_lock:
    gap = _LLM_CALL_INTERVAL - (now - _last_llm_time)
    if gap > 0:
        await asyncio.sleep(gap)
    _last_llm_time = asyncio.get_event_loop().time()
# lock released — LLM call fires here, outside the lock
return await make_coro()
```

Goroutines queue on the lock, each waits for the enforced gap, then fire their calls independently. Exponential backoff handles any residual 429s.

---

### 2. The coroutine factory pattern for retries

When I added exponential backoff for `ResourceExhausted` errors, I hit `RuntimeError: cannot reuse already awaited coroutine`. Python coroutines are single-use iterators — once created, they cannot be re-awaited on retry.

The fix: pass a zero-argument lambda (a factory) instead of the coroutine itself.

```python
# Wrong — creates a coroutine object, can only be awaited once
await _llm_call(agent.generate(problem))

# Correct — passes a factory, each retry creates a fresh coroutine
await _llm_call(lambda: agent.generate(problem))
```

`_llm_call` calls `make_coro()` on each attempt, producing a brand new coroutine every time. This is a subtle async pitfall that only surfaces under retry logic.

---

### 3. Self-repair loop: knowing when to keep the repaired code

Simply replacing the original code with the repair attempt every time is wrong — the model might change approach entirely and introduce a new bug, making a bad score worse. The rule:

```python
if repair_exec_score >= original_exec_score:
    use repaired code
else:
    keep original
```

The repair is also non-fatal by design. If the repair LLM call fails for any reason — quota, network error, malformed response — the original result stands and evaluation continues. A failed repair should never crash a problem's entire eval.

---

### 4. Replacing regex score parsing with structured outputs

The original scorers used a `_parse_score()` regex that handled every LLM format variation: `"Score: 72"`, `"**72**"`, `"72/100"`, etc. Fragile, hard to test, and grew as edge cases accumulated.

The upgrade: `llm.with_structured_output(_ScoreOutput)` where `_ScoreOutput` is a Pydantic model:

```python
class _ScoreOutput(BaseModel):
    score: int
    reasoning: str
```

The LLM now returns a validated typed object directly. No regex. No format instructions cluttering the prompt. Failure is explicit — if the model violates the schema, an exception surfaces immediately rather than silently returning a garbage score. Tests went from mocking raw text strings to mocking typed objects, which is cleaner and more honest about what the code actually uses.

---

### 5. LangGraph for stateful conditional retry routing

The code generation agent needed to retry if the model didn't return a `python` code fence — but only once, and only for that specific failure mode. A `while` loop with mutable state flags would work but is hard to test and reason about.

LangGraph's directed graph with conditional edges is a natural fit:

```
generate_node
    ├── (code found) ──────────────────────────> END
    └── (no fence, attempts == 0) ──> retry_node ──> END
```

State is a `TypedDict` with an `attempts` counter. The routing function is a pure function of state — easy to unit test, impossible to get stuck in an infinite loop. This pattern scales naturally: adding a third node (e.g., a lint check) means adding an edge, not refactoring control flow.

---

## Architecture

```
problems.json
     |
     v
[CodeGenAgent]          LangGraph state graph
  generate_node  ──(no code fence)──> retry_node
       |                                   |
       └──────────── END <─────────────────┘
       |
       v  generated_code: str
       |
  ┌────┴──────────────────────────────────────────┐
  │             Evaluation Pipeline               │
  │                                               │
  │  [Sandbox] first hidden test (timeout: 10s)   │
  │  [ExecutionScorer]  0.0 / 0.5 / 1.0           │
  │       │                                       │
  │       ├─(exec < 1.0)──> [agent.repair()]      │
  │       │                 feed error back        │
  │       │                 re-run sandbox         │
  │       │                 keep if score improves │
  │       │                                       │
  │  [TestPassScorer]   0.0 – 1.0                 │
  │  [QualityScorer]    LLM judge 0–100           │
  │  [CorrectnessScorer] LLM judge 0–100          │
  │                                               │
  │  composite = 0.3×exec + 0.3×test              │
  │            + 0.2×quality + 0.2×corr           │
  └────────────────────────────────────────┬──────┘
                                           |
                                           v
                          results/{model}_{timestamp}.json
                                           |
                                           v
                             [Streamlit Dashboard]
                    Run Overview | Model Comparison | Problem Drilldown
```

---

## Scoring System

| Dimension | Range | Method |
|---|---|---|
| Execution Score | 0.0 / 0.5 / 1.0 | Subprocess exit code + stderr classification |
| Test Pass Rate | 0.0 – 1.0 | Each hidden test run independently |
| Quality Score | 0 – 100 | LLM judge: readability, edge cases, efficiency, simplicity |
| Correctness Score | 0 – 100 | LLM judge: comparison against reference solution |
| **Composite** | **0.0 – 1.0** | **30% exec + 30% test + 20% quality + 20% correctness** |

**Execution score breakdown:**
- `1.0` — code ran and all assertions passed
- `0.5` — code ran but produced wrong output (`AssertionError`)
- `0.0` — syntax error, runtime error, or timeout

---

## Self-Repair Loop

When the first sandbox execution fails (`exec_score < 1.0`), the runner feeds the error back to the agent for one repair attempt:

1. Sandbox runs the generated code against the first hidden test — if it fails, the stderr (or a timeout message) is captured
2. `agent.repair(problem, bad_code, error_message)` is called — a focused single LLM call with the problem description, the failing code, and the exact error
3. The repaired code is run through the sandbox again
4. If the repaired code scores **equal or better**, it replaces the original — otherwise the original is kept
5. The repair is **non-fatal** — any exception during repair is silently ignored and the original result stands

This means a model gets up to two attempts per problem: the initial generation and one error-informed repair.

---

## Project Structure

```
code_judge/
├── codejudge/
│   ├── agent/
│   │   ├── code_gen.py          # LangGraph CodeGenAgent (generate + retry nodes)
│   │   └── prompts.py           # SYSTEM_PROMPT, task_prompt(), RETRY_PROMPT
│   ├── benchmark/
│   │   ├── schema.py            # Pydantic models: Problem, EvalResult, SandboxResult
│   │   └── problems.json        # 50 problems: 20 easy, 20 medium, 10 hard
│   ├── eval/
│   │   ├── runner.py            # EvalRunner: concurrency, rate limiting, result saving
│   │   ├── sandbox.py           # Subprocess-based sandboxed code execution
│   │   └── scorers/
│   │       ├── execution.py     # ExecutionScorer
│   │       ├── test_pass.py     # TestPassScorer
│   │       ├── quality.py       # QualityScorer (LLM)
│   │       └── correctness.py   # CorrectnessScorer (LLM)
│   ├── report/
│   │   └── regression.py        # compare_runs() → RegressionReport
│   ├── dashboard/
│   │   └── app.py               # Streamlit 3-tab dashboard
│   └── tests/
│       ├── test_sandbox.py      # 5 sandbox execution tests
│       ├── test_scorers.py      # 22 scorer unit tests
│       └── test_repair.py       # 11 repair loop tests
├── scripts/
│   ├── run_eval.py              # CLI: --model, --difficulty, --concurrency
│   └── test_agent.py            # Quick agent smoke test (3 problems)
├── results/                     # Timestamped JSON result files (gitignored)
├── requirements.txt
├── pytest.ini
├── Makefile
└── .env.example
```

---

## Tech Stack

| Component | Technology | Reason |
|---|---|---|
| LLM API | Google Gemini (`gemini-3.1-flash-lite-preview`) | Fast, cheap, generous free tier |
| Agent Orchestration | LangGraph | Structured state graph with conditional retry routing |
| LLM Integration | LangChain Google GenAI | Async-native `.ainvoke()`, `.with_structured_output()` for JSON scoring |
| Data Models | Pydantic v2 | Schema validation + `.model_dump()` for JSON serialization |
| Code Sandbox | Python `subprocess` + `tempfile` | No Docker dependency; hard timeout via `subprocess.TimeoutExpired` |
| Dashboard | Streamlit | Rapid interactive UI with minimal boilerplate |
| Async Runtime | Python `asyncio` | Concurrent evaluation of multiple problems |
| Testing | pytest + pytest-asyncio | Async-native tests; `asyncio_mode = auto` |
| Charts | Plotly | Interactive bar, donut, radar, and diverging bar charts |
| Heatmaps | matplotlib (via Streamlit) | Required for `background_gradient` heatmaps |

---

## Setup

**Prerequisites:** Python 3.11+, a Google Gemini API key

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# Edit .env and add: GOOGLE_API_KEY=your_key_here
```

---

## Usage

### Run Evaluation

```bash
# Evaluate easy problems (default model)
python scripts/run_eval.py --difficulty easy

# Evaluate all 50 problems
python scripts/run_eval.py

# Use a specific model
python scripts/run_eval.py --model gemini-1.5-flash --difficulty medium

# Adjust concurrency (default: 1, safe for 5 RPM free tier)
python scripts/run_eval.py --difficulty easy --concurrency 3
```

Results are saved to `results/{model}_{timestamp}.json`.

### Launch Dashboard

```bash
streamlit run codejudge/dashboard/app.py
# or
make dashboard
```

Open [http://localhost:8501](http://localhost:8501)

### Run Tests

```bash
pytest codejudge/tests/ -v
# or
make test
```

### Quick Agent Smoke Test

```bash
python scripts/test_agent.py
```

---

## Dashboard Features

### Tab 1 — Run Overview
- Styled metric cards: avg execution, test pass rate, quality, correctness
- **Plotly bar chart** — composite score per problem, color-coded by difficulty (green / amber / red)
- **Score heatmap** — smooth RdYlGn gradient across problems × dimensions; worst cell per column bold-underlined
- **Failure breakdown** — donut chart + horizontal bar chart side-by-side
- Scores by difficulty table with gradient coloring

### Tab 2 — Model Comparison
- Select any two result files as baseline and candidate (warns if no overlapping problems)
- Delta table with gradient on Baseline/Candidate columns + mini bar chart in Delta column
- **Diverging horizontal bar chart** — green bars right for improvements, red bars left for regressions, at a glance
- Lists of regressed and improved problems with exact composite score changes
- Category heatmap (avg scores by difficulty) with RdYlGn gradient

### Tab 3 — Problem Drilldown
- Full problem statement and examples
- Per-problem score cards across all 5 dimensions
- **Radar chart** — visual fingerprint of the model's performance across all 5 dimensions
- Generated code viewer with syntax highlighting
- Error output (if any)
- LLM judge reasoning for quality and correctness
- Hidden test results with option to re-run live
- Reference solution expander

---

## Benchmark Problems

| Difficulty | Count | Examples |
|---|---|---|
| Easy | 20 | Reverse string, FizzBuzz, Two Sum, Palindrome check, Fibonacci |
| Medium | 20 | Binary search, Merge sort, Valid parentheses, LRU Cache, Group anagrams |
| Hard | 10 | LCS, Coin change, Number of islands, Trapping rain water, Word break |

Each problem has:
- A description with input/output examples
- 5 hidden test cases (assertion-based)
- A reference solution for correctness comparison

---

## Rate Limiting

The free Gemini tier allows **5 RPM (requests per minute)**. The runner enforces:
- A minimum **16-second gap** between LLM calls via `asyncio.Lock`
- Exponential backoff on `ResourceExhausted` (HTTP 429) errors
- Up to **6 retry attempts** per call before raising

For safe operation on the free tier, use `--concurrency 1` (default).

---

## Makefile Commands

```bash
make install    # pip install -r requirements.txt
make eval       # python scripts/run_eval.py
make dashboard  # streamlit run codejudge/dashboard/app.py
make test       # pytest codejudge/tests/ -v
```
