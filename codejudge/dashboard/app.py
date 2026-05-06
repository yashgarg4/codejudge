from __future__ import annotations

import sys
import json
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from codejudge.benchmark.schema import EvalResult, Problem
from codejudge.report.regression import compare_runs, load_run

# ── paths ────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent.parent
_RESULTS_DIR = _ROOT / "results"
_PROBLEMS_PATH = _ROOT / "codejudge" / "benchmark" / "problems.json"

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_data
def _load_problems() -> dict[str, Problem]:
    raw = json.loads(_PROBLEMS_PATH.read_text(encoding="utf-8"))
    return {p["id"]: Problem(**p) for p in raw}


@st.cache_data
def _load_result_file(path: str) -> list[EvalResult]:
    return load_run(path)


def _result_files() -> list[Path]:
    if not _RESULTS_DIR.exists():
        return []
    return sorted(_RESULTS_DIR.glob("*.json"), reverse=True)


def _to_df(results: list[EvalResult]) -> pd.DataFrame:
    problems = _load_problems()
    rows = []
    for r in results:
        prob = problems.get(r.problem_id)
        rows.append({
            "problem_id": r.problem_id,
            "difficulty": prob.difficulty if prob else "unknown",
            "execution": r.execution_score,
            "test_pass": r.test_pass_rate,
            "quality": r.quality_score / 100,
            "correctness": r.correctness_score / 100,
            "composite": r.composite_score,
            "error_type": _error_type(r),
            "generated_code": r.generated_code,
            "quality_reasoning": r.judge_reasoning.get("quality", ""),
            "correctness_reasoning": r.judge_reasoning.get("correctness", ""),
            "error_message": r.error_message,
        })
    return pd.DataFrame(rows)


def _error_type(r: EvalResult) -> str:
    if r.execution_score == 1.0:
        return "none"
    if "SyntaxError" in r.error_message or "IndentationError" in r.error_message:
        return "syntax"
    if "AssertionError" in r.error_message:
        return "wrong_output"
    if "TimeoutExpired" in r.error_message or r.error_message == "":
        return "timeout" if r.execution_score == 0.0 else "wrong_output"
    return "runtime"


_DIFF_COLOR = {"easy": "#4CAF50", "medium": "#FF9800", "hard": "#F44336"}
_DIFF_ORDER = ["easy", "medium", "hard"]

_CHART_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=13),
)
_MARGIN_DEFAULT = dict(t=30, b=10, l=10, r=10)

# ── page config & global CSS ──────────────────────────────────────────────────

st.set_page_config(page_title="CodeJudge", page_icon="🧑‍⚖️", layout="wide")

st.markdown("""
<style>
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1f35 0%, #252b45 100%);
        border: 1px solid #353d5e;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    [data-testid="metric-container"] label {
        color: #9ba3bf !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 26px !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 26px;
        font-weight: 600;
        font-size: 14px;
    }
    h2, h3 { margin-top: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

st.title("CodeJudge — LLM Code Evaluation Framework")

files = _result_files()
if not files:
    st.error("No result files found in `results/`. Run `python scripts/run_eval.py` first.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Run Overview", "Model Comparison", "Problem Drilldown"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Run overview
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.sidebar.header("Run selector")
    selected_file = st.sidebar.selectbox(
        "Result file",
        options=[str(f) for f in files],
        format_func=lambda p: Path(p).name,
        key="tab1_file",
    )

    results = _load_result_file(selected_file)
    df = _to_df(results)

    # ── metric cards ─────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Execution", f"{df['execution'].mean():.3f}")
    c2.metric("Avg Test Pass", f"{df['test_pass'].mean():.3f}")
    c3.metric("Avg Quality", f"{df['quality'].mean()*100:.1f}/100")
    c4.metric("Avg Correctness", f"{df['correctness'].mean()*100:.1f}/100")

    st.markdown("---")

    # ── composite bar chart ──────────────────────────────────────────────────
    st.subheader("Composite score per problem")
    bar_df = df[["problem_id", "difficulty", "composite"]].copy()

    fig_bar = px.bar(
        bar_df,
        x="problem_id",
        y="composite",
        color="difficulty",
        color_discrete_map=_DIFF_COLOR,
        labels={"composite": "Composite Score", "problem_id": ""},
        range_y=[0, 1.08],
        hover_data={"difficulty": True, "composite": ":.3f"},
    )
    fig_bar.update_traces(marker_line_width=0, opacity=0.9)
    fig_bar.update_layout(
        **_CHART_LAYOUT,
        margin=_MARGIN_DEFAULT,
        xaxis_tickangle=-45,
        xaxis_tickfont_size=11,
        yaxis_gridcolor="rgba(255,255,255,0.08)",
        yaxis_title="Score",
        legend_title="Difficulty",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── failure heatmap ───────────────────────────────────────────────────────
    st.subheader("Score heatmap — problems × dimensions")
    dims = ["execution", "test_pass", "quality", "correctness", "composite"]
    heat_df = df.set_index("problem_id")[dims].copy()

    st.dataframe(
        heat_df.style
            .background_gradient(cmap="RdYlGn", vmin=0, vmax=1, axis=None)
            .highlight_min(axis=0, props="font-weight: bold; border-bottom: 2px solid #c00;")
            .format("{:.2f}"),
        use_container_width=True,
        height=min(50 + len(heat_df) * 35, 700),
    )
    st.caption("Red = failing · Yellow = partial · Green = passing · **Bold underline** = worst in column")

    # ── failure breakdown ─────────────────────────────────────────────────────
    st.subheader("Failure type breakdown")
    failed = df[df["execution"] < 1.0]
    if failed.empty:
        st.success("All problems executed successfully.")
    else:
        breakdown = failed["error_type"].value_counts().reset_index()
        breakdown.columns = ["error_type", "count"]

        col_pie, col_bar = st.columns([1, 2])
        with col_pie:
            fig_pie = px.pie(
                breakdown,
                values="count",
                names="error_type",
                hole=0.5,
                color_discrete_sequence=["#F44336", "#FF9800", "#9C27B0", "#607D8B"],
            )
            fig_pie.update_traces(
                textposition="outside",
                textinfo="percent+label",
                pull=[0.05] * len(breakdown),
            )
            fig_pie.update_layout(**_CHART_LAYOUT, margin=_MARGIN_DEFAULT, showlegend=False, height=280)
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_bar:
            fig_hbar = px.bar(
                breakdown.sort_values("count"),
                x="count",
                y="error_type",
                orientation="h",
                color="error_type",
                color_discrete_sequence=["#F44336", "#FF9800", "#9C27B0", "#607D8B"],
                text="count",
                labels={"count": "Problems", "error_type": ""},
            )
            fig_hbar.update_traces(marker_line_width=0, textposition="outside")
            fig_hbar.update_layout(
                **_CHART_LAYOUT,
                margin=_MARGIN_DEFAULT,
                showlegend=False,
                xaxis_gridcolor="rgba(255,255,255,0.08)",
                height=280,
            )
            st.plotly_chart(fig_hbar, use_container_width=True)

    # ── per-difficulty summary ────────────────────────────────────────────────
    st.subheader("Scores by difficulty")
    diff_summary = (
        df.groupby("difficulty")[dims]
        .mean()
        .reindex([d for d in _DIFF_ORDER if d in df["difficulty"].unique()])
        .round(3)
    )
    st.dataframe(
        diff_summary.style
            .background_gradient(cmap="RdYlGn", vmin=0, vmax=1, axis=None)
            .format("{:.3f}"),
        use_container_width=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model comparison
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Compare two runs")

    col_a, col_b = st.columns(2)
    with col_a:
        baseline_file = st.selectbox(
            "Baseline run",
            options=[str(f) for f in files],
            format_func=lambda p: Path(p).name,
            key="baseline",
        )
    with col_b:
        candidate_file = st.selectbox(
            "Candidate run",
            options=[str(f) for f in files],
            index=min(1, len(files) - 1),
            format_func=lambda p: Path(p).name,
            key="candidate",
        )

    if baseline_file == candidate_file:
        st.info("Select two different runs to compare.")
    else:
        run_a = _load_result_file(baseline_file)
        run_b = _load_result_file(candidate_file)

        a_ids = {r.problem_id for r in run_a}
        b_ids = {r.problem_id for r in run_b}
        common_ids = a_ids & b_ids

        if not common_ids:
            st.warning(
                f"No overlapping problems between the two runs. "
                f"Baseline has: {sorted(a_ids)[:3]}{'...' if len(a_ids) > 3 else ''} "
                f"— Candidate has: {sorted(b_ids)[:3]}{'...' if len(b_ids) > 3 else ''}. "
                f"Select two runs that evaluated the same problem set."
            )
            st.stop()

        if len(common_ids) < len(a_ids) or len(common_ids) < len(b_ids):
            st.info(
                f"Comparing on {len(common_ids)} common problems "
                f"(baseline: {len(a_ids)}, candidate: {len(b_ids)})."
            )

        report = compare_runs(run_a, run_b)

        # ── delta table + diverging bar chart ─────────────────────────────────
        st.subheader("Dimension deltas (candidate − baseline)")
        a_map = {r.problem_id: r for r in run_a}
        b_map = {r.problem_id: r for r in run_b}
        delta_rows = []
        dim_labels = {
            "execution_score": "Execution",
            "test_pass_rate": "Test Pass Rate",
            "quality_score": "Quality (normalised)",
            "correctness_score": "Correctness (normalised)",
            "composite_score": "Composite",
        }
        for dim, label in dim_labels.items():
            delta = report.per_dimension_delta.get(dim, 0.0)
            common = set(a_map) & set(b_map)
            avg_a = sum(getattr(a_map[p], dim) for p in common) / len(common) if common else 0
            avg_b = sum(getattr(b_map[p], dim) for p in common) / len(common) if common else 0
            if dim in ("quality_score", "correctness_score"):
                avg_a /= 100; avg_b /= 100
            delta_rows.append({
                "Dimension": label,
                "Baseline": round(avg_a, 3),
                "Candidate": round(avg_b, 3),
                "Delta": round(delta, 3),
            })
        delta_df = pd.DataFrame(delta_rows)

        col_tbl, col_chart = st.columns([1, 1])
        with col_tbl:
            st.dataframe(
                delta_df.style
                    .background_gradient(cmap="RdYlGn", vmin=0, vmax=1, subset=["Baseline", "Candidate"])
                    .bar(subset=["Delta"], align="mid", color=["#F44336", "#4CAF50"], vmin=-0.1, vmax=0.1)
                    .format({"Baseline": "{:.3f}", "Candidate": "{:.3f}", "Delta": "{:+.3f}"}),
                use_container_width=True,
                hide_index=True,
            )

        with col_chart:
            bar_colors = ["#4CAF50" if d >= 0 else "#F44336" for d in delta_df["Delta"]]
            fig_delta = go.Figure(go.Bar(
                x=delta_df["Delta"],
                y=delta_df["Dimension"],
                orientation="h",
                marker_color=bar_colors,
                marker_line_width=0,
                text=[f"{d:+.3f}" for d in delta_df["Delta"]],
                textposition="outside",
                textfont=dict(size=12),
            ))
            fig_delta.add_vline(x=0, line_color="rgba(255,255,255,0.3)", line_width=1)
            fig_delta.update_layout(
                **_CHART_LAYOUT,
                xaxis_title="Delta (candidate − baseline)",
                xaxis_gridcolor="rgba(255,255,255,0.08)",
                yaxis_title=None,
                height=280,
                margin=dict(t=10, b=10, l=10, r=60),
            )
            st.plotly_chart(fig_delta, use_container_width=True)

        # ── regression / improvement lists ────────────────────────────────────
        col_r, col_i = st.columns(2)
        with col_r:
            st.subheader(f"Regressed ({len(report.problems_regressed)})")
            if report.problems_regressed:
                for pid in report.problems_regressed:
                    a_c = a_map[pid].composite_score
                    b_c = b_map[pid].composite_score
                    st.markdown(f"- **{pid}**: {a_c:.3f} → {b_c:.3f} (Δ {b_c-a_c:+.3f})")
            else:
                st.success("No regressions > 0.1")

        with col_i:
            st.subheader(f"Improved ({len(report.problems_improved)})")
            if report.problems_improved:
                for pid in report.problems_improved:
                    a_c = a_map[pid].composite_score
                    b_c = b_map[pid].composite_score
                    st.markdown(f"- **{pid}**: {a_c:.3f} → {b_c:.3f} (Δ {b_c-a_c:+.3f})")
            else:
                st.info("No improvements > 0.1")

        # ── category heatmap ──────────────────────────────────────────────────
        st.subheader("Category heatmap (avg scores by difficulty)")
        for label, bd in report.category_breakdown.items():
            if not bd:
                continue
            st.markdown(f"**{label.capitalize()}**")
            heat_rows = []
            for diff in _DIFF_ORDER:
                if diff in bd:
                    row = {"difficulty": diff}
                    row.update({k: round(v, 3) for k, v in bd[diff].items() if k != "count"})
                    heat_rows.append(row)
            if heat_rows:
                heat_df2 = pd.DataFrame(heat_rows).set_index("difficulty")
                st.dataframe(
                    heat_df2.style
                        .background_gradient(cmap="RdYlGn", vmin=0, vmax=1, axis=None)
                        .format("{:.3f}"),
                    use_container_width=True,
                )


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Problem drilldown
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Problem drilldown")

    drilldown_file = st.selectbox(
        "Result file",
        options=[str(f) for f in files],
        format_func=lambda p: Path(p).name,
        key="drilldown_file",
    )
    drill_results = _load_result_file(drilldown_file)
    drill_df = _to_df(drill_results)
    problems = _load_problems()

    problem_ids = drill_df["problem_id"].tolist()
    selected_pid = st.selectbox("Select problem", problem_ids)

    row = drill_df[drill_df["problem_id"] == selected_pid].iloc[0]
    prob = problems.get(selected_pid)

    if prob:
        diff_badge = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}.get(prob.difficulty, "⚪")
        st.markdown(f"### {diff_badge} {prob.title}  `{selected_pid}` · *{prob.difficulty}*")
        st.markdown(prob.description)

        with st.expander("Examples", expanded=False):
            for ex in prob.examples:
                st.markdown(f"- **Input:** `{ex.input}` → **Output:** `{ex.output}`")

    # ── score cards ───────────────────────────────────────────────────────────
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Execution", f"{row['execution']:.2f}")
    s2.metric("Test Pass", f"{row['test_pass']:.2f}")
    s3.metric("Quality", f"{row['quality']*100:.0f}/100")
    s4.metric("Correctness", f"{row['correctness']*100:.0f}/100")
    s5.metric("Composite", f"{row['composite']:.3f}")

    # ── radar chart ───────────────────────────────────────────────────────────
    radar_dims = ["Execution", "Test Pass", "Quality", "Correctness", "Composite"]
    radar_vals = [
        row["execution"],
        row["test_pass"],
        row["quality"],
        row["correctness"],
        row["composite"],
    ]
    fig_radar = go.Figure(go.Scatterpolar(
        r=radar_vals + [radar_vals[0]],
        theta=radar_dims + [radar_dims[0]],
        fill="toself",
        fillcolor="rgba(92, 133, 214, 0.25)",
        line=dict(color="#5C85D6", width=2),
        marker=dict(size=6, color="#5C85D6"),
    ))
    fig_radar.update_layout(
        **_CHART_LAYOUT,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickfont_size=10, gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=300,
        margin=dict(t=20, b=20, l=40, r=40),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")

    # ── generated code ────────────────────────────────────────────────────────
    st.subheader("Generated code")
    if row["generated_code"]:
        st.code(row["generated_code"], language="python")
    else:
        st.error("No code generated.")

    if row["error_message"]:
        with st.expander("Error output", expanded=True):
            st.code(row["error_message"], language="text")

    # ── judge reasoning ───────────────────────────────────────────────────────
    st.subheader("Judge reasoning")
    j1, j2 = st.columns(2)
    with j1:
        score_color = "green" if row["quality"] >= 0.8 else "orange" if row["quality"] >= 0.5 else "red"
        st.markdown(f"**Quality score: :{score_color}[{row['quality']*100:.0f}/100]**")
        reasoning = row["quality_reasoning"]
        st.info(reasoning if reasoning else "No reasoning available.")

    with j2:
        score_color = "green" if row["correctness"] >= 0.8 else "orange" if row["correctness"] >= 0.5 else "red"
        st.markdown(f"**Correctness score: :{score_color}[{row['correctness']*100:.0f}/100]**")
        reasoning = row["correctness_reasoning"]
        st.info(reasoning if reasoning else "No reasoning available.")

    # ── hidden test results ───────────────────────────────────────────────────
    if prob:
        st.subheader("Hidden test results")
        from codejudge.eval.sandbox import Sandbox
        if row["generated_code"] and st.button("Run hidden tests now"):
            sandbox = Sandbox()
            cols = st.columns(len(prob.hidden_tests))
            for i, (test, col) in enumerate(zip(prob.hidden_tests, cols)):
                result = sandbox.execute(row["generated_code"], test.test_code)
                if result.success:
                    col.success(f"Test {i+1} ✓")
                else:
                    col.error(f"Test {i+1} ✗")
                    col.code(result.stderr[:200], language="text")
        else:
            n_pass = round(row["test_pass"] * (len(prob.hidden_tests) if prob else 5))
            n_total = len(prob.hidden_tests) if prob else 5
            for i in range(n_total):
                status = "✅ Pass" if i < n_pass else "❌ Fail"
                st.markdown(f"- Test {i+1}: {status}")

    # ── reference solution ────────────────────────────────────────────────────
    if prob:
        with st.expander("Reference solution", expanded=False):
            st.code(prob.reference_solution, language="python")
