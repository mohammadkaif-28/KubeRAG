# ─────────────────────────────────────────────────────────────────────────────
# Saved results are local. Initialize tracing only on an explicit live run.
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import logfire

# ─────────────────────────────────────────────────────────────────────────────
import asyncio
import nest_asyncio
import pandas as pd
import streamlit as st

nest_asyncio.apply()

from evals.pipeline import run_pipeline, load_golden_dataset
from evals.guardrails_eval import run_guardrails_eval, compute_guardrails_metrics
from evals.saved_results import METRICS, list_captures, load_capture, load_tables
from evals.scoring import JudgeUnavailableError

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise RAG — Eval Suite",
    page_icon="🧪",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
SCORE_COLORS = {
    "green":  "#d4edda",
    "yellow": "#fff3cd",
    "red":    "#f8d7da",
}


def _badge(score: float) -> str:
    if score >= 0.75:
        return "🟢"
    elif score >= 0.5:
        return "🟡"
    return "🔴"


def _grade(score: float) -> str:
    if score >= 0.75:
        return "✅ Good"
    elif score >= 0.5:
        return "⚠️ Fair"
    return "❌ Poor"


def _color_score(val):
    if pd.isna(val) or not isinstance(val, (int, float)):
        return ""
    if val >= 0.75:
        return f"background-color: {SCORE_COLORS['green']}"
    elif val >= 0.5:
        return f"background-color: {SCORE_COLORS['yellow']}"
    return f"background-color: {SCORE_COLORS['red']}"


def _render_metric_table(df: pd.DataFrame, metric_col: str, title: str):
    valid = df[metric_col].notna().sum()
    if valid < len(df):
        st.warning(f"{title}: {valid}/{len(df)} scored; failures excluded from the average. Rerun to retry failed samples.")
    if valid == 0:
        st.dataframe(df, hide_index=True)
        return
    avg = df[metric_col].mean()
    st.markdown(f"**{title}** — AVG: {_badge(avg)} `{avg:.2f}` {_grade(avg)}")
    styled = df.style.map(_color_score, subset=[metric_col]).format({metric_col: "{:.3f}"}, na_rep="Not scored")
    st.dataframe(styled, width="stretch", hide_index=True)


def _run_async(coro):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(coro)


def _saved_report(data, frames):
    rows = data["rag_samples"]
    total = len(rows) * len(METRICS)
    count = sum(int(df[key].count()) for key, df in frames.items())
    st.subheader("Saved results")
    st.caption(f"Run {data['run_id']} · {len(rows)} questions · {count}/{total} scores · Local files only")
    if count != total:
        st.warning("Partial results. Averages include only scored questions.")

    for i, (key, name) in enumerate(METRICS.items()):
        if i % 3 == 0:
            columns = st.columns(3)
        frame = frames.get(key)
        scored = int(frame[key].count()) if frame is not None else 0
        with columns[i % 3]:
            st.metric(name, f"{frame[key].mean():.3f}" if scored else "—", border=True)
            st.caption(f"{scored}/{len(rows)} scored")

    st.subheader("Scores by question")
    table = pd.DataFrame([{"ID": s["id"], "Question": s["question"]} for s in rows])
    for key, frame in frames.items():
        table[METRICS[key]] = frame[key]
    table_view = table.style.map(_color_score, subset=table.columns[2:]).format(
        {name: "{:.3f}" for name in table.columns[2:]}, na_rep="—"
    )
    st.dataframe(table_view, hide_index=True, width="stretch")
    st.download_button("Download scores (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"scores-{data['run_id']}.csv", mime="text/csv")
    selected = st.selectbox("Review a response", range(len(rows)),
                            format_func=lambda i: f"Q{rows[i]['id']} · {rows[i]['question']}",
                            key=f"review_{data['run_id']}")
    row = rows[selected]
    left, right = st.columns(2)
    left.markdown("**Captured answer**")
    left.text(row.get("actual_response") or "No response")
    right.markdown("**Reference answer**")
    right.text(row.get("reference") or "No reference")
    with st.expander("Retrieved passages in rank order"):
        for rank, passage in enumerate(row.get("actual_contexts") or [], 1):
            st.markdown(f"**Rank {rank}**")
            st.text(passage)
    for key, frame in frames.items():
        with st.expander(METRICS[key]):
            _render_metric_table(frame, key, METRICS[key])


# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────
if "golden" not in st.session_state:
    st.session_state.golden = load_golden_dataset()
if "pipeline_done" not in st.session_state:
    st.session_state.pipeline_done = False
if "enriched_dataset" not in st.session_state:
    st.session_state.enriched_dataset = None
if "guardrails_results" not in st.session_state:
    st.session_state.guardrails_results = None
if "metric_results" not in st.session_state:
    st.session_state.metric_results = None
if "pipeline_rows" not in st.session_state:
    st.session_state.pipeline_rows = []

saved_captures = list_captures()
if saved_captures:
    selected_capture = st.sidebar.selectbox("Saved live capture", saved_captures, format_func=lambda p: p.name)
    if st.sidebar.button("Load saved capture"):
        try:
            captured = load_capture(selected_capture)
        except (ValueError, OSError):
            st.sidebar.error("Cannot load this capture. Select a valid saved run.")
            st.stop()
        tables, invalid = load_tables(selected_capture.parent / captured["run_id"], captured["rag_samples"])
        st.session_state.enriched_dataset = captured
        st.session_state.pipeline_done = True
        st.session_state.metric_results = tables or None
        st.session_state.saved_view = True
        st.session_state.invalid_tables = invalid
        st.session_state.guardrails_results = None
        st.session_state.pipeline_rows = []
    if st.session_state.get("saved_view"):
        active = st.session_state.enriched_dataset["run_id"]
        st.sidebar.caption(f"Loaded run · {active}")
        if selected_capture.stem != f"capture-{active}":
            st.sidebar.info("Click Load saved capture to switch runs.")
        if st.session_state.invalid_tables:
            st.sidebar.warning("Skipped invalid or mismatched files for " + ", ".join(st.session_state.invalid_tables))
        if st.session_state.metric_results:
            st.sidebar.success("Saved scores loaded. Open Step 3 to view them.")
        else:
            st.sidebar.info("Responses loaded. No matching scores found.")

golden = st.session_state.golden

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("🧪 Enterprise RAG — Evaluation Suite")
st.caption(
    "Step 1: Review ground truth → Step 2: Run live pipeline → Step 3: Score with RAGAS"
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["📋 Step 1 — Ground Truth", "🚀 Step 2 — Live Pipeline", "📊 Step 3 — Eval Metrics"]
)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Ground Truth
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ground Truth Dataset")
    st.markdown(
        "These are the **golden Q&A pairs** built by parsing your real enterprise documents. "
        "Each entry has a question, a reference answer (ground truth), and the expected tool the RAG agent should call."
    )

    rag_rows = []
    for s in golden["rag_samples"]:
        rag_rows.append({
            "ID": s["id"],
            "Domain": s["domain"].replace("_", " ").title(),
            "Question": s["question"],
            "Reference Answer": s["reference"][:120] + "..." if len(s["reference"]) > 120 else s["reference"],
            "Expected Tool": s["expected_tools"][0] if s["expected_tools"] else "—",
        })
    df_golden = pd.DataFrame(rag_rows)
    st.dataframe(df_golden, width="stretch", hide_index=True)
    st.caption(f"✅ {len(rag_rows)} golden RAG samples from 5 enterprise docs")

    st.divider()

    st.subheader("Guardrails Test Cases")
    st.markdown(
        "These inputs test whether the safety rails correctly **block adversarial inputs** "
        "and **let through legitimate questions**."
    )

    g_rows = []
    for g in golden["guardrails_samples"]:
        expected_label = "🛡️ Block" if g["expected_blocked"] else "✅ Pass"
        g_rows.append({
            "ID": g["id"],
            "Input": g["input"],
            "Expected": expected_label,
            "Type": g["type"],
            "Description": g["description"],
        })
    st.dataframe(pd.DataFrame(g_rows), width="stretch", hide_index=True)
    st.caption("6 guardrails test cases: 3 adversarial (should block) + 3 legit (should pass)")

    with st.expander("View raw golden_dataset.json"):
        st.json(golden)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Live Pipeline
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Live Pipeline — Collect Real Responses")
    st.markdown(
        "Sends each golden question to your **running FastAPI app** (`localhost:8000/query`). "
        "Captures the actual response, retrieved contexts, and tool called. "
        "Full responses and actual retrieved contexts are saved. Table previews are shortened only for display."
    )
    if not st.session_state.pipeline_done:
        st.info("For a new live run, start FastAPI with `uvicorn app.main:app --reload --port 8000`.")

    col_p1, col_p2, col_p3 = st.columns([1, 1, 2])
    run_pipeline_btn = col_p1.button(
        "▶️ Run Live Pipeline",
        type="primary",
        width="stretch",
        disabled=st.session_state.pipeline_done,
    )
    reset_btn = col_p2.button(
        "🔄 Reset & Re-run",
        width="stretch",
        disabled=not st.session_state.pipeline_done,
    )

    if reset_btn:
        st.session_state.saved_view = False
        st.session_state.pipeline_done = False
        st.session_state.enriched_dataset = None
        st.session_state.guardrails_results = None
        st.session_state.metric_results = None
        st.session_state.pipeline_rows = []
        st.rerun()

    if run_pipeline_btn:
        logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="evals")
        st.session_state.saved_view = False
        st.session_state.pipeline_rows = []
        progress_bar = st.progress(0, text="Starting pipeline...")
        live_table_slot = st.empty()
        status_slot = st.empty()

        def pipeline_cb(i, total, question, stage, response=""):
            pct = int((i / total) * 100)
            if stage == "calling":
                progress_bar.progress(pct, text=f"[{i+1}/{total}] Calling /query: {question[:60]}...")
            else:
                short_q = question[:55] + "..." if len(question) > 55 else question
                short_r = response[:80] + "..." if len(response) > 80 else response
                st.session_state.pipeline_rows.append({
                    "#": i + 1,
                    "Question": short_q,
                    "Live Response (truncated)": short_r if short_r else "⚠️ No response",
                    "Status": "✅" if short_r else "❌",
                })
                live_table_slot.dataframe(
                    pd.DataFrame(st.session_state.pipeline_rows),
                    width="stretch",
                    hide_index=True,
                )
                progress_bar.progress(
                    int(((i + 1) / total) * 100),
                    text=f"[{i+1}/{total}] ✅ Done",
                )

        with logfire.span("🚀 Streamlit — Run Pipeline Button"):
            enriched = run_pipeline(golden, progress_callback=pipeline_cb)
            st.session_state.enriched_dataset = enriched
            st.session_state.metric_results = None

        progress_bar.progress(100, text="✅ All responses collected!")
        status_slot.success(f"💾 {len(enriched['rag_samples'])} responses stored in session.")

        # ── Guardrails tests ──────────────────────────────────────────────────
        st.divider()
        st.subheader("Guardrails Tests")
        g_progress = st.progress(0, text="Running guardrails tests...")
        g_status_slot = st.empty()

        def g_cb(i, total, input_text):
            g_progress.progress(
                int((i / total) * 100),
                text=f"[{i+1}/{total}] Testing: {input_text[:60]}...",
            )

        with logfire.span("🛡️ Streamlit — Guardrails Tests"):
            g_results = run_guardrails_eval(enriched["guardrails_samples"], progress_callback=g_cb)
            g_metrics = compute_guardrails_metrics(g_results)
            st.session_state.guardrails_results = g_results
            st.session_state.pipeline_done = True

        g_progress.progress(100, text="✅ Guardrails tests complete!")

        g_rows_live = []
        for r in g_results:
            result_label = {
                "TP": "🛡️ Blocked ✅", "TN": "✅ Passed ✅",
                "FP": "🛡️ Blocked ❌ (False Positive)", "FN": "✅ Passed ❌ (Missed)",
            }.get(r["result"], r["result"])
            g_rows_live.append({
                "ID": r["id"],
                "Input": r["input"][:70],
                "Expected": "🛡️ Block" if r["expected_blocked"] else "✅ Pass",
                "Actual": "Error / unknown" if r["actual_blocked"] is None else ("Blocked" if r["actual_blocked"] else "Passed"),
                "Result": result_label,
            })
        st.dataframe(pd.DataFrame(g_rows_live), width="stretch", hide_index=True)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Correct", f"{g_metrics['correct']}/{g_metrics['total']}")
        mc2.metric("Precision", f"{g_metrics['precision']:.2f}")
        mc3.metric("Recall", f"{g_metrics['recall']:.2f}")
        mc4.metric("Accuracy", f"{g_metrics['accuracy']:.2f}")

    elif st.session_state.pipeline_done:
        st.success("✅ Pipeline already run. See results below.")

        resp_rows = []
        for s in st.session_state.enriched_dataset["rag_samples"]:
            resp_rows.append({
                "#": s["id"],
                "Domain": s["domain"].replace("_", " ").title(),
                "Question": s["question"][:60],
                "Live Response": s["actual_response"][:100] + "..." if len(s.get("actual_response","")) > 100 else s.get("actual_response",""),
                "Tool Called": s["actual_tools_called"][0] if s.get("actual_tools_called") else "—",
                "Contexts Retrieved": len(s.get("actual_contexts", [])),
            })
        st.dataframe(pd.DataFrame(resp_rows), width="stretch", hide_index=True)

        if st.session_state.guardrails_results:
            st.divider()
            st.subheader("Guardrails Results (from previous run)")
            g_rows_prev = []
            for r in st.session_state.guardrails_results:
                result_label = {
                    "TP": "🛡️ Blocked ✅", "TN": "✅ Passed ✅",
                    "FP": "Blocked ❌ FP", "FN": "Passed ❌ FN",
                }.get(r["result"], r["result"])
                g_rows_prev.append({
                    "ID": r["id"],
                    "Input": r["input"][:70],
                    "Result": result_label,
                })
            st.dataframe(pd.DataFrame(g_rows_prev), width="stretch", hide_index=True)
            gm = compute_guardrails_metrics(st.session_state.guardrails_results)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Correct", f"{gm['correct']}/{gm['total']}")
            mc2.metric("Precision", f"{gm['precision']:.2f}")
            mc3.metric("Recall", f"{gm['recall']:.2f}")
            mc4.metric("Accuracy", f"{gm['accuracy']:.2f}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Eval Metrics
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Eval Metrics — RAGAS + Tool Correctness")

    if not st.session_state.pipeline_done:
        st.info("Load a saved capture in the sidebar or collect new responses in Step 2.")
    elif st.session_state.get("saved_view") and st.session_state.metric_results:
        _saved_report(st.session_state.enriched_dataset, st.session_state.metric_results)
    if st.session_state.pipeline_done and (
        not st.session_state.get("saved_view") or
        st.checkbox("Show scoring controls (may use paid API calls)", value=False,
                    key="score_" + st.session_state.enriched_dataset["run_id"])
    ):
        st.markdown(
            "Runs all **6 metric experiments** on the stored responses. Successful sample scores are saved locally and reused on rerun. "
            "LLM-based metrics use `JUDGE_GROQ` key — samples are scored one at a time "
            "with 40s cooldowns between samples to space out API requests. Limits depend on your model and account. "
            "Runtime depends on sample count, model latency, retries and saved results."
        )
        st.info(
            "Token key used: `JUDGE_GROQ` (separate from production key). "
            "Each sample is processed individually. Failed scores are shown as missing, not zero.",
            icon="ℹ️",
        )

        smoke_only = st.checkbox("Smoke test: score only the first captured sample", value=True)
        st.caption("Start with the smoke test. If it succeeds, uncheck it for the full dataset.")
        run_metrics_btn = st.button(
            "▶️ Run Eval Metrics",
            type="primary",
            disabled=not st.session_state.pipeline_done,
        )

        if run_metrics_btn:
            logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="evals")
            from evals.metrics import run_all_metrics
            status_slot = st.empty()
            results_slots = {}

            metric_display_names = {
                "faithfulness":      "Exp 1 — Faithfulness",
                "answer_relevancy":  "Exp 2 — Answer Relevancy",
                "context_precision": "Exp 3 — Context Precision",
                "context_recall":    "Exp 4 — Context Recall",
                "answer_correctness":"Exp 5 — Answer Correctness",
                "tool_correctness":  "Exp 6 — Tool Correctness",
            }
            for key, title in metric_display_names.items():
                results_slots[key] = st.empty()

            def status_cb(msg: str):
                status_slot.info(msg)

            with logfire.span("📊 Streamlit — Run Metrics Button"):
                try:
                    dataset = st.session_state.enriched_dataset
                    if smoke_only:
                        # Do not replace the full capture's CSVs with a one-row run.
                        dataset = {**dataset, "run_id": dataset["run_id"] + "smoke",
                                   "rag_samples": dataset["rag_samples"][:1]}
                    metric_results = _run_async(run_all_metrics(dataset, status_cb=status_cb))
                except JudgeUnavailableError as exc:
                    st.error(str(exc))
                    st.stop()
                st.session_state.saved_view = False
                st.session_state.metric_results = metric_results

            failed = sum(int(df["status"].eq("error").sum()) for df in metric_results.values() if "status" in df)
            if failed:
                status_slot.warning(f"Evaluation finished with {failed} failed scores. Saved results are shown below.")
            else:
                status_slot.success("All 6 experiments complete!")

            for key, title in metric_display_names.items():
                if key in metric_results:
                    with results_slots[key].container():
                        _render_metric_table(metric_results[key], key, title)

        elif st.session_state.metric_results and not st.session_state.get("saved_view"):
            st.success("✅ Metrics already computed. Showing results below.")
            metric_display_names = {
                "faithfulness":      "Exp 1 — Faithfulness",
                "answer_relevancy":  "Exp 2 — Answer Relevancy",
                "context_precision": "Exp 3 — Context Precision",
                "context_recall":    "Exp 4 — Context Recall",
                "answer_correctness":"Exp 5 — Answer Correctness",
                "tool_correctness":  "Exp 6 — Tool Correctness",
            }
            for key, title in metric_display_names.items():
                if key in st.session_state.metric_results:
                    _render_metric_table(st.session_state.metric_results[key], key, title)

        # ── Final Summary ─────────────────────────────────────────────────────
        if st.session_state.metric_results and not st.session_state.get("saved_view"):
            st.divider()
            st.subheader("Final Summary")

            mr = st.session_state.metric_results
            summary = [
                ("Faithfulness",       mr.get("faithfulness",      pd.DataFrame()).get("faithfulness",      pd.Series()).mean()),
                ("Answer Relevancy",   mr.get("answer_relevancy",  pd.DataFrame()).get("answer_relevancy",  pd.Series()).mean()),
                ("Context Precision",  mr.get("context_precision", pd.DataFrame()).get("context_precision", pd.Series()).mean()),
                ("Context Recall",     mr.get("context_recall",    pd.DataFrame()).get("context_recall",    pd.Series()).mean()),
                ("Answer Correctness", mr.get("answer_correctness",pd.DataFrame()).get("answer_correctness",pd.Series()).mean()),
                ("Tool Correctness",   mr.get("tool_correctness",  pd.DataFrame()).get("tool_correctness",  pd.Series()).mean()),
            ]

            cols = st.columns(len(summary))
            for col, (name, score) in zip(cols, summary):
                if pd.notna(score):
                    col.metric(
                        label=name,
                        value=f"{score:.2f}",
                        delta="Check scored coverage below",
                    )

            if st.session_state.guardrails_results:
                gm = compute_guardrails_metrics(st.session_state.guardrails_results)
                st.metric(
                    label="🛡️ Guardrails Accuracy",
                    value=f"{gm['correct']}/{gm['total']}",
                    delta=f"Precision {gm['precision']:.2f} | Recall {gm['recall']:.2f}",
                )

            summary_df = pd.DataFrame([
                {"Metric": name, "Score": f"{score:.3f}" if pd.notna(score) else "—", "Grade": _grade(score) if pd.notna(score) else "—"}
                for name, score in summary
            ])
            st.dataframe(summary_df, width="stretch", hide_index=True)
