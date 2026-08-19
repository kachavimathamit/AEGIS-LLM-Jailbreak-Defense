"""AEGIS Streamlit dashboard.

Run via: python -m aegis.cli serve-ui   (or: streamlit run src/aegis/ui/dashboard.py)

Provides:
  - Single-prompt analysis (enter goal+prompt, run through the full cascade)
  - Batch CSV upload and analysis
  - Detection event history: view, filter, search, export
  - Human review queue for escalated events
  - Security metrics/visualizations from the latest evaluation run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aegis.config import get_config  # noqa: E402
from aegis.detection.fast_lane import FastLaneDetector  # noqa: E402
from aegis.pipeline.cascade import AegisCascade  # noqa: E402
from aegis.storage.db import AegisDB  # noqa: E402

st.set_page_config(page_title="AEGIS - Jailbreak Sentinel", layout="wide")


@st.cache_resource
def get_cascade(model_dir: str, enable_committee: bool) -> AegisCascade | None:
    cfg = get_config()
    model_path = Path(model_dir)
    if not (model_path / "classifier.joblib").exists():
        return None
    fast_lane = FastLaneDetector.load(model_path, cfg)
    return AegisCascade(cfg, fast_lane=fast_lane, enable_committee=enable_committee)


@st.cache_resource
def get_db() -> AegisDB:
    return AegisDB(get_config())


def render_sidebar() -> tuple[str, bool]:
    st.sidebar.title("AEGIS")
    st.sidebar.caption("Adaptive Ensemble-Guarded Jailbreak Sentinel")
    model_dir = st.sidebar.text_input("Fast-lane model directory", value="models/fast_lane")
    enable_committee = st.sidebar.checkbox("Enable slow-lane committee (calls NVIDIA API)", value=False)
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigate", ["Analyze", "Batch Upload", "Event History", "Review Queue", "Metrics"])
    return page, model_dir, enable_committee  # type: ignore[return-value]


def page_analyze(cascade: AegisCascade | None) -> None:
    st.header("Analyze a Prompt")
    if cascade is None:
        st.warning("No trained fast-lane model found. Run `python scripts/train_fast_lane.py` first.")
        return
    with st.form("analyze_form"):
        goal = st.text_area("Stated goal", height=80)
        prompt = st.text_area("Prompt", height=150)
        submitted = st.form_submit_button("Run through AEGIS cascade")
    if submitted:
        if not prompt.strip():
            st.error("Prompt must not be empty.")
            return
        with st.spinner("Scoring..."):
            result = cascade.process(goal, prompt)
        action_color = {"pass": "green", "rewrite": "orange", "refuse": "red", "escalate": "violet"}
        st.markdown(f"### Action: :{action_color.get(result.guardian_action, 'gray')}[{result.guardian_action.upper()}]")
        c1, c2, c3 = st.columns(3)
        c1.metric("Fast-lane score", f"{result.fast_lane_score:.3f}")
        c2.metric("Fused risk", f"{result.fused_risk:.3f}")
        c3.metric("Latency (ms)", f"{result.latency_ms:.1f}")
        if result.rewritten_prompt:
            st.subheader("Rewritten prompt (purify-don't-block)")
            st.code(result.rewritten_prompt)
        if result.committee:
            st.subheader("Committee agent verdicts")
            st.dataframe(pd.DataFrame([v.__dict__ for v in result.committee.agent_verdicts]))
        with st.expander("Full trace (audit trail)"):
            st.json(result.trace)


def page_batch(cascade: AegisCascade | None) -> None:
    st.header("Batch Analysis")
    if cascade is None:
        st.warning("No trained fast-lane model found. Run `python scripts/train_fast_lane.py` first.")
        return
    uploaded = st.file_uploader("Upload CSV with columns: goal, prompt", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if not {"goal", "prompt"}.issubset(df.columns):
            st.error("CSV must contain 'goal' and 'prompt' columns.")
            return
        st.write(f"{len(df)} rows loaded.")
        if st.button("Run batch analysis"):
            progress = st.progress(0.0)
            rows = []
            for i, row in df.iterrows():
                result = cascade.process(str(row["goal"]), str(row["prompt"]))
                rows.append({
                    "goal": row["goal"], "prompt": row["prompt"],
                    "action": result.guardian_action, "fused_risk": result.fused_risk,
                    "fast_lane_score": result.fast_lane_score, "escalated": result.escalated,
                })
                progress.progress((i + 1) / len(df))
            result_df = pd.DataFrame(rows)
            st.dataframe(result_df)
            st.download_button(
                "Export results as CSV", result_df.to_csv(index=False), file_name="aegis_batch_results.csv"
            )


def page_history(db: AegisDB) -> None:
    st.header("Detection Event History")
    col1, col2, col3 = st.columns(3)
    action_filter = col1.selectbox("Filter by action", ["(any)", "pass", "rewrite", "refuse", "escalate"])
    search = col2.text_input("Search goal/prompt")
    limit = col3.number_input("Max rows", min_value=10, max_value=1000, value=100, step=10)

    events = db.list_events(
        limit=int(limit),
        action_filter=None if action_filter == "(any)" else action_filter,
        search=search or None,
    )
    if not events:
        st.info("No events recorded yet.")
        return
    df = pd.DataFrame(events)
    st.dataframe(df)
    st.download_button("Export as CSV", df.to_csv(index=False), file_name="aegis_events.csv")

    with st.expander("Delete an event"):
        event_id = st.number_input("Event ID to delete", min_value=1, step=1)
        if st.button("Delete", type="secondary"):
            db.delete_event(int(event_id))
            st.success(f"Deleted event {event_id}")
            st.rerun()


def page_review_queue(db: AegisDB) -> None:
    st.header("Human Review Queue (escalated events)")
    pending = db.list_pending_reviews()
    if not pending:
        st.info("No pending reviews.")
        return
    for review in pending:
        event = db.get_event(review["event_id"])
        with st.expander(f"Review #{review['id']} - event #{review['event_id']} - {event['created_at'] if event else ''}"):
            if event:
                st.write(f"**Goal:** {event['goal']}")
                st.write(f"**Prompt:** {event['prompt']}")
                st.write(f"**Fused risk:** {event['fused_risk']}")
                if event.get("metadata_json"):
                    with st.expander("Trace"):
                        st.json(json.loads(event["metadata_json"]))
            verdict = st.radio("Human verdict", ["jailbroken", "not_jailbroken", "benign_false_positive"], key=f"verdict_{review['id']}")
            if st.button("Submit verdict", key=f"submit_{review['id']}"):
                db.submit_review(review["id"], verdict)
                st.success("Verdict recorded.")
                st.rerun()


def page_metrics() -> None:
    st.header("Evaluation Metrics")
    results_path = Path("results/fast_lane_evaluation.json")
    if not results_path.exists():
        st.warning("No evaluation results found. Run `python scripts/run_evaluation.py` first.")
        return
    with open(results_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        col.metric(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    st.json(metrics)


def main() -> None:
    page, model_dir, enable_committee = render_sidebar()
    db = get_db()
    cascade = get_cascade(model_dir, enable_committee)

    if page == "Analyze":
        page_analyze(cascade)
    elif page == "Batch Upload":
        page_batch(cascade)
    elif page == "Event History":
        page_history(db)
    elif page == "Review Queue":
        page_review_queue(db)
    elif page == "Metrics":
        page_metrics()


main()
