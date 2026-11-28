"""Optional Streamlit UI for AI Analyst Crew (`streamlit run app.py`)."""

from __future__ import annotations

import streamlit as st

from analyst.config import Settings
from analyst.guardrails import InputValidationError
from analyst.graph import run_analysis

st.set_page_config(page_title="AI Analyst Crew", page_icon=":bar_chart:", layout="wide")
st.title("AI Analyst Crew")
st.caption("Multi-agent company research with critic loop, deterministic guardrails, and observability")

with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["mock", "groq", "gemini", "ollama"], index=0)
    model = st.text_input("Model override (optional)", value="")
    max_revisions = st.slider("Max Critic Revisions", min_value=0, max_value=3, value=2)

col_input, col_btn = st.columns([4, 1], vertical_alignment="bottom")
with col_input:
    company = st.text_input("Company name", value="Infosys", placeholder="e.g. Infosys")
with col_btn:
    run_clicked = st.button("Run Analyst Crew", type="primary", use_container_width=True)

if run_clicked and company:
    try:
        settings = Settings.from_env(
            provider=provider,
            model=model or None,
            max_revisions=max_revisions,
        )
        with st.spinner(f"Researching {company} using {provider}..."):
            result = run_analysis(company, settings=settings, save_trace=True)
    except InputValidationError as exc:
        st.error(f"Invalid input: {exc}")
    except Exception as exc:
        st.error(f"Run failed: {exc}")
    else:
        state = result["state"]
        summary = result["trace_summary"]
        critique = state["critique"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Critic Score", f"{critique.get('overall', 0.0)} / 10")
        m2.metric("Status", state["status"].upper())
        m3.metric("Revisions", state["revision"])
        m4.metric("Total Tokens", f"{summary['total_tokens']:,}")
        m5.metric("Wall Time", f"{summary['wall_time_s']:.2f}s")

        st.divider()
        col_report, col_meta = st.columns([3, 2], gap="large")
        with col_report:
            st.markdown(state["report"])
        with col_meta:
            st.subheader("Critic Rubric Scores")
            if critique.get("scores"):
                st.json(critique["scores"])
            st.subheader("Per-Agent Observability")
            st.dataframe(summary["by_agent"], use_container_width=True)
            st.caption(f"Run ID: `{result['run_id']}` | Cost: `${summary['total_cost_usd']:.6f}`")
