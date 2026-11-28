"""Optional Streamlit UI for AI Analyst Crew (`streamlit run app.py`)."""

from __future__ import annotations

import streamlit as st

from analyst.config import Settings
from analyst.guardrails import InputValidationError
from analyst.graph import run_analysis

st.set_page_config(page_title="AI Analyst Crew", layout="wide")
st.title("AI Analyst Crew")
st.caption("Multi-agent company research with critic review, guardrails, and observability")

with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["groq", "gemini", "ollama", "mock"], index=3)
    model = st.text_input("Model override (optional)", value="")
    max_revisions = st.slider("Max Critic Revisions", min_value=0, max_value=3, value=2)

company = st.text_input("Company name", placeholder="e.g. Infosys")

if st.button("Run Analyst Crew", type="primary") and company:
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

        col_report, col_meta = st.columns([2, 1])
        with col_report:
            st.markdown(state["report"])
        with col_meta:
            st.subheader("Critic Evaluation")
            st.metric("Overall Score", f"{critique.get('overall', 0.0)} / 10")
            st.metric("Status", state["status"])
            st.metric("Revisions", state["revision"])
            if critique.get("scores"):
                st.json(critique["scores"])

            st.subheader("Observability Summary")
            st.metric("Total Tokens", summary["total_tokens"])
            st.metric("Wall Time (s)", summary["wall_time_s"])
            st.metric("Total Cost ($)", f"{summary['total_cost_usd']:.6f}")
            st.dataframe(summary["by_agent"])
