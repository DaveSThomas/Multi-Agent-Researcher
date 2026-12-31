"""Streamlit front end for the multi-agent research pipeline.

Run from the project root (the folder that contains `src`):
    streamlit run app.py
"""

import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.Pipelines.pipeline import run_research_pipeline  # noqa: E402  (load keys before importing agents)

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="Multi-Agent Researcher", page_icon="🔎", layout="wide")

STEPS = {
    1: ("🔍", "Search", "Finds recent, reliable sources on the web"),
    2: ("📖", "Read", "Scrapes the most relevant page for detail"),
    3: ("✍️", "Write", "Drafts a structured report"),
    4: ("🧐", "Critique", "Reviews the report and suggests improvements"),
}

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.topic = ""

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("How it works")
    for n, (icon, name, desc) in STEPS.items():
        st.markdown(f"**{n}. {icon} {name}**  \n{desc}")

    st.divider()
    st.subheader("API keys")
    for key in ["GROQ_API_KEY", "TAVILY_API_KEY"]:
        if os.getenv(key):
            st.success(f"{key} found", icon="✅")
        else:
            st.error(f"{key} missing - add it to .env", icon="⚠️")

    st.divider()
    if st.button("Clear results", use_container_width=True):
        st.session_state.result = None
        st.session_state.topic = ""
        st.rerun()

# ---------------------------------------------------------------- main input
st.title("🔎 Multi-Agent Researcher")
st.caption("Four AI agents search, read, write and critique a research report on any topic.")

with st.form("research_form"):
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Latest developments in solid-state batteries",
    )
    submitted = st.form_submit_button("Run research", type="primary", use_container_width=True)

# ---------------------------------------------------------------- run pipeline
if submitted:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        st.subheader("Progress")
        progress_bar = st.progress(0, text="Starting...")
        boxes = {}

        def on_step(step, label, output=None):
            icon, name, _ = STEPS[step]
            if output is None:  # step started
                boxes[step] = st.status(f"{icon} Step {step}: {label}...", state="running")
                progress_bar.progress((step - 1) / len(STEPS), text=f"Step {step} of {len(STEPS)}: {name}")
            else:               # step finished
                with boxes[step]:
                    preview = output if len(output) <= 1500 else output[:1500] + "\n\n*...(truncated)*"
                    st.markdown(preview)
                boxes[step].update(label=f"{icon} Step {step}: {name} - done", state="complete", expanded=False)
                progress_bar.progress(step / len(STEPS), text=f"Step {step} of {len(STEPS)} complete")

        try:
            st.session_state.result = run_research_pipeline(topic.strip(), on_step=on_step)
            st.session_state.topic = topic.strip()
            progress_bar.progress(1.0, text="All steps complete")
            st.success("Research complete!")
        except Exception as e:
            for box in boxes.values():
                box.update(state="error")
            st.error(f"The pipeline stopped with an error: {e}")
            with st.expander("Error details"):
                st.exception(e)

# ---------------------------------------------------------------- results
result = st.session_state.result
if result:
    st.divider()
    st.header(f"Results: {st.session_state.topic}")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📄 Report", "🧐 Critic feedback", "🔍 Search results", "📖 Scraped content"]
    )

    with tab_report:
        st.markdown(result.get("report", "*No report produced.*"))
        filename = f"report_{datetime.now():%Y%m%d_%H%M}.md"
        st.download_button(
            "Download report (Markdown)",
            data=f"# {st.session_state.topic}\n\n{result.get('report', '')}\n\n---\n\n"
                 f"## Critic feedback\n\n{result.get('feedback', '')}",
            file_name=filename,
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(result.get("feedback", "*No feedback produced.*"))

    with tab_search:
        st.markdown(result.get("search_results", "*No search results.*"))

    with tab_scraped:
        st.markdown(result.get("scraped_content", "*No scraped content.*"))
