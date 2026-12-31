"""Multi-agent research assistant (Streamlit front end).

Run from the project root (the folder that contains `src`):
    streamlit run app_optimised.py

Colours and fonts live in .streamlit/config.toml.
"""

from datetime import datetime

import streamlit as st

from src.agents.agents import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)

# How much of the search output the reader agent sees. Too small and it loses
# most of the URLs; too large and it can hit Groq's tokens-per-minute limit.
READER_CONTEXT_CHARS = 6000

STEPS = {
    "search": ("Search agent", "Gathers recent web information"),
    "reader": ("Reader agent", "Scrapes and extracts deeper content"),
    "writer": ("Writer chain", "Drafts the full research report"),
    "critic": ("Critic chain", "Reviews and scores the report"),
}

STATES = {
    "waiting": "○ Waiting",
    "running": "● Running",
    "done": "✓ Done",
    "failed": "✕ Failed",
}

EXAMPLES = [
    "Rye Grass Staggers in horses in the UK",
    "Developments in hoof care 2026",
    "Roadmap for saddle fitting",
]

CSS = """
<style>
.stApp {
    background-image:
        radial-gradient(circle at top left, rgba(0,191,255,0.14), transparent 32%),
        radial-gradient(circle at bottom right, rgba(124,58,237,0.12), transparent 30%);
}

.hero { text-align: center; padding: 1rem 0 2rem; }
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #38bdf8;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.2rem, 5vw, 4rem);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.03em;
}
.hero h1 span {
    background: linear-gradient(135deg, #38bdf8, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #b5c3d9; max-width: 520px; margin: 0 auto; line-height: 1.65; }

.step-card {
    --accent: rgba(255,255,255,0.15);
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.08);
    border-left: 4px solid var(--accent);
    border-radius: 14px;
    padding: 1rem 1.4rem;
}
.step-card.running { --accent: #38bdf8; background: rgba(56,189,248,0.06); }
.step-card.done    { --accent: #22c55e; background: rgba(34,197,94,0.05); }
.step-card.failed  { --accent: #f87171; background: rgba(248,113,113,0.06); }
.step-header { display: flex; align-items: center; gap: 0.8rem; }
.step-num, .step-status { font-family: 'DM Mono', monospace; font-size: 0.75rem; }
.step-num { color: #38bdf8; }
.step-title { font-family: 'Syne', sans-serif; font-weight: 700; }
.step-status { margin-left: auto; color: #b5c3d9; }
.step-desc { font-size: 0.85rem; color: #94a3b8; margin-top: 0.3rem; }

.st-key-run button {
    background: linear-gradient(135deg, #0284c7, #7c3aed);
    border: none;
}
</style>
"""


def show_step(slot, step: str, state: str) -> None:
    """Draw one pipeline card in its slot, replacing whatever was there."""
    title, desc = STEPS[step]
    number = list(STEPS).index(step) + 1
    slot.html(
        f'<div class="step-card {state}">'
        f'<div class="step-header">'
        f'<span class="step-num">{number:02d}</span>'
        f'<span class="step-title">{title}</span>'
        f'<span class="step-status">{STATES[state]}</span>'
        f"</div>"
        f'<div class="step-desc">{desc}</div>'
        f"</div>"
    )


def ask_agent(agent, prompt: str) -> str:
    """Send one user message to an agent and return its final answer as text."""
    response = agent.invoke({"messages": [("user", prompt)]})
    return response["messages"][-1].text


def run_step(step: str, topic: str, results: dict, live) -> str:
    """Run a single pipeline step, using the results of the earlier ones."""
    if step == "search":
        return ask_agent(
            build_search_agent(),
            f"Find recent, reliable and detailed information about: {topic}",
        )

    if step == "reader":
        return ask_agent(
            build_reader_agent(),
            f"Based on the following search results about '{topic}', "
            "pick the most relevant URLs and scrape them for deeper content.\n\n"
            f"Search results:\n{results['search'][:READER_CONTEXT_CHARS]}",
        )

    if step == "writer":
        research = (
            f"SEARCH RESULTS:\n{results['search']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
        )
        stream = writer_chain.stream({"topic": topic, "research": research})
        return live.container(border=True).write_stream(stream)

    return critic_chain.invoke({"report": results["writer"]})


def use_example(example: str) -> None:
    st.session_state.topic_input = example


# ---------------------------------------------------------------- page setup
st.set_page_config(
    page_title="Multi-agent research assistant",
    page_icon=":material/travel_explore:",
    layout="wide",
)
st.html(CSS)

st.session_state.setdefault("results", {})   # step name -> output text
st.session_state.setdefault("topic", "")     # topic the results belong to
st.session_state.setdefault("failure", None)  # (step name, error message)

st.html(
    '<div class="hero">'
    '<div class="hero-eyebrow">Multi-agent AI researcher</div>'
    "<h1>Research <span>Assistant</span></h1>"
    "<p>Four specialist AI agents collaborate, searching, scraping, writing and "
    "critiquing, to deliver a polished research report on any topic.</p>"
    "</div>"
)

# ---------------------------------------------------------------- input and pipeline
col_input, col_pipeline = st.columns([5, 4], gap="large")

with col_input:
    with st.form("research_form"):
        topic_input = st.text_input(
            "Research topic",
            placeholder="e.g. AI in horse management",
            key="topic_input",
        )
        submitted = st.form_submit_button(
            "Run research pipeline",
            type="primary",
            icon=":material/play_arrow:",
            key="run",
            width="stretch",
        )

    st.caption("Or try an example:")
    with st.container(horizontal=True):
        for example in EXAMPLES:
            st.button(example, key=f"example_{example}", on_click=use_example, args=(example,))

with col_pipeline:
    st.subheader("Pipeline")
    slots = {step: st.empty() for step in STEPS}

topic = topic_input.strip()
start = submitted and bool(topic)
if submitted and not topic:
    st.warning("Please enter a research topic first.")

if start:
    st.session_state.results = {}
    st.session_state.topic = topic
    st.session_state.failure = None

results = st.session_state.results
failure = st.session_state.failure

for step, slot in slots.items():
    if step in results:
        show_step(slot, step, "done")
    elif failure and failure[0] == step:
        show_step(slot, step, "failed")
    else:
        show_step(slot, step, "waiting")

# ---------------------------------------------------------------- run pipeline
# Runs only in the script run triggered by the submit button, so a failure or an
# unrelated click can never start the paid API calls again.
if start:
    live = st.empty()
    for step, slot in slots.items():
        show_step(slot, step, "running")
        try:
            with st.spinner(f"{STEPS[step][0]} is working..."):
                results[step] = run_step(step, topic, results, live)
        except Exception as error:
            st.session_state.failure = (step, str(error))
            break
        show_step(slot, step, "done")
    st.rerun()  # redraw once with the finished layout

# ---------------------------------------------------------------- results
if failure:
    failed_step, message = failure
    st.error(message, title=f"{STEPS[failed_step][0]} failed")

if results:
    st.header("Results")
    st.caption(f"Topic: {st.session_state.topic}")

    # Agent output includes text from web pages, so it is rendered as plain
    # Markdown and never with unsafe_allow_html.
    if "writer" in results:
        with st.container(border=True):
            st.markdown(results["writer"])
        st.download_button(
            "Download report (.md)",
            data=results["writer"],
            file_name=f"research_report_{datetime.now():%Y%m%d_%H%M}.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
        )

    if "critic" in results:
        st.subheader("Critic feedback")
        with st.container(border=True):
            st.markdown(results["critic"])

    if "search" in results:
        with st.expander("Search results (raw)"):
            st.markdown(results["search"])

    if "reader" in results:
        with st.expander("Scraped content (raw)"):
            st.markdown(results["reader"])

st.caption(
    "Research Assistant - powered by Dave Thomas's multi-agent pipeline",
    text_alignment="center",
)
