"""Streamlit UI for the RAG service.

Talks to the FastAPI service over HTTP (``RAG_API_URL``, default
``http://localhost:8000``). Features: ask box; the route the question took
(keyword and meaning search, fusion, re-ranking, the confidence gate), drawn
from the response and ``/v1/config``; the answer set as a page, each cited
claim underlined and its source in a side-note; confidence against the gate,
citations verified and passages kept; the cited and ranked passages; a
dense/hybrid toggle; and, collapsed, the request's latency and cost, with the
service totals from ``/v1/stats`` in the sidebar.

The look (ADR 0022) lives in ``design.py``; the theme and the bundled serif in
``.streamlit/config.toml`` and ``static/fonts/``, next to this file.

Run locally:  streamlit run ui/app.py
In compose:   the ``ui`` service (http://localhost:8501)
"""

from __future__ import annotations

import os

import requests
import streamlit as st

import design

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Ask the docs · Groundwork", page_icon=":material/menu_book:", layout="wide"
)
st.html(design.stylesheet())


def _ask(question: str, mode: str, top_k: int) -> tuple[dict | None, str | None]:
    """POST /v1/ask; return (body, error_message)."""
    try:
        resp = requests.post(
            f"{API_URL}/v1/ask",
            json={"question": question, "mode": mode, "top_k": top_k},
            timeout=120,
        )
    except requests.RequestException as exc:
        return None, f"Could not reach the API at {API_URL}: {exc}"
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, f"API returned {resp.status_code}: {detail}"
    return resp.json(), None


@st.cache_data(ttl=60, show_spinner=False)
def _config(api_url: str) -> dict | None:
    """GET /v1/config: the gate thresholds, fusion weights and pool size the route shows."""
    try:
        resp = requests.get(f"{api_url}/v1/config", timeout=10)
        return resp.json() if resp.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


config = _config(API_URL)

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.markdown(
        '<div class="gw-side">' + design.masthead("Groundwork", "Retrieval") + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"API: `{API_URL}`")

    mode = st.radio(
        "Retrieval mode",
        ["dense", "hybrid"],
        help="Dense = embedding similarity only. Hybrid adds BM25 keyword "
        "search, fuses the rankings (RRF), and reranks with a local "
        "cross-encoder — better at exact tokens like error codes.",
    )
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 20, 5)

    st.divider()
    if st.button("Refresh service stats"):
        st.session_state.pop("stats", None)
    if "stats" not in st.session_state:
        try:
            st.session_state["stats"] = requests.get(f"{API_URL}/v1/stats", timeout=10).json()
        except requests.RequestException:
            st.session_state["stats"] = None
    stats = st.session_state["stats"]
    if stats and stats.get("requests"):
        st.markdown(design.section_label("Service totals"), unsafe_allow_html=True)
        st.metric("Requests", stats["requests"])
        st.metric("Refusal rate", f"{stats['refusal_rate']:.0%}")
        st.metric("Total cost", f"${stats['total_cost_usd']:.4f}")
        total = stats["latency_ms"].get("total_ms", {})
        if total:
            st.metric("P95 latency", f"{total.get('p95', 0):.0f} ms")
    else:
        st.caption("No requests logged yet.")

# ------------------------------------------------------------------ main --
index = (config or {}).get("index") or {}
mast_meta = ""
if config:
    mast_meta = f"{config.get('collection', '')} · {index.get('chunks', 0):,} passages"
st.markdown(
    design.masthead("Groundwork · Retrieval", "Ask the docs", mast_meta), unsafe_allow_html=True
)
question = st.text_input(
    "Question",
    placeholder="e.g. What does FERRY-429 mean?",
    label_visibility="collapsed",
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving and generating..."):
        body, error = _ask(question.strip(), mode, top_k)
    st.session_state["last"] = (body, error)
    st.session_state["play"] = True

body, error = st.session_state.get("last", (None, None))
# The route and the notes play once, when an answer first renders; later reruns show them still.
play = st.session_state.pop("play", False)

if error:
    st.error(error)

if body:
    # --- The route, the answer with its side-notes (or the refusal), the data strip ---------
    st.markdown(design.answer_view(body, config, play), unsafe_allow_html=True)

    # --- Sources: each cited passage in full -------------------------------------------------
    contexts = body.get("contexts", [])
    if body["citations"]:
        st.markdown(design.section_label("Sources"), unsafe_allow_html=True)
        for cit in sorted(body["citations"], key=lambda c: c["index"]):
            st.markdown(design.anchor(cit["index"]), unsafe_allow_html=True)
            label = f"[{cit['index']}] {cit['source_file'] or 'unresolved'}"
            if cit.get("section_heading"):
                label += f" § {cit['section_heading']}"
            if not cit["resolved"]:
                st.markdown(
                    design.bad_citation(label, "cites a chunk that was not retrieved"),
                    unsafe_allow_html=True,
                )
                continue
            if cit.get("supported") is False:
                label += " · unsupported: the cited chunk does not back this claim"
            elif cit.get("supported") is True:
                label += " · verified"
            chunk = next((c for c in contexts if c["chunk_id"] == cit["chunk_id"]), None)
            with st.expander(design.md_label(label), expanded=False):
                if chunk:
                    st.markdown(design.passage_html(chunk), unsafe_allow_html=True)

    # --- Retrieved passages, ranked -----------------------------------------------------------
    if contexts:
        st.markdown(design.section_label("Retrieved passages, ranked"), unsafe_allow_html=True)
        for rank, chunk in enumerate(contexts, start=1):
            meta = chunk.get("metadata", {})
            heading = meta.get("section_heading") or ""
            title = f"#{rank} · {meta.get('source_file', '?')}"
            if heading:
                title += f" § {heading}"
            with st.expander(design.md_label(f"{title} — score {chunk['score']:.3f}")):
                st.markdown(design.passage_html(chunk), unsafe_allow_html=True)

    # --- Latency and cost, out of the way ---------------------------------------------------
    with st.expander("Latency and cost", expanded=False):
        timings = dict(body.get("timings_ms", {}))
        total_ms = timings.pop("total_ms", 0.0)
        cols = st.columns(4)
        cols[0].metric("Total latency", f"{total_ms:.0f} ms")
        cols[1].metric("Request cost", f"${body.get('cost_usd', 0):.6f}")
        cols[2].metric("Prompt tokens", body["usage"]["prompt_tokens"])
        cols[3].metric("Completion tokens", body["usage"]["completion_tokens"])
        if timings:
            st.dataframe(
                {"stage": list(timings.keys()), "ms": [round(v, 1) for v in timings.values()]},
                hide_index=True,
                use_container_width=True,
            )
