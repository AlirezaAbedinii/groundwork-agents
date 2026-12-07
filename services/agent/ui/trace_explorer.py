"""Trace explorer: the span route map, cost ledger, and replay controls.

The Trace tab draws the task as a route: its top-level steps on one line, review
gates as signals, the spans beneath each step on a branch (names and statuses; the
timed span list is in a collapsed expander). The Costs tab is a ledger of model
calls by agent and model. The look (ADR 0022) lives in ``design.py``; the theme and
the bundled serif in ``.streamlit/config.toml`` and ``static/fonts/``.

Runs against the orchestration API:
    ORCHESTRATOR_API_URL=http://localhost:8080 streamlit run ui/trace_explorer.py --server.port 8512
"""

from __future__ import annotations

import os

import design
import httpx
import streamlit as st

API_URL = os.environ.get("ORCHESTRATOR_API_URL", "http://localhost:8080")


def api(method: str, path: str, **kwargs):
    response = httpx.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    response.raise_for_status()
    return response.json()


def html(block: str) -> None:
    st.markdown(block, unsafe_allow_html=True)


st.set_page_config(
    page_title="Trace explorer · Groundwork", page_icon=":material/route:", layout="wide"
)
st.html(design.stylesheet())

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    html('<div class="gw-side">' + design.masthead("Groundwork", "Traces") + "</div>")
    if st.button("Refresh", use_container_width=True):
        st.rerun()
    tasks = api("GET", "/traces/tasks", params={"limit": 25})["tasks"]
    if not tasks:
        st.info("No tasks yet.")
        st.stop()
    labels = {}
    for task in tasks:
        replay_marker = " · replay" if task["replay_of"] else ""
        labels[
            f"{task['status']} · {task['task_id'][:8]}{replay_marker} · ${task['total_usd']:.4f} · "
            f"{task['request'][:40]}"
        ] = task["task_id"]
    task_id = labels[st.radio("Tasks", list(labels))]

current = next(t for t in tasks if t["task_id"] == task_id)
html(design.masthead("Groundwork · Traces", "Trace explorer"))
html(
    design.running_head(
        "Task", design.clip(current["request"]), f"task {task_id[:8]} · {current['status']}"
    )
)

trace_tab, costs_tab, replay_tab = st.tabs(["Trace", "Costs", "Replay"])

# ------------------------------------------------------------------ trace --
with trace_tab:
    trace = api("GET", f"/traces/{task_id}")
    spans = trace["spans"]
    calls_by_span = {call["span_id"]: call for call in trace["llm_calls"]}

    if not spans:
        html(design.note("No spans recorded for this task (it may predate tracing)."))
    else:
        html(design.kicker("Route", rule=False))
        html(design.route_map_html(spans, play=True))
        with st.expander("Span timings", expanded=False):
            html(design.timed_list_html(spans))

        html(design.kicker("Inspect a span"))
        span_labels = {f"{s['name']} · {s['kind']} · {s['id'][:8]}": s for s in spans}
        selected = span_labels[st.selectbox("Span", list(span_labels))]
        html(design.inspect_html(selected))
        call = calls_by_span.get(selected["id"])
        if call:
            st.caption(
                f"model {call['model']} · {call['prompt_tokens']}→{call['completion_tokens']} tokens "
                f"· ${call['cost_usd']:.5f}"
            )
            with st.expander("Full prompt", expanded=False):
                st.code(call["prompt"])
            with st.expander("Full response", expanded=True):
                st.code(call["response"])
        with st.expander("Raw span (JSON)", expanded=False):
            st.json(selected)

# ------------------------------------------------------------------ costs --
with costs_tab:
    costs = api("GET", f"/traces/{task_id}/costs")
    html(design.ledger_html(costs, play=True))
    if costs["tool_calls"]:
        html(design.kicker("Tool calls"))
        html(design.tool_calls_html(costs["tool_calls"]))
    html(design.time_html(costs["wall_clock_s"], costs["human_review_seconds"]))

    html(design.kicker("Across all tasks"))
    aggregates = api("GET", "/traces/aggregates/costs")
    left, right = st.columns(2)
    with left:
        st.markdown("**Cost per task type**")
        st.dataframe(aggregates["cost_by_task_type"], use_container_width=True)
        st.markdown("**Most expensive agents**")
        st.dataframe(aggregates["most_expensive_agents"], use_container_width=True)
    with right:
        st.markdown("**Tool usage patterns**")
        st.dataframe(
            [{"tool": tool, **stats} for tool, stats in aggregates["tool_usage"].items()],
            use_container_width=True,
        )
        st.markdown("**Escalation rate trend**")
        st.dataframe(aggregates["escalation_trend"], use_container_width=True)

# ----------------------------------------------------------------- replay --
with replay_tab:
    steps = api("GET", f"/replay/{task_id}/steps")["steps"]
    if not steps:
        html(design.note("No recorded model calls to replay."))
    else:
        html(design.kicker(f"Recorded steps · {len(steps)}", rule=False))
        st.dataframe(
            [
                {
                    "step": i + 1,
                    "agent": s["agent"],
                    "model": s["model"],
                    "response": s["response"],
                }
                for i, s in enumerate(steps)
            ],
            use_container_width=True,
            height=240,
        )

        col_replay, col_fork = st.columns(2)
        with col_replay:
            st.markdown("**Deterministic replay** — recorded outputs, zero API calls.")
            if st.button("Replay unchanged", use_container_width=True):
                launched = api("POST", f"/replay/{task_id}", json={})
                st.success(f"Replay started: `{launched['replay_task_id']}` — refresh the sidebar.")
        with col_fork:
            st.markdown("**Fork at a step** — edit one response, execution diverges live.")
            step_labels = {
                f"step {i + 1} · {s['agent']} · {s['response'][:60]}": s
                for i, s in enumerate(steps)
            }
            chosen = step_labels[st.selectbox("Modify which step?", list(step_labels))]
            new_response = st.text_area("Replacement response", value=chosen["response"], height=140)
            if st.button("Fork from this step", use_container_width=True):
                launched = api(
                    "POST",
                    f"/replay/{task_id}",
                    json={"llm_call_id": chosen["id"], "response_text": new_response},
                )
                st.success(f"Fork started: `{launched['replay_task_id']}` — refresh the sidebar.")

        forks = [t for t in tasks if t["replay_of"] == task_id]
        if forks:
            html(design.kicker("Compare against the original"))
            fork_choice = st.selectbox(
                "Replay/fork run", [t["task_id"] for t in forks],
                format_func=lambda tid: f"{tid[:8]} ({next(t['status'] for t in forks if t['task_id'] == tid)})",
            )
            comparison = api("GET", f"/replay/{fork_choice}/compare")
            st.caption(f"{comparison['diverged_steps']} of {len(comparison['steps'])} steps diverged")
            st.dataframe(
                [
                    {
                        "step": s["step"],
                        "diverged": "≠" if s["diverged"] else "",
                        "agent": (s["original"] or s["fork"])["agent"],
                        "original": (s["original"] or {}).get("response", "—"),
                        "fork": (s["fork"] or {}).get("response", "—"),
                    }
                    for s in comparison["steps"]
                ],
                use_container_width=True,
                height=280,
            )
            left, right = st.columns(2)
            with left:
                st.markdown("**Original final output**")
                st.code(comparison["final_output"]["original"] or "—")
            with right:
                marker = " (diverged)" if comparison["final_output"]["diverged"] else ""
                st.markdown(f"**Fork final output{marker}**")
                st.code(comparison["final_output"]["fork"] or "—")
    if task_id and (replay_of := next((t["replay_of"] for t in tasks if t["task_id"] == task_id), None)):
        st.caption(f"This task is itself a replay of `{replay_of}`.")
