"""Human review UI: approval queue, decision context, resolution actions, a
clarifying-question chat grounded in the paused task's state, and the memory
dashboard (what the system remembers per user, with the right-to-forget).

Each approval reads as a memo: the request, why the task stopped, the plan or the
deliverable, and the plan's subtasks as a route with the review gate as a signal.
A decision stamps the memo. The look (ADR 0022) lives in ``design.py``; the theme
and the bundled serif in ``.streamlit/config.toml`` and ``static/fonts/``.

Runs against the orchestration API:
    ORCHESTRATOR_API_URL=http://localhost:8080 streamlit run ui/review_app.py --server.port 8511
"""

from __future__ import annotations

import json
import os
from datetime import date

import design
import httpx
import streamlit as st

API_URL = os.environ.get("ORCHESTRATOR_API_URL", "http://localhost:8080")

TRIGGER_LABELS = {
    "low_plan_confidence": "Low plan confidence",
    "specialist_double_failure": "Specialist failed twice",
    "sensitive_operation": "Sensitive operation",
    "low_review_score": "Review score too low",
    "user_requested": "User-requested review",
}
LEVEL_LABELS = {
    "approve_plan": "Approve plan",
    "approve_action": "Approve action",
    "take_over": "Take over",
    "notify": "Notify",
}


def api(method: str, path: str, **kwargs):
    response = httpx.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def html(block: str) -> None:
    st.markdown(block, unsafe_allow_html=True)


def default_modify_payload(approval: dict) -> dict:
    gate = approval["gate_key"]
    proposed = approval.get("proposed_action") or {}
    if gate == "plan":
        return {"plan": (approval.get("context") or {}).get("plan")}
    if gate.startswith("tool:"):
        return {"arguments": proposed.get("arguments", {})}
    if gate == "final":
        return {"final_output": proposed.get("final_output", "")}
    return {"feedback": proposed.get("feedback", "")}


def take_over_payload(approval: dict, text: str) -> dict:
    gate = approval["gate_key"]
    if gate in ("plan", "final"):
        return {"final_output": text}
    return {"output": text}


def tool_tally(task_id: str) -> str:
    """The task's tool calls so far, from the trace's cost summary (empty if unavailable)."""
    try:
        return design.tool_tally(api("GET", f"/traces/{task_id}/costs").get("tool_calls"))
    except (httpx.HTTPError, ValueError):
        return ""


def resolve(approval: dict, action: str, payload: dict | None, notes: str) -> None:
    try:
        api(
            "POST",
            f"/approvals/{approval['id']}/resolve",
            json={"action": action, "payload": payload, "notes": notes},
        )
    except httpx.HTTPStatusError as error:
        st.error(f"Resolution failed: {error.response.text}")
        return
    st.session_state.pop(f"chat:{approval['id']}", None)
    # Keep the decided memo on screen, stamped, until the reviewer moves on.
    st.session_state["stamped"] = {
        "approval": approval,
        "action": action,
        "notes": notes,
        "date": date.today().isoformat(),
        "tally": tool_tally(approval["task_id"]) if approval["gate_key"] == "final" else "",
    }
    st.rerun()


def clear_stamp() -> None:
    st.session_state.pop("stamped", None)


def render_memory_dashboard() -> None:
    """Everything the system remembers about a user, plus recent activity."""
    html(design.masthead("Groundwork · Memory", "What the system remembers"))
    user_id = st.text_input("User id", value="default")
    if not user_id.strip():
        st.stop()
    data = api("GET", f"/memory/users/{user_id.strip()}")

    counts = data.get("counts") or {}
    for column, kind in zip(st.columns(max(len(counts), 1)), sorted(counts)):
        column.metric(kind, counts[kind])

    for kind, items in sorted((data.get("collections") or {}).items()):
        html(design.kicker(f"{kind} · {len(items)}"))
        if not items:
            st.caption("Nothing stored yet.")
            continue
        st.dataframe(
            [
                {
                    "memory": item["text"],
                    "importance": round(item["importance"] or 0.0, 3),
                    "accessed": item["access_count"] or 0,
                    "from task": (item["task_id"] or "")[:8],
                    "created": (item["created_at"] or "")[:19],
                }
                for item in items
            ],
            use_container_width=True,
            hide_index=True,
        )

    events = data.get("recent_events") or []
    with st.expander(f"Recent memory activity ({len(events)})"):
        for event in events:
            st.caption(
                f"· {event['created_at'][:19]} — {event['action']} {event['kind']} "
                f"`{event['memory_id'][:8]}`"
                + (f" (task {event['task_id'][:8]})" if event.get("task_id") else "")
            )

    html(design.kicker("Right to forget"))
    st.caption("Purges the user's long-term memories, working memory, and audit trail.")
    if st.button(f"Forget everything about '{user_id}'", type="secondary"):
        deleted = api("DELETE", f"/memory/users/{user_id.strip()}")["deleted"]
        st.success(
            f"Deleted {deleted['long_term']} long-term memories, cleared "
            f"{deleted['working_memory_tasks']} working-memory task(s), purged "
            f"{deleted['audit_events']} audit event(s)."
        )


st.set_page_config(
    page_title="Review queue · Groundwork", page_icon=":material/approval:", layout="wide"
)
st.html(design.stylesheet())

with st.sidebar:
    html('<div class="gw-side">' + design.masthead("Groundwork", "Review") + "</div>")
    page = st.radio("Page", ["Review queue", "Memory dashboard"], label_visibility="collapsed")
    st.divider()

if page == "Memory dashboard":
    render_memory_dashboard()
    st.stop()

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    if st.button("Refresh queue", use_container_width=True, on_click=clear_stamp):
        st.rerun()
    pending = api("GET", "/approvals", params={"status": "pending"})["approvals"]
    st.caption(f"{len(pending)} waiting for review")
    selected_id = None
    if pending:
        labels = {
            f"{a['gate_key']} gate · {TRIGGER_LABELS.get(a['trigger'], a['trigger'])} · "
            f"task {a['task_id'][:8]}": a["id"]
            for a in pending
        }
        choice = st.radio("Waiting for review", list(labels), on_change=clear_stamp)
        selected_id = labels[choice]
    resolved_rows = api("GET", "/approvals", params={"status": "resolved"})["approvals"][:5]
    if resolved_rows:
        st.divider()
        st.caption("Recently resolved")
        for row in resolved_rows:
            st.caption(
                f"· {row['resolution_action']} — {row['gate_key']} gate · "
                f"{TRIGGER_LABELS.get(row['trigger'], row['trigger'])}"
            )

waiting = f"{len(pending)} waiting" if pending else "queue clear"
html(design.masthead("Groundwork · Human review", "Review queue", waiting))

# ----------------------------------------------------- a decision just made --
stamped = st.session_state.get("stamped")
if stamped:
    memo_col, side_col = st.columns([3, 2], gap="large")
    with memo_col:
        html(
            design.memo_html(
                stamped["approval"],
                tally=stamped["tally"],
                play=True,
                decision={"action": stamped["action"], "date": stamped["date"]},
            )
        )
    with side_col:
        html(design.kicker("Decision recorded", rule=True))
        said = design.stamp_text(stamped["approval"]["gate_key"], stamped["action"])
        resumes = "The task is resuming." if stamped["action"] != "reject" else "The task stops here."
        html(
            f'<div class="gw-root"><div class="gw-decision-said">{design.esc(said)}. '
            f"{design.esc(resumes)}</div>"
            + (
                f'<div class="gw-decision-note">notes: {design.esc(stamped["notes"])}</div>'
                if stamped["notes"]
                else ""
            )
            + "</div>"
        )
        st.button("Back to the queue", on_click=clear_stamp)
    st.stop()

if not pending:
    html(design.note("Nothing waiting for review. Escalations will appear here."))
    st.stop()

approval = api("GET", f"/approvals/{selected_id}")
context = approval.get("context") or {}

left, right = st.columns([3, 2], gap="large")

with left:
    tally = tool_tally(approval["task_id"]) if approval["gate_key"] == "final" else ""
    html(design.memo_html(approval, tally=tally, play=True))

    with st.expander("Decision point and proposed action (raw JSON)"):
        st.json(
            {
                "level": LEVEL_LABELS.get(approval["level"], approval["level"]),
                "queued_at": approval["created_at"],
                "decision_point": context.get("current_step", {}),
                "proposed_action": approval.get("proposed_action") or {},
            }
        )
    completed = context.get("completed_steps") or {}
    if completed:
        with st.expander(f"Completed step outputs ({len(completed)})"):
            for sid, output in completed.items():
                st.markdown(f"**{sid}**: {output}")

    memories = context.get("relevant_memories") or []
    html(design.kicker("Relevant memories"))
    if memories:
        items = "".join(
            f'<li><span class="gw-kick">{design.esc(m["kind"])}</span> {design.inline(m["text"])}</li>'
            for m in memories
        )
        html(f'<div class="gw-root"><ul class="gw-memories">{items}</ul></div>')
    else:
        st.caption("No related long-term memories.")

    similar = [
        row
        for row in resolved_rows
        if row["trigger"] == approval["trigger"] and row["id"] != approval["id"]
    ]
    html(design.kicker("Similar past decisions"))
    if similar:
        for row in similar[:3]:
            st.markdown(
                f"- task `{row['task_id'][:8]}` → **{row['resolution_action']}**"
                + (f" — “{row['resolution_notes']}”" if row.get("resolution_notes") else "")
            )
    else:
        st.caption("No previous decisions for this trigger.")

with right:
    html(design.kicker("Your decision", rule=True))
    notes = st.text_input("Notes (recorded with the decision)", key=f"notes:{approval['id']}")

    approve_col, reject_col = st.columns(2)
    with approve_col:
        if st.button("Approve", type="primary", use_container_width=True):
            resolve(approval, "approve", None, notes)
    with reject_col:
        if st.button("Reject", use_container_width=True):
            resolve(approval, "reject", None, notes)

    with st.expander("Modify the proposed action"):
        edited = st.text_area(
            "Payload (JSON)",
            value=json.dumps(default_modify_payload(approval), indent=2),
            height=220,
            key=f"modify:{approval['id']}",
        )
        if st.button("Submit modification", use_container_width=True):
            try:
                resolve(approval, "modify", json.loads(edited), notes)
            except json.JSONDecodeError as error:
                st.error(f"Payload is not valid JSON: {error}")

    with st.expander("Take over (agents stand down)"):
        human_output = st.text_area(
            "Provide the output yourself", height=180, key=f"takeover:{approval['id']}"
        )
        if st.button("Submit take-over", use_container_width=True):
            if human_output.strip():
                resolve(approval, "take_over", take_over_payload(approval, human_output), notes)
            else:
                st.error("Provide the output text first.")

    html(design.kicker("Ask the agent"))
    st.caption("Clarifying questions answered from the paused task's checkpointed state.")
    chat_key = f"chat:{approval['id']}"
    history = st.session_state.setdefault(chat_key, [])
    for entry in history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["text"])
    question = st.chat_input("e.g. Why is this step needed?")
    if question:
        history.append({"role": "user", "text": question})
        try:
            answer = api(
                "POST", f"/approvals/{approval['id']}/chat", json={"question": question}
            )["answer"]
        except httpx.HTTPStatusError as error:
            answer = f"(chat failed: {error.response.status_code})"
        history.append({"role": "assistant", "text": answer})
        st.rerun()
