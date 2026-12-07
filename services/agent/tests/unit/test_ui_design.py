"""The review queue's and trace explorer's design helpers (ui/design.py): escaping, the plan's
route and stamp, the span route map, the inspect panel's groups and the cost ledger.

design.py imports no Streamlit, so it loads here without the UI's dependencies.
"""

import importlib.util
import re
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("agent_ui_design", Path(__file__).parents[2] / "ui" / "design.py")
design = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(design)


def span(sid, name, kind, parent=None, start="00", status="success", duration=1234.5, **attributes):
    return {"id": sid, "parent_id": parent, "name": name, "kind": kind, "status": status, "agent": None,
            "start_time": f"2026-01-01T00:00:{start}", "duration_ms": duration, "attributes": attributes}


# A task that pauses at the plan gate and resumes in a second root span.
SPANS = [
    span("r1", "task", "task", start="00"),
    span("a", "intake", "node", "r1", "01"),
    span("b", "plan", "planning", "r1", "02"),
    span("b1", "llm:supervisor", "llm", "b", "03", latency_ms=900.0, **{"gen_ai.request.model": "m"}),
    span("c", "escalate:plan", "escalation", "r1", "04", status="escalated", trigger="user_requested"),
    span("r2", "task:resume", "task", start="10"),
    span("d", "escalate:plan", "escalation", "r2", "11", resolution="approve"),
    span("e", "execute:s1", "specialist", "r2", "12"),
    span("e1", "tool:rag_ask", "tool", "e", "13", latency_ms=20000.0, **{"gen_ai.tool.name": "rag_ask"}),
    span("e2", "review:s1", "review", "e", "14"),
    span("e3", "llm:reviewer", "llm", "e2", "15"),
    span("e4", "tool:file_write", "tool", "e", "16", status="failure"),
    span("f", "deliver", "node", "r2", "17"),
]


def approval(gate="plan", states=None, output="Saved as `notes.md`."):
    return {
        "id": "ap1", "task_id": "0123456789abcdef", "gate_key": gate, "trigger": "user_requested",
        "level": "approve_plan", "reasoning": "The user asked <b>to review</b>",
        "proposed_action": {"type": "deliver", "final_output": output} if gate == "final" else {},
        "context": {
            "task": {"request": "Explain `X` & compare <Y>", "user_id": "someone"},
            "plan": {
                "task_summary": "Explain X.",
                "subtasks": [{"id": "s1", "specialist": "research", "description": "Look it up.",
                              "tools": ["rag_ask", "file_write"]}],
                "deliverables": [{"path": "notes.md", "producer": "s1"}],
                "confidence": 0.9,
            },
            "subtask_states": states or {},
            "current_step": {"gate": gate},
        },
    }


# ---------------------------------------------------------------- escaping --


@pytest.mark.parametrize("text", ["<script>alert(1)</script>", '"><img src=x onerror=alert(1)>'])
def test_markup_in_task_text_is_escaped(text):
    for render in (design.esc, design.esc_block, design.inline):
        out = render(text)
        assert "<script" not in out and "<img" not in out


def test_colons_are_escaped_so_streamlit_icon_shortcodes_cannot_fire():
    assert ":" not in design.esc("tool:rag_ask :material/check:")


def test_clip_marks_text_the_api_cut_and_drops_an_unclosed_code_span():
    cut = "Use the `TypeAdapter` instead of a `BaseModel`, show how to valid"
    assert design.clip(cut, limit=len(cut)) == "Use the `TypeAdapter` instead of a `BaseModel`, show how to…"
    assert design.clip("a `long` b `co de", limit=17) == "a `long` b…"
    assert design.clip("short", limit=120) == "short"


# ------------------------------------------------------------ the memo --


def test_the_memo_escapes_the_request_reasoning_and_deliverable():
    out = design.memo_html(approval("final", output="<script>x</script> in `f.md`"))
    assert "<script" not in out and "<b>" not in out
    assert '<code class="gw-c">X</code>' in out and "&amp;" in out
    assert "someone" not in out  # the user id stays off the page
    assert "\n" not in out


def test_the_plan_route_puts_the_signal_where_the_gate_stands():
    plan = approval()["context"]["plan"]
    kinds = lambda gate: [s["kind"] for s in design.plan_route(plan, {}, gate)]  # noqa: E731
    assert kinds("plan") == ["start", "signal", "subtask", "end"]
    assert kinds("final") == ["start", "subtask", "signal", "end"]


def test_a_completed_subtask_is_drawn_done():
    plan = approval()["context"]["plan"]
    stops = design.plan_route(plan, {"s1": {"status": "completed"}}, "final")
    assert stops[1] == {"kind": "subtask", "label": "s1", "name": "research", "state": "done"}


def test_the_lamp_turns_and_the_train_runs_on_only_once_approved():
    stops = design.plan_route(approval()["context"]["plan"], {}, "plan")
    waiting, _ = design.plan_route_svg(stops, approved=False)
    cleared, _ = design.plan_route_svg(stops, approved=True)
    assert "gw-wait" in waiting and "gw-lamp-go" not in waiting and design.VERMILION in waiting
    assert "gw-wait" not in cleared and "gw-lamp-go" in cleared and design.SAGE in cleared


@pytest.mark.parametrize(
    ("gate", "action", "words"),
    [("plan", "approve", "Plan approved"), ("final", "approve", "Cleared for delivery"),
     ("final", "reject", "Delivery stopped"), ("tool:s1:api_call", "take_over", "Taken over")],
)
def test_a_decision_stamps_the_memo(gate, action, words):
    out = design.memo_html(approval(gate), decision={"action": action, "date": "2026-01-02"})
    assert f'<span class="gw-stamp-main">{words}</span>' in out
    assert "2026-01-02" in out


def test_an_undecided_memo_has_no_stamp():
    assert "gw-stamp" not in design.memo_html(approval())


def test_the_final_memo_lists_the_tool_calls():
    tally = design.tool_tally({"rag_ask": {"success": 3}, "file_write": {"success": 1, "error": 1}})
    assert tally == "rag_ask × 3 · file_write × 2"
    assert "rag_ask × 3" in design.memo_html(approval("final"), tally=tally)


# --------------------------------------------------------- the trace map --


def test_the_route_follows_every_run_and_merges_a_gate_that_paused_and_resumed():
    stops = design.span_route(SPANS)
    assert [s["name"] for s in stops] == ["intake", "plan", "escalate:plan", "execute:s1", "deliver"]
    gate = stops[2]
    assert gate["ids"] == ["c", "d"] and gate["resolution"] == "approve"


def test_each_step_carries_its_spans_as_a_branch():
    execute = design.span_route(SPANS)[3]
    assert [(b["name"], b["depth"]) for b in execute["branch"]] == [
        ("tool:rag_ask", 0), ("review:s1", 0), ("llm:reviewer", 1), ("tool:file_write", 0),
    ]


def test_the_route_map_shows_names_and_statuses_but_no_durations():
    svg = design.span_route_svg(design.span_route(SPANS), play=True)
    text = " ".join(re.findall(r">([^<]+)<", svg))
    for name in ("intake", "execute", "s1", "tool&#58;rag_ask", "llm&#58;reviewer"):
        assert name in text
    assert "1234" not in svg and "1,234" not in svg and "20000" not in svg and " ms" not in text
    assert design.VERMILION in svg  # the failed file_write
    assert "gw-lamp-go" in svg  # the approved gate


# ------------------------------------------------------- inspect a span --


def test_inspect_groups_gen_ai_apart_and_timing_last():
    groups = dict(design.inspect_groups(SPANS[8]))
    assert list(groups) == ["Span", "OpenTelemetry · gen_ai.*", "Timing"]
    assert groups["OpenTelemetry · gen_ai.*"] == [("gen_ai.tool.name", "rag_ask")]
    assert [k for k, _ in groups["Timing"]] == ["duration_ms", "latency_ms"]


def test_inspect_html_escapes_attribute_values():
    out = design.inspect_html(span("x", "tool:a", "tool", arguments='{"q": "<script>"}'))
    assert "<script" not in out and "&lt;script&gt;" in out


# ------------------------------------------------------------- the ledger --

COSTS = {
    "llm": {
        "by_agent_model": [
            {"agent": "research", "model": "m-small", "calls": 3, "prompt_tokens": 900,
             "completion_tokens": 90, "cost_usd": 0.002},
            {"agent": "reviewer", "model": "m-large", "calls": 1, "prompt_tokens": 100,
             "completion_tokens": 80, "cost_usd": 0.008},
        ],
        "total_calls": 4, "total_prompt_tokens": 1000, "total_completion_tokens": 170,
    },
    "tool_calls": {"rag_ask": {"success": 2}}, "total_tool_calls": 2,
    "wall_clock_s": 777.7, "human_review_seconds": 444.4, "total_usd": 0.01,
}


def test_ledger_rows_run_costliest_first_with_bars_to_scale():
    rows = design.ledger_rows(COSTS["llm"]["by_agent_model"])
    assert [(r["agent"], r["share"], r["largest"]) for r in rows] == [
        ("reviewer", 1.0, True), ("research", 0.25, False),
    ]


def test_the_ledger_keeps_time_out_of_it():
    out = design.ledger_html(COSTS, play=True)
    assert "$0.0100" in out and "1,170" in out
    assert out.count("gw-bar-top") == 1
    assert "777" not in out and "444" not in out and "wall clock" not in out
    assert design.time_html(777.7, 444.4).count("777.7 s") == 1


def test_the_odometer_rolls_each_digit_to_its_place_and_reads_as_the_number():
    out = design.odometer_html("$0.05", play=True)
    assert 'aria-label="$0.05"' in out
    assert re.findall(r"--d:(\d+)", out) == ["10", "10", "15"]
