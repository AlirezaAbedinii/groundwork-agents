"""The review queue's and trace explorer's design language: print inks on paper, the plan set
as a memo with its route of subtasks, the trace drawn as a route map, the costs as a ledger.

Pure functions with no Streamlit import, so the unit tests load this file without the UI extra.
The apps render the stylesheet with ``st.html`` and every block with
``st.markdown(..., unsafe_allow_html=True)``: Streamlit sanitises ``st.html`` to plain HTML (it
drops SVG), while the markdown path keeps SVG and drops scripts and event handlers.

Every piece of model, task or user text goes through ``esc`` (or ``inline``) before it reaches
markup. Motion is CSS only and scoped to ``.gw-play``: a block animates the first time it
renders and sits still on later reruns; ``prefers-reduced-motion`` turns it off. The route map
shows span names and statuses, never durations.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path

# The inks (ADR 0022): slate for the agents, vermilion for stamps and the gate, sage for
# "approved", ochre for warnings.
PAPER = "#F5F0E6"
PAPER_2 = "#ECE5D6"
INK = "#1E1B16"
INK_2 = "#4A443A"
MUTED = "#6B6457"
RULE = "#D8CEBB"
VERMILION = "#C2502F"
OCHRE = "#C4912F"
SAGE = "#7D8C5B"
SLATE = "#5B7186"

SPEED = 460.0  # route units per second of the replay

_CODE = re.compile(r"`([^`\n]+)`")
_PLACE = re.compile("\x00(\\d+)\x00")
# Attributes that carry time; the inspect panel sets them apart, below everything else.
TIMING_KEYS = frozenset({"duration_ms", "latency_ms", "wall_clock_s", "human_review_seconds"})


# ------------------------------------------------------------------ text --


def _escape(text: str) -> str:
    # Colons become &#58;: Streamlit's markdown rewrites ":material/name:" even inside raw HTML.
    out = html.escape(text, quote=True).replace(":", "&#58;")
    return out.replace("\r", "").replace("\n", " ")


def esc(text: object) -> str:
    """HTML-escape ``text`` for a text node or an attribute value, on one line."""
    return _escape(str(text).replace("\x00", ""))


def esc_block(text: object) -> str:
    """HTML-escape ``text`` keeping its line breaks as ``&#10;`` (for ``white-space: pre``)."""
    out = html.escape(str(text).replace("\x00", "").replace("\r", ""), quote=True)
    return out.replace(":", "&#58;").replace("\n", "&#10;")


def inline(text: object) -> str:
    """Escape ``text``, then set its `code` spans in the mono face."""
    codes: list[str] = []

    def stash(match: re.Match) -> str:
        codes.append(match.group(1))
        return f"\x00{len(codes) - 1}\x00"

    stashed = _CODE.sub(stash, str(text).replace("\x00", ""))
    return _PLACE.sub(lambda m: f'<code class="gw-c">{_escape(codes[int(m.group(1))])}</code>', _escape(stashed))


def _t(at: float) -> str:
    return f"--at:{at:.2f}s"


def masthead(kicker: str, title: str, meta: str = "") -> str:
    """The page's head: a letterspaced kicker over a serif title, data on the right."""
    meta_html = f'<div class="gw-mast-meta">{esc(meta)}</div>' if meta else ""
    return (
        f'<div class="gw-root gw-mast"><div class="gw-mast-text"><div class="gw-kick">{esc(kicker)}</div>'
        f'<div class="gw-title">{esc(title)}</div></div>{meta_html}</div>'
    )


def clip(text: str, limit: int = 120) -> str:
    """Mark text the API cut at ``limit`` characters: back to the last whole word, an unclosed
    code span dropped, and an ellipsis."""
    if len(text) < limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    if cut.count("`") % 2:
        cut = cut[: cut.rfind("`")].rstrip(" ,;:")
    return cut + "…"


def running_head(label: str, text: str, meta: str = "") -> str:
    """A serif running head under the masthead: what the page is about, set in the book face."""
    meta_html = f'<div class="gw-runmeta">{esc(meta)}</div>' if meta else ""
    return (
        f'<div class="gw-root gw-runhead"><div class="gw-kick">{esc(label)}</div>'
        f'<div class="gw-q">{inline(text)}</div>{meta_html}</div>'
    )


def kicker(text: str, rule: bool = True) -> str:
    cls = "gw-root gw-section" if rule else "gw-root gw-section gw-norule"
    return f'<div class="{cls}"><span class="gw-kick">{esc(text)}</span></div>'


def note(text: str) -> str:
    """A quiet line in the serif: an empty queue, a missing trace."""
    return f'<div class="gw-root gw-quiet">{esc(text)}</div>'


# ---------------------------------------------------------------- review --

GATE_TITLES = {
    "plan": ("Plan gate", "The plan, before it runs"),
    "final": ("Final gate", "The deliverable, before it goes out"),
}
STAMPS = {
    ("plan", "approve"): "Plan approved",
    ("final", "approve"): "Cleared for delivery",
    ("plan", "reject"): "Plan rejected",
    ("final", "reject"): "Delivery stopped",
    ("plan", "modify"): "Plan amended",
    ("final", "modify"): "Deliverable amended",
}


def gate_titles(gate_key: str) -> tuple[str, str]:
    """(kicker, title) for a gate: the plan, the final deliverable, or one step."""
    if gate_key in GATE_TITLES:
        return GATE_TITLES[gate_key]
    return ("Step gate", f"{gate_key}, before it runs")


def stamp_text(gate_key: str, action: str) -> str:
    """The stamp's words for a decision at a gate."""
    if (gate_key, action) in STAMPS:
        return STAMPS[(gate_key, action)]
    words = {"approve": "Approved", "reject": "Rejected", "modify": "Amended", "take_over": "Taken over"}
    return words.get(action, action.replace("_", " ").capitalize())


def tool_tally(tool_calls: dict | None) -> str:
    """``rag_ask × 3 · file_write × 1`` from the costs endpoint's ``tool_calls``."""
    parts = []
    for tool, statuses in (tool_calls or {}).items():
        count = sum(v for v in (statuses or {}).values() if isinstance(v, int))
        parts.append(f"{tool} × {count}")
    return " · ".join(parts)


def plan_route(plan: dict, states: dict, gate_key: str, current_step: dict | None = None) -> list[dict]:
    """The stops of the plan's route in order: the plan, each subtask, the review signal where
    this gate stands, and delivery. Each stop has a kind, a label and a state."""
    subtasks = plan.get("subtasks") or []
    stops = [{"kind": "start", "label": "plan", "state": "done"}]
    signal = {"kind": "signal", "label": f"{gate_key} gate" if gate_key in ("plan", "final") else "gate"}
    sid = (current_step or {}).get("sid")
    if gate_key == "plan":
        stops.append(signal)
    for sub in subtasks:
        if gate_key not in ("plan", "final") and sid == sub.get("id"):
            stops.append(signal)
        status = (states.get(sub.get("id")) or {}).get("status", "pending")
        state = "done" if status == "completed" else "failed" if status in ("failed", "rejected") else "open"
        stops.append({"kind": "subtask", "label": sub.get("id", "?"), "name": sub.get("specialist", ""),
                      "state": state})
    if gate_key == "final" or not any(s["kind"] == "signal" for s in stops):
        stops.append(signal)
    stops.append({"kind": "end", "label": "deliver", "state": "open"})
    return stops


def _signal(x: float, y: float, lamp: str, at: float, approved_at: float | None) -> str:
    """A signal box on a post beside the track, its lamp vermilion until the gate opens."""
    lamp_cls = "gw-lamp gw-lamp-go" if approved_at is not None else "gw-lamp"
    style = _t(approved_at) if approved_at is not None else _t(at)
    return (
        f'<rect class="gw-pop" x="{x - 3:g}" y="{y - 13:g}" width="6" height="26" rx="1.5" fill="{INK}" '
        f'style="{_t(at)}"/>'
        f'<path d="M{x:g} {y - 13:g} V{y - 30:g}" stroke="{INK}" stroke-width="2"/>'
        f'<rect x="{x - 9:g}" y="{y - 58:g}" width="18" height="30" rx="3" fill="{INK}"/>'
        f'<circle class="{lamp_cls}" cx="{x:g}" cy="{y - 43:g}" r="5.5" fill="{lamp}" style="{style}"/>'
    )


def plan_route_svg(stops: list[dict], approved: bool) -> tuple[str, float]:
    """The plan's route in slate: the train runs to the review signal and waits there; once the
    gate is approved the lamp turns sage and the train runs on to delivery. Returns the SVG and
    the second at which the gate's lamp changes (or the train stops at it)."""
    n = len(stops)
    # About 130 units a stop, so a short plan stays legible in a narrow column.
    width = 130.0 * (n - 1) + 68
    y, x0, x1 = 78.0, 34.0, width - 34
    xs = [x0 + (x1 - x0) * k / (n - 1) for k in range(n)]
    gate_i = next(k for k, s in enumerate(stops) if s["kind"] == "signal")
    t0 = 0.2
    t_signal = t0 + (xs[gate_i] - x0) / SPEED
    t_end = t_signal + 0.9 + (x1 - xs[gate_i]) / SPEED if approved else None
    parts: list[str] = []
    length_a = xs[gate_i] - x0
    parts.append(
        f'<path class="gw-seg" d="M{x0:g} {y:g} H{xs[gate_i]:g}" stroke="{SLATE}" stroke-width="6" '
        f'stroke-linecap="round" fill="none" style="--len:{math.ceil(length_a) + 1};{_t(t0)};'
        f'--dur:{length_a / SPEED:.2f}s"/>'
    )
    length_b = x1 - xs[gate_i]
    if approved:
        parts.append(
            f'<path class="gw-seg" d="M{xs[gate_i]:g} {y:g} H{x1:g}" stroke="{SLATE}" stroke-width="6" '
            f'stroke-linecap="round" fill="none" style="--len:{math.ceil(length_b) + 1};'
            f'{_t(t_signal + 0.9)};--dur:{length_b / SPEED:.2f}s"/>'
        )
    else:
        parts.append(
            f'<path d="M{xs[gate_i]:g} {y:g} H{x1:g}" stroke="{SLATE}" stroke-opacity=".28" stroke-width="6" '
            'stroke-linecap="round" stroke-dasharray="1 11" fill="none"/>'
        )
    labels: list[str] = []
    for k, (x, stop) in enumerate(zip(xs, stops, strict=True)):
        beyond = k > gate_i
        at = (t_signal + 0.9 + (x - xs[gate_i]) / SPEED) if beyond and approved else t0 + (x - x0) / SPEED
        if stop["kind"] == "signal":
            parts.append(_signal(x, y, SAGE if approved else VERMILION, t_signal, t_signal + 0.45 if approved else None))
            labels.append(f'<text class="gw-name gw-fade" x="{x:g}" y="{y + 32:g}" text-anchor="middle" '
                          f'style="{_t(t_signal)}">{esc(stop["label"])}</text>')
            continue
        if stop["kind"] in ("start", "end"):
            parts.append(f'<circle class="gw-ring" cx="{x:g}" cy="{y:g}" r="9" stroke="{INK}"/>')
            if stop["kind"] == "start" or approved:
                parts.append(f'<circle class="gw-pop" cx="{x:g}" cy="{y:g}" r="3.6" fill="{INK}" style="{_t(at)}"/>')
            labels.append(f'<text class="gw-name gw-fade" x="{x:g}" y="{y + 30:g}" text-anchor="middle" '
                          f'style="{_t(at)}">{esc(stop["label"])}</text>')
            continue
        fill = {"done": SLATE, "failed": VERMILION}.get(stop["state"], PAPER)
        parts.append(f'<circle class="gw-stn" cx="{x:g}" cy="{y:g}" r="8" style="--c:{fill};{_t(at)}"/>')
        labels.append(f'<text class="gw-sid gw-fade" x="{x:g}" y="{y - 20:g}" text-anchor="middle" '
                      f'style="{_t(at)}">{esc(stop["label"])}</text>')
        labels.append(f'<text class="gw-spec gw-fade" x="{x:g}" y="{y + 32:g}" text-anchor="middle" '
                      f'style="{_t(at)}">{esc(stop.get("name", ""))}</text>')
    end_x = x1 - 2 if approved else xs[gate_i] - 14
    t_done = t_end if t_end is not None else t_signal
    t_gate = t_signal + 0.45 if approved else t_signal
    wait = "" if approved else " gw-wait"
    train = (
        f'<circle class="gw-train{wait}" r="5.5" '
        f"style=\"offset-path:path('M{x0:g} {y:g} H{end_x:g}');{_t(t0)};--dur:{max(t_done - t0, 0.3):.2f}s\"/>"
    )
    label = esc("Route: " + ", ".join(s["label"] for s in stops))
    svg = (
        f'<svg class="gw-route-svg gw-plan-svg" viewBox="0 0 {width:g} 116" style="max-width:{width * 1.15:g}px" '
        f'role="img" aria-label="{label}">'
        + "".join(parts) + "".join(labels) + train + "</svg>"
    )
    return svg, t_gate


def stamp_html(words: str, date: str, at: float = 0.2) -> str:
    """A rubber stamp: vermilion, letterspaced, turned five degrees; it lands at ``at``."""
    return (
        f'<div class="gw-stamp" role="img" aria-label="{esc(words)}" style="{_t(at)}">'
        f'<span class="gw-stamp-main">{esc(words)}</span><span class="gw-stamp-date">{esc(date)}</span></div>'
    )


def memo_html(approval: dict, tally: str = "", play: bool = False, decision: dict | None = None) -> str:
    """The approval as a memo: the request, why it stopped here, the plan (or the deliverable),
    the route of subtasks with the review signal, and, once decided (``decision`` holds the
    ``action`` and its ``date``), the stamp."""
    context = approval.get("context") or {}
    task = context.get("task") or {}
    plan = context.get("plan") or {}
    states = context.get("subtask_states") or {}
    gate_key = approval.get("gate_key", "")
    proposed = approval.get("proposed_action") or {}
    kick, title = gate_titles(gate_key)
    triggers = {
        "low_plan_confidence": "low plan confidence",
        "specialist_double_failure": "a specialist failed twice",
        "sensitive_operation": "a sensitive operation",
        "low_review_score": "a low review score",
        "user_requested": "user-requested review",
    }
    trigger = triggers.get(approval.get("trigger", ""), approval.get("trigger", ""))
    meta = [
        ("Request", f'<span class="gw-serif">{inline(task.get("request", "—"))}</span>'),
        ("Gate", esc(f"{gate_key} · {trigger}")),
        ("Why", f'<span class="gw-serif gw-it">{inline(approval.get("reasoning") or "—")}</span>'),
        ("Task", f'<span class="gw-mono">{esc(approval.get("task_id", "")[:8])}</span>'),
    ]
    dl = "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in meta)

    if gate_key == "final" and proposed.get("final_output"):
        body = (f'<div class="gw-kick">Deliverable</div>'
                f'<p class="gw-memo-p gw-deliverable">{inline(proposed["final_output"])}</p>')
    elif plan.get("task_summary"):
        body = f'<div class="gw-kick">Plan</div><p class="gw-memo-p">{inline(plan["task_summary"])}</p>'
    else:
        body = ""

    subtasks = plan.get("subtasks") or []
    approved = bool(decision) and decision.get("action") in ("approve", "modify")
    route, t_gate = "", 0.0
    if subtasks:
        stops = plan_route(plan, states, gate_key, context.get("current_step"))
        svg, t_gate = plan_route_svg(stops, approved=approved)
        route = f'<div class="gw-memo-route">{svg}</div>'
    steps = []
    for sub in subtasks:
        st_ = states.get(sub.get("id")) or {}
        status = st_.get("status", "pending")
        attempts = st_.get("attempts", 0)
        state = f"{status} · attempt {attempts}" if attempts else status
        tools = " · ".join(sub.get("tools") or [])
        steps.append(
            f'<li><div class="gw-step-head"><span class="gw-sid-html">{esc(sub.get("id", "?"))}</span>'
            f'<span class="gw-spec-html">{esc(sub.get("specialist", ""))}</span>'
            f'<span class="gw-step-state">{esc(state)}</span></div>'
            f'<p class="gw-memo-p gw-step-text">{inline(sub.get("description", ""))}</p>'
            + (f'<div class="gw-step-tools">tools {esc(tools)}</div>' if tools else "")
            + "</li>"
        )
    steps_html = f'<ol class="gw-steps">{"".join(steps)}</ol>' if steps else ""

    foot = []
    if subtasks:
        foot.append(f"{len(subtasks)} subtask{'s' if len(subtasks) != 1 else ''}")
    deliverables = [d.get("path") for d in plan.get("deliverables") or [] if d.get("path")]
    if deliverables:
        foot.append("deliverable " + ", ".join(deliverables))
    if isinstance(plan.get("confidence"), int | float):
        foot.append(f"plan confidence {plan['confidence']:.2f}")
    if tally:
        foot.append(f"tool calls {tally}")
    foot_html = f'<div class="gw-memo-foot">{esc(" · ".join(foot))}</div>' if foot else ""
    stamp_part = ""
    if decision:
        words = stamp_text(gate_key, decision.get("action", ""))
        # The stamp lands as the signal clears, while the train runs on.
        stamp_part = stamp_html(words, decision.get("date", ""), at=t_gate + 0.1)
    root = "gw-root gw-play" if play else "gw-root"
    state_cls = " gw-decided" if decision else ""
    return (
        f'<div class="{root}"><article class="gw-memo{state_cls}" data-gate="{esc(gate_key)}">'
        f'<header class="gw-memo-top"><div><div class="gw-kick">Memo · {esc(kick)}</div>'
        f'<div class="gw-memo-title">{esc(title)}</div></div>{stamp_part}</header>'
        f'{route}<dl class="gw-memo-meta">{dl}</dl>{body}'
        f"{steps_html}{foot_html}</article></div>"
    )


# ----------------------------------------------------------------- trace --


def _children(spans: list[dict]) -> dict[str | None, list[dict]]:
    ids = {s["id"] for s in spans}
    children: dict[str | None, list[dict]] = defaultdict(list)
    for span in spans:
        parent = span.get("parent_id") if span.get("parent_id") in ids else None
        children[parent].append(span)
    for kids in children.values():
        kids.sort(key=lambda s: s.get("start_time") or "")
    return children


def _short_name(name: str) -> tuple[str, str]:
    """``execute:s1`` → ("execute", "s1"); a review gate reads as ("gate", "plan")."""
    if name.startswith("escalate:"):
        return "gate", name.split(":", 1)[1]
    if ":" in name:
        head, tail = name.split(":", 1)
        return head, tail
    return "", name


def span_route(spans: list[dict]) -> list[dict]:
    """The trace as a route: the top-level steps of every run of the task in order (a task that
    paused at a gate resumes in a new root span), each with the spans beneath it. A gate that
    escalated and was then resolved is one stop. Names and statuses only: no durations."""
    children = _children(spans)
    main: list[dict] = []
    for root in children[None]:
        main.extend(children[root["id"]] or [root])
    stops: list[dict] = []

    def branch(span: dict, depth: int, out: list[dict]) -> None:
        for kid in children[span["id"]]:
            out.append({"id": kid["id"], "name": kid["name"], "kind": kid.get("kind", ""),
                        "status": kid.get("status", ""), "depth": depth})
            branch(kid, depth + 1, out)

    for span in main:
        attrs = span.get("attributes") or {}
        prev = stops[-1] if stops else None
        if (span.get("kind") == "escalation" and prev and prev["kind"] == "escalation"
                and prev["name"] == span["name"] and prev["resolution"] is None):
            prev["ids"].append(span["id"])
            prev["status"] = span.get("status", prev["status"])
            prev["resolution"] = attrs.get("resolution")
            continue
        kids: list[dict] = []
        branch(span, 0, kids)
        stops.append({
            "id": span["id"], "ids": [span["id"]], "name": span["name"], "kind": span.get("kind", ""),
            "status": span.get("status", ""), "resolution": attrs.get("resolution"), "branch": kids,
        })
    return stops


def _glyph(kind: str, status: str, x: float, y: float, at: float, r: float = 5.5) -> str:
    if status == "failure":
        return (f'<g class="gw-pop" style="{_t(at)}"><circle cx="{x:g}" cy="{y:g}" r="{r + 1:g}" fill="{VERMILION}"/>'
                f'<path d="M{x - 3:g} {y - 3:g} l6 6 M{x + 3:g} {y - 3:g} l-6 6" stroke="{PAPER}" stroke-width="1.6"/></g>')
    if kind == "llm":
        return f'<circle class="gw-pop" cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{SLATE}" style="{_t(at)}"/>'
    ring = OCHRE if status == "warning" else INK
    if kind == "tool":
        return (f'<circle class="gw-pop" cx="{x:g}" cy="{y:g}" r="{r - 0.5:g}" fill="{PAPER}" stroke="{ring}" '
                f'stroke-width="2" style="{_t(at)}"/>')
    return (f'<circle class="gw-pop" cx="{x:g}" cy="{y:g}" r="{r - 1:g}" fill="{PAPER}" stroke="{MUTED}" '
            f'stroke-width="1.6" style="{_t(at)}"/>')


def _text_width(text: str, px: float = 6.9) -> float:
    return len(text) * px


def span_route_svg(stops: list[dict], play: bool = False) -> str:
    """The span route map: the task's steps on a slate line, review gates as signals, and the
    spans beneath each step on a branch. Names and statuses, no durations."""
    y = 58.0
    row = 23.0
    x = 40.0
    xs: list[float] = []
    prev_extent = 0.0
    for k, stop in enumerate(stops):
        if k:
            gap = 92.0
            if stop["branch"] or stop["kind"] == "escalation":
                gap = max(gap, prev_extent + 28)
            x += gap
        xs.append(x)
        widths = [14 * b["depth"] + 14 + _text_width(b["name"]) for b in stop["branch"]] or [0]
        prev_extent = max(widths)
    width = (xs[-1] if xs else 40) + max(prev_extent, 50) + 30
    rows = max((len(s["branch"]) for s in stops), default=0)
    height = y + 44 + row * rows + (12 if rows else 0)

    parts: list[str] = []
    labels: list[str] = []
    t0 = 0.2
    length = (xs[-1] - xs[0]) if len(xs) > 1 else 0
    if length:
        parts.append(
            f'<path class="gw-seg" d="M{xs[0]:g} {y:g} H{xs[-1]:g}" stroke="{SLATE}" stroke-width="6" '
            f'stroke-linecap="round" fill="none" style="--len:{math.ceil(length) + 1};{_t(t0)};'
            f'--dur:{length / SPEED:.2f}s"/>'
        )
    for stop, sx in zip(stops, xs, strict=True):
        at = t0 + (sx - xs[0]) / SPEED
        head, tail = _short_name(stop["name"])
        if stop["kind"] == "escalation":
            approved = stop["resolution"] == "approve"
            lamp = SAGE if approved else VERMILION
            parts.append(
                f'<rect class="gw-pop" x="{sx - 3:g}" y="{y - 13:g}" width="6" height="26" rx="1.5" fill="{INK}" '
                f'style="{_t(at)}"/><path d="M{sx:g} {y + 13:g} V{y + 26:g}" stroke="{INK}" stroke-width="2"/>'
                f'<rect x="{sx - 8:g}" y="{y + 26:g}" width="16" height="26" rx="3" fill="{INK}"/>'
                f'<circle class="gw-lamp{" gw-lamp-go" if approved else ""}" cx="{sx:g}" cy="{y + 39:g}" r="5" '
                f'fill="{lamp}" style="{_t(at + 0.25)}"/>'
            )
        elif stop["status"] == "failure":
            parts.append(_glyph("", "failure", sx, y, at, r=8))
        else:
            ink = OCHRE if stop["status"] == "warning" else INK
            parts.append(f'<circle class="gw-stn" cx="{sx:g}" cy="{y:g}" r="8" stroke="{ink}" '
                         f'style="--c:{PAPER};{_t(at)}"/>')
            parts.append(f'<circle class="gw-pop" cx="{sx:g}" cy="{y:g}" r="3.4" fill="{ink}" style="{_t(at)}"/>')
        if head:
            labels.append(f'<text class="gw-head gw-fade" x="{sx:g}" y="{y - 36:g}" text-anchor="middle" '
                          f'style="{_t(at)}">{esc(head)}</text>')
        labels.append(f'<text class="gw-stop gw-fade" x="{sx:g}" y="{y - 20:g}" text-anchor="middle" '
                      f'style="{_t(at)}">{esc(tail)}</text>')
        if stop["branch"]:
            top = y + 12
            bottom = y + 44 + row * (len(stop["branch"]) - 1)
            blen = bottom - top
            parts.append(
                f'<path class="gw-seg" d="M{sx:g} {top:g} V{bottom:g}" stroke="{SLATE}" stroke-width="3" '
                f'stroke-linecap="round" fill="none" style="--len:{math.ceil(blen) + 1};{_t(at + 0.1)};'
                f'--dur:{max(blen / 240, 0.2):.2f}s"/>'
            )
            for j, b in enumerate(stop["branch"]):
                by = y + 44 + row * j
                bx = sx + 14 * b["depth"]
                bat = at + 0.15 + j * 0.09
                if b["depth"]:
                    parts.append(f'<path d="M{bx - 14:g} {by - row + 6:g} V{by - 6:g} Q{bx - 14:g} {by:g} {bx - 8:g} {by:g}" '
                                 f'stroke="{SLATE}" stroke-width="2" fill="none" class="gw-fade" style="{_t(bat)}"/>')
                parts.append(_glyph(b["kind"], b["status"], bx, by, bat))
                cls = "gw-branch gw-fail" if b["status"] == "failure" else "gw-branch"
                labels.append(f'<text class="{cls} gw-fade" x="{bx + 11:g}" y="{by + 4:g}" '
                              f'style="{_t(bat)}">{esc(b["name"])}</text>')
    train = ""
    if play and length:
        train = (f'<circle class="gw-train" r="5.5" style="offset-path:path(\'M{xs[0]:g} {y:g} H{xs[-1]:g}\');'
                 f'{_t(t0)};--dur:{length / SPEED:.2f}s"/>')
    label = "Route of the trace: " + ", ".join(s["name"] for s in stops)
    return (
        f'<svg class="gw-route-svg gw-trace-svg" viewBox="0 0 {width:g} {height:g}" '
        f'style="max-width:{width:g}px" role="img" aria-label="{esc(label)}">'
        + "".join(parts) + "".join(labels) + train + "</svg>"
    )


def legend_html() -> str:
    def dot(svg: str) -> str:
        return f'<svg viewBox="0 0 14 14" class="gw-legend-ico" aria-hidden="true">{svg}</svg>'

    items = [
        (dot(f'<circle cx="7" cy="7" r="5" fill="{SLATE}"/>'), "model call"),
        (dot(f'<circle cx="7" cy="7" r="4.5" fill="{PAPER}" stroke="{INK}" stroke-width="2"/>'), "tool call"),
        (dot(f'<circle cx="7" cy="7" r="4" fill="{PAPER}" stroke="{MUTED}" stroke-width="1.6"/>'), "other step"),
        (dot(f'<rect x="3" y="1" width="8" height="12" rx="2" fill="{INK}"/><circle cx="7" cy="7" r="2.6" '
             f'fill="{SAGE}"/>'), "review gate, approved"),
        (dot(f'<circle cx="7" cy="7" r="6" fill="{VERMILION}"/>'), "failed"),
    ]
    return '<div class="gw-legend">' + "".join(f"<span>{i}{esc(t)}</span>" for i, t in items) + "</div>"


def route_map_html(spans: list[dict], play: bool) -> str:
    stops = span_route(spans)
    root = "gw-root gw-play" if play else "gw-root"
    return f'<div class="{root}"><div class="gw-tracemap">{span_route_svg(stops, play)}</div>{legend_html()}</div>'


def inspect_groups(span: dict) -> list[tuple[str, list[tuple[str, object]]]]:
    """A span's fields in four groups: the span itself, its OpenTelemetry ``gen_ai.*``
    attributes, its other attributes, and, set apart last, anything that carries time."""
    attrs = dict(span.get("attributes") or {})
    ident = [("name", span.get("name")), ("kind", span.get("kind")), ("status", span.get("status")),
             ("agent", span.get("agent") or "—")]
    gen_ai = [(k, v) for k, v in attrs.items() if k.startswith("gen_ai.")]
    timing = [(k, v) for k, v in attrs.items() if k in TIMING_KEYS]
    other = [(k, v) for k, v in attrs.items() if not k.startswith("gen_ai.") and k not in TIMING_KEYS]
    if span.get("duration_ms") is not None:
        timing.insert(0, ("duration_ms", span.get("duration_ms")))
    groups = [("Span", ident), ("OpenTelemetry · gen_ai.*", gen_ai), ("Attributes", other), ("Timing", timing)]
    return [(name, rows) for name, rows in groups if rows]


def _value_html(value: object) -> str:
    if isinstance(value, bool):
        return f'<span class="gw-v-mono">{"true" if value else "false"}</span>'
    if isinstance(value, int | float):
        text = f"{value:,.6g}" if isinstance(value, float) else f"{value:,}"
        return f'<span class="gw-v-mono">{esc(text)}</span>'
    if isinstance(value, dict | list):
        return f'<span class="gw-v-mono">{esc(json.dumps(value, ensure_ascii=False))}</span>'
    text = str(value)
    if text[:1] in "[{":
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict | list):
            return f'<span class="gw-v-mono">{esc(json.dumps(parsed, ensure_ascii=False))}</span>'
    return f'<span class="gw-v-mono">{esc(text)}</span>'


def inspect_html(span: dict) -> str:
    """The inspect panel as a definition list, the ``gen_ai.*`` group second and timing last."""
    blocks = []
    for name, rows in inspect_groups(span):
        cls = "gw-dl-group gw-dl-timing" if name == "Timing" else "gw-dl-group"
        cls += " gw-dl-genai" if name.startswith("OpenTelemetry") else ""
        items = "".join(f"<dt>{esc(k)}</dt><dd>{_value_html(v)}</dd>" for k, v in rows)
        blocks.append(f'<section class="{cls}"><div class="gw-kick">{esc(name)}</div><dl>{items}</dl></section>')
    return f'<div class="gw-root gw-inspect">{"".join(blocks)}</div>'


def timed_list_html(spans: list[dict]) -> str:
    """Today's span tree with durations, for the collapsed expander under the route map."""
    children = _children(spans)
    rows: list[str] = []

    def walk(span: dict, depth: int) -> None:
        cost = (span.get("attributes") or {}).get("cost_usd")
        cost_text = f" · ${cost:.5f}" if isinstance(cost, int | float) and cost else ""
        rows.append(
            f'<div class="gw-timed-row" style="padding-left:{depth * 18}px">'
            f'<span class="gw-timed-status gw-s-{esc(span.get("status", ""))}">{esc(span.get("status", ""))}</span>'
            f'<span class="gw-timed-name">{esc(span["name"])}</span>'
            f'<span class="gw-timed-kind">{esc(span.get("kind", ""))}</span>'
            f'<span class="gw-timed-ms">{float(span.get("duration_ms") or 0):.0f} ms{esc(cost_text)}</span></div>'
        )
        for kid in children[span["id"]]:
            walk(kid, depth + 1)

    for root in children[None]:
        walk(root, 0)
    return f'<div class="gw-root gw-timed">{"".join(rows)}</div>'


# ----------------------------------------------------------------- costs --


def ledger_rows(by_agent_model: list[dict]) -> list[dict]:
    """The ledger's rows, costliest first, each with its bar's share of the largest cost and
    whether it is the largest (drawn in vermilion; the rest in slate)."""
    rows = sorted(by_agent_model or [], key=lambda r: r.get("cost_usd") or 0, reverse=True)
    top = (rows[0].get("cost_usd") or 0) if rows else 0
    out = []
    for k, row in enumerate(rows):
        cost = row.get("cost_usd") or 0
        out.append({**row, "share": (cost / top) if top else 0.0, "largest": k == 0 and cost > 0})
    return out


def money(value: float, places: int = 4) -> str:
    return f"${value:,.{places}f}"


def odometer_html(text: str, play: bool) -> str:
    """A rolling counter, CSS only: each digit is a column of 0 to 9 that rolls to its place."""
    cells = []
    k = 0
    for ch in text:
        if ch.isdigit():
            d = int(ch)
            column = "".join(f"<span>{n % 10}</span>" for n in range(20))
            cells.append(f'<span class="gw-odo-col" style="--d:{d + 10};--i:{k}" aria-hidden="true">'
                         f'<span class="gw-odo-roll">{column}</span></span>')
            k += 1
        else:
            cells.append(f'<span class="gw-odo-sep" aria-hidden="true">{esc(ch)}</span>')
    cls = "gw-odo gw-odo-play" if play else "gw-odo"
    return f'<span class="{cls}" role="img" aria-label="{esc(text)}">{"".join(cells)}</span>'


def ledger_html(costs: dict, play: bool) -> str:
    """The Costs tab: the total on an odometer, tokens and calls in mono, then the ledger of
    agent model calls (the agent in the serif, the model in muted mono, a bar to scale, the
    cost on the right) and its total under a double rule."""
    llm = costs.get("llm") or {}
    tokens = (llm.get("total_prompt_tokens") or 0) + (llm.get("total_completion_tokens") or 0)
    total = costs.get("total_usd") or 0.0
    figures = (
        f'<div class="gw-figures"><div class="gw-figure gw-figure-total"><div class="gw-kick">Total cost</div>'
        f'<div class="gw-fig-big">{odometer_html(money(total), play)}</div>'
        f'<div class="gw-fig-note">agent model calls</div></div>'
        f'<div class="gw-figure"><div class="gw-kick">Tokens</div><div class="gw-fig-mid">{tokens:,}</div>'
        f'<div class="gw-fig-note">{(llm.get("total_prompt_tokens") or 0):,} in · '
        f'{(llm.get("total_completion_tokens") or 0):,} out</div></div>'
        f'<div class="gw-figure"><div class="gw-kick">Model calls</div>'
        f'<div class="gw-fig-mid">{llm.get("total_calls") or 0}</div></div>'
        f'<div class="gw-figure"><div class="gw-kick">Tool calls</div>'
        f'<div class="gw-fig-mid">{costs.get("total_tool_calls") or 0}</div></div></div>'
    )
    rows = []
    for k, row in enumerate(ledger_rows(llm.get("by_agent_model") or [])):
        ink = "gw-bar-top" if row["largest"] else "gw-bar"
        calls = row.get("calls") or 0
        detail = (f'{calls} call{"s" if calls != 1 else ""} · {(row.get("prompt_tokens") or 0):,} → '
                  f'{(row.get("completion_tokens") or 0):,} tokens')
        rows.append(
            f'<div class="gw-ledger-row" style="{_t(0.25 + k * 0.12)}">'
            f'<div class="gw-ledger-who"><span class="gw-ledger-agent">{esc(row.get("agent", ""))}</span>'
            f'<span class="gw-ledger-model">{esc(row.get("model", ""))}</span></div>'
            f'<div class="gw-ledger-barcell"><span class="{ink}" style="width:{row["share"] * 100:.1f}%;'
            f'{_t(0.35 + k * 0.12)}"></span><span class="gw-ledger-detail">{esc(detail)}</span></div>'
            f'<div class="gw-ledger-cost">{esc(money(row.get("cost_usd") or 0))}</div></div>'
        )
    ledger = (
        f'<div class="gw-ledger"><div class="gw-ledger-head"><span>Agent · model</span><span></span>'
        f'<span>Cost</span></div>{"".join(rows)}'
        f'<div class="gw-ledger-total"><span>Total</span><span></span><span>{esc(money(total))}</span></div></div>'
    )
    root = "gw-root gw-play" if play else "gw-root"
    return f'<div class="{root} gw-costs">{figures}{kicker_inner("Cost by agent and model")}{ledger}</div>'


def kicker_inner(text: str) -> str:
    return f'<div class="gw-section"><span class="gw-kick">{esc(text)}</span></div>'


def tool_calls_html(tool_calls: dict) -> str:
    items = []
    for tool, statuses in (tool_calls or {}).items():
        detail = " · ".join(f"{n} {s}" for s, n in (statuses or {}).items())
        items.append(f'<div class="gw-toolrow"><span class="gw-toolname">{esc(tool)}</span>'
                     f'<span class="gw-tooldetail">{esc(detail)}</span></div>')
    return f'<div class="gw-root gw-tools">{"".join(items)}</div>'


def time_html(wall_clock_s: float, review_s: float) -> str:
    """Wall clock and time waiting for review, kept below the ledger and apart from it."""
    return (f'<div class="gw-root gw-time"><span class="gw-kick">Time</span>'
            f'<span>wall clock {wall_clock_s:.1f} s</span><span>human review {review_s:.0f} s</span></div>')


# ------------------------------------------------------------- stylesheet --


def stylesheet() -> str:
    """The pages' CSS (``design.css``), for ``st.html``: a style-only block takes no space."""
    return "<style>" + Path(__file__).with_name("design.css").read_text(encoding="utf-8") + "</style>"
