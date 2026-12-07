"""The RAG UI's design language: print inks on paper, the answer set as a page, the route a
question takes drawn above it.

Pure functions with no Streamlit import, so the tests load this file without the UI's
dependencies. ``app.py`` renders the stylesheet with ``st.html`` and every block with
``st.markdown(..., unsafe_allow_html=True)``: Streamlit sanitises ``st.html`` to plain HTML (it
drops SVG), while the markdown path keeps SVG and drops scripts and event handlers.

Every piece of model, document or user text goes through ``esc`` (or ``inline``) before it
reaches markup. Motion is CSS only and scoped to ``.gw-play``: a block animates the first time it
renders and sits still on later reruns, and ``prefers-reduced-motion`` turns it off. The route
is a replay drawn after the answer arrives; its pace is fixed and says nothing about timings.
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path

# The inks (ADR 0022). Vermilion marks answers, notes and the gate; ochre is keyword search,
# sage is meaning search and "verified", slate is the agents.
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

SPEED = 520.0  # route units per second of the replay
ROUTE_START = 0.15  # seconds before the lines start to draw

# ------------------------------------------------------------------ text --

_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*([^*\n]+)\*\*")
_PLACE = re.compile("\x00(\\d+)\x00")
# One citation group: [1], [1, 2] or [1][2] written together.
_MARKS = re.compile(r"(?:\[\s*\d+(?:\s*,\s*\d+)*\s*\])+")
# Where a sentence (or a clause before a colon) ends, inside the text before a marker.
_BOUNDARY = re.compile(r"[.!?:](?=\s)\s*")
_ITEM = re.compile(r"^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$")
_WORD = re.compile(r"[a-z0-9_]+(?:-[a-z0-9_]+)*")
_STOP = frozenset(
    "the and for with that this are from into its their them they you your can not but was were "
    "has have had will would when what which while also than then there these those such use "
    "used using via each any all one two may might more most other some only just how does".split()
)


def _escape(text: str) -> str:
    # Colons become &#58;: Streamlit's markdown rewrites ":material/name:" even inside raw HTML.
    out = html.escape(text, quote=True).replace(":", "&#58;")
    return out.replace("\r", "").replace("\n", " ")


def esc(text: object) -> str:
    """HTML-escape ``text`` for a text node or an attribute value, on one line."""
    return _escape(str(text).replace("\x00", ""))


def esc_block(text: object) -> str:
    """HTML-escape ``text`` keeping its line breaks as ``&#10;`` (for ``white-space: pre``).

    The markup stays on one line, so the markdown parser never sees a blank line and keeps the
    whole block as raw HTML.
    """
    out = html.escape(str(text).replace("\x00", "").replace("\r", ""), quote=True)
    return out.replace(":", "&#58;").replace("\n", "&#10;")


def _stash_code(raw: str) -> tuple[str, list[str]]:
    codes: list[str] = []

    def stash(match: re.Match) -> str:
        codes.append(match.group(1))
        return f"\x00{len(codes) - 1}\x00"

    return _CODE.sub(stash, raw.replace("\x00", "")), codes


def _format(part: str, codes: list[str]) -> str:
    out = _BOLD.sub(r"<strong>\1</strong>", _escape(part))
    return _PLACE.sub(lambda m: f'<code class="gw-c">{_escape(codes[int(m.group(1))])}</code>', out)


def _plain(part: str, codes: list[str]) -> str:
    return _PLACE.sub(lambda m: codes[int(m.group(1))], part)


def inline(text: object) -> str:
    """Escape ``text``, then set its `code` spans in the mono face and its **bold** in semibold."""
    stashed, codes = _stash_code(str(text))
    return _format(stashed, codes)


def citation_refs(marker: str) -> list[int]:
    """The numbers in one citation group: ``[1]`` → [1], ``[1, 2]`` and ``[1][2]`` → [1, 2]."""
    return [int(n) for n in re.findall(r"\d+", marker)]


def _claim_split(before: str) -> tuple[str, str]:
    """Split the text before a citation marker into (lead, claim): the claim is its last
    sentence, or the clause after a colon."""
    stripped = before.rstrip()
    cut = 0
    for match in _BOUNDARY.finditer(stripped):
        cut = match.end()
    lead, claim = before[:cut], before[cut:]
    keep = len(claim) - len(claim.lstrip(" ,;\t"))
    return lead + claim[:keep], claim[keep:]


def _ref_state(citation: dict | None) -> str:
    if citation is None or not citation.get("resolved", True):
        return "missing"
    if citation.get("supported") is False:
        return "unsupported"
    if citation.get("supported") is True:
        return "verified"
    return "unchecked"


def link_citations(text: str, citations: dict[int, dict], claims: list[dict]) -> str:
    """One paragraph or list item as HTML: each cited claim underlined, its markers turned into
    superscript links to ``#src-n``.

    Appends one entry per cited claim to ``claims`` (its refs, its plain text and whether any
    ref is bad), in reading order; the caller times the underlines and notes from it. A marker
    inside a `code` span is left alone.
    """
    stashed, codes = _stash_code(text)
    pieces: list[str] = []
    pos = 0
    for match in _MARKS.finditer(stashed):
        refs = citation_refs(match.group(0))
        lead, claim = _claim_split(stashed[pos : match.start()])
        claim = claim.rstrip()
        pieces.append(_format(lead, codes))
        bad = any(_ref_state(citations.get(n)) in ("missing", "unsupported") for n in refs)
        if claim:
            cls = "gw-claim gw-flag" if bad else "gw-claim"
            pieces.append(
                f'<span class="{cls}" data-claim="{len(claims)}">{_format(claim, codes)}</span>'
            )
        claims.append({"refs": refs, "text": _plain(claim, codes), "bad": bad})
        links = []
        for n in refs:
            bad_ref = _ref_state(citations.get(n)) in ("missing", "unsupported")
            attrs = ' class="gw-bad"' if bad_ref else ""
            links.append(f'<a{attrs} href="#src-{n}">{n}</a>')
        pieces.append(f'<sup class="gw-ref">{"<span>,</span>".join(links)}</sup>')
        pos = match.end()
    pieces.append(_format(stashed[pos:], codes))
    return "".join(pieces)


def answer_blocks(answer: str) -> list[tuple[str, object]]:
    """Split a model answer into blocks: ("p", text), ("ul" | "ol", {"start", "items"}),
    ("code", text) and ("h", text): enough Markdown for what the generator writes; anything
    else stays text."""
    blocks: list[tuple[str, object]] = []
    para: list[str] = []
    items: list[str] | None = None
    kind = ""
    starts: dict[int, int] = {}
    lines = str(answer).replace("\r\n", "\n").split("\n")

    def flush() -> None:
        nonlocal items, kind
        if para:
            blocks.append(("p", " ".join(para)))
            para.clear()
        if items is not None:
            blocks.append((kind, {"start": starts.get(len(blocks), 1), "items": items}))
            items, kind = None, ""

    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^\s*```", line):
            flush()
            code: list[str] = []
            i += 1
            while i < len(lines) and not re.match(r"^\s*```\s*$", lines[i]):
                code.append(lines[i])
                i += 1
            blocks.append(("code", "\n".join(code)))
            i += 1
            continue
        if not line.strip():
            # A blank line ends a paragraph, but not a list whose next item follows it.
            nxt = next((ln for ln in lines[i + 1 :] if ln.strip()), "")
            nxt_item = _ITEM.match(nxt)
            if items is None or not nxt_item or ("ol" if nxt_item.group(1) else "ul") != kind:
                flush()
            i += 1
            continue
        item = _ITEM.match(line)
        if item:
            this = "ol" if item.group(1) else "ul"
            if para or (items is not None and kind != this):
                flush()
            if items is None:
                items, kind = [], this
                if this == "ol":
                    starts[len(blocks)] = int(item.group(1))
            items.append(item.group(2).strip())
        elif items is not None and line.startswith((" ", "\t")):
            items[-1] += " " + line.strip()
        else:
            heading = re.match(r"^\s*#{1,6}\s+(.*)$", line)
            if heading:
                flush()
                blocks.append(("h", heading.group(1).strip()))
            else:
                if items is not None:
                    flush()
                para.append(line.strip())
        i += 1
    flush()
    return blocks


def render_answer(answer: str, citations: list[dict]) -> tuple[str, list[dict]]:
    """The answer as HTML in the serif, and its cited claims in reading order."""
    by_index = {c["index"]: c for c in citations}
    claims: list[dict] = []
    out: list[str] = []
    for kind, value in answer_blocks(answer):
        if kind == "code":
            out.append(f'<div class="gw-codeblock">{esc_block(value)}</div>')
        elif kind in ("ul", "ol"):
            start = f' start="{value["start"]}"' if value["start"] != 1 else ""
            lis = "".join(
                f"<li>{link_citations(item, by_index, claims)}</li>" for item in value["items"]
            )
            out.append(f'<{kind} class="gw-list"{start}>{lis}</{kind}>')
        elif kind == "h":
            out.append(f'<p class="gw-p gw-h">{link_citations(value, by_index, claims)}</p>')
        else:
            out.append(f'<p class="gw-p">{link_citations(value, by_index, claims)}</p>')
    return "".join(out), claims


# -------------------------------------------------------------- passages --


def clean_passage(text: str) -> str:
    """A passage's Markdown reduced to reading text: fences, admonition markers and link
    targets dropped, `code` kept for ``inline``."""
    out = re.sub(r"^\s*```.*$", "", str(text), flags=re.M)
    out = re.sub(r"^\s*(?:!!!|\?\?\?)\s*\w+.*$", "", out, flags=re.M)
    out = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", out)
    out = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", out)
    out = re.sub(r"^\s*[-*+]\s+", "", out, flags=re.M)
    return out


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def excerpt(passage: str, claim: str, limit: int = 170) -> str:
    """The stretch of ``passage`` that best matches ``claim`` (most shared words), at most
    about ``limit`` characters, with an ellipsis wherever it was cut."""
    lines = [ln.strip() for ln in clean_passage(passage).split("\n") if ln.strip()]
    segments: list[str] = []
    for ln in lines:
        segments.extend(s for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip())
    if not segments:
        return ""
    want = _words(claim)
    scores = [len(want & _words(s)) for s in segments]
    best = max(range(len(segments)), key=lambda k: (scores[k], -k))
    if scores[best] == 0:
        best = 0
    picked = segments[best]
    end = best
    while (
        len(picked) < 80
        and end + 1 < len(segments)
        and len(picked) + 1 + len(segments[end + 1]) <= limit
    ):
        end += 1
        picked += " " + segments[end]
    cut_end = end + 1 < len(segments)
    if len(picked) > limit:
        picked = picked[:limit].rsplit(" ", 1)[0].rstrip(",;:")
        cut_end = True
    # A chunk can start mid-sentence: it is a fixed-size window over the document.
    cut_start = best > 0 or not (picked[:1].isupper() or picked[:1] in "`\"'(")
    return ("… " if cut_start else "") + picked + (" …" if cut_end else "")


# ----------------------------------------------------------------- route --


def _short(weight: float) -> str:
    text = f"{weight:.2f}".rstrip("0").rstrip(".")
    return text[1:] if text.startswith("0.") else text


def gate_label(best: float, gate: float | None) -> str:
    """``0.986 ≥ 0.895``: the best passage against the gate, with enough decimals to differ."""
    if gate is None:
        return f"{best:.3f}"
    digits = 3
    while digits < 6 and f"{best:.{digits}f}" == f"{gate:.{digits}f}":
        digits += 1
    sign = "≥" if best >= gate else "<"
    return f"{best:.{digits}f} {sign} {gate:.{digits}f}"


def best_score(body: dict) -> float:
    """The score the gate compares: ``retrieval_confidence``, else the top passage's score."""
    value = body.get("retrieval_confidence")
    if value is None:
        scores = [c.get("score", 0.0) for c in body.get("contexts") or []]
        value = max(scores) if scores else 0.0
    return float(value)


def route_data(body: dict, config: dict | None) -> dict:
    """The stations of the route this answer took, with their data labels, from the
    ``/v1/ask`` response and ``GET /v1/config``. No timings."""
    config = config or {}
    mode = body.get("mode") or config.get("default_mode") or "hybrid"
    hybrid = mode == "hybrid"
    cfg = config.get("hybrid") or {}
    sparse = hybrid and cfg.get("sparse_enabled", True)
    rerank = hybrid and cfg.get("rerank_enabled", True)
    gate = (config.get("thresholds") or {}).get(mode)
    best = best_score(body)
    kept = len(body.get("contexts") or [])
    pool = cfg.get("rerank_candidates") if rerank else None
    citations = body.get("citations") or []
    cited = len({c["index"] for c in citations})
    verified = sum(1 for c in citations if c.get("resolved", True) and c.get("supported") is True)

    if body.get("refused"):
        by = body.get("refused_by") or ("gate" if gate is not None and best < gate else "model")
        end = "gate" if by == "gate" else "model"
    else:
        end = "answer"

    branches = []
    if sparse:
        branches.append({"key": "keywords", "name": "keywords", "label": "BM25", "ink": "ochre"})
    branches.append({"key": "meaning", "name": "meaning", "label": "embeddings", "ink": "sage"})

    stations = [{"key": "question", "name": "question", "label": mode}]
    if len(branches) > 1:
        dense_w, sparse_w = cfg.get("rrf_dense_weight"), cfg.get("rrf_sparse_weight")
        weights = (
            f" {_short(dense_w)}/{_short(sparse_w)}"
            if dense_w is not None and sparse_w is not None
            else ""
        )
        stations.append({"key": "fuse", "name": "fuse", "label": f"RRF{weights}"})
    if rerank:
        stations.append(
            {
                "key": "rerank",
                "name": "re-rank",
                "label": f"{pool} → {kept}" if pool else f"→ {kept}",
            }
        )
    stations.append({"key": "gate", "name": "gate", "label": gate_label(best, gate)})
    if end == "answer":
        answer_label = f"{cited} cited"
    elif end == "model":
        answer_label = "declined"
    else:
        answer_label = ""
    stations.append({"key": "answer", "name": "answer", "label": answer_label})
    return {
        "mode": mode,
        "branches": branches,
        "stations": stations,
        "end": end,
        "best": best,
        "gate": gate,
        "kept": kept,
        "pool": pool,
        "cited": cited,
        "verified": verified,
    }


def _length(points: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))


def _d(points: list[tuple[float, float]]) -> str:
    return "M" + " L".join(f"{x:g} {y:g}" for x, y in points)


def _along(points: list[tuple[float, float]], x: float) -> float:
    """Distance along a polyline to the first point at horizontal position ``x``."""
    walked = 0.0
    for a, b in zip(points, points[1:], strict=False):
        if min(a[0], b[0]) <= x <= max(a[0], b[0]) and a[0] != b[0]:
            return walked + math.dist(a, b) * (x - a[0]) / (b[0] - a[0])
        walked += math.dist(a, b)
    return walked


_INK = {"ochre": OCHRE, "sage": SAGE, "ink": INK, "vermilion": VERMILION, "rule": RULE}


def _t(at: float) -> str:
    return f"--at:{at:.2f}s"


def _station(x: float, y: float, at: float, ink: str, r: float = 7.0) -> str:
    """A stop: filled with its line's ink as the train passes."""
    return f'<circle class="gw-stn" cx="{x:g}" cy="{y:g}" r="{r:g}" style="--c:{ink};{_t(at)}"/>'


def _interchange(x: float, y: float, at: float) -> str:
    """Where lines meet (the question, the fusion): a ring with a dot that pops in."""
    return (
        f'<circle class="gw-ring" cx="{x:g}" cy="{y:g}" r="9"/>'
        f'<circle class="gw-pop" cx="{x:g}" cy="{y:g}" r="3.6" fill="{INK}" style="{_t(at)}"/>'
    )


def _buffer(x: float, y: float, at: float) -> str:
    """A buffer stop: the end of the line."""
    d = f"M{x:g} {y - 15:g} V{y + 15:g} M{x:g} {y - 15:g} h8 M{x:g} {y + 15:g} h8"
    return (
        f'<path class="gw-pop gw-buffer" d="{d}" stroke="{VERMILION}" stroke-width="4.5" '
        f'stroke-linecap="square" fill="none" style="{_t(at)}"/>'
    )


def _train(points: list[tuple[float, float]], at: float) -> str:
    return (
        f'<circle class="gw-train" r="5.5" style="offset-path:path(\'{_d(points)}\');'
        f'{_t(at)};--dur:{_length(points) / SPEED:.2f}s"/>'
    )


def route_svg(route: dict) -> tuple[str, float]:
    """The route as SVG, and when (in seconds) its train reaches the end of the line.

    Lines draw themselves, stations fill as the train passes them, data labels sit above the
    stations and names below. A refusal at the gate ends at a buffer stop."""
    y, x_gate, x_end = 72.0, 740.0, 930.0
    split = len(route["branches"]) > 1
    lines: list[str] = []
    marks: list[str] = []
    labels: list[str] = []
    trains: list[str] = []

    def seg(points, ink, start) -> float:
        length = _length(points)
        dur = length / SPEED
        lines.append(
            f'<path class="gw-seg" d="{_d(points)}" stroke="{_INK[ink]}" stroke-width="6" '
            'fill="none" stroke-linecap="round" stroke-linejoin="round" '
            f'style="--len:{math.ceil(length) + 1};{_t(start)};--dur:{dur:.2f}s"/>'
        )
        return start + dur

    def text(x, ty, value, cls, at):
        labels.append(
            f'<text class="{cls} gw-fade" x="{x:g}" y="{ty:g}" text-anchor="middle" '
            f'style="{_t(at)}">{esc(value)}</text>'
        )

    # The question, then one or two branches.
    marks.append(_interchange(40, y, ROUTE_START))
    text(40, y - 18, route["stations"][0]["label"], "gw-data", ROUTE_START)
    text(40, y + 27, "question", "gw-name", ROUTE_START)
    if split:
        x0 = 420.0
        paths = {
            "keywords": [(40, y), (72, y), (106, y - 34), (354, y - 34), (388, y), (x0, y)],
            "meaning": [(40, y), (72, y), (106, y + 34), (354, y + 34), (388, y), (x0, y)],
        }
        t0 = ROUTE_START
        for branch in route["branches"]:
            pts = paths[branch["key"]]
            t0 = max(t0, seg(pts, branch["ink"], ROUTE_START))
            by = pts[2][1]
            at = ROUTE_START + _along(pts, 230) / SPEED
            marks.append(_station(230, by, at, _INK[branch["ink"]]))
            text(230, by - 14, branch["label"], "gw-data", at)
            text(230, by + 25, branch["name"], "gw-name", at)
            trains.append(_train(pts, ROUTE_START))
        train_pts = paths[route["branches"][0]["key"]][:-1]
    else:
        branch = route["branches"][0]
        x0 = 300.0
        t0 = seg([(40, y), (x0, y)], branch["ink"], ROUTE_START)
        marks.append(_station(x0, y, t0, _INK[branch["ink"]]))
        text(x0, y - 18, branch["label"], "gw-data", t0)
        text(x0, y + 27, branch["name"], "gw-name", t0)
        train_pts = [(40, y)]

    # The trunk in ink: fuse (where the branches merge), re-rank, then the gate.
    trunk = [s for s in route["stations"][1:] if s["key"] not in ("gate", "answer")]
    stops = [s for s in trunk if s["key"] != "fuse"]
    t_gate = seg([(x0, y), (x_gate, y)], "ink", t0)
    for s in trunk:
        sx = (
            x0
            if s["key"] == "fuse"
            else x0 + (x_gate - x0) * (stops.index(s) + 1) / (len(stops) + 1)
        )
        at = t0 + (sx - x0) / SPEED
        marks.append(_interchange(sx, y, at) if s["key"] == "fuse" else _station(sx, y, at, INK))
        text(sx, y - 18, s["label"], "gw-data", at)
        text(sx, y + 27, s["name"], "gw-name", at)

    gate = next(s for s in route["stations"] if s["key"] == "gate")
    answer = route["stations"][-1]
    if route["end"] == "gate":
        # The line ends at a buffer stop on the gate; the rest of the route is a ghost.
        lines.append(
            f'<path class="gw-ghost" d="M{x_gate + 14:g} {y:g} L{x_end:g} {y:g}" stroke="{RULE}" '
            'stroke-width="3" stroke-dasharray="2 7" stroke-linecap="round" fill="none"/>'
        )
        marks.append(
            f'<circle cx="{x_end:g}" cy="{y:g}" r="8" fill="{PAPER}" stroke="{RULE}" '
            'stroke-width="2.5"/>' + _buffer(x_gate, y, t_gate)
        )
        text(x_gate, y - 24, gate["label"], "gw-data gw-stop", t_gate)
        text(x_gate, y + 31, "gate", "gw-name", t_gate)
        text(x_end, y + 27, "answer", "gw-name gw-ghostname", t_gate)
        t_end = t_gate
        train_pts = [*train_pts, (x0, y), (x_gate - 6, y)]
    else:
        marks.append(
            f'<rect class="gw-pop" x="{x_gate - 3:g}" y="{y - 15:g}" width="6" height="30" '
            f'rx="1.5" fill="{INK}" style="{_t(t_gate)}"/>'
        )
        text(x_gate, y - 24, gate["label"], "gw-data", t_gate)
        text(x_gate, y + 31, "gate", "gw-name", t_gate)
        t_end = seg([(x_gate, y), (x_end, y)], "vermilion", t_gate)
        if route["end"] == "answer":
            marks.append(_station(x_end, y, t_end, VERMILION, r=9.5))
        else:  # the model declined after reading the passages
            marks.append(_buffer(x_end, y, t_end))
        text(x_end, y - 18, answer["label"], "gw-data gw-answerlabel", t_end)
        text(x_end, y + 27, "answer", "gw-name", t_end)
        train_pts = [*train_pts, (x0, y), (x_end - 2, y)]

    trains.insert(0, _train(train_pts, ROUTE_START))
    svg = (
        '<svg class="gw-route-svg" viewBox="0 0 980 140" role="img" '
        f'aria-label="{esc(route_summary(route))}">'
        + "".join(lines + marks + labels + trains)
        + "</svg>"
    )
    return svg, t_end


def route_summary(route: dict) -> str:
    """The route in words, for screen readers."""
    names = [b["name"] + " (" + b["label"] + ")" for b in route["branches"]]
    trunk = [
        s["name"] + (" (" + s["label"] + ")" if s["label"] else "") for s in route["stations"][1:]
    ]
    stop = {"gate": "stopped at the gate", "model": "the model declined", "answer": "answered"}
    return (
        "Route: question, then "
        + " and ".join(names)
        + ", then "
        + ", ".join(trunk)
        + "; "
        + stop[route["end"]]
    )


# ----------------------------------------------------------------- blocks --

_CHECK = (
    '<svg class="gw-ico" viewBox="0 0 12 12" aria-hidden="true">'
    f'<path d="M2 6.4 4.8 9 10 3" fill="none" stroke="{SAGE}" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
_FLAG = (
    '<svg class="gw-ico" viewBox="0 0 12 12" aria-hidden="true">'
    f'<path d="M3 11V1.5M3 2h6.5L8 4.5 9.5 7H3" fill="none" stroke="{VERMILION}" '
    'stroke-width="1.6" stroke-linejoin="round"/></svg>'
)

_NOTE_STATE = {
    "verified": ("gw-ok", _CHECK, "verified against the passage"),
    "unsupported": ("gw-flagged", _FLAG, "the passage doesn't support this claim"),
    "missing": ("gw-flagged", _FLAG, "cites a passage that wasn't retrieved"),
    "unchecked": ("gw-unchecked", "", "not checked: verification is off"),
}


def path_html(path: str) -> str:
    """A file path, escaped, that may break after each slash."""
    return "/<wbr>".join(esc(part) for part in str(path).split("/"))


def masthead(kicker: str, title: str, meta: str = "") -> str:
    meta_html = f'<div class="gw-mast-meta">{esc(meta)}</div>' if meta else ""
    return (
        f'<div class="gw-root gw-mast"><div><div class="gw-kick">{esc(kicker)}</div>'
        f'<div class="gw-title">{esc(title)}</div></div>{meta_html}</div>'
    )


def running_head(question: str, meta: str) -> str:
    return (
        f'<div class="gw-runhead"><span class="gw-kick">Question</span>'
        f'<span class="gw-q">{inline(question)}</span>'
        f'<span class="gw-runmeta">{esc(meta)}</span></div>'
    )


def _note(citation: dict, context: dict | None, claim: str, at: float) -> str:
    state = _ref_state(citation)
    cls, icon, words = _NOTE_STATE[state]
    n = citation["index"]
    source = citation.get("source_file") or "unresolved"
    section = citation.get("section_heading")
    quote = ""
    if context is not None and state != "missing":
        quote = (
            f'<div class="gw-note-quote">{inline(excerpt(context.get("text", ""), claim))}</div>'
        )
    section_html = f'<div class="gw-note-sec">§ {inline(section)}</div>' if section else ""
    return (
        f'<div class="gw-note {cls}" id="note-{n}" style="--at:{at:.2f}s">'
        f'<div class="gw-note-head"><span class="gw-note-n">{n}</span>'
        f'<span class="gw-note-src">{path_html(source)}</span></div>{section_html}{quote}'
        f'<div class="gw-note-state">{icon}<span>{esc(words)}</span></div></div>'
    )


def _scale(best: float, gate: float | None, at: float, refused: bool) -> str:
    lo = max(0.0, math.floor((min(best, gate if gate is not None else best) - 0.1) * 10) / 10)
    hi = 1.0

    def pos(v: float) -> float:
        return min(1.0, max(0.0, (v - lo) / (hi - lo)))

    gate_html = (
        f'<span class="gw-gatetick" style="left:{pos(gate) * 100:.2f}%"></span>'
        if gate is not None
        else ""
    )
    caption = f"best passage {best:.3f}" + (f" · gate {gate:.3f}" if gate is not None else "")
    cls = "gw-scale gw-short" if refused else "gw-scale"
    return (
        f'<div class="{cls}" role="img" aria-label="{esc(caption)}">'
        f'<span class="gw-track"></span>{gate_html}'
        f'<span class="gw-marker" style="left:{pos(best) * 100:.2f}%;--at:{at:.2f}s"></span></div>'
        f'<div class="gw-scale-ends"><span>{lo:.1f}</span><span>{hi:.1f}</span></div>'
        f'<div class="gw-scale-cap">{esc(caption)}</div>'
    )


def _strip(body: dict, route: dict, at: float) -> str:
    breakdown = body.get("confidence_breakdown") or {}
    parts = []
    for key, name in (
        ("retrieval", "retrieval"),
        ("citation_coverage", "coverage"),
        ("completeness", "completeness"),
    ):
        value = breakdown.get(key)
        parts.append(f"{name} {value:.2f}" if isinstance(value, int | float) else f"{name} —")
    if breakdown.get("verified") is False:
        parts.append("verification off")
    confidence = (
        f'<div class="gw-cell"><div class="gw-kick">Confidence</div>'
        f'<div class="gw-big">{float(body.get("confidence") or 0):.2f}</div>'
        f"{_scale(route['best'], route['gate'], at, refused=False)}"
        f'<div class="gw-breakdown">{esc(" · ".join(parts))}</div></div>'
    )
    citations = sorted(body.get("citations") or [], key=lambda c: c["index"])
    pips = []
    for k, c in enumerate(citations):
        state = _ref_state(c)
        cls = {"verified": "gw-pip", "unchecked": "gw-pip gw-hollow"}.get(state, "gw-pip gw-badpip")
        pips.append(f'<span class="{cls}" style="--at:{at + 0.5 + k * 0.12:.2f}s"></span>')
    cited = (
        f'<div class="gw-cell"><div class="gw-kick">Citations verified</div>'
        f'<div class="gw-big">{route["verified"]}'
        f'<span class="gw-of"> of {len(citations)}</span></div>'
        f'<div class="gw-pips">{"".join(pips)}</div></div>'
    )
    return f'<div class="gw-strip">{confidence}{cited}{_passages_cell(route, at)}</div>'


def _passages_cell(route: dict, at: float) -> str:
    kept, pool = route["kept"], route["pool"]
    total = max(pool or kept, kept)
    ticks = []
    for k in range(total):
        on = k < kept
        ticks.append(
            f'<span class="gw-tick{" gw-on" if on else ""}" '
            f'style="{_t(at + 0.3 + k * 0.035)}"></span>'
        )
    of = f'<span class="gw-of"> of {pool}</span>' if pool else ""
    return (
        f'<div class="gw-cell"><div class="gw-kick">Passages kept</div>'
        f'<div class="gw-big">{kept}{of}</div><div class="gw-ticks">{"".join(ticks)}</div></div>'
    )


def answer_view(body: dict, config: dict | None, play: bool) -> str:
    """Everything above the sources: the running head, the route, the answer with its
    side-notes (or the refusal), and the data strip."""
    route = route_data(body, config)
    svg, t_end = route_svg(route)
    meta = f"{route['mode']} · top {route['kept']}"
    head = running_head(body.get("question", ""), meta)
    root = "gw-root gw-view gw-play" if play else "gw-root gw-view"
    route_html = f'<div class="gw-route">{svg}</div>'

    if body.get("refused"):
        return (
            f'<div class="{root} gw-refused">{head}{route_html}{_refusal(body, route, t_end)}</div>'
        )

    answer_html, claims = render_answer(body.get("answer", ""), body.get("citations") or [])
    contexts = {c["chunk_id"]: c for c in body.get("contexts") or []}
    first: dict[int, tuple[str, float]] = {}
    under = []
    for k, claim in enumerate(claims):
        at = t_end + 0.1 + k * 0.38
        under.append(at)
        for n in claim["refs"]:
            first.setdefault(n, (claim["text"], at))
    # Underline timings go on the claim spans in order.
    for k, at in enumerate(under):
        answer_html = answer_html.replace(f'data-claim="{k}"', f'style="--at:{at:.2f}s"', 1)
    notes = []
    for c in sorted(body.get("citations") or [], key=lambda c: c["index"]):
        claim, at = first.get(c["index"], ("", t_end + 0.1))
        notes.append(_note(c, contexts.get(c.get("chunk_id")), claim, at))
    page = (
        f'<div class="gw-page"><div class="gw-answer">{answer_html}</div>'
        f'<aside class="gw-notes" aria-label="Sources">{"".join(notes)}</aside></div>'
    )
    return f'<div class="{root}">{head}{route_html}{page}{_strip(body, route, t_end + 0.2)}</div>'


def _refusal(body: dict, route: dict, t_end: float) -> str:
    contexts = (body.get("contexts") or [])[:3]
    question = body.get("question", "")
    scale = _scale(route["best"], route["gate"], t_end + 0.1, refused=True)
    notes = []
    for k, c in enumerate(contexts, start=1):
        meta = c.get("metadata") or {}
        section = meta.get("section_heading")
        notes.append(
            f'<div class="gw-note gw-faint" style="--at:{t_end + 0.5 + k * 0.25:.2f}s">'
            f'<div class="gw-note-head"><span class="gw-note-n gw-n-muted">{k}</span>'
            f'<span class="gw-note-src">{path_html(meta.get("source_file", "?"))}</span>'
            f'<span class="gw-note-score">{float(c.get("score", 0)):.3f}</span></div>'
            + (f'<div class="gw-note-sec">§ {inline(section)}</div>' if section else "")
            + f'<div class="gw-note-quote">{inline(excerpt(c.get("text", ""), question, 150))}'
            + "</div></div>"
        )
    if route["end"] == "gate":
        verdict = "The best passage scores below the gate, so no answer is generated."
    else:
        verdict = "The passages cleared the gate; the model declined after reading them."
    return (
        f'<div class="gw-page"><div class="gw-answer gw-refusal">'
        f'<div class="gw-kick">Confidence gate</div>'
        f'<div class="gw-scaleblock">{scale}</div>'
        f'<div class="gw-nothere">Not in these documents.</div>'
        f'<p class="gw-p gw-said">{inline(body.get("answer", ""))}</p>'
        f'<p class="gw-p gw-why">{esc(verdict)}</p></div>'
        f'<aside class="gw-notes" aria-label="Closest passages"><div class="gw-kick gw-notes-kick">'
        f"Closest passages</div>{''.join(notes)}</aside></div>"
    )


def section_label(text: str) -> str:
    return f'<div class="gw-root gw-section"><span class="gw-kick">{esc(text)}</span></div>'


def anchor(n: int) -> str:
    return f'<div id="src-{int(n)}" class="gw-anchor"></div>'


def passage_html(chunk: dict) -> str:
    return (
        '<div class="gw-root"><div class="gw-passage-meta">'
        f"chunk {esc(chunk.get('chunk_id', ''))} · "
        f"score {float(chunk.get('score', 0)):.3f}</div>"
        f'<div class="gw-passage">{esc_block(chunk.get("text", ""))}</div></div>'
    )


def bad_citation(label: str, words: str) -> str:
    return (
        f'<div class="gw-root gw-badcite">{_FLAG}'
        f'<span class="gw-badcite-label">{inline(label)}</span>'
        f"<span>{esc(words)}</span></div>"
    )


def md_label(text: str) -> str:
    """Text for a Streamlit label (Markdown): its Markdown punctuation escaped."""
    return re.sub(r"([\\`*_\[\]()#+!|<>~$:])", r"\\\1", str(text))


# ------------------------------------------------------------- stylesheet --


def stylesheet() -> str:
    """The page's CSS (``design.css``), for ``st.html``: a style-only block takes no space."""
    css = (Path(__file__).with_name("design.css")).read_text(encoding="utf-8")
    return "<style>" + css + "</style>"
