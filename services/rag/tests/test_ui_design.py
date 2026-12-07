"""The UI's design helpers (ui/design.py): escaping, citation linking and the route's data.

design.py imports no Streamlit, so it loads here without the UI extra.
"""

import importlib.util
import re
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "rag_ui_design", Path(__file__).parents[1] / "ui" / "design.py"
)
design = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(design)

CONFIG = {
    "collection": "docs",
    "default_mode": "hybrid",
    "thresholds": {"dense": 0.5, "hybrid": 0.9},
    "hybrid": {
        "sparse_enabled": True,
        "rerank_enabled": True,
        "rerank_candidates": 20,
        "rrf_dense_weight": 0.7,
        "rrf_sparse_weight": 0.3,
    },
}


def context(chunk_id: str, score: float, text: str, source: str = "guide/install.md") -> dict:
    return {
        "chunk_id": chunk_id,
        "score": score,
        "text": text,
        "metadata": {"source_file": source, "section_heading": "Install"},
    }


def citation(index: int, chunk_id: str, supported: bool | None = True, resolved=True) -> dict:
    return {
        "index": index,
        "chunk_id": chunk_id,
        "source_file": "guide/install.md",
        "section_heading": "Install",
        "resolved": resolved,
        "supported": supported,
    }


def answered(**overrides) -> dict:
    body = {
        "question": "How do I install it?",
        "mode": "hybrid",
        "answer": "Run `tool install`. It writes a lock file [1]. Updates are separate [2].",
        "refused": False,
        "retrieval_confidence": 0.97,
        "contexts": [
            context("c1", 0.97, "Run tool install. It writes a lock file next to the project."),
            context("c2", 0.91, "Updates are a separate command."),
        ],
        "citations": [citation(1, "c1"), citation(2, "c2")],
    }
    return {**body, **overrides}


# ----------------------------------------------------------------- escaping --


@pytest.mark.parametrize(
    ("text", "absent"),
    [
        ("<script>alert(1)</script>", "<script"),
        ('" onmouseover="x', '" onmouseover'),
        ("<img src=x onerror=alert(1)>", "<img"),
    ],
)
def test_markup_in_model_text_is_escaped(text, absent):
    for render in (design.esc, design.esc_block, design.inline):
        assert absent not in render(text)


def test_colons_are_escaped_so_streamlit_icon_shortcodes_cannot_fire():
    assert ":" not in design.esc("see :material/check: here")
    assert ":" not in design.inline("`a:b` and c:d")


def test_escaped_text_stays_on_one_line():
    assert "\n" not in design.esc("one\n\ntwo")
    assert design.esc_block("one\ntwo") == "one&#10;two"


def test_inline_sets_code_spans_and_bold_and_escapes_inside_them():
    out = design.inline("Use `<b>` and **this**")
    assert '<code class="gw-c">&lt;b&gt;</code>' in out
    assert "<strong>this</strong>" in out


def test_md_label_escapes_markdown_punctuation():
    assert design.md_label("[1] a_b.md § *x*") == r"\[1\] a\_b.md § \*x\*"


# ----------------------------------------------------------- citation links --


def test_each_cited_claim_is_underlined_and_linked_to_its_source():
    html, claims = design.render_answer(
        "Run it. It writes a lock file [1]. Updates are separate [2].",
        [citation(1, "c1"), citation(2, "c2")],
    )
    assert [c["refs"] for c in claims] == [[1], [2]]
    assert [c["text"] for c in claims] == ["It writes a lock file", "Updates are separate"]
    assert '<span class="gw-claim" data-claim="0">It writes a lock file</span>' in html
    assert '<a href="#src-1">1</a>' in html and '<a href="#src-2">2</a>' in html
    assert "[1]" not in html


def test_grouped_markers_become_one_superscript():
    html, claims = design.render_answer("Both [1, 2].", [citation(1, "a"), citation(2, "b")])
    assert claims[0]["refs"] == [1, 2]
    sup = '<a href="#src-1">1</a><span>,</span><a href="#src-2">2</a>'
    assert f'<sup class="gw-ref">{sup}</sup>' in html


@pytest.mark.parametrize(
    "bad",
    [citation(1, "c1", supported=False), citation(1, "c1", resolved=False)],
    ids=["unsupported", "not retrieved"],
)
def test_a_bad_citation_is_flagged(bad):
    html, claims = design.render_answer("A claim [1].", [bad])
    assert claims[0]["bad"] is True
    assert 'class="gw-claim gw-flag"' in html
    assert '<a class="gw-bad" href="#src-1">' in html


def test_a_marker_inside_code_is_left_alone():
    html, claims = design.render_answer("Index with `a[1]` here.", [citation(1, "c1")])
    assert claims == []
    assert "a[1]" in html


def test_a_marker_whose_citation_is_missing_is_flagged():
    _, claims = design.render_answer("Claim [3].", [])
    assert claims[0]["bad"] is True


def test_lists_keep_their_numbering_across_blank_lines():
    blocks = design.answer_blocks("- a\n- b\n\n3. x\n\n4. y")
    assert blocks == [
        ("ul", {"start": 1, "items": ["a", "b"]}),
        ("ol", {"start": 3, "items": ["x", "y"]}),
    ]


def test_code_fences_become_a_code_block():
    html, _ = design.render_answer("Run:\n```\nuv tool install x\n```", [])
    assert '<div class="gw-codeblock">uv tool install x</div>' in html


def test_the_answer_view_holds_no_newline_and_no_script():
    body = answered(answer="Hi <script>x()</script>\n\nMore [1].")
    out = design.answer_view(body, CONFIG, play=True)
    assert "\n" not in out
    assert "<script" not in out


# ------------------------------------------------------------- the route --


def test_hybrid_route_labels_come_from_the_response_and_config():
    route = design.route_data(answered(), CONFIG)
    labels = {s["key"]: s["label"] for s in route["stations"]}
    assert [b["label"] for b in route["branches"]] == ["BM25", "embeddings"]
    assert labels == {
        "question": "hybrid",
        "fuse": "RRF .7/.3",
        "rerank": "20 → 2",
        "gate": "0.970 ≥ 0.900",
        "answer": "2 cited",
    }
    assert (route["end"], route["cited"], route["verified"]) == ("answer", 2, 2)


def test_dense_route_has_one_branch_and_no_fusion_or_rerank():
    route = design.route_data(answered(mode="dense"), CONFIG)
    assert [s["key"] for s in route["stations"]] == ["question", "gate", "answer"]
    assert [b["key"] for b in route["branches"]] == ["meaning"]
    assert route["gate"] == 0.5


def test_a_gate_refusal_ends_the_route_at_the_gate():
    body = answered(refused=True, refused_by="gate", retrieval_confidence=0.86, citations=[])
    route = design.route_data(body, CONFIG)
    assert route["end"] == "gate"
    assert route["stations"][-2]["label"] == "0.860 < 0.900"


def test_a_model_refusal_passes_the_gate():
    body = answered(refused=True, refused_by="model", citations=[])
    assert design.route_data(body, CONFIG)["end"] == "model"


@pytest.mark.parametrize(
    ("best", "gate", "label"),
    [(0.8953, 0.895311, "0.89530 < 0.89531"), (0.12, None, "0.120"), (0.5, 0.9, "0.500 < 0.900")],
)
def test_gate_label_adds_decimals_until_the_numbers_differ(best, gate, label):
    assert design.gate_label(best, gate) == label


def test_the_route_shows_no_timings():
    svg, _ = design.route_svg(design.route_data(answered(), CONFIG))
    text = " ".join(re.findall(r">([^<]+)<", svg))
    assert "ms" not in text.split() and not re.search(r"\d\s*s\b", text)


# --------------------------------------------------------------- excerpts --


def test_excerpt_picks_the_passage_sentence_that_matches_the_claim():
    passage = "Intro words here. The lock file records every version. Unrelated ending."
    out = design.excerpt(passage, "It writes a lock file with versions")
    assert out.startswith("… The lock file records every version.")
