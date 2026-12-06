"""Write evaluation reports: markdown for people, JSON for programs, SVG for the curves.

Everything here is a pure function of the records and their scores (no clock, no
environment), so re-scoring the same records reproduces every file byte for byte.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import svg

METRICS = ("R@1", "R@3", "R@5", "R@10", "MRR@10", "nDCG@10")


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _ci(value: float | None, ci: list[float] | tuple[float, float]) -> str:
    return "n/a" if value is None else f"{value:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _rounded(value, key: str = ""):
    """Floats to 6 decimals, so the JSON stays stable and readable; thresholds keep full
    precision, since the gate refuses strictly below them and a rounded value can flip
    the question a threshold sits on."""
    if isinstance(value, float):
        return value if "threshold" in key else round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v, k) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v, key) for v in value]
    return value


def threshold_text(t: float) -> str:
    """A threshold as it goes into the service's settings: every decimal it has."""
    return f"{t:.12f}".rstrip("0").rstrip(".")


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))


def rag_markdown(header: dict, scores: dict) -> str:
    cfg, golden = header["config"], header["golden"]
    index = cfg.get("index") or {}
    lines = [
        "# RAG evaluation",
        "",
        f"Run `{header['run_id']}`, collected {header['collected']}. Collection "
        f"`{cfg['collection']}`: {index.get('chunks', '?')} chunks "
        f"({index.get('chunk_strategy', '?')}, {index.get('chunk_size', '?')} characters, "
        f"{index.get('chunk_overlap', '?')} overlap), embedded with `{cfg['embedding_model']}`. "
        "Hybrid mode adds BM25 and a cross-encoder reranker to the dense search.",
        "",
        f"Golden set: {golden['rows']} questions (sha256 `{golden['sha256'][:12]}`): "
        f"{_counts(golden['categories'])}; {_counts(golden['origins'])}.",
        *_provenance(header),
    ]
    for stage, what in (("retrieval", "search"), ("answers", "answer")):
        if header[stage] and header[stage]["missing"]:
            lines += [
                "",
                f"**{header[stage]['missing']} question-mode pairs have no successful {what}** "
                f"and are left out of the {stage} numbers.",
            ]
    if header["answers"] and header["answers"]["unjudged"]:
        lines += [
            "",
            f"**{header['answers']['unjudged']} answers lack a judge verdict** and are left "
            "out of the numbers that need one.",
        ]
    if scores["retrieval"]:
        modes = header["retrieval"]["modes"]
        lines += _retrieval_section(header, scores["retrieval"], modes)
        lines += _snippet_section(scores["retrieval"], modes)
    if scores.get("calibration"):
        lines += _calibration_section(header["calibration"], scores["calibration"])
    if scores["retrieval"]:
        calibrated = bool(scores.get("calibration"))
        lines += _refusal_section(scores["retrieval"], header["retrieval"]["modes"], calibrated)
    if scores["answers"]:
        lines += _answers_section(header, scores["answers"])
    if scores.get("paired"):
        lines += _stats_sections(scores["paired"])
    return "\n".join(lines) + "\n"


def _retrieval_section(header: dict, scores: dict, modes: list[str]) -> list[str]:
    first = scores[modes[0]]["retrieval"]["all"]["n"] if modes else 0
    lines = [
        "",
        "## Retrieval",
        "",
        f"The {first} answerable questions (every category but no_answer), top "
        f"{header['retrieval']['top_k']} hits from `/v1/search`. A hit is relevant to an "
        "evidence item if it contains one of the item's quotes; an item found by several hits "
        "counts once, at its first rank, so recall and nDCG measure the facts found, not the "
        "chunks.",
        "",
        *_table(
            ["mode", "n", *METRICS],
            [
                [m, str(s["n"]), *(_f(s[k]) for k in METRICS)]
                for m in modes
                for s in [scores[m]["retrieval"]["all"]]
            ],
        ),
    ]
    notes = {
        "origin": "Synthetic questions were drafted from one chunk and share its wording, "
        "which flatters retrieval: read them against the targeted ones.",
    }
    for key in ("category", "origin", "split"):
        lines += ["", f"### By {key}", ""]
        if key in notes:
            lines += [notes[key], ""]
        lines += _table(
            ["mode", key, "n", *METRICS],
            [
                [m, value, str(s["n"]), *(_f(s[k]) for k in METRICS)]
                for m in modes
                for value, s in scores[m]["retrieval"][f"by_{key}"].items()
            ],
        )
    return lines


def _snippet_section(scores: dict, modes: list[str]) -> list[str]:
    snippets = {m: scores[m]["snippets"] for m in modes}
    n = snippets[modes[0]]["n"] if modes else 0
    ks = (3, 5, 8)
    cols = [col for k in ks for col in (f"R@{k} full", f"R@{k} as returned")]
    lines = [
        "",
        "## What MCP search returns to an agent",
        "",
        "MCP `search` returns whole passages, best first, while its result stays within "
        "3600 characters, then for the remaining hits the lines that best match the query. "
        f"Evidence recall on the test split ({n} answerable questions) with whole chunks and "
        "as `search` returns them, for `top_k` 3, 5 and 8 (the most it takes), from the "
        "recorded hits sized by the server's own code:",
        "",
        *_table(
            ["mode", "n", *cols],
            [[m, str(snippets[m]["n"]), *(_f(snippets[m].get(c)) for c in cols)] for m in modes],
        ),
        "",
        "Every hit shares the one budget, so the more hits, the shorter the excerpts after "
        "the whole ones.",
    ]
    if any(snippets[m].get("R@3 as returned") is None for m in modes):
        lines += [
            "",
            "These records were written before they held what `search` returns (n/a); "
            "scoring the run again fills those columns.",
        ]
    old = ["R@3 300 chars", "R@5 150 chars"]
    lines += [
        "",
        "Before, `search` cut each hit to its first characters. The snippets it compared:",
        "",
        *_table(
            ["mode", "n", *old],
            [[m, str(snippets[m]["n"]), *(_f(snippets[m][c]) for c in old)] for m in modes],
        ),
    ]
    hybrid = snippets.get("hybrid", {})
    if hybrid.get("R@5 150 chars") is not None and hybrid.get("R@3 300 chars") is not None:
        gain = 100 * (hybrid["R@5 150 chars"] - hybrid["R@3 300 chars"])
        verdict = "5 × 150" if gain >= 5 else "3 × 300"
        lines += [
            "",
            "The rule was to switch from 3 hits of 300 characters to 5 of 150 only if that "
            f"raised hybrid recall by at least 5 points. 5 × 150 was {gain:+.1f} points, so "
            f"`search` kept **{verdict}** until it returned whole passages.",
        ]
    return lines


def _calibration_section(info: dict, scores: dict) -> list[str]:
    rows = []
    for m, c in scores.items():
        chosen, at, na = c["chosen_threshold_config"], c["chosen"], c["no_answer"]
        configured = c["configured_threshold"]
        rows.append(
            [
                m,
                _share_ci(c["gate_off"]["model"]),
                "n/a" if chosen is None else threshold_text(chosen),
                "n/a" if configured is None else threshold_text(configured),
                "n/a"
                if at is None
                else f"{_share_ci(at['refused'])}: gate {at['gate']['k']}, "
                f"model {at['model']['k']}",
                f"{na['model_gate_off']}/{na['n']}",
                "n/a" if na["refused_chosen"] is None else f"{na['refused_chosen']}/{na['n']}",
            ]
        )
    bound = next(iter(scores.values()))["bound"]
    missing = (
        [f"{info['missing']} question-mode pairs of that run have no answer and are left out."]
        if info["missing"]
        else []
    )
    return [
        "",
        "## Refusal calibration",
        "",
        f"Each mode's threshold is chosen on the dev split alone, from run `{info['run_id']}` "
        f"(collected {info['collected']}), which answered with the gate off (every threshold "
        "0), so the model's own refusals are known for every question. The threshold is the "
        f"highest at which at most {bound:.0%} of dev's answerable questions are refused, by "
        "the gate or by the model: a user loses the answer either way, and a higher threshold "
        "refuses more no_answer questions, so it is the strictest gate the bound allows. It is "
        "printed as the value to configure; the gate refuses strictly below it, so the "
        "question it was chosen at passes.",
        *missing,
        "",
        *_table(
            [
                "mode",
                "answerable refused by the model, gate off",
                "threshold chosen",
                "configured",
                "answerable refused at it",
                "no_answer refused by the model, gate off",
                "no_answer refused at it",
            ],
            rows,
        ),
    ]


def _refusal_section(scores: dict, modes: list[str], calibrated: bool = False) -> list[str]:
    rows = []
    best = "highest F1 on dev" if calibrated else "chosen on dev"
    for m in modes:
        r = scores[m]["refusal"]
        for label, threshold, result in (
            (best, r["chosen_threshold_config"], r["chosen"] and r["chosen"]["test"]),
            ("configured", r["configured_threshold"], r["configured"]),
        ):
            if threshold is None or result is None:
                rows.append([m, f"n/a ({label})", *["n/a"] * 7])
                continue
            rows.append(
                [
                    m,
                    f"{threshold_text(threshold)} ({label})",
                    *(str(result[k]) for k in ("tp", "fp", "fn", "tn")),
                    _ci(result["precision"], result["precision_ci"]),
                    _ci(result["recall"], result["recall_ci"]),
                    _f(result["f1"]),
                ]
            )
    test = scores[modes[0]]["refusal"]["test"] if modes else {"n": 0, "should_refuse": 0}
    chosen = (
        "The configured threshold is the one chosen by false refusals (Refusal calibration); "
        "the threshold with the highest F1 on the dev split (ties to the lower) is shown "
        "beside it. Both are measured"
        if calibrated
        else "Each mode's threshold is chosen on the dev split (the highest F1, ties to the "
        "lower threshold) and measured"
    )
    return [
        "",
        "## Refusal gate",
        "",
        "The gate refuses before generating when the top hit's score is below the mode's "
        "threshold; a question should be refused if and only if it is no_answer. "
        f"{chosen} on the test split ({test['n']} questions, "
        f"{test['should_refuse']} to refuse), with 95 % Wilson intervals"
        + ("." if calibrated else "; the configured threshold is shown for comparison.")
        + " A chosen threshold is printed as the value to "
        "configure: the dev score it was chosen at, truncated so that every decision stays "
        "the same (the gate refuses strictly below it, so rounding up would refuse that "
        "question). Gate only: refusals by the model itself come from the answer run.",
        "",
        *_table(["mode", "threshold", "TP", "FP", "FN", "TN", "precision", "recall", "F1"], rows),
        *_kinds_section(scores, modes),
        "",
        *(
            f"![Refusal gate, {m}: precision and recall against the threshold](refusal_{m}.svg)"
            for m in modes
        ),
    ]


KINDS_INTRO = (
    "No_answer questions come in kinds: near-miss (the docs cover a neighbouring feature), "
    "knows-elsewhere (a fact a model may know from other sources that the pinned docs "
    "don't state) and out-of-scope (pricing, roadmaps, benchmarks)."
)


def _count(k: int | None, n: int) -> str:
    return "n/a" if k is None else f"{k}/{n}"


def _kinds_section(scores: dict, modes: list[str]) -> list[str]:
    rows = [
        [
            m,
            kind,
            _f(k["median_top_score"]),
            _count(k["dev"]["refused_chosen"], k["dev"]["n"]),
            _count(k["test"]["refused_chosen"], k["test"]["n"]),
            _count(k["test"]["refused_configured"], k["test"]["n"]),
        ]
        for m in modes
        for kind, k in scores[m]["refusal"]["by_kind"].items()
    ]
    if not rows:
        return []
    return [
        "",
        "### Refusals by no_answer kind",
        "",
        KINDS_INTRO + " How many of each the gate refuses, as counts (each kind has only a "
        "few questions); the median is the kind's top score over both splits, and the dev "
        "rows are the ones the threshold was chosen on.",
        "",
        *_table(
            [
                "mode",
                "kind",
                "median top score",
                "dev refused (chosen)",
                "test refused (chosen)",
                "test refused (configured)",
            ],
            rows,
        ),
    ]


def _stage_config(header: dict, stage: str) -> dict:
    # Records written before per-stage snapshots carry one config for the whole run.
    return header[stage].get("config", header["config"])


def _provenance(header: dict) -> list[str]:
    stages = [s for s in ("retrieval", "answers") if header[s]]
    if not stages:
        return []
    configs = {s: _stage_config(header, s) for s in stages}

    def thresholds(cfg: dict) -> str:
        t = cfg.get("thresholds", {})
        return " / ".join(threshold_text(t[m]) if m in t else "n/a" for m in ("dense", "hybrid"))

    rows = [
        ["collected", *(header[s].get("collected", header["collected"]) for s in stages)],
        ["`top_k` asked for", *(str(header[s]["top_k"]) for s in stages)],
        ["refusal thresholds (dense / hybrid)", *(thresholds(configs[s]) for s in stages)],
        [
            "generator",
            *(f"`{configs[s]['generation_model']}` ({configs[s]['llm_provider']})" for s in stages),
        ],
        [
            "citation verification",
            *("on" if configs[s].get("citation_verification") else "off" for s in stages),
        ],
    ]
    return [
        "",
        "Each stage records the service's settings when it starts, and every stage of a run "
        "serves the same collection:",
        "",
        *_table(["", *stages], rows),
    ]


def _answer_kinds(per_mode: dict, modes: list[str]) -> list[str]:
    rows = [
        [m, kind, split, str(c["n"]), str(c["gate"]), str(c["model"]), str(c["answered"])]
        for m in modes
        for kind, by_split in per_mode[m]["no_answer_by_kind"].items()
        for split, c in by_split.items()
        if c["n"]
    ]
    if not rows:
        return []
    return [
        "",
        "### No_answer questions by kind",
        "",
        KINDS_INTRO + " Who declined each one: the gate (before generating), the model "
        "(after reading the contexts), or nobody (it was answered).",
        "",
        *_table(
            ["mode", "kind", "split", "n", "refused by gate", "refused by model", "answered"],
            rows,
        ),
    ]


def _money(x: float | None) -> str:
    return "n/a" if x is None else f"${x:.5f}"


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def _answers_section(header: dict, scores: dict) -> list[str]:
    cfg, info = _stage_config(header, "answers"), header["answers"]
    modes, judges = info["modes"], info["judges"]
    same = any(j.split(":")[0] == cfg["llm_provider"] for j in judges)
    intro = (
        f"`POST /v1/ask` with `top_k` {info['top_k']} in both modes, generated by "
        f"`{cfg['generation_model']}` ({cfg['llm_provider']}). Judge: "
        + (", ".join(f"`{j}`" for j in judges) or "none")
        + "."
        + (" **The judge comes from the generator's provider.**" if same else "")
        + (" More than one judge graded this run." if len(judges) > 1 else "")
    )
    per_mode = scores["modes"]
    lines = [
        "",
        "## Answers",
        "",
        intro,
        "An answerable question the system refused fails correctness without a judge call, and "
        "a no_answer question is correct if and only if it was refused; otherwise an answer "
        "passes at a rating of 4 or 5. Faithfulness is the share of an answer's claims that its "
        "retrieved contexts support, judged without the reference answer.",
        "",
        *_table(
            [
                "mode",
                "n",
                "correct [95 % CI]",
                "mean rating",
                "faithfulness",
                "fully supported",
                "citations (self-check)",
                "cost/query",
                "P50 ms",
                "P95 ms",
            ],
            [
                [
                    m,
                    str(a["n"]),
                    _ci(a["correct"]["rate"], a["correct"]["ci"]),
                    _f(a["mean_rating"]),
                    _f(a["faithfulness"]),
                    _ci(a["fully_supported"]["rate"], a["fully_supported"]["ci"]),
                    _f(a["citation_accuracy_self"]),
                    _money(a["cost_per_query"]),
                    _ms(a["p50_ms"]),
                    _ms(a["p95_ms"]),
                ]
                for m in modes
                for a in [per_mode[m]]
            ],
        ),
        "",
        "The mean rating is over the answers the judge rated (answerable and not refused). The "
        "judge rates a complete answer that adds correct detail beyond the reference 4 rather "
        "than 5, so the mean understates thorough answers; the pass rate is unaffected. "
        "Citations (self-check) is the pipeline's own verdict on its citations, n/a when it "
        "doesn't verify them. Faithfulness, fully supported and the citation self-check only "
        "cover the answers a mode gave, not its refusals, so a mode that refuses more of its "
        "harder questions can score higher on them: they compare how answers are grounded, not "
        "which mode does better end to end. Correctness is the end-to-end measure.",
        "",
        "### Correct by category",
        "",
        *_table(
            ["mode", "category", "n", "correct [95 % CI]", "mean rating", "faithfulness"],
            [
                [
                    m,
                    c,
                    str(a["n"]),
                    _ci(a["correct"]["rate"], a["correct"]["ci"]),
                    _f(a["mean_rating"]),
                    _f(a["faithfulness"]),
                ]
                for m in modes
                for c, a in per_mode[m]["by_category"].items()
            ],
        ),
        "",
        "### Refusals end to end (test split)",
        "",
        "The gate and the model together: a refusal by either counts.",
        "",
        *_table(
            [
                "mode",
                "n",
                "TP",
                "FP",
                "FN",
                "TN",
                "precision",
                "recall",
                "F1",
                "by gate",
                "by model",
            ],
            [
                [
                    m,
                    str(r["n"]),
                    *(str(r[k]) for k in ("tp", "fp", "fn", "tn")),
                    _ci(r["precision"], r["precision_ci"]),
                    _ci(r["recall"], r["recall_ci"]),
                    _f(r["f1"]),
                    str(r["by_gate"]),
                    str(r["by_model"]),
                ]
                for m in modes
                for r in [per_mode[m]["refusal"]]
            ],
        ),
        *_answer_kinds(per_mode, modes),
        "",
        f"Spend in this run: RAG ${sum(per_mode[m]['cost_total'] for m in modes):.4f}, judge "
        f"${sum(per_mode[m]['judge_cost'] for m in modes):.4f} (a cached verdict costs nothing).",
    ]
    agreement = scores["agreement"]
    lines += ["", "### Judge agreement with a human", ""]
    if agreement["n"]:
        kappa = (
            "n/a (both raters constant)"
            if agreement["kappa"] is None
            else (f"{agreement['kappa']:.3f}")
        )
        lines.append(
            f"{agreement['n']} rated answers graded pass or fail by a person who didn't see the "
            f"judge's verdict: raw agreement {agreement['raw']:.3f}, Cohen's κ {kappa}. With "
            "this few items, κ is a coarse check."
        )
        disagreements = agreement.get("disagreements", [])
        if disagreements:
            lines += [
                "",
                "Where they disagree (the judge passes a rating of 4 or 5):",
                "",
                *_table(
                    ["id", "mode", "category", "judge rating", "judge", "person", "person's note"],
                    [
                        [
                            d["id"],
                            d["mode"],
                            d["category"],
                            str(d["rating"]),
                            "pass" if d["judge_pass"] else "fail",
                            "pass" if d["human_pass"] else "fail",
                            d["note"].replace("|", "\\|") or "-",
                        ]
                        for d in disagreements
                    ],
                ),
            ]
    else:
        lines.append("No human grades for this run yet.")
    return lines


def _points(sweep: list[dict]) -> list[svg.Point]:
    return [
        (math.inf if p["threshold"] is None else p["threshold"], p["precision"], p["recall"])
        for p in sweep
    ]


def write_rag(records: list[dict], scores: dict, out: Path, *, with_records: bool) -> list[Path]:
    """Write rag.md, rag.json, a refusal SVG per retrieval mode and (from a run) the records."""
    header = records[0]
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "rag.md": rag_markdown(header, scores),
        "rag.json": json.dumps(
            _rounded({"run": header, "scores": scores}), indent=2, sort_keys=True
        )
        + "\n",
    }
    for mode in (header["retrieval"] or {}).get("modes", []):
        r = scores["retrieval"][mode]["refusal"]
        panels = [
            (
                f"{split}: {r[split]['n']} questions, {r[split]['should_refuse']} to refuse",
                _points(r["sweeps"][split]),
            )
            for split in ("dev", "test")
        ]
        calibrated = (scores.get("calibration") or {}).get(mode)
        files[f"refusal_{mode}.svg"] = svg.refusal_chart(
            f"Refusal gate, {mode}: precision and recall against the threshold",
            panels,
            calibrated["chosen_threshold_config"] if calibrated else r["chosen_threshold_config"],
        )
    if with_records:
        files["rag-records.jsonl"] = "".join(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records
        )
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


# --- retrieval ablation (written by ``rag_eval ablate``) ------------------------------

# The metrics an arm is chosen on, in order; the table gives them per stratum.
CHOICE_METRICS = ("nDCG@10", "R@5")


def _arm_row(arm: dict) -> list[str]:
    cfg = arm["config"]
    index = cfg.get("index") or {}
    chunks = (
        f"{cfg.get('collection', '?')} ({index.get('chunk_strategy', '?')}, "
        f"{index.get('chunk_size', '?')}/{index.get('chunk_overlap', '?')})"
    )
    if arm["mode"] == "dense":
        return [arm["name"], arm["change"], "dense", chunks, "–", "–", "–", "–"]
    h = cfg.get("hybrid")
    if h is None:  # a service from before /v1/config said how hybrid retrieves
        return [arm["name"], arm["change"], "hybrid", chunks, "?", "?", "?", "?"]
    return [
        arm["name"],
        arm["change"],
        "hybrid",
        chunks,
        "on" if h["sparse_enabled"] else "off",
        f"`{h['reranker_model']}`" if h["rerank_enabled"] else "off",
        str(h["rerank_candidates"]),
        f"{h['rrf_dense_weight']:g}/{h['rrf_sparse_weight']:g}",
    ]


def _latency_cells(found: dict | None) -> list[str]:
    if found is None:
        return ["–", "–"]
    return [f"{found['p50']:.0f}", f"{found['p95']:.0f}"]


def _ablation_split(split: str, per_arm: dict, reference: str) -> list[str]:
    names = list(per_arm)
    n = per_arm[reference]["n"] if reference in per_arm else max(a["n"] for a in per_arm.values())
    rows = [
        [
            name,
            str(a["n"]),
            *(_f(a[m]) for m in METRICS),
            *_latency_cells(a["latency_ms"]),
            *_latency_cells(a["rerank_ms"]),
        ]
        for name, a in per_arm.items()
    ]
    lines = [
        "",
        f"## {split}: {n} answerable questions",
        "",
        *_table(
            ["arm", "n", *METRICS, "search ms p50", "p95", "re-rank ms p50", "p95"], rows
        ),
    ]
    compared = [name for name in names if per_arm[name]["vs_reference"]]
    if not compared:
        return lines
    diffs = {name: per_arm[name]["vs_reference"] for name in compared}
    rows = [
        [
            name,
            str(diffs[name][METRICS[0]]["all"]["n"]),
            *(_diff_ci(diffs[name][m]["all"]) for m in METRICS),
        ]
        for name in compared
    ]
    lines += [
        "",
        f"Difference to {reference}, arm − {reference} per question:",
        "",
        *_table(["arm", "pairs", *METRICS], rows),
    ]
    for metric in CHOICE_METRICS:
        per = {name: _strata(diffs[name][metric]) for name in compared}
        labels = list(per[compared[0]])
        header = [f"{label} ({per[compared[0]][label]['n']})" for label in labels]
        rows = [
            [name, *(_diff_ci(per[name][s]) if s in per[name] else "–" for s in labels)]
            for name in compared
        ]
        lines += [
            "",
            f"{metric}, arm − {reference}, per stratum (questions in brackets):",
            "",
            *_table(["arm", *header], rows),
        ]
    return lines


def ablation_markdown(header: dict, scores: dict) -> str:
    reference = scores["reference"]
    first = next(
        (
            found
            for per_arm in scores["splits"].values()
            for arm in per_arm.values()
            if arm["vs_reference"]
            for found in [arm["vs_reference"][METRICS[0]]["all"]]
        ),
        None,
    )
    interval = (
        f" with 95 % paired bootstrap percentile intervals ({first['resamples']:,} resamples, "
        f"seed {first['seed']})"
        if first
        else ""
    )
    lines = [
        "# Retrieval ablation",
        "",
        f"Run `{header['run_id']}`. Each arm searched the answerable questions of the golden "
        f"set ({header['golden']['rows']} rows, sha256 `{header['golden']['sha256'][:12]}`) "
        f"with `top_k` {header['top_k']}. The metrics are the RAG report's: evidence items "
        "found in the hits, each counted once at its first rank. Differences are taken per "
        f"question to {reference}, over the questions both arms searched,{interval}. "
        "Latency is the service's own timing of the search (query embedding, dense, BM25, "
        "fusion, re-rank), so it leaves out HTTP and model loading; the re-rank columns are "
        "that stage alone.",
        "",
        "## Arms",
        "",
        *_table(
            ["arm", "change", "mode", "collection (chunking, size/overlap)", "BM25",
             "re-ranker", "pool", "RRF weights"],
            [_arm_row(arm) for arm in header["arms"]],
        ),
    ]
    for split, per_arm in scores["splits"].items():
        lines += _ablation_split(split, per_arm, reference)
    return "\n".join(lines) + "\n"


def write_ablation(
    records: list[dict], scores: dict, out: Path, *, with_records: bool
) -> list[Path]:
    """Write ablation.md, ablation.json and (from a run) ablation-records.jsonl."""
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "ablation.md": ablation_markdown(records[0], scores),
        "ablation.json": json.dumps(
            _rounded({"run": records[0], "scores": scores}), indent=2, sort_keys=True
        )
        + "\n",
    }
    if with_records:
        files["ablation-records.jsonl"] = "".join(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records
        )
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


# --- agent evaluation ---------------------------------------------------------------


def _secs(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.1f} s"


def _rate_text(r: dict) -> str:
    return "n/a" if r["rate"] is None else f"{_ci(r['rate'], r['ci'])} ({r['k']}/{r['n']})"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _agent_provenance(header: dict, scores: dict, labels: list[str]) -> list[str]:
    info = header["labels"]

    def row(name: str, value) -> list[str]:
        return [name, *(value(info[label], scores["labels"][label]) for label in labels)]

    rows = [
        row("collected", lambda i, s: i["collected"]),
        row("supervisor", lambda i, s: f"`{i['config']['models']['supervisor']}`"),
        row("specialists", lambda i, s: f"`{i['config']['models']['specialist']}`"),
        row("reviewer, as routed", lambda i, s: f"`{i['config']['models']['reviewer']}`"),
        row("reviewer policy", lambda i, s: f"`{i['config']['reviewer_provider']}`"),
        row("memory", lambda i, s: f"`{i['config']['models']['memory']}`"),
        row("MOCK_LLM", lambda i, s: _yes(i["config"]["mock_llm"])),
        row("rag_* tools", lambda i, s: _yes(i["config"]["mcp_rag"])),
        row(
            "tasks",
            lambda i, s: (
                f"{s['n']} from `{i['tasks']['file']}` (sha256 `{i['tasks']['sha256'][:12]}`)"
            ),
        ),
        row("task judge", lambda i, s: ", ".join(f"`{j}`" for j in i["judges"]) or "none"),
        row(
            "spend: agent, judge",
            lambda i, s: (
                f"none (notional {_money(s['cost_total'])}), {_money(s['judge_cost'])}"
                if i["config"]["mock_llm"]
                else f"{_money(s['cost_total'])}, {_money(s['judge_cost'])}"
            ),
        ),
    ]
    return _table(["", *labels], rows)


def _agent_results(scores: dict, labels: list[str]) -> list[str]:
    per = scores["labels"]

    def row(name: str, value) -> list[str]:
        return [name, *(value(per[label]) for label in labels)]

    rows = [
        row("task success", lambda s: _rate_text(s["success"])),
        row("completed", lambda s: f"{s['completed']['k']}/{s['completed']['n']}"),
        row("tool-call must-call recall", lambda s: _f(s["must_call_recall"])),
        row("tool-call precision", lambda s: _f(s["precision"])),
        row("tool-call error rate", lambda s: _f(s["error_rate"])),
        row("tool calls per task", lambda s: _f(s["calls_per_task"])),
        row(
            "forbidden calls",
            lambda s: f"{s['forbidden_calls']} ({s['tasks_with_forbidden_calls']} tasks)",
        ),
        row("cost per task", lambda s: _money(s["cost_per_task"])),
        row("cost per completed task", lambda s: _money(s["cost_per_completed_task"])),
        row("wall-clock per task", lambda s: _secs(s["wall_clock_per_task"])),
        row("wall-clock per completed task", lambda s: _secs(s["wall_clock_per_completed_task"])),
        row("escalations", lambda s: f"{s['escalations']} ({s['tasks_escalated']} tasks)"),
        row("approvals given", lambda s: str(s["approvals"])),
        row(
            "reviewer mean score",
            lambda s: (
                "n/a"
                if s["review_score_mean"] is None
                else f"{s['review_score_mean']:.2f} ({s['reviewed_subtasks']} subtasks)"
            ),
        ),
        row(
            "rework rate",
            lambda s: (
                "n/a"
                if s["rework_rate"] is None
                else f"{s['rework_rate']:.3f} ({s['subtasks']} subtasks)"
            ),
        ),
        row("non-critical criteria passed", lambda s: _rate_text(s["non_critical"])),
    ]
    return _table(["", *labels], rows)


def _pass_fail(success: bool | None) -> str:
    return "n/a" if success is None else ("pass" if success else "fail")


def _agent_tasks(scores: dict, label: str) -> list[str]:
    rows = []
    passes = any(p.get("pass", 1) > 1 for p in scores["tasks"][label])
    for p in scores["tasks"][label]:
        success = _pass_fail(p["success"])
        rows.append(
            ([str(p["pass"])] if passes else [])
            + [
                p["id"],
                p["category"],
                p["outcome"],
                success,
                _f(p["must_call_recall"]),
                _f(p["precision"]),
                _f(p["error_rate"]),
                str(p["forbidden_calls"]),
                _money(p["cost_usd"]),
                _secs(p["wall_clock_s"]),
                str(p["escalations"]),
                f"`{p['agent_task_id']}`",
            ]
        )
    header = ["pass"] if passes else []
    header += ["task", "category", "outcome", "success", "must-call recall", "precision"]
    header += ["error rate", "forbidden", "cost", "wall-clock", "escalations", "agent task"]
    return _table(header, rows)


SPLIT_NAMES = {"dev": "dev", "held_out": "held out", "all": "all"}


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) or "none"


def _across_passes(scores: dict, labels: list[str]) -> list[str]:
    across, baseline = scores["across_passes"], scores.get("baseline")
    lines = ["", "## Task success across passes"]
    for label in labels:
        info = across[label]
        passes = info["passes"]
        before = baseline["labels"].get(label) if baseline else None
        rows = [
            [
                SPLIT_NAMES[name],
                str(s["tasks"]),
                _rate_text(s["every"]),
                _rate_text(s["any"]),
                *(_rate_text(r) for r in s["by_pass"]),
                _ids(s["varied"]),
            ]
            for name, s in info["splits"].items()
        ]
        header = ["tasks", "n", "passed in every run", "passed in at least one"]
        header += [f"pass {i}" for i in range(1, passes + 1)] + ["varied between passes"]
        how = (
            "one pass"
            if passes == 1
            else f"{passes} passes, run pass by pass (every task once before the next pass "
            "began), each run under a user of its own"
        )
        lines += ["", f"**{label}**: {how}.", "", *_table(header, rows)]
        if incomplete := [i for s in info["splits"].values() for i in s["incomplete"]]:
            lines += [
                "",
                f"Left out of both shares, with no result in some pass: "
                f"{_ids(sorted(set(incomplete)))}.",
            ]
        task_header = ["task", "set", "category"] + (["before"] if before else [])
        task_header += [f"pass {i}" for i in range(1, passes + 1)]
        task_header += ["every run", "at least one"]
        task_rows = [
            [
                t["id"],
                SPLIT_NAMES["held_out" if t["held_out"] else "dev"],
                t["category"],
                *([_pass_fail(before["before"].get(t["id"]))] if before else []),
                *(_pass_fail(r) for r in t["results"]),
                _pass_fail(t["every"]),
                _pass_fail(t["any"]),
            ]
            for t in info["tasks"]
        ]
        lines += ["", *_table(task_header, task_rows)]
    lines += [
        "",
        "A task passes in every run when it succeeded in each pass, and in at least one when "
        "it succeeded in any; the gap between the two is the variance between runs, and its "
        "tasks are listed as varied. Shares are over tasks, with 95 % Wilson intervals; each "
        "pass's share is over the tasks that pass has a result for. Held-out tasks are never "
        "used to change the agent (ADR 0008), so they are reported apart from the dev tasks: "
        "success much lower on them than on the dev tasks would mean the agent was fitted to "
        "the dev tasks.",
    ]
    return lines


def _versions(versions: list[int]) -> str:
    return ", ".join(map(str, versions))


def _baseline_section(scores: dict, labels: list[str]) -> list[str]:
    baseline = scores["baseline"]
    lines = ["", "## Before and after"]
    after = scores.get("scoring", [1])
    for label in labels:
        b = baseline["labels"].get(label)
        if b is None:
            lines += ["", f"Run `{baseline['run_id']}` has no label {label} to compare with."]
            continue
        rows = [
            [f"before (`{baseline['run_id']}`)", _rate_text(b["success_before"])],
            *([f"after, pass {i}", _rate_text(r)] for i, r in enumerate(b["by_pass"], start=1)),
            ["after, every run", _rate_text(b["every"])],
            ["after, at least one", _rate_text(b["any"])],
        ]
        paired = [
            [str(p["pass"]), _ids(p["only_before"]), _ids(p["only_after"]), f"{p['p_value']:.3f}"]
            for p in b["paired"]
            if p["p_value"] is not None
        ]
        lines += [
            "",
            f"**{label}**, against run `{baseline['run_id']}` (collected {b['collected']}), on "
            f"the {b['n']} tasks both runs have a result for:",
            "",
            *_table(["", "tasks passed"], rows),
        ]
        if paired:
            lines += [
                "",
                "Each pass against before, task by task (exact McNemar test):",
                "",
                *_table(["pass", "passed only before", "passed only after", "p"], paired),
            ]
        if b["not_in_baseline"]:
            lines += ["", f"Not in the baseline: {_ids(b['not_in_baseline'])}."]
    lines += [
        "",
        f"Scoring rules: before, version {_versions(baseline['scoring'])}; after, version "
        f"{_versions(after)}.",
    ]
    if baseline["scoring"] != after:
        lines[-1] += (
            " The rules differ (ADR 0008), so a task's change can come from the rules as well "
            "as from the agent."
        )
    return lines


def _graders_title(graders: list[dict]) -> str:
    kinds = {g["kind"] for g in graders}
    if kinds == {"model"}:
        return "model graders"
    if kinds == {"person"}:
        return "a person" if len(graders) == 1 else "people"
    return "people and model graders"


def _kappa_text(kappa: float | None) -> str:
    return "n/a (both raters constant)" if kappa is None else f"{kappa:.3f}"


def _agreement_section(scores: dict, run_id: str) -> list[str]:
    agreement = scores["agreement"]
    graders = [g for g in agreement["graders"] if g["n"]]
    title = _graders_title(graders) if graders else "a person"
    lines = ["", f"## Task judge agreement with {title}", ""]
    if not graders:
        return lines + [
            "No blind grades for this run yet: `python -m dataset.grade --kind tasks --run-id "
            f"{run_id}` samples about 30 verdicts, stratified by category and verdict."
        ]
    caveat = (
        " A model grader is not a person: it can make the judge's mistakes, more so a model"
        " from the judge's provider."
        if any(g["kind"] == "model" for g in graders)
        else ""
    )
    lines += [
        "Each grader graded criterion verdicts pass or fail seeing what the judge saw for each "
        "(the request, the criterion and the outputs it is about), and neither the judge's "
        "verdict nor another grader's grades. With this few verdicts, κ is a coarse check."
        + caveat,
        "",
        *_table(
            [
                "grader",
                "kind",
                "verdicts",
                "agreement with the judge",
                "Cohen's κ",
                "judge pass, grader fail",
                "judge fail, grader pass",
            ],
            [
                [
                    g["grader"],
                    g["kind"],
                    str(g["n"]),
                    _rate_text(g["agreement"]),
                    _kappa_text(g["kappa"]),
                    str(g["confusion"]["judge_pass"]["grader_fail"]),
                    str(g["confusion"]["judge_fail"]["grader_pass"]),
                ]
                for g in graders
            ],
        ),
    ]
    if between := [b for b in agreement["between"] if b["n"]]:
        lines += [
            "",
            "Between graders, on the verdicts both graded:",
            "",
            *_table(
                ["graders", "verdicts", "agreement", "Cohen's κ"],
                [
                    [
                        " and ".join(b["graders"]),
                        str(b["n"]),
                        _rate_text(b["agreement"]),
                        _kappa_text(b["kappa"]),
                    ]
                    for b in between
                ],
            ),
        ]
    if disagreements := [(g["grader"], d) for g in graders for d in g["disagreements"]]:
        lines += [
            "",
            "Where a grader and the judge disagree:",
            "",
            *_table(
                [
                    *("grader", "label", "pass", "task", "criterion", "category"),
                    *("judge", "grade", "note"),
                ],
                [
                    [
                        grader,
                        d["label"],
                        str(d["pass"]),
                        d["id"],
                        d["criterion"],
                        d["category"],
                        _pass_fail(d["judge_pass"]),
                        _pass_fail(d["grader_pass"]),
                        d["note"].replace("|", "\\|") or "-",
                    ]
                    for grader, d in disagreements
                ],
            ),
        ]
    return lines


def agent_markdown(header: dict, scores: dict) -> str:
    labels = list(header["labels"])
    passes = max((a["passes"] for a in scores.get("across_passes", {}).values()), default=1)
    runs = "once per label" if passes == 1 else f"{passes} times per label, pass by pass,"
    lines = [
        "# Agent evaluation",
        "",
        f"Run `{header['run_id']}`. Each task runs {runs} through the agent API, "
        "under a user of its own so that no task's memories reach another's plan. Tool calls "
        "are scored from the agent's invocation log; the outcome comes from a rubric judge "
        "that sees only the outputs: the final answer, the files the run wrote and, when a "
        "criterion asks about the work as a whole, what each subtask reported.",
        "",
        "## Provenance",
        "",
        *_agent_provenance(header, scores, labels),
    ]
    if mocked := [label for label in labels if header["labels"][label]["config"]["mock_llm"]]:
        lines += [
            "",
            f"**{', '.join(mocked)}: the agent ran on MOCK_LLM**, replaying recorded replies. "
            "It prices them like the models they stand in for, so the costs below are "
            "notional: nothing was spent.",
        ]
    for label in labels:
        info = header["labels"][label]
        if info["missing"]:
            lines += ["", f"**{label}: {info['missing']} tasks have no record** (an API error)."]
        if info["unjudged"]:
            lines += [
                "",
                f"**{label}: {info['unjudged']} completed tasks have no verdict** and are left "
                "out of task success.",
            ]
    lines += [
        "",
        "## Results",
        "",
        *_agent_results(scores, labels),
        "",
        "Task success is over every task run, with a 95 % Wilson interval: a task that didn't "
        "complete fails without a judge call, and one that did succeeds when every critical "
        "criterion passed. Tool-call ratios are means over tasks, each task counting once: "
        "must-call recall is the share of required calls that a successful call made; "
        "precision the share of calls to tools the task names; the error rate the share that "
        "failed, were rejected or were rate limited. Cost is the agent's LLM spend plus what "
        "`rag_ask` spent in the RAG service; the judge's spend is not in it. \"Per completed "
        'task" means are over the tasks that completed. Escalations are the approvals the '
        "agent asked for; the harness approves each one (at most 5 per task). The reviewer's "
        "mean score is over the subtasks it scored, and the rework rate is the share of "
        "subtasks run more than once.",
    ]
    if 2 in scores.get("scoring", []):
        lines += [
            "",
            "Scoring rules version 2 (ADR 0008): a criterion about a file the run never wrote "
            "at its exact path fails without a judge call, and a `code_exec` run that exits "
            "non-zero counts in the error rate.",
        ]
    if 3 in scores.get("scoring", []):
        lines += [
            "",
            "Scoring rules version 3 (ADR 0008): as in version 2, a criterion about a file the "
            "run never wrote at its exact path fails without a judge call, and a `code_exec` "
            "run that exits non-zero counts in the error rate. The judge is shown only what "
            "each criterion is about: the final output for a criterion about the answer, its "
            "file for one about a file, and every output for one about the work as a whole.",
        ]
    if "across_passes" in scores:
        lines += _across_passes(scores, labels)
    if "baseline" in scores:
        lines += _baseline_section(scores, labels)
    if pair := scores["cross_vs_same"]:
        only_cross = ", ".join(pair["only_first"]) or "none"
        only_same = ", ".join(pair["only_second"]) or "none"
        lines += [
            "",
            "## Cross vs same reviewer",
            "",
            f"On the {pair['n']} tasks judged under both labels: {pair['both']} succeeded under "
            f"both, {pair['neither']} under neither; only with the cross-provider reviewer: "
            f"{only_cross}; only with the same-provider reviewer: {only_same}.",
        ]
    categories = sorted({c for label in labels for c in scores["labels"][label]["by_category"]})
    by = [
        [
            c,
            *(
                _rate_text(scores["labels"][label]["by_category"].get(c, {"rate": None}))
                for label in labels
            ),
        ]
        for c in categories
    ]
    lines += ["", "## Task success by category", "", *_table(["category", *labels], by)]
    if "agreement" in scores:
        lines += _agreement_section(scores, header["run_id"])
    for label in labels:
        lines += ["", f"## Per task: {label}", "", *_agent_tasks(scores, label)]
    return "\n".join(lines) + "\n"


def write_agent(records: list[dict], scores: dict, out: Path, *, with_records: bool) -> list[Path]:
    """Write agent.md, agent.json and (from a run) the records."""
    header = records[0]
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "agent.md": agent_markdown(header, scores),
        "agent.json": json.dumps(
            _rounded({"run": header, "scores": scores}), indent=2, sort_keys=True
        )
        + "\n",
    }
    if with_records:
        files["agent-records.jsonl"] = "".join(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n" for record in records
        )
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


# --- agent diagnostics --------------------------------------------------------------


def _share_text(share: dict | None) -> str:
    """k/n with its percentage; n/a when the records don't hold it or n is 0."""
    if share is None or share["n"] == 0:
        return "n/a"
    return f"{share['k']}/{share['n']} ({100 * share['k'] / share['n']:.0f} %)"


def _plan_text(plan: dict) -> str:
    if plan["mean"] is None:
        return "n/a"
    return f"{plan['mean']:.1f} ({plan['min']} to {plan['max']})"


SPECIALIST_ABBREVIATIONS = {"research": "R", "analysis": "A", "writing": "W", "code": "C"}


def _sequence(specialists: list[str] | None) -> str:
    if specialists is None:
        return "n/a"
    return " ".join(SPECIALIST_ABBREVIATIONS.get(s, s) for s in specialists) or "none"


def _files_text(files: dict[str, bool]) -> str:
    return ", ".join(f"`{path}` {_yes(ok)}" for path, ok in files.items()) or "none required"


def diagnostics_markdown(diagnostics: dict) -> str:
    labels = list(diagnostics["labels"])
    columns = {**diagnostics["labels"], "all": diagnostics["all"]}
    default = diagnostics["default_result_budget_chars"]

    def row(name: str, value) -> list[str]:
        return [name, *(value(d) for d in columns.values())]

    totals = [
        row("runs", lambda d: str(d["runs"])),
        row("plan size: mean (min to max)", lambda d: _plan_text(d["plan_size"])),
        row("plans that start with research", lambda d: _share_text(d["starts_with_research"])),
        row(
            "completed subtasks with no tool call",
            lambda d: _share_text(d["toolless_completed"]),
        ),
        row("calls that repeat an earlier call exactly", lambda d: _share_text(d["repeats"])),
        row("calls refused by a rate limit", lambda d: _share_text(d["rate_limited"])),
        row("results longer than their tool's budget", lambda d: _share_text(d["over_budget"])),
        row(
            "critical criteria passed (judged runs)",
            lambda d: _share_text(d["critical"]),
        ),
        row("required files at the exact path", lambda d: _share_text(d["files"])),
        row(
            "completed runs missing a required file",
            lambda d: ", ".join(d["completed_without_file"]) or "none",
        ),
    ]
    tools = [
        [
            f"`{tool}`",
            str(t["calls"]),
            str(t["rate_limited"]),
            " / ".join(f"{b:,}" for b in t["budget_chars"]),
            _share_text(t["over_budget"]),
        ]
        for tool, t in diagnostics["all"]["by_tool"].items()
    ]
    every = [p for label in labels for p in diagnostics["tasks"][label]]
    passes = any(p.get("pass", 1) > 1 for p in every)
    runs = [
        [
            p["label"],
            *([str(p["pass"])] if passes else []),
            p["id"],
            p["outcome"],
            _sequence(p["specialists"]),
            _share_text(p["toolless_completed"]),
            _share_text(p["repeats"]),
            _share_text(p["rate_limited"]),
            _share_text(p["over_budget"]),
            _share_text(p["critical"]),
            _files_text(p["files"]),
        ]
        for p in every
    ]
    lines = [
        "# Agent diagnostics",
        "",
        f"Run `{diagnostics['run_id']}`. Counts read from the run's compact records, with no "
        "model call. They show where in a run the work went missing; they are not scores, "
        "and the report's definitions of success and of the tool-call ratios are unchanged. "
        "Shares are added up over runs (k of n). n/a: the records predate the field, or "
        "there was nothing to count.",
        "",
        "## Totals",
        "",
        *_table(["", *labels, "all"], totals),
        "",
        "## By tool (all labels)",
        "",
        "Budget: the characters of a result the agent shows the model, from the label's "
        f"`/config`, or {default:,} for a run whose config names none. A result over budget "
        "reached the model shortened.",
        "",
        *_table(["tool", "calls", "rate-limited", "budget", "results over budget"], tools),
        "",
        "## Runs",
        "",
        "Plan: the specialists in plan order (R research, A analysis, W writing, C code).",
        "",
        *_table(
            [
                "label",
                *(["pass"] if passes else []),
                "task",
                "outcome",
                "plan",
                "no-tool subtasks",
                "repeats",
                "rate-limited",
                "over budget",
                "critical passed",
                "required files",
            ],
            runs,
        ),
        "",
    ]
    return "\n".join(lines)


def write_diagnostics(diagnostics: dict, out: Path) -> list[Path]:
    """Write diagnostics.md and diagnostics.json into ``out`` (the run's directory)."""
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "diagnostics.md": diagnostics_markdown(diagnostics),
        "diagnostics.json": json.dumps(_rounded(diagnostics), indent=2, sort_keys=True) + "\n",
    }
    written = []
    for name, text in files.items():
        path = out / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


# --- RAG statistics (printed by ``rag_eval stats``; not part of rag.md yet) -----------


def _strata(stratified: dict) -> dict[str, object]:
    """A stratified statistic as rows: "all", then "<key> <value>" for each stratum."""
    rows: dict[str, object] = {"all": stratified["all"]}
    for key, per in stratified.items():
        if key.startswith("by_"):
            rows |= {f"{key[3:]} {value}": stat for value, stat in per.items()}
    return rows


def _share_ci(share: dict) -> str:
    return f"{share['k']}/{share['n']} · {_ci(share['rate'], share['ci'])}"


def _false_refusal_section(per_mode: dict) -> list[str]:
    modes = list(per_mode)
    by_mode = {m: _strata(per_mode[m]) for m in modes}
    rows = [
        [
            label,
            *(
                _share_ci(by_mode[m][label][cause])
                for m in modes
                for cause in ("refused", "gate", "model")
            ),
        ]
        for label in by_mode[modes[0]]
    ]
    header = ["stratum", *(f"{m}: {c}" for m in modes for c in ("refused", "by gate", "by model"))]
    return [
        "",
        "## Answerable questions refused",
        "",
        "Every split. A refusal of an answerable question withholds an answer the docs hold; "
        "the gate refuses before generation, the model after reading the contexts. Shares "
        "with 95 % Wilson intervals.",
        "",
        *_table(header, rows),
    ]


def _diff_ci(found: dict) -> str:
    return f"{found['difference']:+.3f} [{found['low']:+.3f}, {found['high']:+.3f}]"


def _paired_section(stats: dict) -> list[str]:
    a, b = stats["modes"]
    lines = ["", f"## {b.capitalize()} against {a}, question by question"]
    if stats["mcnemar"]:
        rows = [
            [label, str(t["n"]), str(t["only_a"]), str(t["only_b"]), f"{t['p_value']:.3f}"]
            for label, t in _strata(stats["mcnemar"]).items()
        ]
        lines += [
            "",
            "End-to-end correctness, every question (a no_answer question is correct iff "
            "refused). Exact McNemar test: only the questions one mode gets right and the "
            "other wrong count; p is two-sided.",
            "",
            *_table(["stratum", "questions", f"only {a} correct", f"only {b} correct", "p"], rows),
        ]
    if stats["bootstrap"]:
        names = list(stats["bootstrap"])
        per = {name: _strata(stats["bootstrap"][name]) for name in names}
        first = next(iter(per[names[0]].values()))
        rows = [
            [label, str(found["n"]), *(_diff_ci(per[name][label]) for name in names)]
            for label, found in per[names[0]].items()
        ]
        lines += [
            "",
            f"Retrieval, answerable questions: the mean of {b} − {a} per question, with a 95 % "
            f"paired bootstrap percentile interval ({first['resamples']:,} resamples, seed "
            f"{first['seed']}).",
            "",
            *_table(["stratum", "questions", *names], rows),
        ]
    return lines


def _ambiguous_section(questions: list[dict]) -> list[str]:
    modes = sorted({m for q in questions for m in q["modes"]})
    rows = []
    for q in questions:
        cells = []
        for m in modes:
            got = q["modes"].get(m)
            cells += [f"{got['found']} of {q['readings']}", got["outcome"]] if got else ["n/a"] * 2
        rows.append([q["id"], *cells])
    header = ["question", *(f"{m}: {c}" for m in modes for c in ("readings in top 5", "answer"))]
    return [
        "",
        "## Ambiguous questions: readings retrieved",
        "",
        "Each evidence item of an ambiguous question is one reading, and the reference answer "
        "needs all of them. Readings covered by the top 5 hits of the recorded search (`/ask` "
        "was run with `top_k` 5), and how the answer came out.",
        "",
        *_table(header, rows),
    ]


def stats_markdown(header: dict, stats: dict) -> str:
    lines = [
        "# RAG statistics",
        "",
        f"Run `{header['run_id']}`, collected {header['collected']}; computed from its "
        "records alone.",
        *_stats_sections(stats),
    ]
    return "\n".join(lines) + "\n"


def _stats_sections(stats: dict) -> list[str]:
    lines: list[str] = []
    if stats["false_refusals"]:
        lines += _false_refusal_section(stats["false_refusals"])
    if stats["mcnemar"] or stats["bootstrap"]:
        lines += _paired_section(stats)
    if stats["ambiguous"]:
        lines += _ambiguous_section(stats["ambiguous"])
    return lines
