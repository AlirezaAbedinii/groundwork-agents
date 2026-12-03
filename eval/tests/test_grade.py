"""The blind grading tool: what it samples, what it hides, what it records."""

import json
from collections import Counter

import pytest

from dataset.grade import (
    allocate,
    grade,
    grade_tasks,
    judged_answers,
    judged_criteria,
    main,
    sample,
    sample_criteria,
    shown_sha,
)
from rag_eval import answer_sha
from schemas import EvidenceItem, GoldenQuestion, Quote

SECRET = "SECRET-REASONING"


def golden_row(qid: str, category: str) -> GoldenQuestion:
    n_items = {"lookup": 1, "multi_hop": 2, "no_answer": 0}[category]
    evidence = [
        EvidenceItem(quotes=[Quote(source="tool/x.md", text=f"quote number {i} here")])
        for i in range(n_items)
    ]
    return GoldenQuestion(
        id=qid,
        question=f"Question {qid}?",
        reference_answer=f"Reference {qid}.",
        category=category,
        evidence=evidence,
        origin="targeted",
        split="test",
        verified=True,
    )


def judged(qid: str, mode: str, rating: int = 5) -> dict:
    verdict = {"verdict": {"reasoning": SECRET, "rating": rating}, "provider": "fake"}
    return {
        "id": qid,
        "mode": mode,
        "answer": f"Answer to {qid}, {mode[0]}.",
        "refused": False,
        "correctness": verdict,
    }


@pytest.fixture
def run(tmp_path):
    """16 judged answers: per mode, 6 lookup and 2 multi_hop; plus 3 that weren't judged."""
    lookups = [f"q{i:03}" for i in range(1, 7)]
    multis = ["q011", "q012"]
    rows = [golden_row(q, "lookup") for q in lookups] + [golden_row(q, "multi_hop") for q in multis]
    rows.append(golden_row("q020", "no_answer"))
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    records = [judged(q, mode) for mode in ("dense", "hybrid") for q in lookups + multis]
    records += [
        {
            "id": "q020",
            "mode": "dense",
            "answer": "Made up.",
            "refused": False,
            "correctness": None,
            "faithfulness": {},
        },  # a no_answer question is never rated
        {"id": "q001", "mode": "other", "error": "HTTPStatusError: 503"},
        {"id": "q002", "mode": "other", "answer": "I don't know.", "refused": True},
    ]
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return run_dir, golden


def test_only_answers_the_judge_rated_are_candidates(run):
    items = judged_answers(*run)
    assert len(items) == 16
    assert {i["mode"] for i in items} == {"dense", "hybrid"}
    assert all(i["answer_sha"] == answer_sha(i["answer"]) for i in items)


def test_allocate_splits_in_proportion_with_largest_remainders():
    assert allocate({"a": 6, "b": 2, "c": 6, "d": 2}, 8) == {"a": 3, "b": 1, "c": 3, "d": 1}
    # 30 of 10 + 7 + 3: exact 15, 10.5, 4.5 -> 15, 10, 4 with one left; the .5 tie goes
    # to the first key in order.
    assert allocate({"a": 20, "b": 14, "c": 6}, 30) == {"a": 15, "b": 11, "c": 4}
    assert allocate({"a": 2, "b": 1}, 5) == {"a": 2, "b": 1}  # fewer than asked: all


def test_the_sample_is_stratified_and_repeatable(run):
    items = judged_answers(*run)
    picked = sample(items, 8, seed=0)
    strata = sorted((i["mode"], i["category"]) for i in picked)
    assert strata.count(("dense", "lookup")) == 3 and strata.count(("hybrid", "multi_hop")) == 1
    assert sample(items, 8, seed=0) == picked
    assert sample(items, 8, seed=1) != picked


def test_grading_is_blind_and_records_the_answer_it_saw(run, tmp_path):
    items = sample(judged_answers(*run), 4, seed=0)
    keys = iter(["p", "fine", "f", "", "x", "s", "q"])
    shown: list[str] = []
    grades = tmp_path / "grades.jsonl"
    tally = grade(items, grades, "r1", ask=lambda _: next(keys), out=shown.append)
    assert tally == {"passed": 1, "failed": 1, "skipped": 1}
    text = "\n".join(shown)
    assert SECRET not in text and "rating" not in text
    assert "dense" not in text and "hybrid" not in text
    rows = [json.loads(line) for line in grades.read_text().splitlines()]
    assert [(r["id"], r["pass"], r["note"]) for r in rows] == [
        (items[0]["id"], True, "fine"),
        (items[1]["id"], False, ""),
    ]
    assert rows[0]["answer_sha"] == items[0]["answer_sha"] and rows[0]["run_id"] == "r1"


def test_resuming_skips_what_was_graded(run, tmp_path):
    items = sample(judged_answers(*run), 4, seed=0)
    grades = tmp_path / "grades.jsonl"
    first = iter(["p", "", "q"])
    grade(items, grades, "r1", ask=lambda _: next(first), out=lambda _: None)
    shown: list[str] = []
    grade(items, grades, "r1", ask=lambda _: "q", out=shown.append)
    assert shown[0].startswith("1 of 4 already graded")
    assert f"== 1/3  {items[1]['id']}" in shown


# --- task-judge verdicts -------------------------------------------------------------

TASK_SECRET = "TASK-JUDGE-REASONING"


def agent_task(tid: str, category: str) -> dict:
    """A task with a criterion of each subject: its file, the answer, and the whole."""
    return {
        "id": tid,
        "request": f"Request {tid}: write {tid}.md",
        "category": category,
        "must_call": [{"tool": "file_write", "args": {"path": f"{tid}.md"}}],
        "rubric": [
            {"id": "c1", "description": f"`{tid}.md` names the flag."},
            {"id": "c2", "description": "The answer says where the file is."},
            {"id": "c3", "description": "The work names the flag.", "critical": False},
        ],
    }


def task_run(
    tid: str,
    category: str,
    pass_: int,
    passed: dict[str, bool],
    *,
    scoring: int = 3,
    wrote: bool = True,
) -> dict:
    """A raw agent-run record as ``agent_eval run`` writes it, judged under ``scoring``."""
    calls = []
    if wrote:
        content = f"FILE {tid} pass {pass_}"
        calls.append(
            {
                "tool_name": "file_write",
                "specialist": "writing",
                "status": "success",
                "arguments": {"path": f"{tid}.md", "content": content},
            }
        )
    criteria = [{"id": c, "reasoning": TASK_SECRET, "passed": p} for c, p in passed.items()]
    if not wrote:  # the rules fail c1 without the judge
        criteria.append({"id": "c1", "reasoning": "the file was not written", "passed": False})
    return {
        "id": tid,
        "pass": pass_,
        "label": "cross",
        "user_id": f"eval-r1-cross-{tid}",
        "scoring": scoring,
        "task": agent_task(tid, category),
        "agent_task_id": f"agent-{tid}-{pass_}",
        "outcome": "completed",
        "calls": calls,
        "bundle": {
            "final_output": f"FINAL {tid} pass {pass_}",
            "subtasks": [
                {"sid": "s1", "specialist": "writing", "description": "write", "output": "REPORT"}
            ],
        },
        "verdict": {"criteria": criteria, "provider": "fake", "model": "m", "prompt_version": "v3"},
    }


@pytest.fixture
def task_run_dir(tmp_path):
    """Four docs runs and two data runs under version 3, one with an unwritten file, plus
    a version 2 run, an unjudged run and an API error, none of which can be sampled."""
    rows = [
        task_run("t01", "docs", 1, {"c1": True, "c2": True, "c3": True}),
        task_run("t01", "docs", 2, {"c1": False, "c2": True, "c3": False}),
        task_run("t02", "docs", 1, {"c2": False, "c3": True}, wrote=False),
        task_run("t03", "data", 1, {"c1": True, "c2": False, "c3": True}),
        task_run("t04", "docs", 1, {"c1": True, "c2": True, "c3": True}, scoring=2),
        task_run("t05", "data", 1, {}) | {"verdict": None},
        {"id": "t06", "pass": 1, "label": "cross", "error": "HTTPStatusError: 503"},
    ]
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "agent-cross.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run_dir


def test_task_verdicts_are_candidates_only_where_the_judge_decided_them(task_run_dir):
    items = judged_criteria(task_run_dir, "cross")
    keys = [(i["id"], i["pass"], i["criterion"]) for i in items]
    # t02's c1 was decided by the rules (its file was never written); t04 was judged
    # under version 2, when one call saw every output; t05 has no verdict; t06 no record
    assert keys == [
        ("t01", 1, "c1"),
        ("t01", 1, "c2"),
        ("t01", 1, "c3"),
        ("t01", 2, "c1"),
        ("t01", 2, "c2"),
        ("t01", 2, "c3"),
        ("t02", 1, "c2"),
        ("t02", 1, "c3"),
        ("t03", 1, "c1"),
        ("t03", 1, "c2"),
        ("t03", 1, "c3"),
    ]
    assert {i["agent_task_id"] for i in items if i["id"] == "t01"} == {"agent-t01-1", "agent-t01-2"}


def test_each_task_verdict_is_shown_with_what_the_judge_saw_for_it(task_run_dir):
    items = {
        (i["id"], i["pass"], i["criterion"]): i for i in judged_criteria(task_run_dir, "cross")
    }
    about_file, about_answer, whole = (items[("t01", 2, c)] for c in ("c1", "c2", "c3"))
    assert about_file["shown"] == '<file path="t01.md">\nFILE t01 pass 2\n</file>'
    assert about_answer["shown"] == "<final_output>\nFINAL t01 pass 2\n</final_output>"
    for marker in ("FINAL t01 pass 2", "FILE t01 pass 2", "REPORT"):
        assert marker in whole["shown"]
    assert about_file["shown_sha"] == shown_sha(
        about_file["request"], about_file["description"], about_file["shown"]
    )
    assert len({i["shown_sha"] for i in items.values()}) == len(items)


def test_the_task_sample_is_stratified_by_category_and_verdict(task_run_dir):
    items = judged_criteria(task_run_dir, "cross")
    # docs pass: t01 p1 c1-c3, t01 p2 c2, t02 c3; docs fail: t01 p2 c1 and c3, t02 c2;
    # data: t03's c1 and c3 pass, c2 fails
    sizes = Counter((i["category"], i["judge_pass"]) for i in items)
    assert sizes == {("docs", True): 5, ("docs", False): 3, ("data", True): 2, ("data", False): 1}
    picked = sample_criteria(items, 6, seed=0)
    # 6 of 11 by largest remainder: 2.73, 1.64, 1.09, 0.55 -> 2, 1, 1, 0 and two more
    # to the largest remainders, docs-pass (.73) and docs-fail (.64)
    assert Counter((i["category"], i["judge_pass"]) for i in picked) == {
        ("docs", True): 3,
        ("docs", False): 2,
        ("data", True): 1,
    }
    assert sample_criteria(items, 6, seed=0) == picked
    assert sample_criteria(items, 6, seed=1) != picked


def test_task_grading_is_blind_and_records_the_run_it_saw(task_run_dir, tmp_path):
    items = sample_criteria(judged_criteria(task_run_dir, "cross"), 4, seed=0)
    keys = iter(["p", "fine", "f", "", "x", "s", "q"])
    shown: list[str] = []
    grades = tmp_path / "task_grades.jsonl"
    tally = grade_tasks(items, grades, ask=lambda _: next(keys), out=shown.append)
    assert tally == {"passed": 1, "failed": 1, "skipped": 1}
    text = "\n".join(shown)
    assert TASK_SECRET not in text and "the file was not written" not in text
    for hidden in ("cross", "critical", "True", "False", "docs", "data"):
        assert hidden not in text
    assert f"Criterion: {items[0]['description']}" in text and items[0]["shown"] in text
    rows = [json.loads(line) for line in grades.read_text().splitlines()]
    assert [(r["id"], r["criterion"], r["passed"], r["note"]) for r in rows] == [
        (items[0]["id"], items[0]["criterion"], True, "fine"),
        (items[1]["id"], items[1]["criterion"], False, ""),
    ]
    first = rows[0]
    assert (first["agent_task_id"], first["shown_sha"], first["pass"]) == (
        items[0]["agent_task_id"],
        items[0]["shown_sha"],
        items[0]["pass"],
    )
    assert (first["run_id"], first["label"]) == ("r1", "cross")


def test_task_grading_resumes_past_what_was_graded(task_run_dir, tmp_path):
    items = sample_criteria(judged_criteria(task_run_dir, "cross"), 4, seed=0)
    grades = tmp_path / "task_grades.jsonl"
    first = iter(["f", "", "q"])
    grade_tasks(items, grades, ask=lambda _: next(first), out=lambda _: None)
    shown: list[str] = []
    grade_tasks(items, grades, ask=lambda _: "q", out=shown.append)
    assert shown[0].startswith("1 of 4 already graded")
    assert f"== 1/3  {items[1]['id']} {items[1]['criterion']}" in shown


def test_task_grading_needs_verdicts_under_version_3(tmp_path, capsys):
    run_dir = tmp_path / "runs" / "old"
    run_dir.mkdir(parents=True)
    old = task_run("t01", "docs", 1, {"c1": True, "c2": True, "c3": True}, scoring=2)
    (run_dir / "agent-cross.jsonl").write_text(json.dumps(old) + "\n")
    with pytest.raises(SystemExit) as exc:
        main(["--kind", "tasks", "--run-id", "old", "--runs", str(tmp_path / "runs")])
    assert exc.value.code == 2
    assert "no task-judge verdicts under scoring version 3" in capsys.readouterr().err
