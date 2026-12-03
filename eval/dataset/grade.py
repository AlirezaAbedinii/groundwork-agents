"""Grade a sample of judge verdicts by hand, blind to the judge, to measure the judge.

    python -m dataset.grade --run-id my-run                  # RAG answers
    python -m dataset.grade --kind tasks --run-id my-run     # agent task criteria

Samples ``--n`` answers (30) that the judge rated for correctness in a run's answer
stage, stratified by mode and category with a fixed seed, and shows them in shuffled
order: the question, the reference answer and the system's answer, never the judge's
rating or reasoning, nor the mode. Keys: ``p`` pass, ``f`` fail, ``s`` skip, ``q``
quit; a pass or a fail takes an optional note. Pass means what the judge's pass means:
correct in substance, so a reader following the answer gets everything the question
asked for right (a 4 or 5 on the judge's scale).

Grades are appended to ``golden/human_grades.jsonl`` with a hash of the answer, so a
grade only ever counts against the answer it was given for, and already graded answers
are skipped when grading resumes. ``rag_eval score`` then reports Cohen's kappa between
the judge and these grades.

``--kind tasks`` does the same for the agent's task judge. It samples ``--n`` criterion
verdicts (30) that the judge gave under scoring version 3 in a run's ``--label``
(cross), stratified by the task's category and the judge's verdict with a fixed seed, so
both verdicts are in the sample in the run's proportions. Each is shown as the judge saw
it: the request, the criterion and only the outputs the criterion is about (the final
output, one file, or the work as a whole), never the verdict, the reasoning, the label,
nor whether the criterion is critical. A criterion the scoring rules decided without the
judge (a file the run never wrote) has no verdict to check and is never sampled. Pass
means what the judge's pass means: the outputs shown state what the criterion asks for.
Grades are appended to ``golden/task_grades.jsonl`` with the agent task id of the run
they were given for, which ``agent_eval score`` joins on; resuming skips what is graded.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import agent_eval
from dataset.synthesize import append_jsonl, read_jsonl
from judge import task_views
from rag_eval import answer_sha, latest, load_golden
from schemas import AgentTask

KEYS = "[p]ass  [f]ail  [s]kip  [q]uit > "
GUIDE = (
    "Pass if a reader following the answer gets everything the question asked for right "
    "(different wording or a missing minor detail is fine); fail otherwise."
)
TASK_GUIDE = (
    "Pass if the outputs shown state what the criterion asks for: the same fact in other "
    "words passes, a summary or a promise of the work doesn't, a different value or name "
    "fails. Judge only what is shown, taking the criterion's facts as correct."
)


def judged_answers(run_dir: Path, golden: Path) -> list[dict]:
    """The run's answers that carry a correctness verdict, with what a grader needs."""
    questions = {q.id: q for q in load_golden(golden)}
    items = []
    for (qid, mode), r in sorted(latest(run_dir / "answers.jsonl").items()):
        if "error" in r or not r.get("correctness") or qid not in questions:
            continue
        q = questions[qid]
        items.append(
            {
                "id": qid,
                "mode": mode,
                "category": q.category,
                "question": q.question,
                "reference": q.reference_answer,
                "answer": r["answer"],
                "answer_sha": answer_sha(r["answer"]),
            }
        )
    return items


def allocate(sizes: dict, n: int) -> dict:
    """Split ``n`` across strata in proportion to their sizes (largest remainder)."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    exact = {k: n * size / total for k, size in sizes.items()}
    quotas = {k: math.floor(v) for k, v in exact.items()}
    by_remainder = sorted(exact, key=lambda k: (-(exact[k] - quotas[k]), str(k)))
    for k in by_remainder[: n - sum(quotas.values())]:
        quotas[k] += 1
    return quotas


def _answer_stratum(item: dict) -> tuple:
    return item["mode"], item["category"]


def _answer_order(item: dict) -> tuple:
    return item["mode"], item["id"]


def sample(
    items: Sequence[dict],
    n: int,
    seed: int,
    *,
    stratum: Callable[[dict], tuple] = _answer_stratum,
    order: Callable[[dict], tuple] = _answer_order,
) -> list[dict]:
    """A stratified sample (by default by mode and category), in an order that mixes the
    strata. ``order`` sorts the items first, so the same seed draws the same sample."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for item in sorted(items, key=order):
        strata[stratum(item)].append(item)
    quotas = allocate({k: len(v) for k, v in strata.items()}, n)
    picked = [item for k in sorted(strata) for item in rng.sample(strata[k], quotas[k])]
    rng.shuffle(picked)
    return picked


def grade(
    items: Sequence[dict],
    grades_path: Path,
    run_id: str,
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> Counter[str]:
    graded = {(g["id"], g["mode"], g["answer_sha"]) for g in read_jsonl(grades_path)}
    todo = [i for i in items if (i["id"], i["mode"], i["answer_sha"]) not in graded]
    tally: Counter[str] = Counter()
    out(f"{len(items) - len(todo)} of {len(items)} already graded. {GUIDE}")
    for n, item in enumerate(todo, start=1):
        out("")
        out(f"== {n}/{len(todo)}  {item['id']}")
        out(f"Q: {item['question']}")
        out(f"Reference: {item['reference']}")
        out("Answer:")
        out(item["answer"])
        key = _decision(ask, out)
        if key == "q":
            break
        if key == "s":
            tally["skipped"] += 1
            continue
        note = ask("note (optional) > ").strip()
        append_jsonl(
            grades_path,
            {
                "id": item["id"],
                "mode": item["mode"],
                "answer_sha": item["answer_sha"],
                "pass": key == "p",
                "note": note,
                "run_id": run_id,
                "graded_on": date.today().isoformat(),
            },
        )
        tally["passed" if key == "p" else "failed"] += 1
    out(_summary(tally))
    return tally


def _decision(ask: Callable[[str], str], out: Callable[[str], None]) -> str:
    """``p``, ``f``, ``s`` or ``q``, asked again until one of them is given."""
    while True:
        key = ask(KEYS).strip().lower()
        if key in ("p", "f", "s", "q"):
            return key
        out("unknown key")


# --- task-judge verdicts ------------------------------------------------------------


def shown_sha(request: str, criterion: str, shown: str) -> str:
    """Identifies what a grader of a task verdict was shown."""
    return answer_sha(json.dumps([request, criterion, shown], ensure_ascii=False))


def judged_criteria(run_dir: Path, label: str) -> list[dict]:
    """The criterion verdicts the task judge gave in a run's ``label`` under scoring
    version 3, each with what the judge was shown for it (``judge.task_views``, the
    criterion alone) and what a grader needs. Under earlier versions one call saw every
    output, so those runs' verdicts are not sampled. The latest record of each task run
    counts, as in ``agent_eval``."""
    path = run_dir / f"agent-{label}.jsonl"
    runs = {agent_eval.record_key(r): r for r in read_jsonl(path)}
    items = []
    for (task_id, pass_), r in sorted(runs.items()):
        if "error" in r or not r.get("verdict"):
            continue
        if agent_eval.scoring_version(r) < agent_eval.ISOLATED_JUDGE:
            continue
        task = AgentTask.model_validate(r["task"])
        decided = {c.id for c in agent_eval.decided_criteria(task, r)}
        verdicts = {c["id"]: c["passed"] for c in r["verdict"]["criteria"]}
        files = agent_eval.files_written(r["calls"])
        subtasks = agent_eval.subtask_outputs(r["bundle"])
        final = r["bundle"]["final_output"] or ""
        for criterion in task.rubric:
            if criterion.id in decided or criterion.id not in verdicts:
                continue
            [view] = task_views(task, [criterion], final, files, subtasks)
            items.append(
                {
                    "run_id": run_dir.name,
                    "label": label,
                    "pass": pass_,
                    "id": task_id,
                    "agent_task_id": r["agent_task_id"],
                    "criterion": criterion.id,
                    "category": task.category,
                    "judge_pass": verdicts[criterion.id],
                    "request": task.request,
                    "description": criterion.description,
                    "shown": view.outputs,
                    "shown_sha": shown_sha(task.request, criterion.description, view.outputs),
                }
            )
    return items


def _task_stratum(item: dict) -> tuple:
    return item["category"], item["judge_pass"]


def _task_order(item: dict) -> tuple:
    return item["pass"], item["id"], item["criterion"]


def sample_criteria(items: Sequence[dict], n: int, seed: int) -> list[dict]:
    """A sample stratified by the task's category and the judge's verdict."""
    return sample(items, n, seed, stratum=_task_stratum, order=_task_order)


def grade_tasks(
    items: Sequence[dict],
    grades_path: Path,
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> Counter[str]:
    """Show each sampled verdict's request, criterion and outputs, blind, and record the
    grade. Already graded verdicts (same agent task and criterion) are skipped."""
    graded = {(g["agent_task_id"], g["criterion"]) for g in read_jsonl(grades_path)}
    todo = [i for i in items if (i["agent_task_id"], i["criterion"]) not in graded]
    tally: Counter[str] = Counter()
    out(f"{len(items) - len(todo)} of {len(items)} already graded. {TASK_GUIDE}")
    for n, item in enumerate(todo, start=1):
        out("")
        out(f"== {n}/{len(todo)}  {item['id']} {item['criterion']}")
        out(f"Request: {item['request']}")
        out(f"Criterion: {item['description']}")
        out("Outputs:")
        out(item["shown"])
        key = _decision(ask, out)
        if key == "q":
            break
        if key == "s":
            tally["skipped"] += 1
            continue
        note = ask("note (optional) > ").strip()
        append_jsonl(
            grades_path,
            {
                "run_id": item["run_id"],
                "label": item["label"],
                "pass": item["pass"],
                "id": item["id"],
                "criterion": item["criterion"],
                "agent_task_id": item["agent_task_id"],
                "shown_sha": item["shown_sha"],
                "passed": key == "p",
                "note": note,
                "graded_on": date.today().isoformat(),
            },
        )
        tally["passed" if key == "p" else "failed"] += 1
    out(_summary(tally))
    return tally


def _summary(tally: Counter[str]) -> str:
    return f"{tally['passed']} passed · {tally['failed']} failed · {tally['skipped']} skipped"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dataset.grade", description="Grade judge verdicts by hand, blind."
    )
    parser.add_argument(
        "--kind",
        choices=["answers", "tasks"],
        default="answers",
        help="answers: the RAG answer judge's; tasks: the agent task judge's criteria",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--golden", type=Path, default=Path("golden/golden_set.jsonl"))
    parser.add_argument(
        "--grades",
        type=Path,
        help="default golden/human_grades.jsonl (answers) or golden/task_grades.jsonl (tasks)",
    )
    parser.add_argument("--label", default="cross", help="tasks: the run's label (cross)")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.kind == "tasks":
        grades = args.grades or Path("golden/task_grades.jsonl")
        criteria = judged_criteria(args.runs / args.run_id, args.label)
        if not criteria:
            parser.error(
                f"run {args.run_id} has no task-judge verdicts under scoring version "
                f"{agent_eval.ISOLATED_JUDGE} for label {args.label}"
            )
        grade_tasks(sample_criteria(criteria, args.n, args.seed), grades)
        return 0
    args.grades = args.grades or Path("golden/human_grades.jsonl")
    items = judged_answers(args.runs / args.run_id, args.golden)
    if not items:
        parser.error(f"run {args.run_id} has no judged answers; run its answer stage first")
    grade(sample(items, args.n, args.seed), args.grades, args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
