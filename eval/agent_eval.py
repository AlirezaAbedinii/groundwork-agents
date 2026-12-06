"""Evaluate the agent service over HTTP: run tasks, score them for free.

    python -m agent_eval run --tasks tasks/agent_tasks.jsonl --label cross --run-id my-run \\
        --max-cost-usd 1.50 [--repeat 2]
    python -m agent_eval score --run-id my-run                        # -> runs/my-run/report/
    python -m agent_eval score --run-id my-run --baseline reports/agent-records.jsonl
    python -m agent_eval score --run-id my-run --out reports          # publish
    python -m agent_eval score --records reports/agent-records.jsonl  # re-score in place
    python -m agent_eval diagnose --run-id my-run                     # -> runs/my-run/

``run`` is the only step that talks to the agent or a judge. It records ``GET /config``
per label in ``runs/<id>/agent-run.json`` and refuses a label the agent doesn't match:
``cross`` and ``same`` name the reviewer policy and need real models, ``smoke`` needs
MOCK_LLM. Tasks run one at a time, each under its own user id, so no task's memories
reach another's plan: ``POST /tasks``, then ``GET /tasks/{id}`` every 2 s, approving each
pending approval (counted, at most 5 per task) until the task completes, fails or runs
out of time (600 s). Then the task's costs are read: for a completed task once its trace
holds the ``deliver`` span, which ends after the memory step (the agent extracts
memories after a task completes); otherwise, or if that span hasn't appeared within
60 s, once its LLM-call count holds still. Its invocation log and
bundle are fetched, and a completed task goes to the rubric judge, one call per subject
its criteria name: the final output for criteria about the answer, the file for criteria
about a file, and the final output, every file and the subtasks' outputs for criteria
about the work as a whole. ``--max-cost-usd``
caps the agent's spend and the judge's together: a task starts only if its reserve
(``--task-reserve-usd``, 0 on MOCK_LLM) fits, and its real cost, the LLM total plus every
``rag_ask``'s ``cost_usd``, is recorded when it ends. On real models the agent's own
per-task ceiling (``max_task_cost_usd`` in ``/config``) must be set and at most the
reserve, and a task that times out is charged at least the reserve, since it runs on
inside the agent. Runs resume: a recorded task is
skipped, and a completed task without a verdict is judged again without running again.
Tasks marked ``held_out`` are left out unless ``--include-held-out`` asks for them, and
naming one in ``--ids`` without it is an error, so no run made to change the agent sees
them by accident.

``--repeat N`` runs every task N times, pass by pass: each task once before the next
pass starts, so a cap that stops the run leaves whole passes rather than tasks run
twice beside tasks never run. Each record carries its ``pass``, and from the second
pass on a task runs under a user of its own (``user_id``), so memories from its earlier
runs don't shape its plan. The label records N, and a resume must ask for the same N.

Scoring rules are versioned (``metrics``): ``run`` stamps each record with
``SCORING_VERSION``, and a record without the stamp is scored by version 1, the rules
the first published run used. Under version 2 a criterion about a file the run never
wrote fails without being sent to the judge, and a ``code_exec`` run that exits
non-zero is a tool error. Version 3 adds the judge's isolation above (versions 1 and 2
showed one call everything); it happens when the run is judged, so ``score --scoring 3``
refuses records collected under 1 or 2.

``score`` never calls anything. It turns the run into compact records (each holding the
task it ran, so the records file alone is enough to re-score), computes every number
from them with ``metrics``, and writes the report. A run of several passes, or with
held-out tasks, also gets each task's result across passes: success in every run and in
at least one, dev and held-out tasks apart. ``--baseline`` names an earlier run's
records, and the report compares task by task with it. Under scoring version 3 the
report also shows how the task judge agrees with blind grades (``--grades``): a
person's, written by ``python -m dataset.grade --kind tasks``, or model graders', each
grade naming its ``grader`` and ``grader_kind`` "model". Each grader is shown apart.

``diagnose`` never calls anything either. From the same compact records it counts where
each run's work went missing (plan shape, subtasks finished without a tool, repeated and
rate-limited calls, results longer than the tool loop shows, required files) and writes
``diagnostics.md`` and ``diagnostics.json`` beside the run. Records collected before
these fields existed still diagnose, with ``n/a`` for what they don't hold.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import metrics
import report
from budget import Budget, BudgetExceeded
from judge import SubtaskOutput, file_subjects, task_views
from llm import LLMError, load_env
from schemas import AgentTask, CriterionVerdict, PlannedSubtask, Share, TaskVerdict, ToolCall

LABELS = ("cross", "same", "smoke")
POLL_S = 2.0
TIMEOUT_S = 600.0
# An escalated subtask that is approved runs again, and may escalate again; past this
# many approvals the harness stops approving, and the task ends as "approval_limit".
MAX_APPROVALS = 5
APPROVAL_NOTE = "approved by the evaluation harness"
TASK_RESERVE_USD = 0.25  # what a task may spend before the cap is checked again
TERMINAL = ("completed", "failed", "rejected", "escalated")
# Tool-call arguments go into the records cut to this many characters (file contents
# and code are long); must_call args are short, so scoring never needs more.
ARG_CHARS = 200
PLAN_DESCRIPTION_CHARS = 200  # each planned subtask's description, in the records
MAX_USER_ID = 64  # the agent's user_id columns
# The scoring rules new records are collected under; a record without "scoring" is 1.
SCORING_VERSION = 3
# From this version on, the rules decide what the judge is shown, which is fixed when a
# run is judged: a record collected under an earlier version can't be scored under them.
ISOLATED_JUDGE = 3
# The memory step runs after a task is marked completed, inside the deliver span. A
# completed task's costs are read once its trace holds that span, waited for at most
# DELIVER_WAIT_S (a failed span export is only logged). Otherwise, and for every other
# outcome, they are polled until the LLM-call count is the same on two polls in a row,
# for at most COST_SETTLE_S.
DELIVER_SPAN = "deliver"
DELIVER_WAIT_S = 60.0
COST_SETTLE_S = 10.0


def load_tasks(path: Path) -> list[AgentTask]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [AgentTask.model_validate_json(line) for line in lines if line.strip()]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _append(f, record: dict) -> None:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()


def _error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def user_id(run_id: str, label: str, task_id: str, pass_: int = 1) -> str:
    """A fresh user per run, label, task and pass: long-term memory is per user, so one
    task's memories never shape another's plan, nor one reviewer arm's the other's, nor
    one pass's the next. The first pass keeps the form runs had before passes."""
    user = f"eval-{run_id}-{label}-{task_id}"
    return user if pass_ == 1 else f"{user}-p{pass_}"


def record_key(record: dict) -> tuple[str, int]:
    """A task run's place in its label: the task and the pass (1 for a record from
    before passes)."""
    return record["id"], record.get("pass", 1)


# --- run: the label's snapshot ------------------------------------------------------


def check_label(label: str, config: dict) -> None:
    if label == "smoke":
        if not config["mock_llm"]:
            raise SystemExit(
                "label smoke replays the agent's fixtures: run the agent with MOCK_LLM=1"
            )
    elif config["mock_llm"]:
        raise SystemExit(f"label {label} measures real models, but the agent runs on MOCK_LLM")
    elif config["reviewer_provider"] != label:
        raise SystemExit(
            f"label {label} needs REVIEWER_PROVIDER={label}; "
            f"the agent runs {config['reviewer_provider']}"
        )


def check_ceiling(config: dict, reserve: float) -> None:
    """On real models the reserve bounds a task's spend only if the agent stops the task
    there: its own ceiling (``max_task_cost_usd``) must be set and fit in the reserve."""
    if config["mock_llm"]:
        return
    ceiling = config.get("max_task_cost_usd")
    if ceiling is None:
        raise SystemExit("the agent's /config reports no max_task_cost_usd")
    if ceiling == 0 or ceiling > reserve:
        above = f"(${ceiling:.2f}) is above the ${reserve:.2f} reserve"
        what = "is 0 (none)" if ceiling == 0 else above
        raise SystemExit(
            f"the agent's per-task spend ceiling {what}, so a task could spend past its "
            "reserve: set MAX_TASK_COST_USD above 0 and at most --task-reserve-usd"
        )


def open_label(
    agent: httpx.Client,
    run_dir: Path,
    label: str,
    tasks_path: Path,
    *,
    reserve: float,
    repeat: int = 1,
) -> dict:
    """The agent's config for ``label``, checked against the label and, on real models, the
    reserve. The first run of a label records it with the tasks file's hash and the number
    of passes; resuming the label needs the same config, tasks file and passes."""
    config = agent.get("/config").raise_for_status().json()
    check_label(label, config)
    check_ceiling(config, reserve)
    tasks = {
        "file": tasks_path.name,
        "sha256": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "agent-run.json"
    run = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    run = run or {"run_id": run_dir.name, "labels": {}}
    if label in run["labels"]:
        held = run["labels"][label]
        if held["config"] != config:
            raise SystemExit(
                f"{run_dir.name}: the agent's /config changed since label {label} began"
            )
        if held["tasks"] != tasks:
            raise SystemExit(f"{run_dir.name}: {tasks_path} changed since label {label} began")
        if held.get("repeat", 1) != repeat:
            raise SystemExit(
                f"{run_dir.name}: label {label} began with --repeat {held.get('repeat', 1)}; "
                "resume it with the same"
            )
        return config
    started = datetime.now(UTC).isoformat(timespec="seconds")
    run["labels"][label] = {
        "started_at": started,
        "config": config,
        "tasks": tasks,
        "repeat": repeat,
    }
    path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return config


def provider(spec: str) -> str:
    """``openai`` from ``openai:gpt-4o``."""
    return spec.split(":", 1)[0]


def check_judge(judge: Any, config: dict, allow_same_provider: bool) -> None:
    producers = {provider(config["models"][a]) for a in ("supervisor", "specialist")}
    if judge.provider in producers and not allow_same_provider:
        raise SystemExit(
            f"the judge ({judge.provider}:{judge.model}) comes from a provider that writes the "
            f"agent's outputs ({', '.join(sorted(producers))}); pass "
            "--allow-same-provider-judge to run it anyway"
        )


# --- run: one task ------------------------------------------------------------------


def run_task(
    agent: httpx.Client,
    task: AgentTask,
    user: str,
    *,
    poll_s: float,
    timeout_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> dict:
    """Start the task, approve what it asks for, wait for it to end, fetch what it did."""
    tid = agent.post("/tasks", json={"request": task.request, "user_id": user})
    tid = tid.raise_for_status().json()["task_id"]
    start, approvals, outcome = clock(), 0, None
    while outcome is None:
        status = agent.get(f"/tasks/{tid}").raise_for_status().json()["status"]
        if status in TERMINAL:
            outcome = status
            break
        if status == "awaiting_approval":
            pending = agent.get("/approvals", params={"status": "pending", "task_id": tid})
            for approval in pending.raise_for_status().json()["approvals"]:
                if approvals >= MAX_APPROVALS:
                    outcome = "approval_limit"
                    break
                resolved = agent.post(
                    f"/approvals/{approval['id']}/resolve",
                    json={"action": "approve", "notes": APPROVAL_NOTE},
                )
                if resolved.status_code != 409:  # 409: someone else resolved it meanwhile
                    resolved.raise_for_status()
                    approvals += 1
        if outcome is None and clock() - start >= timeout_s:
            outcome = "timeout"
        if outcome is None:
            sleep(poll_s)
    costs = final_costs(agent, tid, outcome, poll_s=poll_s, sleep=sleep, clock=clock)
    return {
        "agent_task_id": tid,
        "outcome": outcome,
        "approvals": approvals,
        "bundle": agent.get(f"/tasks/{tid}").raise_for_status().json(),
        "costs": costs,
        "calls": agent.get(f"/traces/{tid}/tools").raise_for_status().json()["calls"],
    }


def final_costs(
    agent: httpx.Client,
    tid: str,
    outcome: str,
    *,
    poll_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> dict:
    """The task's costs once nothing more will be added. A completed task's last call is
    the memory step's, inside the deliver span, and the agent stores a span when it ends:
    its costs are read once ``GET /traces/{id}`` holds that span, polled ``poll_s`` apart
    for up to ``DELIVER_WAIT_S``. Past that, and for every other outcome, the count rule
    (``settled_costs``) decides."""
    if outcome == "completed":
        start = clock()
        while True:
            spans = agent.get(f"/traces/{tid}").raise_for_status().json()["spans"]
            if any(span["name"] == DELIVER_SPAN for span in spans):
                return agent.get(f"/traces/{tid}/costs").raise_for_status().json()
            if clock() - start >= DELIVER_WAIT_S:
                break
            sleep(poll_s)
    return settled_costs(agent, tid, poll_s=poll_s, sleep=sleep, clock=clock)


def settled_costs(
    agent: httpx.Client,
    tid: str,
    *,
    poll_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> dict:
    """The task's costs once its LLM-call count stops changing: the same on two polls in
    a row, ``poll_s`` apart, or whatever the last poll says after ``COST_SETTLE_S``. A
    memory call slower than ``poll_s`` can still be missed."""
    start = clock()
    costs = agent.get(f"/traces/{tid}/costs").raise_for_status().json()
    while clock() - start < COST_SETTLE_S:
        sleep(poll_s)
        again = agent.get(f"/traces/{tid}/costs").raise_for_status().json()
        if again["llm"]["total_calls"] == costs["llm"]["total_calls"]:
            return again
        costs = again
    return costs


def rag_ask_cost(calls: Sequence[dict]) -> float:
    """What the RAG service spent answering the run's ``rag_ask`` calls: each successful
    call's output carries it (the agent's LLM total doesn't include it)."""
    total = 0.0
    for call in calls:
        if call["tool_name"] != "rag_ask" or call["status"] != "success":
            continue
        output = call.get("output") or {}
        content = output.get("content", output) if isinstance(output, dict) else {}
        if isinstance(content, dict) and isinstance(content.get("cost_usd"), int | float):
            total += content["cost_usd"]
    return total


def task_cost(raw: dict) -> float:
    return raw["costs"]["total_usd"] + rag_ask_cost(raw["calls"])


def charged_cost(raw: dict, reserve: float) -> float:
    """What a task's run is charged against the cap: its cost, or for a task that timed
    out at least the reserve, since it keeps running and may spend up to its ceiling. The
    record keeps the measured cost."""
    cost = task_cost(raw)
    return max(cost, reserve) if raw["outcome"] == "timeout" else cost


def files_written(calls: Sequence[dict]) -> dict[str, str]:
    """Each file's content as the run last wrote it: a reworked file is written again."""
    files: dict[str, str] = {}
    for call in calls:
        args = call.get("arguments") or {}
        if call["tool_name"] == "file_write" and call["status"] == "success" and "path" in args:
            files[args["path"]] = str(args.get("content", ""))
    return files


def subtask_outputs(bundle: dict) -> list[SubtaskOutput]:
    return [
        SubtaskOutput(s["sid"], s["specialist"], s["description"], s["output"])
        for s in bundle.get("subtasks", [])
        if s.get("output")
    ]


def needs_verdict(record: dict) -> bool:
    return record["outcome"] == "completed" and not record.get("verdict")


def scoring_version(record: dict) -> int:
    return record.get("scoring", 1)


def decided_criteria(task: AgentTask, record: dict) -> list[CriterionVerdict]:
    """The criteria the rules decide without the judge: under version 2, those about a
    file the run never wrote; none under version 1."""
    if scoring_version(record) < 2:
        return []
    calls = [ToolCall.model_validate(c) for c in record["calls"]]
    return metrics.unwritten_file_criteria(file_subjects(task), calls)


def _judge(judge: Any, task: AgentTask, record: dict) -> tuple[dict, BudgetExceeded | None]:
    """The rubric verdict of a completed task; a budget stop leaves it for a resume. The
    judge sees only the criteria the scoring rules leave open, and isn't called when
    they decide every one.

    Under version 3 each subject the open criteria name gets its own call, shown only
    that subject (``judge.task_views``), and each call decides only the criteria it was
    asked about. A record collected under an earlier version is judged in one call, as
    that version did. Every call is checked against the budget before it is sent; a
    stop between calls leaves the record unjudged, and the calls already made are cached,
    so a resume repeats none of them.
    """
    record = dict(record)
    if not needs_verdict(record):
        return record, None
    decided = decided_criteria(task, record)
    open_ = [c for c in task.rubric if c.id not in {d.id for d in decided}]
    before = judge.budget.spent_usd
    judged: list[CriterionVerdict] = []
    views = task_views(
        task,
        open_,
        record["bundle"]["final_output"] or "",
        files_written(record["calls"]),
        subtask_outputs(record["bundle"]),
        isolate=scoring_version(record) >= ISOLATED_JUDGE,
    )
    for view in views:
        try:
            verdict = judge.task(task.request, view.outputs, view.criteria)
        except BudgetExceeded as exc:
            return record, exc
        except LLMError as exc:
            record["judge_error"] = _error(exc)
            return record, None
        asked = {c.id for c in view.criteria}
        judged += [c for c in verdict.criteria if c.id in asked]
    record.pop("judge_error", None)
    record["verdict"] = {
        "criteria": [c.model_dump() for c in [*judged, *decided]],
        "provider": judge.provider,
        "model": judge.model,
        "prompt_version": judge.prompt_version,
        "cost_usd": judge.budget.spent_usd - before,  # 0 for a cached verdict
    }
    return record, None


def run_label(
    agent: httpx.Client,
    judge: Any,
    budget: Budget,
    tasks: Sequence[AgentTask],
    label: str,
    run_dir: Path,
    *,
    reserve: float,
    repeat: int = 1,
    notional: bool = False,
    poll_s: float = POLL_S,
    timeout_s: float = TIMEOUT_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run and judge every task under ``label``, ``repeat`` passes of every task one after
    the other; returns 1 on a budget stop or any error.

    ``notional``: the agent runs on MOCK_LLM, which prices its scripted replies like the
    models they stand in for. Nothing is spent, so those costs aren't held against the cap.
    """
    out = run_dir / f"agent-{label}.jsonl"
    previous = {record_key(r): r for r in read_jsonl(out)}
    counts: Counter[str] = Counter()
    runs = [(pass_, task) for pass_ in range(1, repeat + 1) for task in tasks]
    with out.open("a", encoding="utf-8") as f:
        try:
            for pass_, task in runs:
                record = previous.get((task.id, pass_))
                if record and "error" not in record:
                    if not needs_verdict(record):
                        counts["recorded"] += 1
                        continue
                    counts["re-judged"] += 1
                else:
                    budget.check(reserve)
                    user = user_id(run_dir.name, label, task.id, pass_)
                    try:
                        raw = run_task(
                            agent,
                            task,
                            user,
                            poll_s=poll_s,
                            timeout_s=timeout_s,
                            sleep=sleep,
                            clock=clock,
                        )
                    except (httpx.HTTPError, KeyError, ValueError) as exc:
                        failed = {"id": task.id, "pass": pass_, "label": label}
                        _append(f, failed | {"error": _error(exc)})
                        counts["errors"] += 1
                        continue
                    if not notional:
                        budget.record(charged_cost(raw, reserve))
                    record = {"id": task.id, "pass": pass_, "label": label, "user_id": user}
                    record["scoring"] = SCORING_VERSION
                    record |= {"task": task.model_dump(), **raw, "verdict": None}
                    counts[raw["outcome"]] += 1
                record, stop = _judge(judge, task, record)
                if "judge_error" in record:
                    counts["judge errors"] += 1
                _append(f, record)
                if stop:
                    raise stop
        except BudgetExceeded as exc:
            print(f"stopped: {exc}")
            counts["stopped"] += 1
    summary = ", ".join(f"{n} {what}" for what, n in sorted(counts.items()))
    print(f"{label}: {summary or 'nothing to do'} -> {out} · {budget.summary()}")
    return 1 if counts["stopped"] or counts["errors"] or counts["judge errors"] else 0


# --- records ------------------------------------------------------------------------


def _cut(value: Any) -> Any:
    if isinstance(value, str) and len(value) > ARG_CHARS:
        return value[:ARG_CHARS] + f"… ({len(value)} chars)"
    if isinstance(value, dict):
        return {k: _cut(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cut(v) for v in value]
    return value


def _judge_id(verdict: dict) -> str:
    return f"{verdict['provider']}:{verdict['model']} prompts {verdict['prompt_version']}"


def _exit_code(call: dict) -> int | None:
    """A successful ``code_exec`` call's exit status; None for any other call."""
    if call["tool_name"] != "code_exec" or call["status"] != "success":
        return None
    output = call.get("output")
    code = output.get("exit_code") if isinstance(output, dict) else None
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _result_chars(call: dict) -> int | None:
    """The length of a successful call's output as the specialist's tool loop serializes
    it (``json.dumps``, before the loop cuts it); None for a call without a result."""
    if call["status"] != "success" or call.get("output") is None:
        return None
    return len(json.dumps(call["output"]))


def _call(call: dict) -> dict:
    kept = {k: _cut(call[k]) for k in ("tool_name", "specialist", "status", "arguments")}
    return kept | {
        "sid": call.get("subtask_sid"),
        "exit_code": _exit_code(call),
        "result_chars": _result_chars(call),
    }


def _plan(bundle: dict) -> list[dict]:
    """The supervisor's plan in order; [] when the task never got one."""
    return [
        {
            "sid": s["id"],
            "specialist": s["specialist"],
            "depends_on": s.get("depends_on") or [],
            "description": (s.get("description") or "")[:PLAN_DESCRIPTION_CHARS],
        }
        for s in (bundle.get("plan") or {}).get("subtasks", [])
    ]


def _record(label: str, raw: dict) -> dict:
    task, bundle, costs, verdict = raw["task"], raw["bundle"], raw["costs"], raw["verdict"]
    return {
        "record": "agent",
        "label": label,
        "id": raw["id"],
        "category": task["category"],
        "task": task,
        "agent_task_id": raw["agent_task_id"],
        "outcome": raw["outcome"],
        "error": (bundle.get("error") or "")[:300] or None,
        "calls": [_call(c) for c in raw["calls"]],
        "plan": _plan(bundle),
        "subtasks": [
            {k: s[k] for k in ("sid", "specialist", "status", "attempts", "review_score")}
            for s in bundle.get("subtasks", [])
        ],
        "llm_usd": costs["total_usd"],
        "rag_usd": rag_ask_cost(raw["calls"]),
        "llm_calls": costs["llm"]["total_calls"],
        "wall_clock_s": costs["wall_clock_s"],
        "escalations": costs["escalations"],
        "approvals": raw["approvals"],
        "criteria": (
            [{"id": c["id"], "passed": c["passed"]} for c in verdict["criteria"]]
            if verdict
            else None
        ),
        "judge": _judge_id(verdict) if verdict else None,
        "judge_cost_usd": verdict["cost_usd"] if verdict else 0.0,
    } | {k: raw[k] for k in ("scoring", "pass") if k in raw}


def build_records(run_dir: Path) -> list[dict]:
    """The run as a header and one compact record per label, task and pass."""
    run = json.loads((run_dir / "agent-run.json").read_text(encoding="utf-8"))
    header: dict = {"record": "run", "run_id": run["run_id"], "labels": {}}
    records: list[dict] = []
    for label, snapshot in run["labels"].items():
        raw = {record_key(r): r for r in read_jsonl(run_dir / f"agent-{label}.jsonl")}
        rows = [_record(label, r) for r in raw.values() if "error" not in r]
        rows.sort(key=lambda r: record_key(r)[::-1])  # pass by pass, then by task
        header["labels"][label] = {
            "collected": snapshot["started_at"][:10],
            "config": snapshot["config"],
            "tasks": snapshot["tasks"],
            "missing": sum("error" in r for r in raw.values()),
            "unjudged": sum(r["outcome"] == "completed" and not r["criteria"] for r in rows),
            "judges": sorted({r["judge"] for r in rows if r["judge"]}),
        }
        if snapshot.get("repeat", 1) > 1:
            header["labels"][label]["repeat"] = snapshot["repeat"]
        records += rows
    return [header, *records]


# --- score --------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _rate(flags: Sequence[bool]) -> dict:
    k, n = sum(flags), len(flags)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci": metrics.wilson_interval(k, n)}


def _verdict(record: dict) -> TaskVerdict | None:
    if record["criteria"] is None:
        return None
    return TaskVerdict(
        criteria=[
            CriterionVerdict(id=c["id"], reasoning="", passed=c["passed"])
            for c in record["criteria"]
        ]
    )


def task_scores(record: dict) -> dict:
    """One task run's numbers. A task succeeds only if it completed and its critical
    criteria passed; a completed task the judge never saw has success None."""
    task = AgentTask.model_validate(record["task"])
    calls = [ToolCall.model_validate(c) for c in record["calls"]]
    version = scoring_version(record)
    tool = metrics.tool_call_scores(calls, task, exit_codes=version >= 2)
    verdict = _verdict(record)
    if verdict is not None:
        verdict = metrics.overrule(verdict, decided_criteria(task, record))
    completed = record["outcome"] == "completed"
    if not completed:
        success = False
    else:
        success = None if verdict is None else metrics.task_success(verdict, task)
    passed = metrics.criteria_passed(verdict, task) if verdict is not None else {}
    non_critical = [passed[c.id] for c in task.rubric if not c.critical] if passed else []
    return {
        "id": record["id"],
        "agent_task_id": record["agent_task_id"],
        "category": record["category"],
        "outcome": record["outcome"],
        "completed": completed,
        "success": success,
        "must_call_recall": tool.must_call_recall,
        "precision": tool.precision,
        "error_rate": tool.error_rate,
        "forbidden_calls": tool.forbidden_calls,
        "n_calls": tool.n_calls,
        "cost_usd": record["llm_usd"] + record["rag_usd"],
        "wall_clock_s": record["wall_clock_s"],
        "escalations": record["escalations"],
        "approvals": record["approvals"],
        "review_scores": [
            s["review_score"] for s in record["subtasks"] if s["review_score"] is not None
        ],
        "subtasks": len(record["subtasks"]),
        "reworked": sum(s["attempts"] > 1 for s in record["subtasks"]),
        "non_critical": non_critical,
        "judge_cost_usd": record["judge_cost_usd"],
    } | ({"pass": record["pass"]} if "pass" in record else {})


def _defined(per: list[dict], key: str) -> list[float]:
    return [p[key] for p in per if p[key] is not None]


def label_scores(per: list[dict]) -> dict:
    """A label's aggregates. Tool-call ratios are means over tasks (each task counts once);
    "per completed task" means are over the tasks that completed."""
    done = [p for p in per if p["completed"]]
    reviewed = [s for p in per for s in p["review_scores"]]
    subtasks = sum(p["subtasks"] for p in per)
    categories = sorted({p["category"] for p in per})
    return {
        "n": len(per),
        "outcomes": dict(Counter(p["outcome"] for p in per)),
        "completed": _rate([p["completed"] for p in per]),
        "success": _rate(_defined(per, "success")),
        "unjudged": sum(p["success"] is None for p in per),
        "by_category": {
            c: _rate([p["success"] for p in per if p["category"] == c and p["success"] is not None])
            for c in categories
        },
        "must_call_recall": _mean(_defined(per, "must_call_recall")),
        "precision": _mean(_defined(per, "precision")),
        "error_rate": _mean(_defined(per, "error_rate")),
        "calls_per_task": _mean([p["n_calls"] for p in per]),
        "forbidden_calls": sum(p["forbidden_calls"] for p in per),
        "tasks_with_forbidden_calls": sum(p["forbidden_calls"] > 0 for p in per),
        "cost_total": sum(p["cost_usd"] for p in per),
        "cost_per_task": _mean([p["cost_usd"] for p in per]),
        "cost_per_completed_task": _mean([p["cost_usd"] for p in done]),
        "wall_clock_per_task": _mean([p["wall_clock_s"] for p in per]),
        "wall_clock_per_completed_task": _mean([p["wall_clock_s"] for p in done]),
        "escalations": sum(p["escalations"] for p in per),
        "tasks_escalated": sum(p["escalations"] > 0 for p in per),
        "approvals": sum(p["approvals"] for p in per),
        "review_score_mean": _mean(reviewed),
        "reviewed_subtasks": len(reviewed),
        "rework_rate": sum(p["reworked"] for p in per) / subtasks if subtasks else None,
        "subtasks": subtasks,
        "non_critical": _rate([x for p in per for x in p["non_critical"]]),
        "judge_cost": sum(p["judge_cost_usd"] for p in per),
    }


def paired(a: list[dict], b: list[dict]) -> dict:
    """Success on the tasks both labels judged: where they agree and where they don't."""
    left = {p["id"]: p["success"] for p in a if p["success"] is not None}
    right = {p["id"]: p["success"] for p in b if p["success"] is not None}
    both = sorted(left.keys() & right.keys())
    return {
        "n": len(both),
        "both": sum(left[i] and right[i] for i in both),
        "only_first": sorted(i for i in both if left[i] and not right[i]),
        "only_second": sorted(i for i in both if right[i] and not left[i]),
        "neither": sum(not left[i] and not right[i] for i in both),
    }


def passes_of(header: dict, label: str, rows: Sequence[dict]) -> int:
    """How many passes a label ran: what it recorded, and at least the highest pass its
    records hold (1 for records from before passes)."""
    seen = max((r.get("pass", 1) for r in rows), default=1)
    return max(header["labels"][label].get("repeat", 1), seen)


def task_results(rows: Sequence[dict], per: Sequence[dict], passes: int) -> list[dict]:
    """Each task's success in each pass (``rows`` and their ``task_scores``, one label),
    in task order. "every" is whether it succeeded in every pass, "any" in at least one;
    both are None when some pass has no result (no record, or a completed run the judge
    never saw), so the two are always over the same tasks."""
    tasks: dict[str, dict] = {}
    for record, p in zip(rows, per, strict=True):
        task = tasks.setdefault(
            record["id"],
            {
                "id": record["id"],
                "category": record["category"],
                "held_out": bool(record["task"].get("held_out", False)),
                "results": [None] * passes,
            },
        )
        task["results"][record.get("pass", 1) - 1] = p["success"]
    out = []
    for task in sorted(tasks.values(), key=lambda t: t["id"]):
        results = task["results"]
        known = None not in results
        every = all(results) if known else None
        out.append(task | {"every": every, "any": any(results) if known else None})
    return out


def split_scores(tasks: Sequence[dict], passes: int) -> dict:
    """Success over a set of tasks, counted in tasks: in every run, in at least one, and in
    each pass (over the tasks that pass has a result for), each with a Wilson interval.
    ``varied`` lists the tasks whose result changed between passes; ``incomplete`` those
    left out of the first two for want of a result in some pass."""
    known = [t for t in tasks if t["every"] is not None]
    return {
        "tasks": len(tasks),
        "every": _rate([t["every"] for t in known]),
        "any": _rate([t["any"] for t in known]),
        "by_pass": [
            _rate([t["results"][i] for t in tasks if t["results"][i] is not None])
            for i in range(passes)
        ],
        "varied": [t["id"] for t in known if t["every"] != t["any"]],
        "incomplete": [t["id"] for t in tasks if t["every"] is None],
    }


def across_passes(tasks: list[dict], passes: int) -> dict:
    """A label's tasks across its passes: each task's results, and success over the dev
    tasks and the held-out ones apart, and over both when there are both. Held-out tasks
    are never used to change the agent, so a gap between the two measures how much the
    agent was fitted to the dev tasks."""
    groups = {
        "dev": [t for t in tasks if not t["held_out"]],
        "held_out": [t for t in tasks if t["held_out"]],
    }
    splits = {name: split_scores(group, passes) for name, group in groups.items() if group}
    if len(splits) == 2:
        splits["all"] = split_scores(tasks, passes)
    return {"passes": passes, "tasks": tasks, "splits": splits}


def baseline_scores(
    baseline: list[dict], after: dict[str, list[dict]], passes: dict[str, int]
) -> dict:
    """Each label's tasks (``task_results``) beside an earlier run's under the same label.

    A task's result before is its success in the baseline (in every pass, if the baseline
    ran more than one). Over the tasks both runs have a result for: success before, in
    each pass after, in every run and in at least one, and per pass an exact McNemar test
    against before, which pairs the two results of each task (the tasks that passed only
    before, only after, and the p-value). Each pass is one run, as the baseline's is, so
    it is the pass that is tested: success in every run of several is stricter than in
    one, and success in at least one more lenient.
    """
    header, rows = baseline[0], baseline[1:]
    scored = score_records(baseline)
    out: dict = {"run_id": header["run_id"], "scoring": scored.get("scoring", [1]), "labels": {}}
    for label, tasks in after.items():
        if label not in header["labels"]:
            continue
        mine = [r for r in rows if r["label"] == label]
        ran = task_results(mine, scored["tasks"][label], passes_of(header, label, mine))
        before = {t["id"]: t["every"] for t in ran}
        both = [t for t in tasks if t["every"] is not None and before.get(t["id"]) is not None]
        was = [before[t["id"]] for t in both]
        paired_passes = []
        for i in range(passes[label]):
            now = [t["results"][i] for t in both]
            test = metrics.mcnemar_exact(was, now) if both else None
            paired_passes.append(
                {
                    "pass": i + 1,
                    "only_before": [
                        t["id"] for t, w, n in zip(both, was, now, strict=True) if w and not n
                    ],
                    "only_after": [
                        t["id"] for t, w, n in zip(both, was, now, strict=True) if n and not w
                    ],
                    "p_value": None if test is None else test.p_value,
                }
            )
        out["labels"][label] = {
            "collected": header["labels"][label]["collected"],
            "before": {t["id"]: before[t["id"]] for t in tasks if t["id"] in before},
            "n": len(both),
            "success_before": _rate(was),
            "by_pass": [_rate([t["results"][i] for t in both]) for i in range(passes[label])],
            "every": _rate([t["every"] for t in both]),
            "any": _rate([t["any"] for t in both]),
            "paired": paired_passes,
            "not_in_baseline": [t["id"] for t in tasks if t["id"] not in before],
        }
    return out


GRADER_KINDS = ("person", "model")
SIDES = (("pass", True), ("fail", False))


def _graders(grades: Sequence[dict]) -> dict[str, dict]:
    """Each grader's name, kind and latest grade of each verdict, in the order the grades
    first name them. A grade without ``grader`` is a person's, as the grading tool
    writes it; ``grader_kind`` is "person" (the default) or "model"."""
    graders: dict[str, dict] = {}
    for g in grades:
        name, kind = g.get("grader", "person"), g.get("grader_kind", "person")
        if kind not in GRADER_KINDS:
            raise ValueError(f"grader {name!r}: grader_kind must be one of {GRADER_KINDS}")
        grader = graders.setdefault(name, {"kind": kind, "grades": {}})
        if grader["kind"] != kind:
            raise ValueError(f"grader {name!r} is graded as both {grader['kind']} and {kind}")
        grader["grades"][(g["agent_task_id"], g["criterion"])] = g
    return graders


def judge_agreement(rows: Sequence[dict], grades: Sequence[dict]) -> dict:
    """The task judge's criterion verdicts against blind grades of the same outputs, each
    grader's apart: a person's (``python -m dataset.grade --kind tasks``) or a model
    grader's, named by its grades' ``grader`` and ``grader_kind``.

    A grade joins the verdict on its criterion in the task run it was given for
    (``agent_task_id``: a run's outputs never change); a grader's latest grade of a
    verdict wins. A criterion the scoring rules decided without the judge has no verdict
    of the judge's to check, so it is left out. Raw agreement has a Wilson interval; kappa
    is Cohen's (``metrics.cohens_kappa``). The confusion counts read judge by grader. Two
    or more graders are also compared with each other, pair by pair, on the verdicts both
    graded.
    """
    verdicts: list[tuple[dict, dict]] = []
    for r in rows:
        if not r["criteria"]:
            continue
        decided = {c.id for c in decided_criteria(AgentTask.model_validate(r["task"]), r)}
        verdicts += [(r, c) for c in r["criteria"] if c["id"] not in decided]
    out: dict = {"graders": [], "between": []}
    joined: dict[str, dict[tuple[str, str], bool]] = {}
    for name, grader in _graders(grades).items():
        pairs = [
            (r, c, g)
            for r, c in verdicts
            if (g := grader["grades"].get((r["agent_task_id"], c["id"]))) is not None
        ]
        joined[name] = {(r["agent_task_id"], c["id"]): g["passed"] for r, c, g in pairs}
        both = [(c["passed"], g["passed"]) for _, c, g in pairs]
        tally = Counter(both)
        disagreements = [
            {
                "label": r["label"],
                "pass": r.get("pass", 1),
                "id": r["id"],
                "criterion": c["id"],
                "category": r["category"],
                "judge_pass": c["passed"],
                "grader_pass": g["passed"],
                "note": g.get("note", ""),
            }
            for r, c, g in pairs
            if c["passed"] != g["passed"]
        ]
        disagreements.sort(key=lambda d: (d["label"], d["pass"], d["id"], d["criterion"]))
        out["graders"].append(
            {
                "grader": name,
                "kind": grader["kind"],
                "n": len(pairs),
                "agreement": _rate([j == p for j, p in both]),
                "kappa": metrics.cohens_kappa(*zip(*both, strict=True)) if pairs else None,
                "confusion": {
                    f"judge_{j}": {f"grader_{p}": tally[(jv, pv)] for p, pv in SIDES}
                    for j, jv in SIDES
                },
                "disagreements": disagreements,
            }
        )
    for a, b in itertools.combinations(joined, 2):
        common = [k for k in joined[a] if k in joined[b]]
        first, second = [joined[a][k] for k in common], [joined[b][k] for k in common]
        out["between"].append(
            {
                "graders": [a, b],
                "n": len(common),
                "agreement": _rate([x == y for x, y in zip(first, second, strict=True)]),
                "kappa": metrics.cohens_kappa(first, second) if common else None,
            }
        )
    return out


def score_records(
    records: list[dict],
    *,
    grades: Sequence[dict] = (),
    baseline: list[dict] | None = None,
) -> dict:
    """Every number of the report, from the records alone (and the grades and baseline
    records, when given). What a published single-pass run's report holds is unchanged:
    results across passes appear only for a run of several passes, with held-out tasks
    or with a baseline, and judge agreement only for records scored under version 3, the
    version blind grading is for."""
    header, rows = records[0], records[1:]
    by_label = {label: [r for r in rows if r["label"] == label] for label in header["labels"]}
    per = {label: [task_scores(r) for r in mine] for label, mine in by_label.items()}
    scores: dict = {
        "labels": {label: label_scores(p) for label, p in per.items()},
        "tasks": per,
        "cross_vs_same": None,
    }
    # Only records stamped with a version name one, so version 1 records score as published.
    if versions := sorted({r["scoring"] for r in rows if "scoring" in r}):
        scores["scoring"] = versions
    if "cross" in per and "same" in per:
        scores["cross_vs_same"] = paired(per["cross"], per["same"])
    passes = {label: passes_of(header, label, mine) for label, mine in by_label.items()}
    results = {label: task_results(by_label[label], per[label], passes[label]) for label in per}
    held_out = any(t["held_out"] for tasks in results.values() for t in tasks)
    if max(passes.values(), default=1) > 1 or held_out or baseline:
        scores["across_passes"] = {
            label: across_passes(tasks, passes[label]) for label, tasks in results.items()
        }
    if baseline:
        scores["baseline"] = baseline_scores(baseline, results, passes)
    if any(scoring_version(r) >= ISOLATED_JUDGE for r in rows):
        scores["agreement"] = judge_agreement(rows, grades)
    return scores


# --- diagnose -----------------------------------------------------------------------


def _share(share: Share | None) -> dict | None:
    return None if share is None else {"k": share.k, "n": share.n}


def task_diagnostics(record: dict, budgets: dict[str, int] | None = None) -> dict:
    """One task run's diagnostics (``metrics``' agent diagnostics), JSON-ready. Shares are
    ``{"k", "n"}``; None marks what the record doesn't hold. Critical criteria are counted
    for a run the judge saw, which only a completed run is. ``budgets`` are the tools'
    result budgets from the label's ``/config`` (None for a run from before it had them)."""
    task = AgentTask.model_validate(record["task"])
    calls = [ToolCall.model_validate(c) for c in record["calls"]]
    plan = None
    if record.get("plan") is not None:
        plan = [PlannedSubtask.model_validate(s) for s in record["plan"]]
    verdict = _verdict(record)
    by_tool = {}
    for tool in sorted({c.tool_name for c in calls}):
        mine = [c for c in calls if c.tool_name == tool]
        by_tool[tool] = {
            "calls": len(mine),
            "rate_limited": metrics.rate_limited_share(mine).k,
            "over_budget": _share(metrics.cut_result_share(mine, budgets)),
            "budget_chars": metrics.result_budget(tool, budgets),
        }
    return {
        "id": record["id"],
        "label": record["label"],
        "pass": record.get("pass", 1),
        "outcome": record["outcome"],
        "plan_size": metrics.plan_size(plan),
        "specialists": None if plan is None else [s.specialist for s in plan],
        "starts_with_research": metrics.starts_with_research(plan),
        "toolless_completed": _share(metrics.toolless_completed(record["subtasks"], calls)),
        "repeats": _share(metrics.repeat_call_share(calls)),
        "rate_limited": _share(metrics.rate_limited_share(calls)),
        "over_budget": _share(metrics.cut_result_share(calls, budgets)),
        "critical": None if verdict is None else _share(metrics.critical_pass_share(verdict, task)),
        "files": metrics.artifact_at_path(calls, task),
        "by_tool": by_tool,
    }


def _total(shares: Sequence[dict | None]) -> dict | None:
    """Shares added up over runs (k and n summed); None when no run has the share."""
    known = [s for s in shares if s is not None]
    if not known:
        return None
    return {"k": sum(s["k"] for s in known), "n": sum(s["n"] for s in known)}


def label_diagnostics(per: Sequence[dict]) -> dict:
    """Diagnostics added up over runs: every share is the sum of the runs' counts, so a
    run with many calls weighs more than one with few (unlike the report's tool-call
    ratios, which are means over tasks)."""
    sizes = [p["plan_size"] for p in per if p["plan_size"] is not None]
    research = [p["starts_with_research"] for p in per if p["starts_with_research"] is not None]
    files = [ok for p in per for ok in p["files"].values()]
    by_tool: dict[str, dict] = {}
    for tool in sorted({t for p in per for t in p["by_tool"]}):
        rows = [p["by_tool"][tool] for p in per if tool in p["by_tool"]]
        by_tool[tool] = {
            "calls": sum(r["calls"] for r in rows),
            "rate_limited": sum(r["rate_limited"] for r in rows),
            "over_budget": _total([r["over_budget"] for r in rows]),
            # each budget the tool's calls were measured against (labels' configs can differ)
            "budget_chars": sorted({r["budget_chars"] for r in rows}),
        }
    return {
        "runs": len(per),
        "plan_size": {
            "mean": _mean(sizes),
            "min": min(sizes, default=None),
            "max": max(sizes, default=None),
        },
        "starts_with_research": {"k": sum(research), "n": len(research)} if research else None,
        "toolless_completed": _total([p["toolless_completed"] for p in per]),
        "repeats": _total([p["repeats"] for p in per]),
        "rate_limited": _total([p["rate_limited"] for p in per]),
        "over_budget": _total([p["over_budget"] for p in per]),
        "critical": _total([p["critical"] for p in per]),
        "files": {"k": sum(files), "n": len(files)} if files else None,
        "completed_without_file": sorted(
            f"{p['label']} {p['id']}" + (f" pass {p['pass']}" if p.get("pass", 1) > 1 else "")
            for p in per
            if p["outcome"] == "completed" and not all(p["files"].values())
        ),
        "by_tool": by_tool,
    }


def diagnose_records(records: list[dict]) -> dict:
    """Every run's diagnostics, each label's totals, and the totals over all labels."""
    header, rows = records[0], records[1:]
    per = {
        label: [
            task_diagnostics(r, held["config"].get("result_budget_chars"))
            for r in rows
            if r["label"] == label
        ]
        for label, held in header["labels"].items()
    }
    every = [p for runs in per.values() for p in runs]
    return {
        "run_id": header["run_id"],
        "default_result_budget_chars": metrics.RESULT_BUDGET_CHARS,
        "labels": {label: label_diagnostics(runs) for label, runs in per.items()},
        "all": label_diagnostics(every),
        "tasks": per,
    }


# --- CLI ----------------------------------------------------------------------------


def _make_judge(kind: str, budget: Budget) -> Any:
    if kind == "fake":
        from judge_fake import FakeJudge

        return FakeJudge()
    from judge import Judge

    return Judge.from_env(budget=budget)


def main(
    argv: Sequence[str] | None = None,
    *,
    agent_client: httpx.Client | None = None,
    judge: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent_eval", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run tasks through the agent into runs/<id>/")
    run.add_argument("--tasks", type=Path, default=Path("tasks/agent_tasks.jsonl"))
    run.add_argument("--label", choices=LABELS, required=True)
    run.add_argument("--agent", metavar="URL", help="the agent API (default: $AGENT_URL)")
    run.add_argument("--run-id", required=True)
    run.add_argument("--runs", type=Path, default=Path("runs"))
    run.add_argument("--ids", help="only these task ids, comma-separated (a pilot)")
    run.add_argument(
        "--include-held-out",
        action="store_true",
        help="also run tasks marked held_out; without it they are left out, and naming one"
        " in --ids is an error",
    )
    run.add_argument(
        "--max-cost-usd", type=float, required=True, help="the agent's and judge's spend"
    )
    run.add_argument(
        "--task-reserve-usd",
        type=float,
        default=TASK_RESERVE_USD,
        help=f"held against the cap before each task (default {TASK_RESERVE_USD}; 0 on MOCK_LLM)",
    )
    run.add_argument(
        "--judge",
        choices=["env", "fake"],
        default="env",
        help="env: JUDGE_PROVIDER/JUDGE_MODEL (default claude-haiku-4-5); fake: scripted, $0",
    )
    run.add_argument("--allow-same-provider-judge", action="store_true")
    run.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="run every task N times, pass by pass: each task once before the next pass",
    )
    score = sub.add_parser("score", help="score a run or a records file; never calls anything")
    source = score.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id")
    source.add_argument("--records", type=Path, help="an agent-records.jsonl written by score")
    score.add_argument("--runs", type=Path, default=Path("runs"))
    score.add_argument(
        "--out", type=Path, help="report directory (default: runs/<id>/report, or the records' own)"
    )
    score.add_argument(
        "--scoring",
        type=int,
        choices=range(1, SCORING_VERSION + 1),
        help="score every record under these rules, not the ones it was collected under",
    )
    score.add_argument(
        "--baseline",
        type=Path,
        help="an earlier run's agent-records.jsonl to compare with, task by task",
    )
    score.add_argument(
        "--grades",
        type=Path,
        default=Path("golden/task_grades.jsonl"),
        help="blind grades of task-judge verdicts, a person's (python -m dataset.grade --kind"
        " tasks) or model graders' (grader, grader_kind), for the judge's agreement under"
        " scoring version 3",
    )
    diagnose = sub.add_parser(
        "diagnose",
        help="write diagnostics.md and diagnostics.json into runs/<id>/; never calls anything",
    )
    diagnose.add_argument("--run-id", required=True)
    diagnose.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    if args.command == "diagnose":
        run_dir = args.runs / args.run_id
        if not (run_dir / "agent-run.json").is_file():
            parser.error(f"{run_dir} holds no agent run (agent-run.json)")
        records = build_records(run_dir)
        written = report.write_diagnostics(diagnose_records(records), run_dir)
        print("\n".join(f"wrote {path}" for path in written))
        return 0

    if args.command == "run":
        if args.repeat < 1:
            parser.error("--repeat must be at least 1")
        load_env(Path(".env"))
        url = args.agent or os.environ.get("AGENT_URL")
        if not url and agent_client is None:
            parser.error("--agent or AGENT_URL is required")
        tasks = load_tasks(args.tasks)
        if args.ids:
            wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
            if unknown := wanted - {t.id for t in tasks}:
                parser.error(f"not in {args.tasks}: {sorted(unknown)}")
            tasks = [t for t in tasks if t.id in wanted]
        held = [t.id for t in tasks if t.held_out]
        if held and not args.include_held_out:
            if args.ids:
                parser.error(f"held out: {held}; only --include-held-out runs them")
            tasks = [t for t in tasks if not t.held_out]
            print(f"left out {len(held)} held-out tasks (--include-held-out runs them)")
            if not tasks:
                parser.error(f"every task in {args.tasks} is held out")
        users = {t.id: user_id(args.run_id, args.label, t.id, args.repeat) for t in tasks}
        if too_long := sorted(i for i, u in users.items() if len(u) > MAX_USER_ID):
            parser.error(f"--run-id is too long: user ids for {too_long} pass {MAX_USER_ID} chars")
        run_dir = args.runs / args.run_id
        budget = Budget(args.max_cost_usd)
        with agent_client or httpx.Client(base_url=url, timeout=30) as agent:
            config = open_label(
                agent,
                run_dir,
                args.label,
                args.tasks,
                reserve=args.task_reserve_usd,
                repeat=args.repeat,
            )
            needs_rag = any(
                tool.startswith("rag_") for t in tasks for e in t.must_call for tool in e.tools
            )
            if needs_rag and not config["mcp_rag"]:
                raise SystemExit("the tasks need the rag_* tools, but the agent has no MCP_RAG_URL")
            judge = judge or _make_judge(args.judge, budget)
            check_judge(judge, config, args.allow_same_provider_judge)
            mock = config["mock_llm"]
            reserve = 0.0 if mock else args.task_reserve_usd
            return run_label(
                agent,
                judge,
                budget,
                tasks,
                args.label,
                run_dir,
                reserve=reserve,
                repeat=args.repeat,
                notional=mock,
                sleep=sleep,
                clock=clock,
            )

    def agent_records(path: Path) -> list[dict]:
        records = read_jsonl(path)
        if not records or records[0].get("record") != "run" or "labels" not in records[0]:
            parser.error(f"{path} isn't an agent records file written by score")
        return records

    baseline = agent_records(args.baseline) if args.baseline else None
    if args.records:
        records = agent_records(args.records)
        out = args.out or args.records.parent
    else:
        records = build_records(args.runs / args.run_id)
        out = args.out or args.runs / args.run_id / "report"
    if args.scoring:
        older = sorted({v for r in records[1:] if (v := scoring_version(r)) < ISOLATED_JUDGE})
        if args.scoring >= ISOLATED_JUDGE and older:
            parser.error(
                f"--scoring {args.scoring} can't score records collected under version "
                f"{', '.join(map(str, older))}: from version {ISOLATED_JUDGE} on, what the "
                "judge is shown is decided when the run is judged, so run and judge the "
                "tasks again"
            )
        records = [records[0], *({**r, "scoring": args.scoring} for r in records[1:])]
    scores = score_records(records, grades=read_jsonl(args.grades), baseline=baseline)
    written = report.write_agent(records, scores, out, with_records=not args.records)
    print("\n".join(f"wrote {path}" for path in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
