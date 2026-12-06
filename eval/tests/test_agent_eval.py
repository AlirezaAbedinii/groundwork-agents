"""The agent evaluation end to end, against a fake agent API and a scripted judge.

The fake answers the endpoints the harness uses over ``httpx.MockTransport``: tasks step
through scripted statuses on each poll (an ``awaiting_approval`` step waits until its
approval is resolved), and each has its own invocation log, subtasks and costs. A fake
clock advances only when the harness sleeps, so polling and timeouts take no time.
Every number below is worked out in a comment.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
import httpx
import httpx2  # the Anthropic SDK's fork of httpx
import pytest

import agent_eval
import metrics
import report
from budget import Budget, BudgetExceeded
from judge import Judge
from judge_fake import FakeJudge
from llm import LLMError
from schemas import AgentTask, CriterionVerdict, TaskVerdict

CONFIG = {
    "models": {
        "supervisor": "openai:gpt-4o",
        "specialist": "openai:gpt-4o-mini",
        "reviewer": "anthropic:claude-sonnet-5",
        "memory": "openai:gpt-4o-mini",
    },
    "reviewer_provider": "cross",
    "mcp_rag": True,
    "mock_llm": False,
    "run_mode": "inline",
    "max_task_llm_calls": 60,
    "max_task_cost_usd": 0.25,  # the default reserve
    "result_budget_chars": {"rag_ask": 4000, "rag_search": 4000, "web_search": 2000},
}
DOCS = {"tool": ["rag_search", "rag_ask"]}
TASKS = [
    {
        "id": "t01",
        "request": "Using the team's documentation, write notes.md about the cache",
        "category": "docs",
        "must_call": [DOCS, {"tool": "file_write", "args": {"path": "notes.md"}}],
        "may_call": ["rag_list_sources", "file_read"],
        "forbidden": ["api_call"],
        "rubric": [
            {"id": "c1", "description": "`notes.md` names UV_CACHE_DIR.", "critical": True},
            {"id": "c2", "description": "`notes.md` says how to prune.", "critical": False},
        ],
    },
    {
        "id": "t02",
        "request": "From the demo database, rank the databases by stars",
        "category": "data",
        "must_call": [{"tool": "db_query"}],
        "may_call": ["code_exec"],
        "forbidden": ["api_call"],
        "rubric": [{"id": "c1", "description": "The answer ranks qdrant first.", "critical": True}],
    },
    {
        "id": "t03",
        "request": "From the demo database, sum the stars",
        "category": "data",
        "must_call": [{"tool": "db_query"}],
        "may_call": [],
        "forbidden": ["api_call"],
        "rubric": [{"id": "c1", "description": "The answer gives 58,000.", "critical": True}],
    },
]


def call(tool, specialist, status="success", output=None, sid="s1", **arguments) -> dict:
    return {
        "created_at": "2026-10-13T10:00:00+00:00",
        "subtask_sid": sid,
        "specialist": specialist,
        "tool_name": tool,
        "status": status,
        "arguments": arguments,
        "output": output,
        "error": None if status == "success" else "boom",
        "latency_ms": 5.0,
        "sensitive": False,
    }


def subtask(sid, specialist, attempts=1, review_score=None, output="done") -> dict:
    return {
        "sid": sid,
        "description": f"subtask {sid}",
        "specialist": specialist,
        "depends_on": [],
        "status": "completed",
        "attempts": attempts,
        "output": output,
        "review_score": review_score,
        "review_feedback": None,
        "error": None,
    }


@dataclass
class Script:
    statuses: list[str]  # one per poll; "awaiting_approval" holds until its approval is resolved
    final_output: str | None = "done"
    calls: list[dict] = field(default_factory=list)
    subtasks: list[dict] = field(default_factory=list)
    llm_usd: float = 0.0
    wall_clock_s: float = 10.0
    escalations: int = 0
    plan: dict | None = None  # the supervisor's plan, as GET /tasks/{id} returns it
    # (LLM calls, LLM spend) on each costs poll in turn, the last repeating: a late call
    # is the memory step. Empty: 3 calls and llm_usd on every poll.
    cost_polls: list[tuple[int, float]] = field(default_factory=list)
    # the trace poll (from 1) that first holds the deliver span; None: it never appears
    deliver_at: int | None = 1


def planned(sid, specialist, depends_on=(), description=None) -> dict:
    return {
        "id": sid,
        "description": description or f"subtask {sid}",
        "specialist": specialist,
        "required_inputs": [],
        "expected_output_format": "text",
        "estimated_complexity": "low",
        "depends_on": list(depends_on),
    }


# t01's web search returns more than the specialist's tool loop shows (2,000 characters)
LONG_RESULT = {"results": "x" * 2100}


def scripts() -> dict[str, Script]:
    t01, t02, t03 = (t["request"] for t in TASKS)
    return {
        t01: Script(
            ["planning", "executing", "completed"],
            final_output="Saved notes.md.",
            calls=[
                call(
                    "rag_ask", "research", output={"content": {"answer": "a", "cost_usd": 0.0004}}
                ),
                call("file_write", "writing", sid="s2", path="notes.md", content="first draft"),
                call("web_search", "research", output=LONG_RESULT, query="uv cache"),
                call(
                    "file_write",
                    "writing",
                    sid="s2",
                    path="notes.md",
                    content="UV_CACHE_DIR moves it.",
                ),
            ],
            plan={
                "task_summary": "notes on the cache",
                "subtasks": [planned("s1", "research"), planned("s2", "writing", ["s1"])],
                "confidence": 0.8,
            },
            subtasks=[
                subtask("s1", "research", review_score=4, output="research note"),
                subtask("s2", "writing", attempts=2, review_score=3, output="Saved notes.md."),
            ],
            llm_usd=0.02,
            wall_clock_s=30.0,
        ),
        t02: Script(
            ["planning", "awaiting_approval", "executing", "completed"],
            final_output="qdrant > chroma > weaviate",
            calls=[
                call("db_query", "analysis", sql="SELECT 1"),
                call("code_exec", "analysis", status="failure", code="print(1)"),
            ],
            subtasks=[subtask("s1", "analysis", review_score=5)],
            plan={"task_summary": "rank", "subtasks": [planned("s1", "analysis")]},
            llm_usd=0.01,
            wall_clock_s=20.0,
            escalations=1,
        ),
        t03: Script(["executing"], final_output=None, llm_usd=0.005, wall_clock_s=601.0),
    }


class FakeAgent:
    """The agent API endpoints the harness calls, driven by one script per request."""

    def __init__(self, scripts: dict[str, Script], config: dict = CONFIG) -> None:
        self.scripts = scripts
        self.config = dict(config)
        self.tasks: dict[str, dict] = {}
        self.approvals: dict[str, dict] = {}
        self.posts: list[dict] = []
        self.resolved: list[str] = []
        self.cost_polls: dict[str, int] = {}
        self.trace_polls: dict[str, int] = {}
        self.requests: list[str] = []  # "GET /path", in order

    def status(self, tid: str) -> str:
        state = self.tasks[tid]
        statuses = state["script"].statuses
        return statuses[min(state["step"], len(statuses) - 1)]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.requests.append(f"{method} {path}")
        if path == "/config":
            return httpx.Response(200, json=self.config)
        if method == "POST" and path == "/tasks":
            body = json.loads(request.content)
            self.posts.append(body)
            tid = f"task-{len(self.tasks) + 1}"
            self.tasks[tid] = {"script": self.scripts[body["request"]], "step": 0, "body": body}
            return httpx.Response(202, json={"task_id": tid, "status": "pending"})
        if path == "/approvals":
            tid = request.url.params["task_id"]
            pending = [
                a
                for a in self.approvals.values()
                if a["task_id"] == tid and a["status"] == "pending"
            ]
            return httpx.Response(200, json={"approvals": pending})
        if method == "POST" and path.startswith("/approvals/"):
            approval = self.approvals[path.split("/")[2]]
            approval["status"] = "resolved"
            self.resolved.append(approval["id"])
            self.tasks[approval["task_id"]]["step"] += 1
            return httpx.Response(200, json={"approval": approval, "resumed": True})
        parts = path.strip("/").split("/")
        if parts[0] == "tasks":
            return httpx.Response(200, json=self.poll(parts[1]))
        if len(parts) == 2:  # GET /traces/{id}: the spans stored so far
            tid = parts[1]
            polled = self.trace_polls[tid] = self.trace_polls.get(tid, 0) + 1
            at = self.tasks[tid]["script"].deliver_at
            names = ["plan", "execute"] + (["deliver"] if at is not None and polled >= at else [])
            spans = [{"name": name, "kind": "node"} for name in names]
            return httpx.Response(200, json={"task_id": tid, "spans": spans})
        tid, what = parts[1], parts[2]
        script = self.tasks[tid]["script"]
        if what == "costs":
            polled = self.cost_polls[tid] = self.cost_polls.get(tid, 0) + 1
            calls, usd = (3, script.llm_usd)
            if script.cost_polls:
                calls, usd = script.cost_polls[min(polled, len(script.cost_polls)) - 1]
            return httpx.Response(
                200,
                json={
                    "task_id": tid,
                    "llm": {"total_calls": calls},
                    "wall_clock_s": script.wall_clock_s,
                    "escalations": script.escalations,
                    "total_usd": usd,
                },
            )
        return httpx.Response(200, json={"task_id": tid, "calls": script.calls})

    def poll(self, tid: str) -> dict:
        state, status = self.tasks[tid], self.status(tid)
        if status == "awaiting_approval":
            aid = f"ap-{tid}-{state['step']}"
            self.approvals.setdefault(aid, {"id": aid, "task_id": tid, "status": "pending"})
        elif state["step"] < len(state["script"].statuses) - 1:
            state["step"] += 1
        script = state["script"]
        return {
            "task_id": tid,
            "request": state["body"]["request"],
            "status": status,
            "plan": script.plan,
            "subtasks": script.subtasks,
            "final_output": script.final_output if status == "completed" else None,
            "error": None,
        }


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def failing_t02(request, outputs, criteria) -> TaskVerdict:
    passed = "rank" not in request  # t02's request asks to rank: its criterion fails
    return TaskVerdict(
        criteria=[CriterionVerdict(id=c.id, reasoning="scripted", passed=passed) for c in criteria]
    )


@pytest.fixture
def tasks_file(tmp_path) -> Path:
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in TASKS), encoding="utf-8")
    return path


def run(tmp_path, tasks_file, fake, *extra, judge=None, label="cross", cap="1.00", run_id="run1"):
    clock = Clock()
    args = ["run", "--tasks", str(tasks_file), "--label", label, "--run-id", run_id]
    args += ["--runs", str(tmp_path / "runs"), "--max-cost-usd", cap, *extra]
    client = httpx.Client(base_url="http://agent.test", transport=httpx.MockTransport(fake))
    return agent_eval.main(
        args,
        agent_client=client,
        judge=judge or FakeJudge(task=failing_t02),
        sleep=clock.sleep,
        clock=clock,
    )


def raw(tmp_path, label="cross", run_id="run1") -> dict[str, dict]:
    path = tmp_path / "runs" / run_id / f"agent-{label}.jsonl"
    return {r["id"]: r for r in agent_eval.read_jsonl(path)}


def score(tmp_path, run_id="run1", *extra) -> dict:
    out = tmp_path / "report"
    args = ["score", "--run-id", run_id, "--runs", str(tmp_path / "runs"), "--out", str(out)]
    # no grades unless a test writes them, whatever golden/ holds
    grades = ["--grades", str(tmp_path / "task_grades.jsonl")]
    agent_eval.main([*args, *grades, *extra])
    return json.loads((out / "agent.json").read_text())


# --- run ----------------------------------------------------------------------------


def test_each_task_runs_under_its_own_user_and_is_recorded(tmp_path, tasks_file):
    fake = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, fake) == 0
    assert [p["user_id"] for p in fake.posts] == [
        "eval-run1-cross-t01",
        "eval-run1-cross-t02",
        "eval-run1-cross-t03",
    ]
    records = raw(tmp_path)
    assert {i: r["outcome"] for i, r in records.items()} == {
        "t01": "completed",
        "t02": "completed",
        "t03": "timeout",
    }
    run_json = json.loads((tmp_path / "runs" / "run1" / "agent-run.json").read_text())
    assert run_json["labels"]["cross"]["config"] == CONFIG
    assert run_json["labels"]["cross"]["tasks"]["file"] == "tasks.jsonl"


def test_pending_approvals_are_approved_and_counted(tmp_path, tasks_file):
    fake = FakeAgent(scripts())
    run(tmp_path, tasks_file, fake)
    assert fake.resolved == ["ap-task-2-1"]  # t02 paused once, at its second status
    assert raw(tmp_path)["t02"]["approvals"] == 1


def test_a_task_that_never_ends_times_out_without_a_judge_call(tmp_path, tasks_file):
    judge = FakeJudge(task=failing_t02)
    run(tmp_path, tasks_file, FakeAgent(scripts()), judge=judge)
    t03 = raw(tmp_path)["t03"]
    assert (t03["outcome"], t03["verdict"]) == ("timeout", None)
    assert [r[1][0] for r in judge.requests] == [TASKS[0]["request"], TASKS[1]["request"]]


def test_approvals_stop_at_the_limit(tmp_path, tasks_file):
    looping = scripts()
    looping[TASKS[1]["request"]].statuses = ["awaiting_approval"] * 7 + ["completed"]
    fake = FakeAgent(looping)
    run(tmp_path, tasks_file, fake)
    t02 = raw(tmp_path)["t02"]
    assert (t02["outcome"], t02["approvals"]) == ("approval_limit", agent_eval.MAX_APPROVALS)
    assert len(fake.resolved) == agent_eval.MAX_APPROVALS


def test_the_judge_sees_the_last_version_of_each_file_and_no_subtask_reports(tmp_path, tasks_file):
    judge = FakeJudge(task=failing_t02)
    run(tmp_path, tasks_file, FakeAgent(scripts()), judge=judge)
    # t01's criteria all name notes.md: that file alone, neither the answer nor a report
    request, shown, criteria = judge.requests[0][1]
    assert shown == '<file path="notes.md">\nUV_CACHE_DIR moves it.\n</file>'
    # t02's criterion names the answer: the final output alone
    assert judge.requests[1][1][1] == "<final_output>\nqdrant > chroma > weaviate\n</final_output>"


def test_cost_is_the_llm_total_plus_every_rag_ask(tmp_path, tasks_file):
    calls = [
        call("rag_ask", "research", output={"content": {"cost_usd": 0.0004}}),
        call("rag_ask", "research", output={"cost_usd": 0.0001}),  # content sent as text
        call("rag_ask", "research", status="failure"),
        call("rag_search", "research", output={"content": {"cost_usd": 9.0}}),  # not an ask
    ]
    # 0.0004 + 0.0001; a failed ask has no output, and search doesn't spend
    assert agent_eval.rag_ask_cost(calls) == pytest.approx(0.0005)
    assert agent_eval.task_cost({"costs": {"total_usd": 0.02}, "calls": calls}) == pytest.approx(
        0.0205
    )


def test_the_cap_holds_each_task_to_a_reserve(tmp_path, tasks_file, capsys):
    # t01 starts (0.25 <= 0.26) and spends 0.0204; t02 would need 0.0204 + 0.25 > 0.26
    fake = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, fake, cap="0.26") == 1
    assert len(fake.posts) == 1
    assert "stopped" in capsys.readouterr().out
    # on MOCK_LLM nothing can spend, so a $0 cap runs everything
    smoke = FakeAgent(scripts(), config=CONFIG | {"mock_llm": True})
    assert run(tmp_path, tasks_file, smoke, label="smoke", cap="0", run_id="run2") == 0
    assert len(smoke.posts) == 3


@pytest.mark.parametrize(
    ("ceiling", "reserve", "message"),
    [
        (0.0, "0.25", "is 0 \\(none\\)"),  # no ceiling: a task can spend without limit
        (0.50, "0.25", "\\(\\$0.50\\) is above the \\$0.25 reserve"),
        (None, "0.25", "reports no max_task_cost_usd"),  # an agent from before the field
        (0.25, "0.25", None),  # at the reserve
        (0.10, "0.25", None),
        (0.50, "0.50", None),
    ],
)
def test_a_real_model_label_needs_a_task_ceiling_within_the_reserve(
    tmp_path, tasks_file, ceiling, reserve, message
):
    config = CONFIG | {"max_task_cost_usd": ceiling}
    if ceiling is None:
        del config["max_task_cost_usd"]
    fake = FakeAgent(scripts(), config=config)
    if message is None:
        assert run(tmp_path, tasks_file, fake, "--task-reserve-usd", reserve) == 0
        assert len(fake.posts) == 3
        return
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, tasks_file, fake, "--task-reserve-usd", reserve)
    assert fake.posts == []
    assert not (tmp_path / "runs" / "run1" / "agent-run.json").exists()  # the label isn't begun


def test_on_mock_llm_the_ceiling_is_not_checked(tmp_path, tasks_file):
    smoke = FakeAgent(scripts(), config=CONFIG | {"mock_llm": True, "max_task_cost_usd": 0.0})
    assert run(tmp_path, tasks_file, smoke, label="smoke", cap="0") == 0


def test_a_timed_out_task_is_charged_at_least_the_reserve(tmp_path, tasks_file, capsys):
    stuck = scripts()
    stuck[TASKS[0]["request"]] = Script(["executing"], final_output=None, llm_usd=0.005)
    fake = FakeAgent(stuck)
    # t01 starts (0.25 <= 0.49) and times out having spent 0.005, but it runs on inside the
    # agent and may reach its ceiling: charged 0.25, t02 would need 0.25 + 0.25 > 0.49
    assert run(tmp_path, tasks_file, fake, cap="0.49") == 1
    assert len(fake.posts) == 1
    assert "$0.250000 of a $0.49 cap" in capsys.readouterr().out
    t01 = raw(tmp_path)["t01"]
    assert (t01["outcome"], t01["costs"]["total_usd"]) == ("timeout", 0.005)  # as measured


def test_the_charge_is_the_cost_unless_a_timed_out_task_spent_less_than_the_reserve():
    def ran(outcome, usd):
        return {"outcome": outcome, "costs": {"total_usd": usd}, "calls": []}

    assert agent_eval.charged_cost(ran("completed", 0.01), 0.25) == 0.01
    assert agent_eval.charged_cost(ran("failed", 0.01), 0.25) == 0.01
    assert agent_eval.charged_cost(ran("timeout", 0.01), 0.25) == 0.25
    assert agent_eval.charged_cost(ran("timeout", 0.30), 0.25) == 0.30


def test_resume_skips_recorded_tasks_and_judges_without_running_again(tmp_path, tasks_file):
    def unavailable(*args):
        raise LLMError("judge down")

    fake = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, fake, judge=FakeJudge(task=unavailable)) == 1
    assert raw(tmp_path)["t01"]["verdict"] is None
    posts = len(fake.posts)
    assert run(tmp_path, tasks_file, fake) == 0
    assert len(fake.posts) == posts  # nothing ran again
    assert raw(tmp_path)["t01"]["verdict"]["criteria"][0]["passed"] is True


@pytest.mark.parametrize(
    ("label", "config", "message"),
    [
        ("same", CONFIG, "needs REVIEWER_PROVIDER=same"),
        ("smoke", CONFIG, "MOCK_LLM=1"),
        ("cross", CONFIG | {"mock_llm": True}, "runs on MOCK_LLM"),
    ],
)
def test_a_label_must_match_the_agent(tmp_path, tasks_file, label, config, message):
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, tasks_file, FakeAgent(scripts(), config=config), label=label)


def test_a_judge_from_the_producers_provider_needs_a_flag(tmp_path, tasks_file):
    judge = FakeJudge(task=failing_t02)
    judge.provider = "openai"
    with pytest.raises(SystemExit, match="allow-same-provider-judge"):
        run(tmp_path, tasks_file, FakeAgent(scripts()), judge=judge)
    assert (
        run(tmp_path, tasks_file, FakeAgent(scripts()), "--allow-same-provider-judge", judge=judge)
        == 0
    )


def test_tasks_that_need_rag_tools_need_an_agent_that_has_them(tmp_path, tasks_file):
    with pytest.raises(SystemExit, match="MCP_RAG_URL"):
        run(tmp_path, tasks_file, FakeAgent(scripts(), config=CONFIG | {"mcp_rag": False}))


def test_a_run_needs_a_cap(tmp_path, tasks_file):
    with pytest.raises(SystemExit) as exc:
        agent_eval.main(["run", "--tasks", str(tasks_file), "--label", "cross", "--run-id", "r"])
    assert exc.value.code == 2


def test_held_out_tasks_run_only_when_the_flag_asks_for_them(tmp_path, capsys):
    path = tmp_path / "held.jsonl"

    def write(tasks: list[dict]) -> None:
        path.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")

    write([TASKS[0] | {"held_out": True}, *TASKS[1:]])
    refused = FakeAgent(scripts())
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, path, refused, "--ids", "t01,t02")
    assert exc.value.code == 2
    assert "held out: ['t01']" in capsys.readouterr().err
    assert refused.posts == []
    # a run without --ids leaves t01 out and says so
    fake = FakeAgent(scripts())
    assert run(tmp_path, path, fake) == 0
    assert [p["user_id"] for p in fake.posts] == ["eval-run1-cross-t02", "eval-run1-cross-t03"]
    assert "left out 1 held-out tasks" in capsys.readouterr().out
    flagged = FakeAgent(scripts())
    run(tmp_path, path, flagged, "--ids", "t01", "--include-held-out", run_id="run2")
    assert [p["user_id"] for p in flagged.posts] == ["eval-run2-cross-t01"]
    write([t | {"held_out": True} for t in TASKS])
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, path, FakeAgent(scripts()), run_id="run3")
    assert exc.value.code == 2
    assert "every task in" in capsys.readouterr().err


# --- score --------------------------------------------------------------------------


def test_scores_per_task_and_label(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    scores = score(tmp_path)["scores"]
    t01, t02, t03 = scores["tasks"]["cross"]
    # t01: rag_ask meets the docs entry and the last file_write meets notes.md (2/2); 3 of 4
    # calls went to named tools (web_search isn't); no errors; $0.02 + $0.0004 of rag_ask
    assert (t01["success"], t01["must_call_recall"], t01["precision"], t01["error_rate"]) == (
        True,
        1.0,
        0.75,
        0.0,
    )
    assert t01["cost_usd"] == pytest.approx(0.0204)
    # t02: completed, but its critical criterion failed; 1 of 2 calls failed
    assert (t02["success"], t02["must_call_recall"], t02["precision"], t02["error_rate"]) == (
        False,
        1.0,
        1.0,
        0.5,
    )
    # t03 timed out: it fails without a verdict; no calls, so recall 0/1 and no ratios
    assert (t03["success"], t03["must_call_recall"], t03["precision"]) == (False, 0.0, None)

    cross = scores["labels"]["cross"]
    assert (cross["success"]["k"], cross["success"]["n"]) == (1, 3)
    assert (cross["completed"]["k"], cross["completed"]["n"]) == (2, 3)
    assert cross["must_call_recall"] == pytest.approx(2 / 3)  # (1 + 1 + 0) / 3
    assert cross["precision"] == pytest.approx(0.875)  # (0.75 + 1.0) / 2: t03 has none
    assert cross["error_rate"] == pytest.approx(0.25)  # (0 + 0.5) / 2
    assert cross["calls_per_task"] == pytest.approx(2.0)  # (4 + 2 + 0) / 3
    assert cross["cost_total"] == pytest.approx(0.0354)  # 0.0204 + 0.01 + 0.005
    assert cross["cost_per_task"] == pytest.approx(0.0118)  # 0.0354 / 3
    assert cross["cost_per_completed_task"] == pytest.approx(0.0152)  # (0.0204 + 0.01) / 2
    assert cross["wall_clock_per_task"] == pytest.approx(217.0)  # (30 + 20 + 601) / 3
    assert cross["wall_clock_per_completed_task"] == pytest.approx(25.0)  # (30 + 20) / 2
    assert (cross["escalations"], cross["tasks_escalated"], cross["approvals"]) == (1, 1, 1)
    assert cross["review_score_mean"] == pytest.approx(4.0)  # (4 + 3 + 5) / 3
    assert cross["rework_rate"] == pytest.approx(1 / 3)  # t01's s2 of 3 subtasks
    assert (cross["non_critical"]["k"], cross["non_critical"]["n"]) == (1, 1)  # t01's c2
    assert cross["by_category"]["docs"]["k"] == 1 and cross["by_category"]["data"]["k"] == 0
    assert cross["outcomes"] == {"completed": 2, "timeout": 1}


def test_cross_vs_same_pairs_the_tasks(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))

    def all_pass(request, outputs, criteria) -> TaskVerdict:
        return TaskVerdict(
            criteria=[CriterionVerdict(id=c.id, reasoning="", passed=True) for c in criteria]
        )

    same = FakeAgent(scripts(), config=CONFIG | {"reviewer_provider": "same"})
    run(tmp_path, tasks_file, same, label="same", judge=FakeJudge(task=all_pass))
    report = score(tmp_path)
    # t01 passes under both, t02 only under same, t03 times out under both
    assert report["scores"]["cross_vs_same"] == {
        "n": 3,
        "both": 1,
        "neither": 1,
        "only_first": [],
        "only_second": ["t02"],
    }
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "|  | cross | same |" in md and "## Cross vs same reviewer" in md
    for row in (
        "task success",
        "tool-call must-call recall",
        "cost per task",
        "wall-clock per task",
    ):
        assert f"| {row} |" in md


def test_records_cut_long_arguments_and_keep_the_task(tmp_path, tasks_file):
    long = scripts()
    long[TASKS[0]["request"]].calls[3]["arguments"]["content"] = "x" * 500
    run(tmp_path, tasks_file, FakeAgent(long))
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    header, t01 = records[0], records[1]
    assert header["labels"]["cross"]["unjudged"] == 0
    assert t01["task"]["id"] == "t01" and t01["rag_usd"] == pytest.approx(0.0004)
    assert t01["calls"][3]["arguments"]["content"] == "x" * 200 + "… (500 chars)"
    assert t01["calls"][3]["arguments"]["path"] == "notes.md"


def test_score_from_records_reproduces_score_from_the_run(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    score(tmp_path)
    first = tmp_path / "report"
    again = tmp_path / "again"
    agent_eval.main(["score", "--records", str(first / "agent-records.jsonl"), "--out", str(again)])
    for name in ("agent.md", "agent.json"):
        assert (again / name).read_bytes() == (first / name).read_bytes()


# --- diagnose -----------------------------------------------------------------------

NEW_CALL_FIELDS = ("sid", "exit_code", "result_chars")


def test_exit_code_is_kept_for_a_code_exec_run_only():
    ran = call("code_exec", "code", output={"stdout": "", "stderr": "", "exit_code": 1})
    assert agent_eval._exit_code(ran) == 1
    assert agent_eval._exit_code(ran | {"status": "failure", "output": None}) is None
    assert agent_eval._exit_code(ran | {"tool_name": "db_query"}) is None  # not a code run
    assert agent_eval._exit_code(ran | {"output": {"exit_code": True}}) is None  # not a status
    assert agent_eval._exit_code(ran | {"output": {"stdout": "1"}}) is None  # none reported


def test_result_chars_is_the_serialized_output_length_of_a_successful_call():
    ok = call("db_query", "analysis", output={"rows": [[1, "é"]]})
    # json.dumps escapes non-ASCII, as the tool loop does: {"rows": [[1, "\u00e9"]]}
    assert agent_eval._result_chars(ok) == len('{"rows": [[1, "\\u00e9"]]}') == 25
    assert agent_eval._result_chars(ok | {"status": "rate_limited"}) is None
    assert agent_eval._result_chars(ok | {"output": None}) is None


def test_plan_keeps_each_subtask_in_order_with_a_short_description():
    bundle = {
        "plan": {
            "subtasks": [
                planned("s1", "research", description="d" * 300),
                planned("s2", "writing", ["s1"]),
            ]
        }
    }
    assert agent_eval._plan(bundle) == [
        {"sid": "s1", "specialist": "research", "depends_on": [], "description": "d" * 200},
        {"sid": "s2", "specialist": "writing", "depends_on": ["s1"], "description": "subtask s2"},
    ]
    assert agent_eval._plan({"plan": None}) == agent_eval._plan({}) == []  # never planned


def test_records_keep_each_calls_subtask_and_result_size_and_the_plan(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    t01, t02, t03 = agent_eval.build_records(tmp_path / "runs" / "run1")[1:]
    rag_ask, write, web, _ = t01["calls"]
    assert (rag_ask["sid"], write["sid"], web["sid"]) == ("s1", "s2", "s1")
    assert web["result_chars"] == len(json.dumps(LONG_RESULT)) == 2115
    assert write["result_chars"] is None  # the fake's write returns no output
    assert all(c["exit_code"] is None for c in t01["calls"])  # no code_exec
    assert t02["calls"][1]["exit_code"] is None  # code_exec failed: it never ran
    assert [(s["sid"], s["specialist"], s["depends_on"]) for s in t01["plan"]] == [
        ("s1", "research", []),
        ("s2", "writing", ["s1"]),
    ]
    assert t03["plan"] == []  # timed out before a plan


def test_task_diagnostics(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    t01, t02, t03 = (
        agent_eval.task_diagnostics(r, CONFIG["result_budget_chars"])
        for r in agent_eval.build_records(tmp_path / "runs" / "run1")[1:]
    )
    assert (t01["plan_size"], t01["specialists"], t01["starts_with_research"]) == (
        2,
        ["research", "writing"],
        True,
    )
    # s1 made the rag_ask and web_search calls, s2 the two writes: none is tool-less
    assert t01["toolless_completed"] == {"k": 0, "n": 2}
    assert t01["repeats"] == {"k": 0, "n": 4}  # the second write has other content
    assert t01["rate_limited"] == {"k": 0, "n": 4}
    # results recorded for rag_ask and web_search; only web_search's passes its 2,000
    assert t01["over_budget"] == {"k": 1, "n": 2}
    assert t01["critical"] == {"k": 1, "n": 1}  # c1 passed; c2 isn't critical
    assert t01["files"] == {"notes.md": True}
    assert t01["by_tool"]["web_search"] == {
        "calls": 1,
        "rate_limited": 0,
        "over_budget": {"k": 1, "n": 1},
        "budget_chars": 2000,
    }
    assert t01["by_tool"]["rag_ask"]["budget_chars"] == 4000
    assert t01["by_tool"]["file_write"]["budget_chars"] == 2000  # not named: the default
    assert (t02["starts_with_research"], t02["critical"]) == (False, {"k": 0, "n": 1})
    assert t02["files"] == {}  # t02 requires no file
    # t03 timed out: no plan, no calls, no subtasks, no verdict
    assert (t03["plan_size"], t03["starts_with_research"], t03["critical"]) == (0, False, None)
    assert (t03["toolless_completed"], t03["over_budget"]) == ({"k": 0, "n": 0}, {"k": 0, "n": 0})


def test_label_diagnostics_add_up_the_runs():
    def run_diag(**overrides) -> dict:
        base = {
            "id": "t01",
            "label": "cross",
            "outcome": "completed",
            "plan_size": 4,
            "starts_with_research": True,
            "toolless_completed": {"k": 1, "n": 3},
            "repeats": {"k": 2, "n": 10},
            "rate_limited": {"k": 1, "n": 10},
            "over_budget": {"k": 1, "n": 4},
            "critical": {"k": 1, "n": 2},
            "files": {"a.md": True},
            "by_tool": {
                "rag_search": {
                    "calls": 10,
                    "rate_limited": 1,
                    "over_budget": None,
                    "budget_chars": 4000,
                }
            },
        }
        return base | overrides

    per = [
        run_diag(),
        run_diag(
            id="t02",
            plan_size=6,
            starts_with_research=False,
            repeats={"k": 0, "n": 2},
            critical=None,  # not judged
            files={"b.md": False},
            outcome="approval_limit",
        ),
        run_diag(id="t03", plan_size=None, starts_with_research=None, files={"c.md": False}),
    ]
    # another label's run, from an agent without per-tool budgets
    per[2]["by_tool"]["rag_search"] = per[2]["by_tool"]["rag_search"] | {"budget_chars": 2000}
    totals = agent_eval.label_diagnostics(per)
    assert totals["runs"] == 3
    assert totals["plan_size"] == {"mean": 5.0, "min": 4, "max": 6}  # t03 has no plan
    assert totals["starts_with_research"] == {"k": 1, "n": 2}
    assert totals["toolless_completed"] == {"k": 3, "n": 9}
    assert totals["repeats"] == {"k": 4, "n": 22}  # summed, not averaged: 2 + 0 + 2
    assert totals["critical"] == {"k": 2, "n": 4}  # t02 has no verdict
    assert totals["files"] == {"k": 1, "n": 3}
    assert totals["completed_without_file"] == ["cross t03"]  # t02 didn't complete
    assert totals["by_tool"]["rag_search"] == {
        "calls": 30,
        "rate_limited": 3,
        "over_budget": None,
        "budget_chars": [2000, 4000],
    }
    empty = agent_eval.label_diagnostics([])
    assert (empty["plan_size"]["mean"], empty["repeats"], empty["files"]) == (None, None, None)


def strip_new_fields(records: list[dict]) -> list[dict]:
    """Records as score wrote them before the diagnostics' fields existed."""
    old = [records[0]]
    for r in records[1:]:
        r = {k: v for k, v in r.items() if k != "plan"}
        r["calls"] = [{k: v for k, v in c.items() if k not in NEW_CALL_FIELDS} for c in r["calls"]]
        old.append(r)
    return old


def test_records_without_the_new_fields_still_score_and_diagnose(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    old = strip_new_fields(records)
    assert agent_eval.score_records(old) == agent_eval.score_records(records)
    path = tmp_path / "old" / "agent-records.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
    assert agent_eval.main(["score", "--records", str(path)]) == 0

    diagnostics = agent_eval.diagnose_records(old)
    t01 = diagnostics["tasks"]["cross"][0]
    assert (t01["plan_size"], t01["specialists"], t01["starts_with_research"]) == (None,) * 3
    assert t01["toolless_completed"] is None  # calls can't be put in their subtasks
    assert t01["over_budget"] == {"k": 0, "n": 0}  # no sizes recorded
    assert t01["repeats"] == {"k": 0, "n": 4}  # needs only what was always recorded
    cross = diagnostics["labels"]["cross"]
    assert cross["starts_with_research"] is None
    # only t03, with no calls and no subtasks, can be counted: 0 of 0, printed as n/a
    assert cross["toolless_completed"] == {"k": 0, "n": 0}
    md = report.diagnostics_markdown(diagnostics)
    assert "| completed subtasks with no tool call | n/a | n/a |" in md
    assert "| results longer than their tool's budget | n/a | n/a |" in md


def test_share_text():
    assert report._share_text({"k": 1, "n": 4}) == "1/4 (25 %)"
    assert report._share_text({"k": 0, "n": 0}) == "n/a"
    assert report._share_text(None) == "n/a"


def test_diagnose_writes_into_the_run_directory(tmp_path, tasks_file, capsys):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    same = FakeAgent(scripts(), config=CONFIG | {"reviewer_provider": "same"})
    run(tmp_path, tasks_file, same, label="same")
    run_dir = tmp_path / "runs" / "run1"
    assert agent_eval.main(["diagnose", "--run-id", "run1", "--runs", str(tmp_path / "runs")]) == 0
    assert "diagnostics.md" in capsys.readouterr().out
    saved = json.loads((run_dir / "diagnostics.json").read_text())
    assert saved["run_id"] == "run1" and saved["default_result_budget_chars"] == 2000
    # each label: t01's 4 calls and t02's 2; all labels: twice that
    assert saved["labels"]["cross"]["repeats"] == {"k": 0, "n": 6}
    assert saved["all"]["repeats"] == {"k": 0, "n": 12}
    assert saved["all"]["files"] == {"k": 2, "n": 2}  # t01's notes.md, in each label
    md = (run_dir / "diagnostics.md").read_text()
    assert "|  | cross | same | all |" in md
    assert "| plans that start with research | 1/3 (33 %) | 1/3 (33 %) | 2/6 (33 %) |" in md
    assert "| cross | t01 | completed | R W |" in md
    # diagnosing never touches the run's records or its report
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "agent-cross.jsonl",
        "agent-run.json",
        "agent-same.jsonl",
        "diagnostics.json",
        "diagnostics.md",
    ]


def test_diagnose_measures_each_label_against_its_own_configs_budgets(tmp_path, tasks_file):
    # t01's web_search result is 2,100 characters: within 4,000 under cross's config; the
    # same agent before /config reported budgets measures it against 2,000
    cross = CONFIG | {"result_budget_chars": {"web_search": 4000}}
    old = {k: v for k, v in CONFIG.items() if k != "result_budget_chars"} | {
        "reviewer_provider": "same"
    }
    run(tmp_path, tasks_file, FakeAgent(scripts(), config=cross))
    run(tmp_path, tasks_file, FakeAgent(scripts(), config=old), label="same")
    diagnostics = agent_eval.diagnose_records(agent_eval.build_records(tmp_path / "runs" / "run1"))
    labels = diagnostics["labels"]
    tools = {label: labels[label]["by_tool"]["web_search"] for label in ("cross", "same")}
    assert {label: (t["over_budget"], t["budget_chars"]) for label, t in tools.items()} == {
        "cross": ({"k": 0, "n": 1}, [4000]),
        "same": ({"k": 1, "n": 1}, [2000]),
    }
    md = report.diagnostics_markdown(diagnostics)
    assert "| `web_search` | 2 | 0 | 2,000 / 4,000 | 1/2 (50 %) |" in md


def test_diagnose_needs_a_run(tmp_path):
    with pytest.raises(SystemExit):
        agent_eval.main(["diagnose", "--run-id", "nope", "--runs", str(tmp_path)])


# --- scoring rules ------------------------------------------------------------------


def test_a_completed_tasks_costs_are_read_once_its_trace_holds_the_deliver_span(
    tmp_path, tasks_file
):
    late = scripts()
    # the memory step's call is made, then the deliver span ends: the third trace poll has it
    late[TASKS[0]["request"]].deliver_at = 3
    late[TASKS[0]["request"]].cost_polls = [(4, 0.021)]
    fake = FakeAgent(late)
    run(tmp_path, tasks_file, fake)
    assert (fake.trace_polls["task-1"], fake.cost_polls["task-1"]) == (3, 1)
    last_trace = max(i for i, r in enumerate(fake.requests) if r == "GET /traces/task-1")
    assert fake.requests.index("GET /traces/task-1/costs") > last_trace
    t01 = raw(tmp_path)["t01"]
    assert (t01["costs"]["llm"]["total_calls"], t01["costs"]["total_usd"]) == (4, 0.021)
    # t02's span is there at the first look; t03 timed out, so the count rule decides
    assert (fake.trace_polls["task-2"], fake.cost_polls["task-2"]) == (1, 1)
    assert ("task-3" in fake.trace_polls, fake.cost_polls["task-3"]) == (False, 2)


def test_without_the_deliver_span_costs_are_recorded_once_the_llm_call_count_holds_still(
    tmp_path, tasks_file
):
    late = scripts()
    # the span's export failed, so the trace never holds it; the count rule decides:
    # the memory step's call lands after the first poll; two polls agree on 4 calls
    late[TASKS[0]["request"]].deliver_at = None
    late[TASKS[0]["request"]].cost_polls = [(3, 0.02), (4, 0.021), (4, 0.021)]
    fake = FakeAgent(late)
    run(tmp_path, tasks_file, fake)
    t01 = raw(tmp_path)["t01"]
    assert (t01["costs"]["llm"]["total_calls"], t01["costs"]["total_usd"]) == (4, 0.021)
    # trace polls at 0, 2, ..., 60 s, then the count rule's three
    assert fake.trace_polls["task-1"] == agent_eval.DELIVER_WAIT_S / agent_eval.POLL_S + 1 == 31
    assert fake.cost_polls["task-1"] == 3
    assert fake.cost_polls["task-3"] == 2  # the timeout settled at once: two equal polls


def test_costs_are_recorded_after_ten_seconds_if_the_count_never_settles(tmp_path, tasks_file):
    busy = scripts()
    busy[TASKS[0]["request"]].deliver_at = None
    busy[TASKS[0]["request"]].cost_polls = [(n, n / 100) for n in range(3, 12)]
    fake = FakeAgent(busy)
    run(tmp_path, tasks_file, fake)
    # polls at 0, 2, 4, 6, 8 and 10 s: the sixth is the last and is recorded
    assert fake.cost_polls["task-1"] == 6
    assert raw(tmp_path)["t01"]["costs"]["llm"]["total_calls"] == 8


MIXED_T01 = TASKS[0] | {
    "rubric": [
        *TASKS[0]["rubric"],
        {"id": "c3", "description": "The answer says where notes.md is.", "critical": True},
    ]
}


def tasks_with(tmp_path, *tasks) -> Path:
    path = tmp_path / "custom-tasks.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    return path


def misnamed() -> dict[str, Script]:
    """t01 writes notes.txt where the task asked for notes.md."""
    s = scripts()
    for c in s[TASKS[0]["request"]].calls:
        if c["tool_name"] == "file_write":
            c["arguments"]["path"] = "notes.txt"
    return s


def test_a_misnamed_file_fails_its_criteria_and_the_judge_sees_only_the_rest(tmp_path):
    tasks = tasks_with(tmp_path, MIXED_T01, TASKS[1], TASKS[2])
    judge = FakeJudge(task=failing_t02)
    run(tmp_path, tasks, FakeAgent(misnamed()), judge=judge)
    t01 = raw(tmp_path)["t01"]
    assert t01["scoring"] == agent_eval.SCORING_VERSION == 3
    asked = [args[2] for kind, args in judge.requests if args[0] == TASKS[0]["request"]]
    assert [[c.id for c in criteria] for criteria in asked] == [["c3"]]
    verdicts = {c["id"]: (c["passed"], c["reasoning"]) for c in t01["verdict"]["criteria"]}
    assert verdicts["c1"] == verdicts["c2"] == (False, "the file was not written")
    assert verdicts["c3"][0] is True  # the judge's
    t01_score = score(tmp_path)["scores"]["tasks"]["cross"][0]
    assert t01_score["success"] is False  # c1 is critical


def test_a_missing_file_with_only_file_criteria_needs_no_judge_call(tmp_path, tasks_file):
    gone = scripts()
    request = TASKS[0]["request"]
    gone[request].calls = [c for c in gone[request].calls if c["tool_name"] != "file_write"]
    judge = FakeJudge(task=failing_t02)
    run(tmp_path, tasks_file, FakeAgent(gone), judge=judge)
    assert all(args[0] != request for _, args in judge.requests)
    verdict = raw(tmp_path)["t01"]["verdict"]
    assert verdict["cost_usd"] == 0
    assert [(c["id"], c["passed"]) for c in verdict["criteria"]] == [("c1", False), ("c2", False)]


def test_a_written_file_leaves_its_criteria_to_the_judge(tmp_path, tasks_file):
    judge = FakeJudge(task=failing_t02)
    run(tmp_path, tasks_file, FakeAgent(scripts()), judge=judge)
    asked = [args[2] for _, args in judge.requests if args[0] == TASKS[0]["request"]]
    assert [[c.id for c in criteria] for criteria in asked] == [["c1", "c2"]]


def failed_code_run() -> dict[str, Script]:
    """t02's code run succeeds as a call but exits 1."""
    s = scripts()
    s[TASKS[1]["request"]].calls[1] = call(
        "code_exec", "analysis", output={"stdout": "", "stderr": "boom", "exit_code": 1}, code="1/0"
    )
    return s


def test_a_failed_code_run_is_a_tool_error_under_version_2(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(failed_code_run()))
    t02 = score(tmp_path)["scores"]["tasks"]["cross"][1]
    assert t02["error_rate"] == 0.5  # db_query ran; code_exec exited 1


def as_version_1(records: list[dict]) -> list[dict]:
    """Records as published before the rules were versioned: no "scoring" field."""
    return [records[0], *({k: v for k, v in r.items() if k != "scoring"} for r in records[1:])]


def test_version_1_records_score_by_the_rules_they_were_published_with(tmp_path, tasks_file):
    # Collected under version 1, t01's misnamed file was judged like any output and its
    # criteria passed; t02's failed code run counted as a success.
    def everything_passes(request, outputs, criteria):
        return TaskVerdict(
            criteria=[CriterionVerdict(id=c.id, reasoning="", passed=True) for c in criteria]
        )

    s = misnamed()
    s[TASKS[1]["request"]] = failed_code_run()[TASKS[1]["request"]]
    run(tmp_path, tasks_file, FakeAgent(s), judge=FakeJudge(task=everything_passes))
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    # the version 2 run decided t01's file criteria itself; restore what a version 1
    # judge said, so the records are what a version 1 run would have recorded
    records[1]["criteria"] = [{"id": "c1", "passed": True}, {"id": "c2", "passed": True}]
    path = tmp_path / "v1" / "agent-records.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in as_version_1(records)), "utf-8")

    agent_eval.main(["score", "--records", str(path)])
    v1 = json.loads((path.parent / "agent.json").read_text())["scores"]
    t01, t02 = v1["tasks"]["cross"][:2]
    assert (t01["success"], t02["error_rate"]) == (True, 0.0)
    assert "scoring" not in v1
    assert "Scoring rules version 2" not in (path.parent / "agent.md").read_text()

    out = tmp_path / "v2"
    agent_eval.main(["score", "--records", str(path), "--scoring", "2", "--out", str(out)])
    v2 = json.loads((out / "agent.json").read_text())["scores"]
    t01, t02 = v2["tasks"]["cross"][:2]
    assert (t01["success"], t02["error_rate"]) == (False, 0.5)
    assert t01["non_critical"] == [False]  # c2 is about notes.md too
    assert v2["scoring"] == [2]
    assert "Scoring rules version 2" in (out / "agent.md").read_text()


# --- version 3: each criterion judged on its own subject -----------------------------

# Every kind of subject: the answer, two files the task requires, and the work as a
# whole. Each output is a marker, so what a call was shown can be read off its input.
SUBJECTS_TASK = {
    "id": "t30",
    "request": "Read the build log, write summary.md and errors.txt, and name the slowest step",
    "category": "combined",
    "must_call": [
        {"tool": "file_write", "args": {"path": "summary.md"}},
        {"tool": "file_write", "args": {"path": "errors.txt"}},
    ],
    "may_call": ["file_read"],
    "forbidden": ["api_call"],
    "rubric": [
        {"id": "c1", "description": "The answer names the link step as the slowest."},
        {"id": "c2", "description": "`summary.md` gives the build's total time."},
        {"id": "c3", "description": "`errors.txt` lists both compiler errors."},
        {"id": "c4", "description": "Says which step failed first.", "critical": False},
        {"id": "c5", "description": "`summary.md` names the target.", "critical": False},
    ],
}
MARKERS = ("FINAL-OUTPUT", "SUMMARY-FILE", "ERRORS-FILE", "EXTRA-FILE", "REPORT-S1")


def subjects_script() -> dict[str, Script]:
    return {
        SUBJECTS_TASK["request"]: Script(
            ["executing", "completed"],
            final_output="FINAL-OUTPUT",
            calls=[
                call("file_write", "writing", path="summary.md", content="SUMMARY-FILE"),
                call("file_write", "writing", path="errors.txt", content="ERRORS-FILE"),
                call("file_write", "writing", path="extra.txt", content="EXTRA-FILE"),
            ],
            subtasks=[subtask("s1", "writing", output="REPORT-S1")],
        )
    }


def test_each_subject_is_judged_in_its_own_call_shown_only_that_subject(tmp_path):
    judge = FakeJudge()
    run(tmp_path, tasks_with(tmp_path, SUBJECTS_TASK), FakeAgent(subjects_script()), judge=judge)
    shown = {tuple(c.id for c in criteria): out for _, (_, out, criteria) in judge.requests}
    assert {ids: [m for m in MARKERS if m in out] for ids, out in shown.items()} == {
        ("c1",): ["FINAL-OUTPUT"],  # the answer: no file content
        ("c2", "c5"): ["SUMMARY-FILE"],  # its file and nothing else
        ("c3",): ["ERRORS-FILE"],
        ("c4",): list(MARKERS),  # the work as a whole: everything, as under version 2
    }
    verdict = raw(tmp_path)["t30"]["verdict"]
    assert [c["id"] for c in verdict["criteria"]] == ["c1", "c2", "c5", "c3", "c4"]


def test_a_call_decides_only_the_criteria_it_was_asked_about(tmp_path):
    rubric = AgentTask.model_validate(SUBJECTS_TASK).rubric

    def answers_for_all(request, outputs, criteria) -> TaskVerdict:
        # fails every criterion it wasn't shown the subject of
        return TaskVerdict(
            criteria=[CriterionVerdict(id=c.id, reasoning="", passed=c in criteria) for c in rubric]
        )

    run(
        tmp_path,
        tasks_with(tmp_path, SUBJECTS_TASK),
        FakeAgent(subjects_script()),
        judge=FakeJudge(task=answers_for_all),
    )
    verdict = raw(tmp_path)["t30"]["verdict"]
    assert len(verdict["criteria"]) == 5
    assert all(c["passed"] for c in verdict["criteria"])


# The shape version 3 exists for: the request asks for no file, the run wrote one anyway,
# and the final output points at it instead of stating the result.
POINTER_TASK = {
    "id": "t31",
    "request": "From the demo database, find the team with the most open tickets",
    "category": "data",
    "must_call": [{"tool": "db_query"}],
    "may_call": ["file_write"],
    "forbidden": ["api_call"],
    "rubric": [
        {"id": "c1", "description": "The answer names platform as the team with the most."},
    ],
}


def pointer_script() -> dict[str, Script]:
    return {
        POINTER_TASK["request"]: Script(
            ["executing", "completed"],
            final_output="The open tickets per team are saved in ticket_counts.txt.",
            calls=[
                call("db_query", "analysis", sql="SELECT team, count(*) FROM tickets GROUP BY 1"),
                call("file_write", "analysis", path="ticket_counts.txt", content="platform 12"),
            ],
            subtasks=[subtask("s1", "analysis", output="platform has 12 open tickets")],
        )
    }


def credits_what_it_sees(request, outputs, criteria) -> TaskVerdict:
    """Passes a criterion when its fact is anywhere in what the call shows, whatever the
    criterion is about: a judge that doesn't keep its own rule."""
    passed = "platform" in outputs
    return TaskVerdict(
        criteria=[CriterionVerdict(id=c.id, reasoning="", passed=passed) for c in criteria]
    )


def test_an_answer_that_points_at_a_file_fails_a_criterion_about_the_answer(tmp_path):
    judge = FakeJudge(task=credits_what_it_sees)
    run(tmp_path, tasks_with(tmp_path, POINTER_TASK), FakeAgent(pointer_script()), judge=judge)
    record = raw(tmp_path)["t31"]
    assert record["verdict"]["criteria"][0]["passed"] is False
    assert score(tmp_path)["scores"]["tasks"]["cross"][0]["success"] is False
    # A record collected under version 2 is judged in one call, as version 2 did: shown
    # the file as well, the same judge passes the criterion.
    task = AgentTask.model_validate(POINTER_TASK)
    older, stop = agent_eval._judge(judge, task, record | {"scoring": 2, "verdict": None})
    assert stop is None and len(judge.requests) == 2
    assert older["verdict"]["criteria"][0]["passed"] is True


def anthropic_judge(tmp_path, budget: Budget, reply: dict) -> tuple[Judge, list[dict]]:
    """The real judge and prompts, over a mocked Anthropic transport that sends ``reply``."""
    sent: list[dict] = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=reply)

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    judge = Judge(
        "anthropic", "claude-haiku-4-5", cache_dir=tmp_path / "judge", budget=budget, client=client
    )
    return judge, sent


def verdict_reply(*ids: str, output_tokens: int = 60) -> dict:
    criteria = [{"id": i, "reasoning": "It does.", "passed": True} for i in ids]
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [
            {"type": "tool_use", "id": "t1", "name": "verdict", "input": {"criteria": criteria}}
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 400, "output_tokens": output_tokens},
    }


def test_every_judge_call_is_checked_against_the_budget_and_a_resume_repeats_none(tmp_path):
    task = AgentTask.model_validate(MIXED_T01)  # notes.md (c1, c2), then the answer (c3)
    record = {
        "outcome": "completed",
        "scoring": agent_eval.SCORING_VERSION,
        "calls": [call("file_write", "writing", path="notes.md", content="UV_CACHE_DIR moves it.")],
        "bundle": {"final_output": "Saved notes.md.", "subtasks": []},
        "verdict": None,
    }
    # Each call is checked at its worst case, about $0.011 (the prompt plus 2,048 output
    # tokens at $5 per million). The first costs $0.0106 (400 in, 2,048 out), so a $0.02
    # cap admits it and refuses the second before it is sent.
    first = verdict_reply("c1", "c2", output_tokens=2048)
    judge, sent = anthropic_judge(tmp_path, Budget(0.02), first)
    stopped, stop = agent_eval._judge(judge, task, record)
    assert isinstance(stop, BudgetExceeded)
    assert len(sent) == 1 and stopped["verdict"] is None
    # The resume sends the second call only, the first being cached: the answer's call,
    # shown the final output and none of the file.
    judge, sent = anthropic_judge(tmp_path, Budget(1.0), verdict_reply("c3"))
    judged, stop = agent_eval._judge(judge, task, stopped)
    assert stop is None and len(sent) == 1 and judge.cache_hits == 1
    user = sent[0]["messages"][0]["content"]
    assert "Saved notes.md." in user and "UV_CACHE_DIR moves it." not in user
    verdict = judged["verdict"]
    assert [c["id"] for c in verdict["criteria"]] == ["c1", "c2", "c3"]
    assert verdict["cost_usd"] == pytest.approx(0.0007)  # the second call: 400 in, 60 out
    assert verdict["prompt_version"] == "v3"


def test_scoring_3_refuses_records_collected_under_an_earlier_version(
    tmp_path, tasks_file, capsys
):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    as_version_2 = [records[0], *({**r, "scoring": 2} for r in records[1:])]
    for version, older in (("1", as_version_1(records)), ("2", as_version_2)):
        path = tmp_path / f"v{version}" / "agent-records.jsonl"
        path.parent.mkdir()
        path.write_text("".join(json.dumps(r) + "\n" for r in older), "utf-8")
        with pytest.raises(SystemExit) as exc:
            agent_eval.main(["score", "--records", str(path), "--scoring", "3"])
        assert exc.value.code == 2
        assert f"collected under version {version}:" in capsys.readouterr().err
        assert not (path.parent / "agent.json").exists()
    # records collected under version 3 score under it, and the report says what it means
    out = tmp_path / "v3"
    runs = ["--runs", str(tmp_path / "runs")]
    agent_eval.main(["score", "--run-id", "run1", *runs, "--scoring", "3", "--out", str(out)])
    assert json.loads((out / "agent.json").read_text())["scores"]["scoring"] == [3]
    assert "Scoring rules version 3" in (out / "agent.md").read_text()


# --- repeated runs: passes, results across them, a baseline, the judge's agreement ------


def judge_by_pass(fail_first: set[str]) -> FakeJudge:
    """Fails every criterion of the requests in ``fail_first`` the first time each is
    judged, and passes everything else: a task that fails its first pass only."""
    seen: Counter[str] = Counter()

    def verdict(request, outputs, criteria) -> TaskVerdict:
        seen[request] += 1
        passed = not (request in fail_first and seen[request] == 1)
        return TaskVerdict(
            criteria=[CriterionVerdict(id=c.id, reasoning="", passed=passed) for c in criteria]
        )

    return FakeJudge(task=verdict)


def users(fake: FakeAgent) -> list[str]:
    return [p["user_id"] for p in fake.posts]


def test_repeat_runs_every_task_once_before_the_next_pass(tmp_path, tasks_file):
    fake = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, fake, "--repeat", "2") == 0
    assert users(fake) == [
        "eval-run1-cross-t01",
        "eval-run1-cross-t02",
        "eval-run1-cross-t03",
        "eval-run1-cross-t01-p2",
        "eval-run1-cross-t02-p2",
        "eval-run1-cross-t03-p2",
    ]
    rows = agent_eval.read_jsonl(tmp_path / "runs" / "run1" / "agent-cross.jsonl")
    assert [(r["id"], r["pass"]) for r in rows] == [
        ("t01", 1),
        ("t02", 1),
        ("t03", 1),
        ("t01", 2),
        ("t02", 2),
        ("t03", 2),
    ]
    run_json = json.loads((tmp_path / "runs" / "run1" / "agent-run.json").read_text())
    assert run_json["labels"]["cross"]["repeat"] == 2
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    assert records[0]["labels"]["cross"]["repeat"] == 2
    assert [(r["pass"], r["id"]) for r in records[1:]] == [
        (1, "t01"),
        (1, "t02"),
        (1, "t03"),
        (2, "t01"),
        (2, "t02"),
        (2, "t03"),
    ]
    assert len({r["agent_task_id"] for r in records[1:]}) == 6  # six runs of the agent


def test_a_cap_can_stop_a_pass_and_a_resume_finishes_it(tmp_path, tasks_file, capsys):
    # Each task is held to the $0.25 reserve before it starts; t01 spends 0.0204, t02 0.01.
    # Pass 1: t01 (0.25 <= 0.29), t02 (0.0204 + 0.25); pass 2: t01 (0.0304 + 0.25); pass 2's
    # t02 would need 0.0508 + 0.25 > 0.29.
    fake = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, fake, "--ids", "t01,t02", "--repeat", "2", cap="0.29") == 1
    assert "stopped" in capsys.readouterr().out
    assert users(fake) == ["eval-run1-cross-t01", "eval-run1-cross-t02", "eval-run1-cross-t01-p2"]
    # the resume runs only what is left: pass 2's t02
    assert run(tmp_path, tasks_file, fake, "--ids", "t01,t02", "--repeat", "2", cap="0.29") == 0
    assert users(fake)[3:] == ["eval-run1-cross-t02-p2"]
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    assert [(r["pass"], r["id"]) for r in records[1:]] == [
        (1, "t01"),
        (1, "t02"),
        (2, "t01"),
        (2, "t02"),
    ]


def test_a_resume_must_ask_for_the_same_number_of_passes(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2")
    with pytest.raises(SystemExit, match="began with --repeat 2"):
        run(tmp_path, tasks_file, FakeAgent(scripts()))
    # a label begun before passes existed resumes as one pass
    run(tmp_path, tasks_file, FakeAgent(scripts()), run_id="old")
    path = tmp_path / "runs" / "old" / "agent-run.json"
    began = json.loads(path.read_text())
    del began["labels"]["cross"]["repeat"]
    path.write_text(json.dumps(began))
    again = FakeAgent(scripts())
    assert run(tmp_path, tasks_file, again, run_id="old") == 0
    assert again.posts == []  # everything was recorded


def test_later_passes_run_under_users_of_their_own(tmp_path, tasks_file, capsys):
    assert agent_eval.user_id("r", "cross", "t01") == "eval-r-cross-t01"  # as before passes
    assert agent_eval.user_id("r", "cross", "t01", 2) == "eval-r-cross-t01-p2"
    # eval- (5) + 49 + -cross- (7) + t01 (3) is the limit's 64 characters; -p2 passes it
    assert run(tmp_path, tasks_file, FakeAgent(scripts()), run_id="r" * 49) == 0
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2", run_id="s" * 49)
    assert exc.value.code == 2
    assert "--run-id is too long" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "0")
    assert exc.value.code == 2


def test_success_across_passes_in_every_run_and_in_at_least_one(tmp_path, tasks_file):
    # t01 passes both passes; t02 fails its first and passes its second; t03 times out twice
    judge = judge_by_pass({TASKS[1]["request"]})
    run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2", judge=judge)
    scores = score(tmp_path)["scores"]
    success = scores["labels"]["cross"]["success"]
    assert (success["k"], success["n"]) == (3, 6)  # over every task run
    across = scores["across_passes"]["cross"]
    assert across["passes"] == 2
    assert [(t["id"], t["results"], t["every"], t["any"]) for t in across["tasks"]] == [
        ("t01", [True, True], True, True),
        ("t02", [False, True], False, True),
        ("t03", [False, False], False, False),
    ]
    assert list(across["splits"]) == ["dev"]  # no held-out task
    dev = across["splits"]["dev"]
    assert (dev["tasks"], dev["every"]["k"], dev["every"]["n"]) == (3, 1, 3)
    assert (dev["any"]["k"], dev["any"]["n"]) == (2, 3)
    assert dev["every"]["ci"] == pytest.approx(metrics.wilson_interval(1, 3), abs=1e-6)
    assert dev["any"]["ci"] == pytest.approx(metrics.wilson_interval(2, 3), abs=1e-6)
    assert [(p["k"], p["n"]) for p in dev["by_pass"]] == [(1, 3), (2, 3)]
    assert (dev["varied"], dev["incomplete"]) == (["t02"], [])
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "## Task success across passes" in md
    assert "| tasks | n | passed in every run | passed in at least one | pass 1 | pass 2 |" in md
    assert "| t02 | dev | data | fail | pass | fail | pass |" in md
    assert "| pass | task | category | outcome |" in md  # the per-task table names each pass
    assert "No blind grades for this run yet" in md


def test_held_out_tasks_are_reported_apart_from_the_dev_tasks(tmp_path):
    tasks = tasks_with(tmp_path, TASKS[0], TASKS[1], TASKS[2] | {"held_out": True})
    run(tmp_path, tasks, FakeAgent(scripts()), "--include-held-out")
    across = score(tmp_path)["scores"]["across_passes"]["cross"]
    assert across["passes"] == 1  # held-out tasks are reported apart even in one pass
    splits = across["splits"]
    names = ["dev", "held_out", "all"]
    assert sorted(splits) == sorted(names)
    assert [splits[s]["tasks"] for s in names] == [2, 1, 3]
    # t01 passes and t02 fails (dev); t03, held out, times out
    assert [(splits[s]["every"]["k"], splits[s]["every"]["n"]) for s in names] == [
        (1, 2),
        (0, 1),
        (1, 3),
    ]
    md = (tmp_path / "report" / "agent.md").read_text()
    rows = [line.split(" |")[0] for line in md.splitlines() if line.startswith("| ")]
    assert rows[rows.index("| dev") : rows.index("| dev") + 3] == ["| dev", "| held out", "| all"]
    assert "| t03 | held out | data |" in md


def test_a_task_without_a_result_in_some_pass_is_left_out_of_both_shares(tmp_path, tasks_file):
    seen: Counter[str] = Counter()

    def down_for_t01s_second_pass(request, outputs, criteria):
        seen[request] += 1
        if request == TASKS[0]["request"] and seen[request] == 2:
            raise LLMError("judge down")
        return failing_t02(request, outputs, criteria)

    judge = FakeJudge(task=down_for_t01s_second_pass)
    assert run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2", judge=judge) == 1
    across = score(tmp_path)["scores"]["across_passes"]["cross"]
    t01 = across["tasks"][0]
    assert (t01["results"], t01["every"], t01["any"]) == ([True, None], None, None)
    dev = across["splits"]["dev"]
    assert dev["incomplete"] == ["t01"]
    assert (dev["every"]["k"], dev["every"]["n"], dev["any"]["n"]) == (0, 2, 2)  # t02, t03
    assert [(p["k"], p["n"]) for p in dev["by_pass"]] == [(1, 3), (0, 2)]
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "Left out of both shares, with no result in some pass: t01." in md


def test_a_baseline_is_compared_task_by_task_and_pass_by_pass(tmp_path, tasks_file):
    # before: t01 passes and t02 fails; t03 isn't in the baseline. After, two passes: t01
    # passes both, t02 fails then passes, t03 times out both.
    run(tmp_path, tasks_file, FakeAgent(scripts()), "--ids", "t01,t02", run_id="base")
    agent_eval.main(["score", "--run-id", "base", "--runs", str(tmp_path / "runs")])
    base = tmp_path / "runs" / "base" / "report" / "agent-records.jsonl"
    judge = judge_by_pass({TASKS[1]["request"]})
    run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2", judge=judge)
    scores = score(tmp_path, "run1", "--baseline", str(base))["scores"]
    baseline = scores["baseline"]
    assert (baseline["run_id"], baseline["scoring"]) == ("base", [3])
    cross = baseline["labels"]["cross"]
    assert cross["before"] == {"t01": True, "t02": False}
    assert (cross["n"], cross["not_in_baseline"]) == (2, ["t03"])
    assert (cross["success_before"]["k"], cross["success_before"]["n"]) == (1, 2)
    assert [(p["k"], p["n"]) for p in cross["by_pass"]] == [(1, 2), (2, 2)]
    assert (cross["every"]["k"], cross["any"]["k"]) == (1, 2)
    # pass 2 against before: t02 passed only after, one discordant task: p = 2 * 1 / 2 = 1
    assert cross["paired"] == [
        {"pass": 1, "only_before": [], "only_after": [], "p_value": 1.0},
        {"pass": 2, "only_before": [], "only_after": ["t02"], "p_value": 1.0},
    ]
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "## Before and after" in md
    # task, set, category, before, pass 1, pass 2, every run, at least one
    assert "| t02 | dev | data | fail | fail | pass | fail | pass |" in md
    assert "| t03 | dev | data | n/a | fail | fail | fail | fail |" in md
    assert "| after, pass 2 | 1.000 [" in md
    assert "Not in the baseline: t03." in md
    assert "Scoring rules: before, version 3; after, version 3." in md
    assert "The rules differ" not in md


def test_a_baseline_under_other_rules_or_without_the_label_says_so(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()), run_id="base")
    records = agent_eval.build_records(tmp_path / "runs" / "base")
    base = tmp_path / "v1.jsonl"
    base.write_text("".join(json.dumps(r) + "\n" for r in as_version_1(records)), "utf-8")
    score(tmp_path, "base", "--baseline", str(base))
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "before, version 1; after, version 3. The rules differ" in md
    same = FakeAgent(scripts(), config=CONFIG | {"reviewer_provider": "same"})
    run(tmp_path, tasks_file, same, label="same", run_id="other")
    score(tmp_path, "other", "--baseline", str(base))
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "Run `base` has no label same to compare with." in md


def test_a_published_single_pass_run_scores_as_before(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    assert "repeat" not in records[0]["labels"]["cross"]
    published = [
        records[0],
        *({k: v for k, v in r.items() if k not in ("scoring", "pass")} for r in records[1:]),
    ]
    scores = agent_eval.score_records(published)
    assert not {"across_passes", "baseline", "agreement"} & scores.keys()
    assert all("pass" not in p for p in scores["tasks"]["cross"])
    # a single pass collected now, under version 3, adds only the agreement (none graded)
    scores = agent_eval.score_records(records)
    assert scores.keys() - {"across_passes", "baseline"} == scores.keys()
    assert scores["agreement"] == {"graders": [], "between": []}


def test_the_judges_agreement_with_a_persons_blind_grades(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    t01, t02 = (raw(tmp_path)[i]["agent_task_id"] for i in ("t01", "t02"))

    def grade(agent_task_id, criterion, passed, note=""):
        return {
            "agent_task_id": agent_task_id,
            "criterion": criterion,
            "passed": passed,
            "note": note,
        }

    grades = [
        grade(t01, "c1", True),
        grade(t01, "c1", False, "names it | wrongly"),  # the latest grade counts
        grade(t01, "c2", True),
        grade(t02, "c1", False),
        grade("task-elsewhere", "c1", True),  # another run's: not joined
    ]
    path = tmp_path / "task_grades.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in grades), "utf-8")
    [agreement] = score(tmp_path)["scores"]["agreement"]["graders"]
    # judge: t01 c1 pass, t01 c2 pass, t02 c1 fail; person: fail, pass, fail
    assert (agreement["grader"], agreement["kind"]) == ("person", "person")
    assert agreement["n"] == 3
    assert (agreement["agreement"]["k"], agreement["agreement"]["n"]) == (2, 3)
    # p_o = 2/3; the judge passes 2/3, the person 1/3: p_e = 2/9 + 2/9 = 4/9;
    # kappa = (2/3 - 4/9) / (1 - 4/9) = 0.4
    assert agreement["kappa"] == pytest.approx(0.4, abs=1e-6)
    assert agreement["confusion"] == {
        "judge_pass": {"grader_pass": 1, "grader_fail": 1},
        "judge_fail": {"grader_pass": 0, "grader_fail": 1},
    }
    assert [
        (d["id"], d["criterion"], d["judge_pass"], d["grader_pass"])
        for d in agreement["disagreements"]
    ] == [("t01", "c1", True, False)]
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "## Task judge agreement with a person" in md
    assert "| person | person | 3 | 0.667 " in md and "| 0.400 | 1 | 0 |" in md
    assert "A model grader" not in md and "Between graders" not in md
    assert "names it \\| wrongly" in md


def test_a_grade_of_a_criterion_the_rules_decided_is_left_out(tmp_path):
    tasks = tasks_with(tmp_path, MIXED_T01, TASKS[1], TASKS[2])
    run(tmp_path, tasks, FakeAgent(misnamed()))  # t01's c1 and c2: notes.md never written
    t01 = raw(tmp_path)["t01"]["agent_task_id"]
    grades = [
        {"agent_task_id": t01, "criterion": c, "passed": True, "note": ""} for c in ("c1", "c3")
    ]
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    [agreement] = agent_eval.score_records(records, grades=grades)["agreement"]["graders"]
    assert agreement["n"] == 1  # c3, the judge's


def test_blind_grades_from_the_grading_tool_join_their_verdicts(tmp_path, tasks_file):
    from dataset.grade import KEYS, grade_tasks, judged_criteria, sample_criteria

    run(tmp_path, tasks_file, FakeAgent(scripts()), "--repeat", "2")
    items = judged_criteria(tmp_path / "runs" / "run1", "cross")
    # t01's c1 and c2 and t02's c1 in each pass; t03 timed out, so has no verdict
    assert len(items) == 6
    path = tmp_path / "task_grades.jsonl"
    picked = sample_criteria(items, 30, seed=0)
    grade_tasks(picked, path, ask=lambda prompt: "p" if prompt == KEYS else "", out=lambda _: None)
    [agreement] = score(tmp_path)["scores"]["agreement"]["graders"]
    # the person passes all six, the judge t01's four: p_o = 4/6 = p_e, so kappa is 0
    assert (agreement["n"], agreement["agreement"]["k"]) == (6, 4)
    assert agreement["kappa"] == pytest.approx(0.0, abs=1e-6)
    assert agreement["confusion"]["judge_fail"] == {"grader_pass": 2, "grader_fail": 0}
    assert [(d["pass"], d["id"]) for d in agreement["disagreements"]] == [(1, "t02"), (2, "t02")]


def model_grade(agent_task_id, criterion, passed, grader, note=""):
    return {
        "agent_task_id": agent_task_id,
        "criterion": criterion,
        "passed": passed,
        "note": note,
        "grader": grader,
        "grader_kind": "model",
    }


def test_model_graders_are_shown_apart_and_against_each_other(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    t01, t02 = (raw(tmp_path)[i]["agent_task_id"] for i in ("t01", "t02"))
    # judge: t01 c1 pass, t01 c2 pass, t02 c1 fail; grader-a agrees on all three,
    # grader-b fails t01 c2
    grades = [
        model_grade(t01, "c1", True, "grader-a"),
        model_grade(t01, "c2", True, "grader-a"),
        model_grade(t02, "c1", False, "grader-a"),
        model_grade(t01, "c1", True, "grader-b"),
        model_grade(t01, "c2", False, "grader-b", "leaves out | the flag"),
        model_grade(t02, "c1", False, "grader-b"),
    ]
    path = tmp_path / "task_grades.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in grades), "utf-8")
    agreement = score(tmp_path)["scores"]["agreement"]
    a, b = agreement["graders"]
    assert [(g["grader"], g["kind"], g["n"]) for g in (a, b)] == [
        ("grader-a", "model", 3),
        ("grader-b", "model", 3),
    ]
    assert a["kappa"] == pytest.approx(1.0) and not a["disagreements"]
    # b: p_o = 2/3; the judge passes 2/3, b 1/3: p_e = 4/9, so kappa = 0.4
    assert b["kappa"] == pytest.approx(0.4, abs=1e-6)
    assert b["confusion"]["judge_pass"] == {"grader_pass": 1, "grader_fail": 1}
    [between] = agreement["between"]
    assert between["graders"] == ["grader-a", "grader-b"]
    assert (between["n"], between["agreement"]["k"]) == (3, 2)
    assert between["kappa"] == pytest.approx(0.4, abs=1e-6)
    md = (tmp_path / "report" / "agent.md").read_text()
    assert "## Task judge agreement with model graders" in md
    assert "A model grader is not a person" in md
    assert "| grader-a | model | 3 | 1.000 " in md and "| grader-b | model | 3 | 0.667 " in md
    assert "| grader-a and grader-b | 3 | 0.667 " in md
    row = "| grader-b | cross | 1 | t01 | c2 | docs | pass | fail | leaves out \\| the flag |"
    assert row in md


def test_a_grader_is_a_person_or_a_model_and_stays_one(tmp_path, tasks_file):
    run(tmp_path, tasks_file, FakeAgent(scripts()))
    t01 = raw(tmp_path)["t01"]["agent_task_id"]
    records = agent_eval.build_records(tmp_path / "runs" / "run1")
    person = {"agent_task_id": t01, "criterion": "c1", "passed": True, "note": ""}
    mixed = [person, model_grade(t01, "c1", True, "grader-a")]
    scores = agent_eval.score_records(records, grades=mixed)
    assert [g["kind"] for g in scores["agreement"]["graders"]] == ["person", "model"]
    md = report.agent_markdown(records[0], scores)
    assert "## Task judge agreement with people and model graders" in md
    with pytest.raises(ValueError, match="grader_kind"):
        agent_eval.score_records(records, grades=[person | {"grader_kind": "llm"}])
    with pytest.raises(ValueError, match="both person and model"):
        agent_eval.score_records(records, grades=[person, person | {"grader_kind": "model"}])


def test_diagnostics_name_each_pass(tmp_path, tasks_file):
    gone = scripts()
    request = TASKS[0]["request"]
    gone[request].calls = [c for c in gone[request].calls if c["tool_name"] != "file_write"]
    run(tmp_path, tasks_file, FakeAgent(gone), "--repeat", "2")
    agent_eval.main(["diagnose", "--run-id", "run1", "--runs", str(tmp_path / "runs")])
    run_dir = tmp_path / "runs" / "run1"
    diagnostics = json.loads((run_dir / "diagnostics.json").read_text())
    assert [(p["pass"], p["id"]) for p in diagnostics["tasks"]["cross"]][:4] == [
        (1, "t01"),
        (1, "t02"),
        (1, "t03"),
        (2, "t01"),
    ]
    assert diagnostics["labels"]["cross"]["completed_without_file"] == [
        "cross t01",
        "cross t01 pass 2",
    ]
    assert "| label | pass | task | outcome |" in (run_dir / "diagnostics.md").read_text()
