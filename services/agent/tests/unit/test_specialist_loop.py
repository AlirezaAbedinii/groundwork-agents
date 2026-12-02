"""Acceptance tests for the specialist's native tool-call loop.

Each test pins one rule of the loop's contract: what it sends the LLM client
(messages in, native tool calls out), how every tool result goes back to the
model, how it uses the tool registry and the human-approval gate, and when an
attempt fails. The model is scripted and the tools are in-process stubs, so
nothing here reads fixtures from disk.
"""

import itertools
import json
import threading
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from orchestrator.agents.specialists import ResearchSpecialist
from orchestrator.agents.specialists.base import (
    ANSWER_MARKER,
    ANSWER_RULE,
    FEEDBACK_MARKER,
    LAST_TURN,
    RECEIPT_CHARS,
    REPEAT_PREFIX,
    REQUEST_MARKER,
    SpecialistError,
    SpecialistResult,
    receipt,
    redact,
)
from orchestrator.config import get_settings
from orchestrator.llm.mock import LLMResponse, ToolCall
from orchestrator.tools.base import InMemoryInvocationStore, ToolContext, ToolExecutionError, ToolSpec
from orchestrator.tools.registry import ToolRegistry
from orchestrator.tools.serialize import render_result

pytestmark = pytest.mark.anyio

SPEC = {"id": "s1", "description": "Compare Chroma and Qdrant", "expected_output_format": "a bullet list"}
CTX = ToolContext(task_id="t1", specialist="research", subtask_id="s1")

_call_ids = itertools.count(1)


# --- the scripted model --------------------------------------------------------


def call(name: str, **arguments) -> ToolCall:
    return ToolCall(id=f"call_{next(_call_ids)}", name=name, arguments=arguments)


def turn(*tool_calls: ToolCall, text: str = "") -> LLMResponse:
    """A model turn that asks for one or more tool calls."""
    return LLMResponse(text=text, tool_calls=tool_calls)


def final(text: str) -> LLMResponse:
    """A model turn with no tool calls: the deliverable."""
    return LLMResponse(text=text)


class ScriptedLLM:
    """Plays the scripted turns in order and records what each chat call received."""

    def __init__(self, *responses: LLMResponse):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def chat(self, agent, messages, *, tools=None, output_schema=None, producer_provider=None):
        # a copy: the loop keeps appending to the list it passed in
        self.calls.append(
            {"agent": agent, "messages": list(messages), "tools": tools, "output_schema": output_schema}
        )
        if not self.responses:
            raise AssertionError(f"chat call {len(self.calls)} was not scripted")
        return self.responses.pop(0)


class ScriptedGate:
    """Answers each sensitive call with the next scripted decision and records the consultation."""

    def __init__(self, store: InMemoryInvocationStore, *decisions: dict):
        self.store = store
        self.decisions = list(decisions)
        self.calls: list[dict] = []

    def __call__(self, tool_name: str, arguments: dict, iteration: int, transcript: list[str]) -> dict:
        self.calls.append(
            {
                "tool": tool_name,
                "arguments": dict(arguments),
                "iteration": iteration,
                "transcript": list(transcript),
                "invocations_so_far": len(self.store.records),
            }
        )
        if not self.decisions:
            raise AssertionError(f"the gate was consulted for an unscripted call: {tool_name}({arguments})")
        return self.decisions.pop(0)


# --- stub tools ----------------------------------------------------------------


class EchoIn(BaseModel):
    msg: str
    delay: float = 0.0


class EchoOut(BaseModel):
    msg: str


def make_registry(store: InMemoryInvocationStore, barrier: threading.Barrier | None = None) -> ToolRegistry:
    """echo (sensitive when msg == "danger"), boom (always fails), once (one call per task)."""

    def echo(args: EchoIn, ctx: ToolContext) -> EchoOut:
        if barrier is not None:
            barrier.wait()  # returns only when every call of the batch is running at the same time
        time.sleep(args.delay)
        return EchoOut(msg=args.msg)

    def boom(args: EchoIn, ctx: ToolContext) -> EchoOut:
        raise ToolExecutionError("boom failed: kaput")

    common = dict(input_schema=EchoIn, output_schema=EchoOut, owners=frozenset({"research"}))
    registry = ToolRegistry(store)
    registry.register(
        ToolSpec(name="echo", description="Echo the message back", rate_limit=20, handler=echo,
                 sensitive_when=lambda args: args.msg == "danger", **common)
    )
    registry.register(ToolSpec(name="boom", description="A tool that always fails", rate_limit=20, handler=boom,
                               **common))
    registry.register(ToolSpec(name="once", description="Echo, allowed once per task", rate_limit=1,
                               handler=lambda args, ctx: EchoOut(msg=args.msg), **common))
    return registry


@pytest.fixture()
def store() -> InMemoryInvocationStore:
    return InMemoryInvocationStore()


def tool_messages(messages) -> list[ToolMessage]:
    return [message for message in messages if isinstance(message, ToolMessage)]


# --- 1. the first call ---------------------------------------------------------


async def test_a_reply_without_tool_calls_is_the_result_after_one_chat(store):
    registry = make_registry(store)
    llm = ScriptedLLM(final("- Chroma: embedded\n- Qdrant: server"))

    result = await ResearchSpecialist(llm, registry).execute(SPEC, {"s0": "PRIOR-OUTPUT"}, None, CTX)

    assert result == SpecialistResult(output="- Chroma: embedded\n- Qdrant: server", tool_calls=[])
    (only,) = llm.calls
    assert only["agent"] == "research"
    assert only["output_schema"] is None
    # the tools travel natively, as the registry's definitions ...
    assert only["tools"] == registry.tool_definitions_for("research", CTX.task_id)
    system, human = only["messages"]
    assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
    # ... and never as text
    for definition in only["tools"]:
        assert definition["function"]["description"] not in system.text + human.text
    assert ResearchSpecialist.ROLE in system.text
    assert SPEC["description"] in human.text
    assert SPEC["expected_output_format"] in human.text
    assert "PRIOR-OUTPUT" in human.text  # inputs from completed subtasks
    assert not store.records


def test_the_research_role_says_when_to_ask_and_what_a_refusal_means():
    role = ResearchSpecialist.ROLE

    assert "rag_ask first" in role and "rag_search" in role
    assert "refused=true" in role and "not documented" in role
    assert "never fill the gap from your own knowledge" in role
    # rag_ask returns the passages behind its answer; the points come from them, not the summary
    assert "take each point you report or write from those passages" in role


async def test_the_opening_message_leads_with_the_users_request(store):
    request = "Write parse_duration and run it on 1h30m15s, 45s, 2h5m and 90m."
    llm = ScriptedLLM(final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(
        SPEC, {"s0": "PRIOR-OUTPUT"}, "add citations", CTX, request=f"  {request}\n"
    )

    system, human = llm.calls[0]["messages"]
    assert human.text.startswith(f"{REQUEST_MARKER} {request}\n\nSubtask: ")
    assert request not in system.text  # the system prompt stays the same for every task
    # after the request, the subtask, its format, the inputs and the feedback keep their order
    parts = [
        f"Subtask: {SPEC['description']}",
        f"Expected output format: {SPEC['expected_output_format']}",
        "Inputs from completed subtasks:\n[s0] PRIOR-OUTPUT",
        f"{FEEDBACK_MARKER} add citations",
    ]
    positions = [human.text.index(part) for part in parts]
    assert positions == sorted(positions)


async def test_an_opening_without_a_request_says_so(store):
    llm = ScriptedLLM(final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert llm.calls[0]["messages"][1].text.startswith(f"{REQUEST_MARKER} (none)\n\nSubtask: ")


async def test_a_reply_delivered_as_the_answer_is_told_to_state_the_results(store):
    llm = ScriptedLLM(final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(
        SPEC, {}, None, CTX, request="Write a function, run it and report the results.", delivered_as_answer=True
    )

    human = llm.calls[0]["messages"][1].text
    # once, right after the format the subtask asks for, before the inputs
    assert human.count(ANSWER_MARKER) == 1
    assert (f"Expected output format: {SPEC['expected_output_format']}\n{ANSWER_RULE}\n"
            "Inputs from completed subtasks:") in human
    rule = " ".join(ANSWER_RULE.split())
    assert "state in full each result the request asks for (values, lists, code)" in rule
    assert "never refer the user to a file instead" in rule
    # a decline stays a decline: the reply adds nothing the tools did not give
    assert "Where your tools gave nothing for something the request asks for, say so plainly" in rule
    assert "never fill the gap from your own knowledge" in rule


async def test_an_opening_whose_reply_is_not_the_answer_is_the_one_from_before(store):
    llm = ScriptedLLM(final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX, request="R")

    assert llm.calls[0]["messages"][1].text == (
        f"{REQUEST_MARKER} R\n\nSubtask: {SPEC['description']}\n"
        f"Expected output format: {SPEC['expected_output_format']}\n"
        "Inputs from completed subtasks:\n(none)"
    )


# --- 2. one call, one answer ---------------------------------------------------


async def test_a_tool_call_is_answered_by_one_tool_message(store):
    long_msg = "x" * 3000
    first = turn(call("echo", msg=long_msg), text="Checking the sources.")
    llm = ScriptedLLM(first, final("DONE"))

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    # one receipt per call that ran: the tool, its status, the first RECEIPT_CHARS characters of the answer
    digest = render_result({"msg": long_msg}, 2000)[:RECEIPT_CHARS]
    assert result == SpecialistResult(
        output="DONE", tool_calls=["echo"], receipts=[{"tool": "echo", "status": "success", "digest": digest}]
    )
    (record,) = store.records  # the registry ran it, with the loop's context
    assert (record.tool_name, record.status, record.arguments) == ("echo", "success", {"msg": long_msg})
    assert (record.task_id, record.subtask_id) == (CTX.task_id, CTX.subtask_id)

    system, human, assistant, answer = llm.calls[1]["messages"]
    assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
    assert isinstance(assistant, AIMessage) and isinstance(answer, ToolMessage)
    (requested,) = first.tool_calls
    assert assistant.text == "Checking the sources."
    assert [(c["id"], c["name"], c["args"]) for c in assistant.tool_calls] == [
        (requested.id, "echo", {"msg": long_msg})
    ]
    assert (answer.tool_call_id, answer.name, answer.status) == (requested.id, "echo", "success")
    # the output as JSON within the tool's budget, 2000 chars by default: valid, with the cut marked
    assert answer.content == render_result({"msg": long_msg}, 2000)
    kept, marker = json.loads(answer.content)["msg"].split("…")
    assert kept == "x" * len(kept) and marker == f"[+{3000 - len(kept)} chars]"


async def test_each_result_is_valid_json_within_its_own_tools_budget(store):
    registry = make_registry(store)
    registry.register(ToolSpec(name="wide", description="Echo, with twice the result budget", input_schema=EchoIn,
                               output_schema=EchoOut, owners=frozenset({"research"}), rate_limit=20,
                               handler=lambda args, ctx: EchoOut(msg=args.msg), result_budget_chars=4000))
    long_msg = "x" * 5000
    llm = ScriptedLLM(turn(call("echo", msg=long_msg), call("wide", msg=long_msg)), final("DONE"))

    await ResearchSpecialist(llm, registry).execute(SPEC, {}, None, CTX)

    narrow, wide = tool_messages(llm.calls[1]["messages"])
    for answer, budget in ((narrow, 2000), (wide, 4000)):
        assert budget - 20 < len(answer.content) <= budget
        assert json.loads(answer.content)["msg"].endswith(" chars]")


# --- 3. a batch is concurrent, ordered, and one turn -----------------------------


async def test_two_calls_in_one_turn_run_together_and_count_as_one_turn(store, monkeypatch):
    # the batch plus the final answer fit a budget of two turns only if the batch is one turn
    monkeypatch.setattr(get_settings(), "max_tool_iterations", 2)
    # both calls must be in flight together to pass the barrier; the first one then finishes last
    registry = make_registry(store, barrier=threading.Barrier(2, timeout=5))
    batch = turn(call("echo", msg="first", delay=0.1), call("echo", msg="second"))
    llm = ScriptedLLM(batch, final("BOTH"))

    result = await ResearchSpecialist(llm, registry).execute(SPEC, {}, None, CTX)

    assert [r.status for r in store.records] == ["success", "success"], "the two calls did not run concurrently"
    assert result == SpecialistResult(output="BOTH", tool_calls=["echo", "echo"], receipts=[
        receipt("echo", "success", '{"msg": "first"}'), receipt("echo", "success", '{"msg": "second"}'),
    ])
    assert len(llm.calls) == 2
    *_, assistant, first_answer, second_answer, notice = llm.calls[1]["messages"]  # turn 2 of 2 is the last
    assert len(assistant.tool_calls) == 2 and notice.text == LAST_TURN
    # answered in call order, not in completion order
    assert [first_answer.tool_call_id, second_answer.tool_call_id] == [c.id for c in batch.tool_calls]
    assert [json.loads(first_answer.content), json.loads(second_answer.content)] == [
        {"msg": "first"}, {"msg": "second"},
    ]


# --- 4. tool errors are results; anything else fails the attempt ------------------


async def test_tool_errors_go_back_to_the_model_and_other_errors_escape(store):
    llm = ScriptedLLM(turn(call("boom", msg="x")), final("RECOVERED"))

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    # a ToolError becomes a result the model sees, and the attempt goes on;
    # the call still ran, so it is listed
    (error,) = tool_messages(llm.calls[1]["messages"])
    assert result == SpecialistResult(
        output="RECOVERED", tool_calls=["boom"], receipts=[receipt("boom", "error", error.content)]
    )
    assert error.status == "error"
    assert "boom failed: kaput" in error.content
    assert [r.status for r in store.records] == ["failure"]

    class BrokenStore(InMemoryInvocationStore):
        def record(self, record):
            raise RuntimeError("invocation store unavailable")

    # not a ToolError (here the invocation log itself fails): not for the model, it fails the attempt
    llm = ScriptedLLM(turn(call("echo", msg="hi")), final("unreachable"))
    with pytest.raises(RuntimeError, match="invocation store unavailable"):
        await ResearchSpecialist(llm, make_registry(BrokenStore())).execute(SPEC, {}, None, CTX)
    assert len(llm.calls) == 1


# --- 5. rate limits are tool errors too ------------------------------------------


async def test_a_rate_limited_call_comes_back_as_an_error_result(store):
    llm = ScriptedLLM(turn(call("once", msg="a")), turn(call("once", msg="b")), final("DONE"))

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert [r.status for r in store.records] == ["success", "rate_limited"]
    allowed, limited = tool_messages(llm.calls[2]["messages"])
    assert result == SpecialistResult(output="DONE", tool_calls=["once", "once"], receipts=[
        receipt("once", "success", allowed.content), receipt("once", "error", limited.content),
    ])
    assert (allowed.status, limited.status) == ("success", "error")
    assert limited.content == (
        "Rate limit of 1 calls per task exceeded for 'once'; this tool is unavailable for the rest of this task."
    )


def offered(chat: dict) -> list[str]:
    return [tool["function"]["name"] for tool in chat["tools"]]


async def test_a_tool_at_its_rate_limit_is_not_offered_again(store):
    llm = ScriptedLLM(
        turn(call("once", msg="a")),
        turn(call("once", msg="b"), call("echo", msg="c")),  # refused; echo is unaffected
        turn(call("once", msg="d")),  # asked for anyway: refused by the registry again
        final("DONE"),
    )

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert [offered(chat) for chat in llm.calls] == [
        ["echo", "boom", "once"], ["echo", "boom", "once"], ["echo", "boom"], ["echo", "boom"],
    ]
    assert sorted((r.tool_name, r.status) for r in store.records) == [  # a batch logs in completion order
        ("echo", "success"), ("once", "rate_limited"), ("once", "rate_limited"), ("once", "success"),
    ]
    assert tool_messages(llm.calls[3]["messages"])[-1].status == "error"


async def test_each_turn_shows_the_calls_left_on_each_tool(store):
    llm = ScriptedLLM(turn(call("once", msg="a"), call("echo", msg="b")), turn(call("echo", msg="c")), final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    def limits(chat: dict) -> dict[str, str]:
        return {tool["function"]["name"]: tool["function"]["description"].split("Limit: ")[1] for tool in chat["tools"]}

    assert [limits(chat) for chat in llm.calls] == [
        {"echo": "20 calls per task, 20 left.", "boom": "20 calls per task, 20 left.", "once": "1 calls per task, 1 left."},
        {"echo": "20 calls per task, 19 left.", "boom": "20 calls per task, 20 left.", "once": "1 calls per task, 0 left."},
        {"echo": "20 calls per task, 18 left.", "boom": "20 calls per task, 20 left.", "once": "1 calls per task, 0 left."},
    ]


# --- 6. the turn budget --------------------------------------------------------


async def test_running_out_of_turns_fails_the_attempt(store, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_tool_iterations", 3)
    llm = ScriptedLLM(*(turn(call("echo", msg=f"try {n}")) for n in range(4)))

    with pytest.raises(SpecialistError, match="exceeded 3 tool iterations"):
        await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)
    assert len(llm.calls) == 3


async def test_the_last_turn_is_announced_after_the_answers(store, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_tool_iterations", 3)
    llm = ScriptedLLM(turn(call("echo", msg="a")), turn(call("echo", msg="b")), final("WHAT I HAVE"))

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert result.output == "WHAT I HAVE"
    announced = [[m.text for m in chat["messages"]].count(LAST_TURN) for chat in llm.calls]
    assert announced == [0, 0, 1]
    *_, last_answer, notice = llm.calls[2]["messages"]  # after every answer of the turn before
    assert isinstance(last_answer, ToolMessage) and isinstance(notice, HumanMessage)


async def test_the_failure_carries_a_digest_of_the_last_three_exchanges(store, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_tool_iterations", 4)
    llm = ScriptedLLM(
        turn(call("echo", msg="first")),
        turn(call("echo", msg="x" * 3000)),
        turn(call("boom", msg="y")),
        turn(call("echo", msg="last")),
    )

    with pytest.raises(SpecialistError) as failure:
        await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    digest = failure.value.digest
    assert len(digest) <= 600
    long, failed, last = digest.split("\n")
    assert long.startswith('-> echo returned: {"msg": "xxx') and long.endswith("…") and len(long) == 199
    assert failed == "-> boom failed: boom failed: kaput"
    assert last == '-> echo returned: {"msg": "last"}'


def test_a_receipt_keeps_the_start_of_the_answer_on_one_line():
    answer = "relation \"stars\" does not exist\nLINE 1: SELECT  stars\tFROM stars\n" + "x" * 400
    kept = receipt("db_query", "error", answer)
    assert kept["tool"] == "db_query" and kept["status"] == "error"
    assert kept["digest"].startswith('relation "stars" does not exist LINE 1: SELECT stars FROM stars x')
    assert len(kept["digest"]) == RECEIPT_CHARS and "\n" not in kept["digest"]


def test_a_receipt_shows_no_credentials():
    # built at run time, so this file holds nothing shaped like a real key
    key = "sk-" + "proj-" + "a1B2c3D4" * 4
    token = "eyJ" + "hbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4"
    answer = (
        f"OPENAI_API_KEY={key}\nDATABASE_URL=postgresql://app:hunter2@db:5432/agent\n"
        f'{{"password": "s3cret", "rows": 3}} Authorization: Bearer {token} and {key}'
    )
    assert receipt("file_read", "success", answer)["digest"] == (
        "OPENAI_API_KEY=[redacted] DATABASE_URL=postgresql://app:[redacted]@db:5432/agent "
        '{"password": "[redacted]", "rows": 3} Authorization: Bearer [redacted] and [redacted]'
    )
    # redacted before the cut: a key the cut would shorten past recognition is still found
    kept = receipt("code_exec", "success", "y" * 190 + " " + key)["digest"]
    assert len(kept) == RECEIPT_CHARS and "sk-" not in kept
    # text that only names a secret is left as it is
    prose = "the secrets: none were found; a password field is required; max tokens: 128"
    assert redact(prose) == prose


def test_a_digest_keeps_each_line_on_one_line():
    from orchestrator.agents.specialists.base import _digest

    assert _digest(["-> a failed: Invalid arguments:\n  msg\n    Field required"]) == (
        "-> a failed: Invalid arguments: msg Field required"
    )
    assert _digest([]) == ""


# --- 7. the human-approval gate ---------------------------------------------------


async def test_the_gate_decides_sensitive_calls_before_the_batch_runs(store):
    gate = ScriptedGate(
        store,
        {"action": "reject", "payload": {}, "notes": "no external posts"},
        {"action": "take_over", "payload": {"output": "HUMAN-RESULT"}, "notes": ""},
        {"action": "modify", "payload": {"arguments": {"msg": "edited"}}, "notes": ""},
    )
    llm = ScriptedLLM(
        turn(call("echo", msg="hello"), call("echo", msg="danger")),  # turn 0: rejected
        turn(call("echo", msg="danger")),  # turn 1: taken over
        turn(call("echo", msg="danger")),  # turn 2: modified
        final("DONE"),
    )

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX, gate=gate)

    # only sensitive calls reach the gate, one consultation each, with the turn index
    assert [(c["tool"], c["arguments"], c["iteration"]) for c in gate.calls] == [
        ("echo", {"msg": "danger"}, 0),
        ("echo", {"msg": "danger"}, 1),
        ("echo", {"msg": "danger"}, 2),
    ]
    assert gate.calls[0]["invocations_so_far"] == 0  # decided before any call of its batch ran
    assert all(isinstance(line, str) for c in gate.calls for line in c["transcript"])
    assert gate.calls[-1]["transcript"]  # later decisions see what has happened so far

    # rejected and taken-over calls never reach the registry; the modified one runs as edited
    assert [r.arguments for r in store.records] == [{"msg": "hello"}, {"msg": "edited"}]
    assert result.tool_calls == ["echo", "echo[human]", "echo"]
    # a human's rejection is a receipt of its own kind: not a tool failure
    assert result.receipts == [
        receipt("echo", "success", '{"msg": "hello"}'),
        receipt("echo", "denied", "denied by human reviewer: no external posts"),
        receipt("echo", "success", "(human-provided) HUMAN-RESULT"),
        receipt("echo", "success", '{"msg": "edited"}'),
    ]

    hello, denied, by_hand, edited = tool_messages(llm.calls[3]["messages"])
    assert json.loads(hello.content) == {"msg": "hello"}
    assert (denied.status, denied.content) == ("error", "denied by human reviewer: no external posts")
    assert by_hand.content == "(human-provided) HUMAN-RESULT"
    assert json.loads(edited.content) == {"msg": "edited"}


# --- 8. reviewer feedback -------------------------------------------------------


async def test_reviewer_feedback_is_in_the_human_message_only_when_given(store):
    with_feedback = ScriptedLLM(final("V2"))
    await ResearchSpecialist(with_feedback, make_registry(store)).execute(SPEC, {}, "add citations", CTX)
    human = with_feedback.calls[0]["messages"][1]
    assert FEEDBACK_MARKER in human.text
    assert "add citations" in human.text

    without = ScriptedLLM(final("V1"))
    await ResearchSpecialist(without, make_registry(store)).execute(SPEC, {}, None, CTX)
    assert all(FEEDBACK_MARKER not in message.text for message in without.calls[0]["messages"])


# --- 9. what every provider requires ---------------------------------------------


async def test_every_tool_call_is_answered_right_after_its_turn(store):
    gate = ScriptedGate(
        store,
        {"action": "take_over", "payload": {"output": "BY-HAND"}, "notes": ""},
        {"action": "reject", "payload": {}, "notes": ""},
    )
    llm = ScriptedLLM(
        turn(call("echo", msg="a"), call("boom", msg="b"), call("echo", msg="danger")),
        turn(call("echo", msg="danger"), call("once", msg="c")),
        final("DONE"),
    )

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX, gate=gate)

    assert len(llm.calls) == 3
    # for every assistant turn with n tool calls, the next n messages answer exactly those ids, in order
    for chat in llm.calls:
        messages = chat["messages"]
        for index, message in enumerate(messages):
            if isinstance(message, AIMessage) and message.tool_calls:
                expected = [c["id"] for c in message.tool_calls]
                answers = messages[index + 1 : index + 1 + len(expected)]
                assert all(isinstance(answer, ToolMessage) for answer in answers), messages
                assert [answer.tool_call_id for answer in answers] == expected


# --- 10. a repeated call is answered from the attempt's history -----------------------


async def test_five_identical_calls_reach_the_registry_once(store):
    # across turns and within one turn; the order of the arguments does not matter
    same = {"msg": "a", "delay": 0.0}
    reordered = {"delay": 0.0, "msg": "a"}
    llm = ScriptedLLM(
        turn(ToolCall(id="r1", name="echo", arguments=same)),
        turn(ToolCall(id="r2", name="echo", arguments=reordered), ToolCall(id="r3", name="echo", arguments=same)),
        turn(ToolCall(id="r4", name="echo", arguments=same), ToolCall(id="r5", name="echo", arguments=same)),
        final("DONE"),
    )

    result = await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert [(r.tool_name, r.status) for r in store.records] == [("echo", "success")]
    # repeats ran nothing: neither listed nor receipted
    assert result == SpecialistResult(
        output="DONE", tool_calls=["echo"], receipts=[receipt("echo", "success", '{"msg": "a"}')]
    )
    first, *repeats = tool_messages(llm.calls[3]["messages"])  # still one answer per call, in order
    assert [m.tool_call_id for m in (first, *repeats)] == ["r1", "r2", "r3", "r4", "r5"]
    assert json.loads(first.content) == {"msg": "a"}
    assert all(m.content == f"{REPEAT_PREFIX} {first.content}" and m.status == "success" for m in repeats)


async def test_a_repeated_failing_call_is_answered_with_the_same_error(store):
    llm = ScriptedLLM(turn(call("boom", msg="x")), turn(call("boom", msg="x"), call("boom", msg="y")), final("DONE"))

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX)

    assert [(r.arguments, r.status) for r in store.records] == [({"msg": "x"}, "failure"), ({"msg": "y"}, "failure")]
    failed, repeated, other = tool_messages(llm.calls[2]["messages"])
    assert (repeated.status, repeated.content) == ("error", f"{REPEAT_PREFIX} {failed.content}")
    assert not other.content.startswith(REPEAT_PREFIX)  # other arguments are another call


async def test_a_call_that_ran_is_reused_but_a_human_answer_is_asked_again(store):
    gate = ScriptedGate(
        store,
        {"action": "approve", "payload": {}, "notes": ""},
        {"action": "modify", "payload": {"arguments": {"msg": "edited"}}, "notes": ""},
        {"action": "reject", "payload": {}, "notes": "no"},
    )
    llm = ScriptedLLM(
        turn(call("echo", msg="danger"), call("echo", msg="danger")),  # one ruling for the pair
        turn(call("echo", msg="danger")),  # ran as asked: reused, no ruling
        turn(call("echo", msg="danger", delay=0.0)),  # other arguments: ruled on, run as edited
        turn(call("echo", msg="danger", delay=0.0)),  # what ran was the edit, so: ruled on again
        final("DONE"),
    )

    await ResearchSpecialist(llm, make_registry(store)).execute(SPEC, {}, None, CTX, gate=gate)

    assert [c["iteration"] for c in gate.calls] == [0, 2, 3]
    assert [r.arguments for r in store.records] == [{"msg": "danger"}, {"msg": "edited"}]
    answers = tool_messages(llm.calls[4]["messages"])
    assert [m.content.startswith(REPEAT_PREFIX) for m in answers] == [False, True, True, False, False]
    assert answers[-1].content == "denied by human reviewer: no"


# --- 11. a call that changes state makes earlier answers stale ----------------------


def registry_with_writes(store: InMemoryInvocationStore) -> ToolRegistry:
    """make_registry's tools, plus write and run (both change state) and write_once (also rate-limited)."""
    registry = make_registry(store)
    for name, rate_limit in (("write", 20), ("run", 20), ("write_once", 1)):
        registry.register(ToolSpec(name=name, description=f"{name}, changing state", input_schema=EchoIn,
                                   output_schema=EchoOut, owners=frozenset({"research"}), rate_limit=rate_limit,
                                   handler=lambda args, ctx: EchoOut(msg=args.msg), changes_state=True))
    return registry


@pytest.mark.parametrize(
    ("turns", "runs", "reused"),
    [
        # read, write, read: the write makes the first read stale
        ([[("echo", "a")], [("write", "x")], [("echo", "a")]], 3, [False, False, False]),
        # A, B, A with a read-only B: still reused
        ([[("echo", "a")], [("echo", "b")], [("echo", "a")]], 2, [False, False, True]),
        # a call that changes state, straight after itself (code_exec X, X): reused
        ([[("run", "x")], [("run", "x")]], 1, [False, True]),
        # code_exec X, Y, X: Y may have changed what X sees
        ([[("run", "x")], [("run", "y")], [("run", "x")]], 3, [False, False, False]),
        # a repeat runs nothing, so it clears nothing
        ([[("run", "x")], [("echo", "a")], [("run", "x")], [("echo", "a")]], 2, [False, False, True, True]),
        # neither does a refusal at the rate limit
        ([[("write_once", "1")], [("echo", "a")], [("write_once", "2")], [("echo", "a")]], 2,
         [False, False, False, True]),
        # a read in the same turn as a write may have seen either state, so it is not kept
        ([[("echo", "a"), ("write", "x")], [("echo", "a")]], 3, [False, False, False]),
        # a repeat in the same turn as a write is answered from before it, and not kept either
        ([[("echo", "a")], [("echo", "a"), ("write", "x")], [("echo", "a")]], 3, [False, True, False, False]),
        # the same with code_exec
        ([[("echo", "a")], [("echo", "a"), ("run", "x")], [("echo", "a")]], 3, [False, True, False, False]),
    ],
)
async def test_a_call_that_changes_state_makes_earlier_answers_stale(store, turns, runs, reused):
    llm = ScriptedLLM(*(turn(*(call(name, msg=msg) for name, msg in calls)) for calls in turns), final("DONE"))

    await ResearchSpecialist(llm, registry_with_writes(store)).execute(SPEC, {}, None, CTX)

    assert len([r for r in store.records if r.status in ("success", "failure")]) == runs
    assert [m.content.startswith(REPEAT_PREFIX) for m in tool_messages(llm.calls[-1]["messages"])] == reused
