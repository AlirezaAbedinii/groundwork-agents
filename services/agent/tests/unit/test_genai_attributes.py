"""OpenTelemetry generative-AI attribute names on LLM and tool spans.

Model calls and tool calls carry the conventions' `gen_ai.*` names beside the
orchestrator's own (`model`, `prompt_tokens`, `tool`, ...), which the trace explorer,
the cost views and the Application Insights cost check read. Uses a local
TracerProvider with an in-memory exporter, never the global one.
"""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from orchestrator.llm.mock import LLMResponse
from orchestrator.observability import tracing
from orchestrator.observability.tracing import TracedLLMClient, child_span, task_run_span
from orchestrator.tools.base import InMemoryInvocationStore, ToolContext, ToolPermissionError, ToolSpec
from orchestrator.tools.registry import ToolRegistry

pytestmark = pytest.mark.anyio


@pytest.fixture()
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", lambda: provider.get_tracer("test"))

    def finished(name: str) -> dict:
        (span,) = [span for span in exporter.get_finished_spans() if span.name == name]
        return dict(span.attributes)

    return finished


class FixedLLM:
    def __init__(self, response: LLMResponse | None = None, error: Exception | None = None):
        self.response, self.error = response, error

    async def chat(self, agent, messages, **kwargs):
        if self.error is not None:
            raise self.error
        return self.response


async def test_an_llm_span_carries_both_the_old_and_the_standard_names(spans):
    response = LLMResponse(text="ok", model="openai:gpt-4o-mini", prompt_tokens=120, completion_tokens=30)
    with task_run_span("t1"):
        await TracedLLMClient(FixedLLM(response), max_calls=0, max_cost_usd=0).chat("research", [])

    attributes = spans("llm:research")
    assert attributes["model"] == "openai:gpt-4o-mini"
    assert attributes["prompt_tokens"] == 120
    assert attributes["completion_tokens"] == 30
    assert attributes["cost_usd"] > 0
    assert attributes["orchestrator.agent"] == "research"
    assert attributes["gen_ai.operation.name"] == "chat"
    assert attributes["gen_ai.provider.name"] == "openai"
    assert attributes["gen_ai.request.model"] == "gpt-4o-mini"
    assert attributes["gen_ai.usage.input_tokens"] == 120
    assert attributes["gen_ai.usage.output_tokens"] == 30
    assert "error.type" not in attributes


async def test_a_fixture_model_names_no_provider(spans):
    response = LLMResponse(text="ok", model="mock-gpt-4o", prompt_tokens=1, completion_tokens=1)
    await TracedLLMClient(FixedLLM(response), max_calls=0, max_cost_usd=0).chat("planner", [])

    attributes = spans("llm:planner")
    assert attributes["gen_ai.request.model"] == "mock-gpt-4o"
    assert "gen_ai.provider.name" not in attributes


async def test_a_failed_llm_call_names_its_error_type(spans):
    with pytest.raises(TimeoutError):
        await TracedLLMClient(FixedLLM(error=TimeoutError("slow")), max_calls=0, max_cost_usd=0).chat("reviewer", [])

    attributes = spans("llm:reviewer")
    assert attributes["gen_ai.operation.name"] == "chat"
    assert attributes["error.type"] == "TimeoutError"
    assert attributes["orchestrator.status"] == "failure"


class Echo(BaseModel):
    text: str


def _registry() -> ToolRegistry:
    registry = ToolRegistry(InMemoryInvocationStore())
    registry.register(
        ToolSpec(
            name="echo",
            description="Echo the text.",
            input_schema=Echo,
            output_schema=Echo,
            owners=frozenset({"research"}),
            rate_limit=5,
            handler=lambda args, ctx: Echo(text=args.text),
        )
    )
    return registry


def test_a_tool_span_carries_both_the_old_and_the_standard_names(spans):
    _registry().invoke("echo", {"text": "hi"}, ToolContext(task_id="t1", specialist="research", subtask_id="s1"))

    attributes = spans("tool:echo")
    assert attributes["tool"] == "echo"
    assert attributes["specialist"] == "research"
    assert attributes["sid"] == "s1"
    assert attributes["gen_ai.operation.name"] == "execute_tool"
    assert attributes["gen_ai.tool.name"] == "echo"
    assert attributes["gen_ai.agent.name"] == "research"
    assert "error.type" not in attributes


def test_a_rejected_tool_call_keeps_its_status_and_names_its_error_type(spans):
    with pytest.raises(ToolPermissionError):
        _registry().invoke("echo", {"text": "hi"}, ToolContext(task_id="t1", specialist="code"))

    attributes = spans("tool:echo")
    assert attributes["orchestrator.status"] == "rejected"
    assert attributes["error.type"] == "ToolPermissionError"


def test_other_spans_get_no_standard_names(spans):
    with pytest.raises(RuntimeError):
        with child_span("memory:retrieve", kind="memory"):
            raise RuntimeError("down")

    attributes = spans("memory:retrieve")
    assert not [key for key in attributes if key.startswith("gen_ai.") or key == "error.type"]
