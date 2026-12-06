"""Execution tracing: OpenTelemetry spans exported to Postgres.

Every planning decision, specialist step, tool call, reviewer evaluation,
memory retrieval, and escalation becomes a span with custom `orchestrator.*`
attributes, exported synchronously by a custom SpanExporter into the `spans`
table (no collector/Jaeger service needed — the trace explorer reads SQL).
Full LLM prompts/responses are stored in `llm_calls`, referenced by span id.
With APPLICATIONINSIGHTS_CONNECTION_STRING set, the same provider also batches
every span (FastAPI's request spans included) to Azure Monitor.

Tracing is opt-in per process: nothing is exported until `setup_tracing()`
installs the provider (the production runner does; unit tests never do, so
their spans are no-ops). LangGraph runs sync nodes in the executor and async
nodes on the loop, and OTel context does not propagate into the executor, so
each task run opens a root span whose context is kept in a task_id-keyed
registry; node spans attach to it explicitly and everything inside a node
(LLM, tool, review, memory spans) nests via normal context propagation.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache

from langchain_core.messages import BaseMessage
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from orchestrator.config import Settings, get_settings
from orchestrator.llm.messages import render_messages

logger = logging.getLogger(__name__)

_TRACER_NAME = "orchestrator"
_current_task_id: ContextVar[str | None] = ContextVar("orchestrator_task_id", default=None)
_task_roots: dict[str, object] = {}  # task_id -> otel Context holding the run's root span

# OpenTelemetry's generative-AI semantic conventions (status: Development), set on
# LLM and tool spans beside the orchestrator's own names, which the trace explorer
# and the cost views read. Plain strings: the conventions package ships these names
# only from a private, incubating module.
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
ERROR_TYPE = "error.type"


# --- exporter ---------------------------------------------------------------


def _ns_to_dt(nanoseconds: int) -> datetime:
    return datetime.fromtimestamp(nanoseconds / 1e9, tz=timezone.utc)


def span_to_row(span: ReadableSpan) -> dict:
    context = span.get_span_context()
    attributes = dict(span.attributes or {})
    status = attributes.pop("orchestrator.status", None) or (
        "failure" if span.status.status_code is StatusCode.ERROR else "success"
    )
    return {
        "id": format(context.span_id, "016x"),
        "trace_id": format(context.trace_id, "032x"),
        "parent_id": format(span.parent.span_id, "016x") if span.parent else None,
        "task_id": attributes.pop("orchestrator.task_id", None),
        "name": span.name,
        "kind": attributes.pop("orchestrator.kind", "node"),
        "agent": attributes.pop("orchestrator.agent", None),
        "status": status,
        "attributes": attributes,
        "start_time": _ns_to_dt(span.start_time),
        "end_time": _ns_to_dt(span.end_time),
        "duration_ms": (span.end_time - span.start_time) / 1e6,
    }


class PostgresSpanExporter(SpanExporter):
    """Writes finished spans into the `spans` table (or a test sink)."""

    def __init__(self, session_factory=None, sink: Callable[[list[dict]], None] | None = None):
        self._sessions = session_factory
        self._sink = sink

    def export(self, spans) -> SpanExportResult:
        rows = [row for row in (span_to_row(s) for s in spans) if row["task_id"]]
        if not rows:
            return SpanExportResult.SUCCESS
        if self._sink is not None:
            self._sink(rows)
            return SpanExportResult.SUCCESS
        try:
            from orchestrator.db.models import SpanRow
            from orchestrator.db.session import get_sessionmaker

            sessions = self._sessions or get_sessionmaker()
            with sessions() as session, session.begin():
                for row in rows:
                    session.add(SpanRow(**row))
            return SpanExportResult.SUCCESS
        except Exception as error:
            logger.warning("Span export failed: %s", error)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:  # pragma: no cover - nothing to release
        return None


def build_provider(
    settings: Settings,
    *,
    postgres: SpanExporter | None = None,
    azure_monitor: SpanExporter | None = None,
) -> TracerProvider:
    """The tracer provider: Postgres always, Azure Monitor when a connection string is set.

    The Postgres exporter writes as each span ends, so the trace explorer sees a
    run as it happens; the Azure Monitor one batches in the background, so network
    calls never sit inside a run. Tests pass both exporters in.
    """
    provider = TracerProvider(
        resource=Resource.create({"service.name": "groundwork-agent", "service.version": settings.app_version})
    )
    provider.add_span_processor(SimpleSpanProcessor(postgres or PostgresSpanExporter()))
    if settings.applicationinsights_connection_string:
        if azure_monitor is None:
            from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter

            azure_monitor = AzureMonitorTraceExporter(
                connection_string=settings.applicationinsights_connection_string, tracer_provider=provider
            )
        provider.add_span_processor(BatchSpanProcessor(azure_monitor))
    return provider


@lru_cache
def setup_tracing() -> TracerProvider:
    """Install the global tracer provider (idempotent) and return it."""
    provider = build_provider(get_settings())
    trace.set_tracer_provider(provider)
    return provider


# --- span helpers ------------------------------------------------------------


def _tracer():
    return trace.get_tracer(_TRACER_NAME)


def current_task_id() -> str | None:
    return _current_task_id.get()


def set_attr(span, key: str, value) -> None:
    """Attribute setter that coerces non-primitive values to short JSON."""
    if value is None:
        return
    if isinstance(value, (str, bool, int, float)):
        span.set_attribute(key, value)
        return
    try:
        span.set_attribute(key, json.dumps(value, default=str)[:800])
    except Exception:
        span.set_attribute(key, str(value)[:800])


def _mark_exception_status(span, exc: BaseException) -> None:
    try:
        from langgraph.errors import GraphInterrupt

        if isinstance(exc, GraphInterrupt):
            span.set_attribute("orchestrator.status", "escalated")
            return
    except Exception:  # pragma: no cover - langgraph always importable here
        pass
    span.set_attribute("orchestrator.status", "failure")


@contextmanager
def task_run_span(task_id: str, name: str = "task"):
    """Root span for one graph run (initial run, resume, or replay)."""
    token = _current_task_id.set(task_id)
    try:
        # Always a new trace: an inline run executes inside the web request that
        # started it, and FastAPI (0.142+) opens a span for every request.
        with _tracer().start_as_current_span(name, context=otel_context.Context()) as root:
            root.set_attribute("orchestrator.task_id", task_id)
            root.set_attribute("orchestrator.kind", "task")
            _task_roots[task_id] = trace.set_span_in_context(root)
            try:
                yield root
            except BaseException as exc:
                _mark_exception_status(root, exc)
                raise
            finally:
                _task_roots.pop(task_id, None)
    finally:
        _current_task_id.reset(token)


@contextmanager
def node_span(task_id: str, name: str, kind: str = "node", **attrs):
    """Span for a graph node; attaches to the task's root span across threads."""
    parent_context = _task_roots.get(task_id)
    token = _current_task_id.set(task_id)
    try:
        with _tracer().start_as_current_span(name, context=parent_context) as span:
            span.set_attribute("orchestrator.task_id", task_id)
            span.set_attribute("orchestrator.kind", kind)
            for key, value in attrs.items():
                set_attr(span, key, value)
            try:
                yield span
            except BaseException as exc:
                _mark_exception_status(span, exc)
                raise
    finally:
        _current_task_id.reset(token)


@contextmanager
def child_span(
    name: str,
    kind: str,
    error_status: Callable[[BaseException], str] | None = None,
    gen_ai_operation: str | None = None,
    **attrs,
):
    """Span nested under whatever is current (LLM/tool/review/memory work).

    ``gen_ai_operation`` marks a model call (``chat``) or a tool call
    (``execute_tool``) in the conventions' terms: the span gets
    ``gen_ai.operation.name`` when it starts and ``error.type`` if it fails.
    """
    with _tracer().start_as_current_span(name) as span:
        task_id = current_task_id()
        if task_id:
            span.set_attribute("orchestrator.task_id", task_id)
        span.set_attribute("orchestrator.kind", kind)
        if gen_ai_operation:
            span.set_attribute(GEN_AI_OPERATION_NAME, gen_ai_operation)
        for key, value in attrs.items():
            set_attr(span, key, value)
        try:
            yield span
        except BaseException as exc:
            if error_status is not None:
                span.set_attribute("orchestrator.status", error_status(exc))
            else:
                _mark_exception_status(span, exc)
            if gen_ai_operation:
                span.set_attribute(ERROR_TYPE, type(exc).__qualname__)
            raise


# --- LLM wrapper -------------------------------------------------------------


class TaskBudgetExceeded(Exception):
    """A task reached its ceiling on model calls or spend; the run ends and the task fails.

    Raised before the call that would pass the ceiling, so it is never made. Graph
    nodes re-raise it (it is not a failed attempt) and the runner records the message
    as the task's failure reason.
    """

    def __init__(self, task_id: str, calls: int, cost_usd: float, max_calls: int, max_cost_usd: float):
        self.task_id = task_id
        self.calls = calls
        self.cost_usd = cost_usd
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        limits = ", ".join(
            limit
            for limit, active in ((f"{max_calls} calls", max_calls), (f"${max_cost_usd:.2f}", max_cost_usd))
            if active
        )
        super().__init__(f"task budget exceeded: {calls} calls, ${cost_usd:.4f} (limit {limits})")

    def __reduce__(self):
        return type(self), (self.task_id, self.calls, self.cost_usd, self.max_calls, self.max_cost_usd)


class TracedLLMClient:
    """Wraps any LLM client: every call gets a span and a durable llm_calls row
    with the full prompt/response, token usage, and computed cost.

    It also enforces the per-task ceilings (``max_task_llm_calls``,
    ``max_task_cost_usd``; 0 disables either). Totals are kept in process per task
    id and seeded from the call store the first time the task is seen in a run, so
    calls made before a resume, or by another worker, count too. A call is counted
    when it starts, so concurrent calls of one task cannot all slip under the call
    ceiling; its cost is added when it returns, so concurrent calls can each pass
    the spend ceiling by what they cost. The runner drops a task's totals when its
    run ends (``forget``) and the next run reads them from the store again. Calls
    outside a task (memory consolidation) are not limited.
    """

    def __init__(self, inner, calls=None, *, max_calls: int | None = None, max_cost_usd: float | None = None):
        self.inner = inner
        self._calls = calls
        self._max_calls = max_calls  # None: the setting, read at each call
        self._max_cost_usd = max_cost_usd
        self._usage: dict[str, list] = {}  # task_id -> [calls, cost_usd]

    async def chat(
        self,
        agent: str,
        messages: list[BaseMessage],
        *,
        tools: list[dict] | None = None,
        output_schema: type[BaseModel] | None = None,
        producer_provider: str | None = None,
    ):
        task_id = current_task_id()
        usage = self._admit(task_id) if task_id else None
        with child_span(f"llm:{agent}", kind="llm", gen_ai_operation="chat", agent=agent) as span:
            response = await self.inner.chat(
                agent, messages, tools=tools, output_schema=output_schema, producer_provider=producer_provider
            )
            cost = self._record(span, agent, render_messages(messages), response)
        if usage is not None:
            usage[1] += cost
        return response

    def usage(self, task_id: str) -> tuple[int, float] | None:
        """The task's in-process totals (calls started, cost so far), if it is being tracked."""
        entry = self._usage.get(task_id)
        return (entry[0], entry[1]) if entry is not None else None

    def forget(self, task_id: str) -> None:
        """Drop the task's in-process totals; the next run seeds them from the store."""
        self._usage.pop(task_id, None)

    def _admit(self, task_id: str) -> list:
        """Count the call about to start, or raise if a ceiling has been reached."""
        usage = self._usage.get(task_id)
        if usage is None:
            totals = self._calls.totals(task_id) if self._calls is not None else (0, 0.0)
            usage = self._usage[task_id] = [totals[0], totals[1]]
        settings = get_settings()
        max_calls = settings.max_task_llm_calls if self._max_calls is None else self._max_calls
        max_cost = settings.max_task_cost_usd if self._max_cost_usd is None else self._max_cost_usd
        calls, cost = usage
        if (max_calls and calls >= max_calls) or (max_cost and cost >= max_cost):
            raise TaskBudgetExceeded(task_id, calls, cost, max_calls, max_cost)
        usage[0] += 1
        return usage

    def _record(self, span, agent: str, prompt: str, response) -> float:
        from orchestrator.llm.pricing import cost_usd

        span.set_attribute("orchestrator.agent", agent)
        cost = cost_usd(response.model, response.prompt_tokens, response.completion_tokens)
        set_attr(span, "model", response.model)
        set_attr(span, "prompt_tokens", response.prompt_tokens)
        set_attr(span, "completion_tokens", response.completion_tokens)
        set_attr(span, "cost_usd", cost)
        # A real client names its model "<provider>:<model>"; a fixture's has no provider.
        provider, separator, model = response.model.partition(":")
        if not separator:
            provider, model = "", response.model
        set_attr(span, GEN_AI_PROVIDER_NAME, provider or None)
        set_attr(span, GEN_AI_REQUEST_MODEL, model or None)
        set_attr(span, GEN_AI_USAGE_INPUT_TOKENS, response.prompt_tokens)
        set_attr(span, GEN_AI_USAGE_OUTPUT_TOKENS, response.completion_tokens)
        if response.tool_calls:
            set_attr(span, "tool_calls", [call.name for call in response.tool_calls])
        if self._calls is not None:
            span_context = span.get_span_context()
            span_id = format(span_context.span_id, "016x") if span_context.span_id else None
            self._calls.record(
                span_id=span_id,
                task_id=current_task_id(),
                agent=agent,
                model=response.model,
                prompt=prompt,
                response=response.text,
                tool_calls=[asdict(call) for call in response.tool_calls],
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost_usd=cost,
            )
        return cost
