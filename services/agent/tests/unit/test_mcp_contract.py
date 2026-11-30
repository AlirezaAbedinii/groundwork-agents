"""The real MCP server (mcp/server.py) behind the real adapter and registry, over a fake RAG API.

The server is loaded by path, since the mcp/ project isn't a package; its RAG
API is an httpx.MockTransport that records every request. No service runs.
"""

import asyncio
import importlib.util
import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from langchain_core.messages import ToolMessage

from orchestrator.agents.specialists import ResearchSpecialist
from orchestrator.llm.mock import LLMResponse, ToolCall
from orchestrator.tools.base import InMemoryInvocationStore, ToolContext, ToolExecutionError
from orchestrator.tools.defaults import RAG_MCP_POLICY
from orchestrator.tools.mcp_client import discover_tools
from orchestrator.tools.mcp_models import McpToolPolicy
from orchestrator.tools.registry import ToolRegistry

MCP_DIR = Path(__file__).resolve().parents[4] / "mcp"
RESEARCH = frozenset({"research"})
POLICY = {
    "search": McpToolPolicy(owners=RESEARCH, rate_limit=10),
    "ask": McpToolPolicy(owners=RESEARCH, rate_limit=5),
    "list_sources": McpToolPolicy(owners=RESEARCH, rate_limit=3),
}
CHUNK = "FERRY-429 — Rate Limit Exceeded. The response includes a Retry-After header. " * 12
ANSWER = "FERRY-429 means the client exceeded its submission quota [1]; retry after the header's delay [2]. " * 8


@pytest.fixture(scope="module")
def server_module():
    """mcp/server.py, imported by path; it imports tool_models from its own directory."""
    sys.path.append(str(MCP_DIR))
    try:
        spec = importlib.util.spec_from_file_location("rag_mcp_server", MCP_DIR / "server.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(MCP_DIR))


@pytest.fixture()
def rag_requests() -> list[httpx.Request]:
    return []


@pytest.fixture()
def rag_documents() -> list[dict]:
    """What the fake RAG API's /v1/documents lists; a test may replace the contents."""
    return [{"source_file": "04-error-codes.md", "chunks": 4}]


@pytest.fixture()
def rag_can_answer() -> dict:
    """Whether the fake RAG API answers /v1/ask; it is keyless (503) unless a test turns this on."""
    return {"on": False}


def answered(question: str) -> dict:
    """A /v1/ask response: the answer, two citations and the five contexts it came from."""
    contexts = [
        {
            "chunk_id": f"5be80d6a91c2f4{n:02d}",
            "text": CHUNK,
            "score": 0.97 - n / 100,
            "metadata": {"source_file": "05-rate-limits.md", "section_heading": "Limits", "ordinal": n},
        }
        for n in range(5)
    ]
    citations = [
        {"index": n + 1, "resolved": True, "chunk_id": c["chunk_id"], "source_file": "05-rate-limits.md",
         "section_heading": "Limits", "supported": True}
        for n, c in enumerate(contexts[:2])
    ]
    return {"question": question, "answer": ANSWER, "mode": "hybrid", "refused": False, "confidence": 0.81,
            "citations": citations, "contexts": contexts, "cost_usd": 0.000261}


@pytest.fixture()
def rag_server(server_module, rag_requests, rag_documents, rag_can_answer):
    """The real server over a fake RAG API: search answers, ask is keyless (503) unless
    rag_can_answer is on, documents list."""

    def fake_rag(request: httpx.Request) -> httpx.Response:
        rag_requests.append(request)
        if request.url.path == "/v1/search":
            body = json.loads(request.content)
            hits = [
                {
                    "chunk_id": f"a3f9c2e17b4d8e{n:02d}",
                    "text": CHUNK,
                    "score": 0.91 - n / 100,
                    "source_file": "04-error-codes.md",
                    "section_heading": "Request errors",
                }
                for n in range(body["top_k"])
            ]
            return httpx.Response(200, json={"query": body["query"], "mode": "hybrid", "hits": hits})
        if request.url.path == "/v1/ask" and rag_can_answer["on"]:
            return httpx.Response(200, json=answered(json.loads(request.content)["question"]))
        if request.url.path == "/v1/ask":
            return httpx.Response(503, json={"detail": "Missing required configuration: OPENAI_API_KEY."})
        if request.url.path == "/v1/documents":
            total = sum(d["chunks"] for d in rag_documents)
            return httpx.Response(200, json={"documents": rag_documents, "total_chunks": total})
        return httpx.Response(404, json={"detail": "Not Found"})

    http = httpx.AsyncClient(base_url="http://rag.test", transport=httpx.MockTransport(fake_rag))
    yield server_module.build_server("http://rag.test", http=http)
    asyncio.run(http.aclose())


@pytest.fixture()
def served_rag(rag_server):
    """The same server on Streamable HTTP (uvicorn in a thread, free port); yields its URL."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(rag_server.streamable_http_app(), log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(10)
    sock.close()


def registry_for(target, policy=POLICY) -> tuple[ToolRegistry, InMemoryInvocationStore]:
    store = InMemoryInvocationStore()
    registry = ToolRegistry(store)
    for spec in asyncio.run(discover_tools(target, policy, prefix="rag_")):
        registry.register(spec)
    return registry, store


CTX = ToolContext(task_id="t1", specialist="research", subtask_id="s1")


def test_the_real_server_in_process_through_the_registry(rag_server):
    registry, store = registry_for(rag_server)

    definitions = {d["function"]["name"]: d["function"] for d in registry.tool_definitions_for("research")}
    assert sorted(definitions) == ["rag_ask", "rag_list_sources", "rag_search"]
    assert definitions["rag_search"]["description"].startswith("Search the team's indexed documentation")

    hits = registry.invoke("rag_search", {"query": "FERRY-429"}, CTX)["content"]["hits"]
    assert (hits[0]["source_file"], hits[0]["section_heading"]) == ("04-error-codes.md", "Request errors")
    assert [(hit["complete"], hit["text"]) for hit in hits] == [(True, CHUNK)] * 3  # whole passages

    with pytest.raises(ToolExecutionError, match="retrieval service returned 503: Missing required configuration"):
        registry.invoke("rag_ask", {"question": "What does FERRY-429 mean?"}, CTX)
    assert [record.status for record in store.records] == ["success", "failure"]


def test_the_real_server_over_streamable_http(served_rag):
    registry, store = registry_for(served_rag)

    output = registry.invoke("rag_list_sources", {}, CTX)

    sources = [{"source_file": "04-error-codes.md", "chunks": 4}]
    assert output == {"content": {"sources": sources, "truncated": None, "total_chunks": 4, "directories": None}}
    assert [record.status for record in store.records] == ["success"]


def test_arguments_the_server_would_reject_stop_in_the_registry(rag_server, rag_requests):
    registry, store = registry_for(rag_server)

    with pytest.raises(ToolExecutionError, match="Invalid arguments"):
        registry.invoke("rag_search", {"query": "FERRY-429", "top_k": 99}, CTX)
    assert rag_requests == []  # nothing reached the RAG API

    registry.invoke("rag_search", {"query": "FERRY-429"}, CTX)
    assert [(r.url.path, json.loads(r.content)) for r in rag_requests] == [
        ("/v1/search", {"query": "FERRY-429", "top_k": 3})
    ]


class CallThenFinish:
    """A model that makes one tool call, then finishes; keeps the messages of its second turn."""

    def __init__(self, name: str, arguments: dict) -> None:
        call = ToolCall(id="call_1", name=name, arguments=arguments)
        self.turns = [LLMResponse(text="", tool_calls=(call,)), LLMResponse(text="DONE")]
        self.second_turn: list = []

    async def chat(self, agent, messages, *, tools=None, output_schema=None, producer_provider=None):
        self.second_turn = list(messages)
        return self.turns.pop(0)


def seen_by_the_model(registry, name: str, arguments: dict) -> tuple[str, dict]:
    """The tool message the research specialist's model reads after one call, and its JSON."""
    llm = CallThenFinish(name, arguments)
    task = {"id": "s1", "description": "Explain FERRY-429", "expected_output_format": "plain text"}

    asyncio.run(ResearchSpecialist(llm, registry).execute(task, {}, None, CTX))

    answer = llm.second_turn[-1]
    assert isinstance(answer, ToolMessage) and answer.status == "success"
    return answer.content, json.loads(answer.content)


def test_the_largest_search_reaches_the_model_whole_within_its_budget(rag_server, server_module):
    registry, store = registry_for(rag_server, RAG_MCP_POLICY)  # the agent's own policy: 4000 chars for search
    top_k = server_module.MAX_TOP_K

    text, seen = seen_by_the_model(registry, "rag_search", {"query": "FERRY-429", "top_k": top_k})

    assert len(text) <= RAG_MCP_POLICY["search"].result_budget_chars
    # Nothing was cut on the way: the model reads exactly what the server sent.
    assert seen == store.records[0].output
    hits = seen["content"]["hits"]
    assert len(hits) == top_k and hits[0]["complete"] and not hits[-1]["complete"]
    assert all(hit["text"] and hit["text"] in CHUNK for hit in hits)


def test_a_long_source_list_reaches_the_model_whole_as_counts_per_directory(rag_server, rag_documents):
    rag_documents[:] = [
        {"source_file": f"{area}/{section}/page-{n:02d}.md", "chunks": 2}
        for area in ("fastapi", "uv", "pydantic")
        for section in ("tutorial", "guides", "concepts")
        for n in range(25)
    ]
    registry, store = registry_for(rag_server, RAG_MCP_POLICY)

    text, seen = seen_by_the_model(registry, "rag_list_sources", {})

    assert len(text) <= RAG_MCP_POLICY["list_sources"].result_budget_chars
    assert seen == store.records[0].output
    listed = seen["content"]
    assert listed["truncated"]["of"] == 225 and len(listed["directories"]) == 9
    assert listed["total_chunks"] == 450


def test_an_answer_reaches_the_model_whole_with_the_passages_behind_it(rag_server, rag_can_answer):
    rag_can_answer["on"] = True
    registry, store = registry_for(rag_server, RAG_MCP_POLICY)  # the agent's own policy: 8000 chars for ask

    text, seen = seen_by_the_model(registry, "rag_ask", {"question": "What does FERRY-429 mean?"})

    assert len(text) <= RAG_MCP_POLICY["ask"].result_budget_chars
    assert seen == store.records[0].output  # nothing was cut on the way
    result = seen["content"]
    assert (result["answer"], result["refused"]) == (ANSWER, False)
    assert [c["index"] for c in result["citations"]] == [1, 2]
    passages = result["passages"]
    assert [p["chunk_id"] for p in passages] == [f"5be80d6a91c2f4{n:02d}" for n in range(5)]
    assert passages[0]["complete"] and passages[0]["text"] == CHUNK
    assert all(p["text"] and p["text"] in CHUNK for p in passages)
