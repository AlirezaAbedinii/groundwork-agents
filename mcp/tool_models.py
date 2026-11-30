"""What the MCP tools return: structured results, sized for the agents that read them.

Every tool returns one of these models, so the SDK publishes an output schema for
it and sends the result as ``structured_content`` next to the text. The agent
loop shows the model at most 4000 characters of ``search``'s and
``list_sources``'s JSON and 8000 of ``ask``'s
(services/agent/src/orchestrator/tools/defaults.py), and wraps the result in
``{"content": …}`` first. ``search`` and ``list_sources`` size their results to
RESULT_BUDGET_CHARS and ``ask`` to ASK_RESULT_BUDGET_CHARS, which leave room for
that, so they arrive whole.

``fit_hits``, ``fit_ask`` and ``fit_sources`` do the sizing. They take and return
plain dicts, so the retrieval evaluation (eval/rag_eval.py) loads this module and
measures exactly what an agent is sent. Sizes are characters of ``json.dumps`` output with
its defaults, as the agent loop counts them: each non-ASCII character is six.
"""

import json
import re
from collections import defaultdict
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field

RESULT_BUDGET_CHARS = 3600
# ask carries the passages its answer came from: five passages at the 90th-percentile
# size of the public docs corpus's chunks (about 1040 characters each as JSON) fit
# whole beside the longest answer and citations recorded (about 2000).
ASK_RESULT_BUDGET_CHARS = 7600
DEFAULT_TOP_K = 3
MAX_TOP_K = 8
# The query is echoed back; a longer one is echoed cut, so it can't crowd out the hits.
QUERY_ECHO_CHARS = 200
# A query term is a word of the query, lower-cased, longer than two characters.
_WORD = re.compile(r"\w+")
_NEWLINE_CHARS = 2  # "\n" inside a JSON string

# RAG chunk metadata reports "" for a chunk with no section heading.
Heading = Annotated[str | None, BeforeValidator(lambda heading: heading or None)]


class SearchHit(BaseModel):
    """One retrieved chunk: the whole text, or the part of it that best matches the query."""

    chunk_id: str
    source_file: str
    section_heading: Heading
    score: float = Field(description="Retrieval score; higher is more relevant.")
    complete: bool = Field(description="True when text is the whole chunk.")
    text: str = Field(
        description="The chunk's text when complete; otherwise the consecutive lines of it "
        "with the most query words, or its start when no such lines fit."
    )


class SearchResult(BaseModel):
    """Result of ``search``: the best-matching chunks, best first."""

    query: str = Field(description=f"The query; its first {QUERY_ECHO_CHARS} chars if longer.")
    mode: str
    hits: list[SearchHit]


class Citation(BaseModel):
    """One ``[n]`` citation in an answer, mapped to the chunk it cites."""

    index: int = Field(description="The n in [n], as written in the answer.")
    chunk_id: str
    source_file: str
    section_heading: Heading
    supported: bool | None = Field(
        description="Whether a verifier judged that the chunk supports the claim; "
        "null when verification did not run."
    )


class AskResult(BaseModel):
    """Result of ``ask``: a grounded answer and the passages it was written from."""

    answer: str
    refused: bool = Field(description="True when the service declined to answer.")
    confidence: float = Field(description="Composite confidence in [0, 1].")
    citations: list[Citation]
    cost_usd: float = Field(description="What the retrieval service spent on this answer.")
    passages: list[SearchHit] = Field(
        description="The passages the answer was written from, best first, as search returns "
        "hits; empty when refused."
    )


class Source(BaseModel):
    """One indexed document."""

    source_file: str
    chunks: int


class Shown(BaseModel):
    """How much of a list a result holds."""

    shown: int
    of: int


class Directory(BaseModel):
    """The documents directly in one directory."""

    directory: str = Field(description="The path up to the file names; '' for the top level.")
    documents: int
    chunks: int


class SourcesResult(BaseModel):
    """Result of ``list_sources``: the matching documents and their chunk counts."""

    sources: list[Source] = Field(description="Every matching document, or the first ones.")
    truncated: Shown | None = Field(
        default=None, description="Set when sources holds only the first matching documents."
    )
    total_chunks: int = Field(description="Chunks in all the matching documents.")
    directories: list[Directory] | None = Field(
        default=None,
        description="Set with truncated: each directory of the matching documents, as many "
        "as fit. A directory is a prefix that lists its documents.",
    )


def _chars(value: Any) -> int:
    """Characters of ``value`` as JSON."""
    return len(json.dumps(value))


def _text_chars(text: str) -> int:
    """Characters ``text`` takes inside a JSON string."""
    return _chars(text) - 2


def query_terms(query: str) -> frozenset[str]:
    """The words of ``query`` an excerpt is chosen by: lower-cased, longer than two characters."""
    return frozenset(word for word in _WORD.findall(query.lower()) if len(word) > 2)


def fit_hits(query: str, mode: str, hits: list[dict], budget: int = RESULT_BUDGET_CHARS) -> dict:
    """A search result of at most ``budget`` characters: ``{"query", "mode", "hits"}``.

    ``hits`` are the RAG API's (chunk_id, source_file, section_heading, score,
    text), best first. Hits take whole texts in rank order while the result stays
    within the budget; from the first that doesn't fit, each takes an excerpt in
    an equal share of what is left (a share an excerpt doesn't use passes to the
    hits after it). Every hit keeps its metadata. Only metadata too long to fit
    at all drops hits, from the end.
    """
    echo = query if len(query) <= QUERY_ECHO_CHARS else query[:QUERY_ECHO_CHARS] + "…"
    result = {"query": echo, "mode": mode, "hits": []}
    result["hits"] = fit_passages(query, hits, budget - _chars(result) + len("[]"))
    return result


def fit_passages(query: str, hits: list[dict], budget: int) -> list[dict]:
    """Passages for ``query`` as a JSON list of at most ``budget`` characters.

    ``hits`` are (chunk_id, source_file, section_heading, score, text) dicts, best
    first, and are fitted as ``fit_hits`` describes.
    """
    shaped = [
        {
            "chunk_id": hit["chunk_id"],
            "source_file": hit["source_file"],
            "section_heading": hit["section_heading"] or None,
            "score": hit["score"],
            "complete": False,
            "text": "",
        }
        for hit in hits
    ]
    while shaped and _chars(shaped) > budget:
        shaped.pop()
    room = budget - _chars(shaped)
    terms = query_terms(query)
    whole = True
    for rank, out in enumerate(shaped):
        text = hits[rank]["text"]
        whole = whole and _text_chars(text) <= room
        out["text"] = text if whole else excerpt(text, terms, room // (len(shaped) - rank))
        out["complete"] = out["text"] == text
        room -= _text_chars(out["text"]) - out["complete"]  # true is a character shorter than false
    return shaped


def fit_ask(question: str, answered: dict, budget: int = ASK_RESULT_BUDGET_CHARS) -> dict:
    """An ask result: the RAG API's answer, its citations and the passages behind it.

    ``answered`` is the RAG API's ``/v1/ask`` response. The answer and its citations
    are kept whole. Unless the service refused, the retrieved contexts it answered
    from follow as ``passages``, best first, fitted like search hits into what the
    rest leaves of ``budget``; a refusal brings none, so there is no text to fill
    the gap from. Only an answer too long for the budget makes the result longer,
    and then it has no passages.
    """
    result = AskResult.model_validate(answered | {"passages": []}).model_dump(mode="json")
    if not answered["refused"]:
        contexts = [
            {
                "chunk_id": context["chunk_id"],
                "source_file": str(context["metadata"].get("source_file", "")),
                "section_heading": context["metadata"].get("section_heading"),
                "score": context["score"],
                "text": context["text"],
            }
            for context in answered.get("contexts", [])
        ]
        room = budget - _chars(result) + len("[]")
        result["passages"] = fit_passages(question, contexts, room)
    return result


def excerpt(text: str, terms: frozenset[str], limit: int) -> str:
    """At most ``limit`` characters (inside a JSON string) of ``text``.

    All of it if it fits. Otherwise the window of consecutive lines with the most
    distinct ``terms`` (the earliest of equals), each window as long as fits from
    its first line; with no term in any window that fits, the text's start.
    """
    if _text_chars(text) <= limit:
        return text
    lines = text.split("\n")
    sizes = [_text_chars(line) for line in lines]
    found = [terms & set(_WORD.findall(line.lower())) for line in lines]
    best, most = None, 0
    for start in range(len(lines)):
        size, covered, end = -_NEWLINE_CHARS, set(), start
        while end < len(lines) and size + _NEWLINE_CHARS + sizes[end] <= limit:
            size += _NEWLINE_CHARS + sizes[end]
            covered |= found[end]
            end += 1
        if len(covered) > most:
            best, most = (start, end), len(covered)
    if best is None:
        return _prefix(text, limit)
    return "\n".join(lines[best[0] : best[1]])


def _prefix(text: str, limit: int) -> str:
    """The longest start of ``text`` within ``limit`` characters inside a JSON string."""
    return text[: _most(len(text), lambda n: _text_chars(text[:n]) <= limit)]


def fit_sources(
    documents: list[dict], total_chunks: int, budget: int = RESULT_BUDGET_CHARS
) -> dict:
    """A list_sources result of at most ``budget`` characters.

    Every document when they fit. Otherwise a count per directory (in path order,
    as many as fit) and then the first documents that fit, with how many those are.
    """
    whole = {"sources": documents, "truncated": None, "total_chunks": total_chunks}
    whole["directories"] = None
    if _chars(whole) <= budget:
        return whole
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for document in documents:
        directory = document["source_file"].rpartition("/")[0]
        count = counts[directory + "/" if directory else ""]
        count[0] += 1
        count[1] += document["chunks"]
    directories = [
        {"directory": name, "documents": n, "chunks": chunks}
        for name, (n, chunks) in sorted(counts.items())
    ]

    def shaped(shown: int, listed: int) -> dict:
        return {
            "sources": documents[:shown],
            "truncated": {"shown": shown, "of": len(documents)},
            "total_chunks": total_chunks,
            "directories": directories[:listed],
        }

    listed = _most(len(directories), lambda n: _chars(shaped(0, n)) <= budget)
    shown = _most(len(documents) - 1, lambda n: _chars(shaped(n, listed)) <= budget)
    return shaped(shown, listed)


def _most(high: int, fits) -> int:
    """The largest n in [0, high] with ``fits(n)``; ``fits`` is true up to some n, then false."""
    low = 0
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low
