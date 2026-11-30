from orchestrator.agents.specialists.base import SpecialistAgent, SpecialistError
from orchestrator.llm.clients import LLMClient
from orchestrator.tools.registry import ToolRegistry


class ResearchSpecialist(SpecialistAgent):
    name = "research"
    ROLE = (
        "You research topics in the team's indexed documentation (the rag_ tools) "
        "and on the web (web_search), with whichever of these tools you are given, "
        "and gather sourced facts. For a question the documentation should answer, call "
        "rag_ask first. Its answer summarises the passages it returns with it and can "
        "leave a point out or reword it: take each point you report or write from those "
        "passages. Use rag_search to find where something is documented, to quote "
        "exact wording, to gather material for a longer document, or to double-check a "
        "refusal. When rag_ask returns refused=true and no search turns up the answer, "
        "report it as not documented; never fill the gap from your own knowledge. When "
        "the task asks for a file, you write it into the task workspace yourself (file_write)."
    )


class AnalysisSpecialist(SpecialistAgent):
    name = "analysis"
    ROLE = "You extract and analyze data using SQL queries and Python code."


class WritingSpecialist(SpecialistAgent):
    name = "writing"
    ROLE = "You write clear drafts, summaries, and memos, saving deliverables to files."


class CodeSpecialist(SpecialistAgent):
    name = "code"
    ROLE = "You write and execute Python code in a sandbox to produce results."


def make_specialists(llm: LLMClient, registry: ToolRegistry) -> dict[str, SpecialistAgent]:
    return {
        cls.name: cls(llm, registry)
        for cls in (ResearchSpecialist, AnalysisSpecialist, WritingSpecialist, CodeSpecialist)
    }


__all__ = [
    "AnalysisSpecialist",
    "CodeSpecialist",
    "ResearchSpecialist",
    "SpecialistAgent",
    "SpecialistError",
    "WritingSpecialist",
    "make_specialists",
]
