"""Shared state that every node in the graph reads and updates."""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Full conversation history. add_messages appends new messages instead of overwriting.
    messages: Annotated[list, add_messages]
    question: str            # the user's latest question
    needs_research: bool     # planner's decision: search tools, or answer from chat history?
    plan: list[str]          # sub-questions to research
    sources: list[dict]      # evidence found: {id, title, source, snippet, tool}
    loops: int               # how many research rounds this turn (prevents endless loops)
    decision: str            # evaluator's decision: "enough" or "more"
    extra_query: str         # extra search query when the evaluator wants more evidence
    errors: list[str]        # tool errors, shown to the user honestly
