import operator
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """Shared state schema for the LangGraph multi-agent pipeline."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    topic: str
    model: str
    page_min: int
    page_max: int
    research: str                 # Raw research from the Researcher
    sections: list                # List of section dicts from Planner
    shared_context: str           # Consistency brief all Writers must follow
    section_assignment: dict      # Current section assignment (used by Send())
    section_outputs: Annotated[list, operator.add]  # Accumulates from parallel Writers
    final_report: str             # Final assembled markdown report
    sender: str
    next: str
