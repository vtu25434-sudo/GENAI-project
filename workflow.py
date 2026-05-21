"""
LangGraph Workflow — Sequential pipeline with parallel Writers node
===================================================================
Pipeline:
  Supervisor → Researcher → Supervisor → Planner → Supervisor
  → Writers (asyncio.gather for ALL sections concurrently)
  → Supervisor → Assembler → Supervisor → Reviewer → END
"""

from langgraph.graph import StateGraph, END
from state import AgentState
from agents import (
    researcher_node,
    planner_node,
    writers_node,
    assembler_node,
    reviewer_node,
    supervisor_node,
)

# Build graph
workflow = StateGraph(AgentState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Researcher", researcher_node)
workflow.add_node("Planner", planner_node)
workflow.add_node("Writers", writers_node)       # async node: runs all writers concurrently
workflow.add_node("Assembler", assembler_node)
workflow.add_node("Reviewer", reviewer_node)

workflow.set_entry_point("Supervisor")

# All worker nodes return to Supervisor
workflow.add_edge("Researcher", "Supervisor")
workflow.add_edge("Planner", "Supervisor")
workflow.add_edge("Writers", "Supervisor")
workflow.add_edge("Assembler", "Supervisor")
workflow.add_edge("Reviewer", "Supervisor")

# Supervisor routes
workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next"],
    {
        "Researcher": "Researcher",
        "Planner": "Planner",
        "Writers": "Writers",
        "Assembler": "Assembler",
        "Reviewer": "Reviewer",
        "FINISH": END,
    },
)

app = workflow.compile()
