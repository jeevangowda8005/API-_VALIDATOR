"""LangGraph stateful cyclic SDLC workflow: Planner -> Developer -> Tester -> Reviewer."""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from agents.developer import developer_node
from agents.planner import planner_node
from agents.reviewer import reviewer_node
from agents.state import AgentSDLCState
from agents.tester import tester_node


def route_after_tester(state: AgentSDLCState) -> Literal["developer", "reviewer"]:
    """Retry developer directly on test failure if iterations remain, else proceed to reviewer."""
    test_passed = bool(state.get("test_passed", False))
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 3))

    if not test_passed and iteration < max_iterations:
        return "developer"
    return "reviewer"


def route_after_reviewer(state: AgentSDLCState) -> Literal["developer", "__end__"]:
    """Finish when approved or max iterations reached; otherwise loop back to developer."""
    review_passed = bool(state.get("review_passed", False))
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 3))

    if review_passed or iteration >= max_iterations:
        return "__end__"
    return "developer"


def build_sdlc_graph():
    """Compile and return the cyclic LangGraph state machine."""
    graph = StateGraph(AgentSDLCState)

    graph.add_node("planner", planner_node)
    graph.add_node("developer", developer_node)
    graph.add_node("tester", tester_node)
    graph.add_node("reviewer", reviewer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "developer")
    graph.add_edge("developer", "tester")

    graph.add_conditional_edges(
        "tester",
        route_after_tester,
        {
            "developer": "developer",
            "reviewer": "reviewer",
        },
    )
    graph.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {
            "developer": "developer",
            "__end__": END,
        },
    )

    return graph.compile()


sdlc_graph = build_sdlc_graph()
