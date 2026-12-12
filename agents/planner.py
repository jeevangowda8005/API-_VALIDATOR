"""Agent 1: Planning Agent — translates Product Owner requirements into an API spec."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents import get_llm, invoke_structured, make_log
from agents.state import AgentSDLCState, EndpointPlan

PLANNER_SYSTEM_PROMPT = """You are a Principal API Architect in an automated software development lifecycle (SDLC).
Given a Product Owner's plain-English requirement, design a clean, production-ready FastAPI microservice specification.

Guidelines:
- Design RESTful, idiomatic FastAPI endpoints with clear HTTP methods, paths, status codes, and Pydantic v2 models.
- Always include a `GET /health` endpoint for readiness checks.
- Keep storage self-contained (e.g., thread-safe in-memory store or SQLite in local workspace without external database servers) so the API runs and passes automated pytest tests out of the box.
- Identify realistic validation constraints (min/max lengths, numeric bounds, formats, duplicate checks) and edge cases (404, 400, 409, 422).
- Identify security considerations (input sanitization, avoiding hardcoded secrets, safe error messages, no eval/exec).
"""


def _format_plan_markdown(plan: EndpointPlan) -> str:
    lines: list[str] = [
        f"# {plan.title} (`{plan.project_name}`)",
        "",
        plan.description,
        "",
        "## Endpoints",
    ]
    for ep in plan.endpoints:
        lines.append(f"- **`{ep.method.upper()} {ep.path}`** — {ep.summary}")
        lines.append(f"  - Request: {ep.request_body}")
        lines.append(f"  - Response: {ep.response_schema}")
        if ep.validation_rules:
            lines.append(f"  - Validation: {'; '.join(ep.validation_rules)}")
    if plan.data_models:
        lines.extend(["", "## Data Models", *[f"- {m}" for m in plan.data_models]])
    if plan.edge_cases:
        lines.extend(["", "## Edge Cases", *[f"- {e}" for e in plan.edge_cases]])
    if plan.security_considerations:
        lines.extend(
            [
                "",
                "## Security Considerations",
                *[f"- {s}" for s in plan.security_considerations],
            ]
        )
    return "\n".join(lines)


def planner_node(state: AgentSDLCState) -> dict[str, Any]:
    """Generate the structured architectural plan from the Product Owner requirement."""
    requirement = state["requirement"]
    plan: EndpointPlan = invoke_structured(
        EndpointPlan,
        [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Product Owner Requirement:\n"
                    f"{requirement}\n\n"
                    "Produce a complete, well-structured EndpointPlan."
                )
            ),
        ],
        llm_factory=get_llm,
    )

    plan_dict = plan.model_dump()
    plan_md = _format_plan_markdown(plan)

    return {
        "iteration": 0,
        "plan": plan_dict,
        "plan_markdown": plan_md,
        "status": "running",
        "logs": [
            make_log(
                agent="planner",
                level="success",
                iteration=0,
                message=(
                    f"Designed architecture '{plan.title}' with "
                    f"{len(plan.endpoints)} endpoint(s) and "
                    f"{len(plan.edge_cases)} edge case(s)."
                ),
                details={"project_name": plan.project_name},
            )
        ],
    }
