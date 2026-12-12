"""Shared LangGraph state and structured schemas for the Agentic SDLC pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field


class EndpointSpec(BaseModel):
    """Specification for a single API endpoint."""

    method: str = Field(description="HTTP method (GET, POST, PUT, PATCH, DELETE)")
    path: str = Field(description="URL route path, e.g. /items/{item_id}")
    summary: str = Field(description="Short summary of what the endpoint does")
    request_body: str = Field(
        default="None",
        description="Expected JSON request schema or query/path parameters",
    )
    response_schema: str = Field(
        description="Expected JSON response schema and HTTP status codes"
    )
    validation_rules: list[str] = Field(
        default_factory=list,
        description="Input validation constraints and edge-case rules",
    )


class EndpointPlan(BaseModel):
    """Structured architectural plan produced by the Planning Agent."""

    project_name: str = Field(description="Short snake_case project slug")
    title: str = Field(description="Human-readable API service title")
    description: str = Field(description="High-level architectural summary")
    endpoints: list[EndpointSpec] = Field(
        description="List of endpoints to implement"
    )
    data_models: list[str] = Field(
        default_factory=list,
        description="Pydantic models and in-memory/data structures required",
    )
    edge_cases: list[str] = Field(
        default_factory=list,
        description="Error states, boundary inputs, and edge cases to handle",
    )
    security_considerations: list[str] = Field(
        default_factory=list,
        description="Security best practices (validation, sanitization, no secrets, etc.)",
    )


class GeneratedCodeBundle(BaseModel):
    """Structured code output from the Developer Agent."""

    main_py: str = Field(
        description="Complete, self-contained FastAPI application code for main.py"
    )
    schemas_py: str = Field(
        description="Complete Pydantic models and helper schemas for schemas.py"
    )
    requirements_txt: str = Field(
        description="Minimal pip requirements needed to run the generated FastAPI app"
    )
    readme_md: str = Field(
        description="Concise README.md with run instructions and example curl calls"
    )
    implementation_notes: str = Field(
        default="",
        description="Summary of design choices or fixes made in this iteration",
    )


class GeneratedTests(BaseModel):
    """Structured pytest suite output from the Tester Agent."""

    test_main_py: str = Field(
        description="Complete pytest test suite using fastapi.testclient.TestClient"
    )
    test_strategy: str = Field(
        default="",
        description="Brief summary of test cases covered",
    )


class ReviewVerdict(BaseModel):
    """Structured code & security review verdict from the Review Agent."""

    approved: bool = Field(
        description="True only if tests pass, static checks are clean, and implementation meets requirements"
    )
    score: int = Field(
        ge=0,
        le=100,
        description="Overall quality and security readiness score from 0 to 100",
    )
    summary: str = Field(description="Concise executive summary of the review")
    critical_issues: list[str] = Field(
        default_factory=list,
        description="Blocking correctness, security, lint, or test issues that must be fixed",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Non-blocking recommendations or improvements",
    )
    feedback_for_developer: str = Field(
        default="",
        description="Specific actionable instructions for the Developer Agent if rejected",
    )


class AgentSDLCState(TypedDict, total=False):
    """Shared LangGraph state flowing across Planner -> Developer -> Tester -> Reviewer."""

    run_id: str
    workspace_dir: str
    requirement: str
    iteration: int
    max_iterations: int

    # Planner outputs
    plan: dict[str, Any]
    plan_markdown: str

    # Developer outputs
    generated_files: dict[str, str]
    implementation_notes: str

    # Tester outputs
    test_code: str
    test_passed: bool
    test_output: str
    test_summary: dict[str, Any]

    # Reviewer outputs
    ruff_passed: bool
    ruff_output: str
    bandit_passed: bool
    bandit_output: str
    review_passed: bool
    review_feedback: str
    review_report: dict[str, Any]

    # Lifecycle & streaming logs
    status: str
    logs: Annotated[list[dict[str, Any]], operator.add]
