"""Agent 4: Review Agent — runs ruff & bandit static audits and performs security/quality review."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents import get_llm, invoke_structured, make_log, read_workspace_files
from agents.state import AgentSDLCState, ReviewVerdict

REVIEWER_SYSTEM_PROMPT = """You are a Principal Application Security & Code Quality Reviewer.
Evaluate the generated FastAPI application using:
1. The Product Owner's original requirement and Architectural Plan.
2. Automated pytest execution output.
3. Automated `ruff` linter findings.
4. Automated `bandit` static security findings.
5. Direct inspection of `schemas.py`, `main.py`, and `test_main.py`.

Rules for your verdict:
- Set `approved = True` ONLY when:
  a) Pytest passed completely.
  b) Ruff has zero lint errors.
  c) Bandit has zero security issues.
  d) The implementation faithfully satisfies the Product Owner requirement, validates inputs properly, handles errors cleanly, and has no logic or security flaws.
- If ANY check failed or you detect a bug/security flaw/missing requirement, set `approved = False` and provide concrete, actionable `feedback_for_developer`.
"""


def run_ruff_check(workspace_dir: str) -> tuple[bool, str]:
    """Run ruff lint check on all Python files in the workspace."""
    ws_path = Path(workspace_dir).resolve()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--isolated",
                "--line-length",
                "120",
                "--select",
                "E,F,W,B,UP",
                "--output-format",
                "json",
                ".",
            ],
            cwd=str(ws_path),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Ruff check timed out."

    raw_out = (proc.stdout or "").strip()
    if proc.returncode == 0:
        return True, "Ruff check passed with 0 issues."

    try:
        findings = json.loads(raw_out) if raw_out else []
    except json.JSONDecodeError:
        return False, (raw_out or proc.stderr or "Ruff failed with unparseable output.").strip()

    if not findings:
        err = (proc.stderr or raw_out or "Ruff exited non-zero.").strip()
        return False, err

    lines = [f"Ruff found {len(findings)} issue(s):"]
    for item in findings[:30]:
        filename = Path(item.get("filename", "")).name
        loc = item.get("location", {})
        row = loc.get("row", "?")
        col = loc.get("column", "?")
        code = item.get("code", "")
        msg = item.get("message", "")
        lines.append(f"- {filename}:{row}:{col} [{code}] {msg}")
    return False, "\n".join(lines)


def run_bandit_check(workspace_dir: str) -> tuple[bool, str]:
    """Run bandit static security analysis on application code in the workspace."""
    ws_path = Path(workspace_dir).resolve()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "bandit",
                "-r",
                ".",
                "-f",
                "json",
                "-x",
                "test_main.py",
                "-q",
            ],
            cwd=str(ws_path),
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Bandit security scan timed out."

    raw_out = (proc.stdout or "").strip()
    try:
        report = json.loads(raw_out) if raw_out else {}
    except json.JSONDecodeError:
        if proc.returncode == 0:
            return True, "Bandit scan passed with 0 issues."
        return False, (raw_out or proc.stderr or "Bandit failed.").strip()

    results = report.get("results", [])
    if not results and proc.returncode == 0:
        return True, "Bandit security scan passed with 0 issues."

    if not results:
        return False, (proc.stderr or raw_out or "Bandit exited with errors.").strip()

    lines = [f"Bandit detected {len(results)} security finding(s):"]
    for item in results[:20]:
        filename = Path(item.get("filename", "")).name
        line_no = item.get("line_number", "?")
        sev = item.get("issue_severity", "UNKNOWN")
        conf = item.get("issue_confidence", "UNKNOWN")
        test_id = item.get("test_id", "")
        text = item.get("issue_text", "")
        lines.append(f"- {filename}:{line_no} [{test_id} | {sev}/{conf}] {text}")
    return False, "\n".join(lines)


def reviewer_node(state: AgentSDLCState) -> dict[str, Any]:
    """Run ruff + bandit audits and synthesize the final security/code review verdict."""
    iteration = state.get("iteration", 1)
    max_iterations = state.get("max_iterations", 3)
    workspace_dir = state["workspace_dir"]
    requirement = state["requirement"]
    plan_markdown = state.get("plan_markdown", "")
    files = state.get("generated_files") or read_workspace_files(workspace_dir)

    test_passed = bool(state.get("test_passed", False))
    test_output = state.get("test_output", "")

    ruff_passed, ruff_output = run_ruff_check(workspace_dir)
    bandit_passed, bandit_output = run_bandit_check(workspace_dir)

    verdict: ReviewVerdict = invoke_structured(
        ReviewVerdict,
        [
            SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"## Product Owner Requirement\n{requirement}\n\n"
                    f"## Architectural Plan\n{plan_markdown}\n\n"
                    f"## `schemas.py`\n```python\n{files.get('schemas.py', '')}\n```\n\n"
                    f"## `main.py`\n```python\n{files.get('main.py', '')}\n```\n\n"
                    f"## `test_main.py`\n```python\n{files.get('test_main.py', '')}\n```\n\n"
                    f"## Pytest Passed: {test_passed}\n```\n{test_output[:3000]}\n```\n\n"
                    f"## Ruff Passed: {ruff_passed}\n```\n{ruff_output}\n```\n\n"
                    f"## Bandit Passed: {bandit_passed}\n```\n{bandit_output}\n```"
                )
            ),
        ],
        llm_factory=get_llm,
    )

    critical_issues = list(verdict.critical_issues)
    feedback_parts: list[str] = []
    if verdict.feedback_for_developer.strip():
        feedback_parts.append(verdict.feedback_for_developer.strip())

    if not test_passed:
        critical_issues.append("Pytest suite did not pass.")
        feedback_parts.append(f"Pytest failures:\n{test_output[:2000]}")
    if not ruff_passed:
        critical_issues.append("Ruff linter reported errors.")
        feedback_parts.append(f"Fix Ruff findings:\n{ruff_output}")
    if not bandit_passed:
        critical_issues.append("Bandit security scan reported findings.")
        feedback_parts.append(f"Fix Bandit security findings:\n{bandit_output}")

    # Deterministic gate: never approve if any automated check failed
    approved = bool(verdict.approved and test_passed and ruff_passed and bandit_passed)
    review_feedback = "\n\n".join(feedback_parts).strip()

    score = verdict.score
    if not approved and score >= 80:
        score = 65

    if approved:
        final_status = "approved"
    elif iteration >= max_iterations:
        final_status = "max_iterations_reached"
    else:
        final_status = "running"

    report = {
        "approved": approved,
        "score": score,
        "summary": verdict.summary,
        "critical_issues": critical_issues,
        "suggestions": verdict.suggestions,
        "ruff_passed": ruff_passed,
        "bandit_passed": bandit_passed,
        "test_passed": test_passed,
    }

    log_level = "success" if approved else "warning"
    log_msg = (
        f"Review {'APPROVED' if approved else 'CHANGES REQUESTED'} "
        f"(score: {score}/100 | ruff: {'pass' if ruff_passed else 'fail'} | "
        f"bandit: {'pass' if bandit_passed else 'fail'} | "
        f"pytest: {'pass' if test_passed else 'fail'}). {verdict.summary}"
    )

    return {
        "ruff_passed": ruff_passed,
        "ruff_output": ruff_output,
        "bandit_passed": bandit_passed,
        "bandit_output": bandit_output,
        "review_passed": approved,
        "review_feedback": review_feedback,
        "review_report": report,
        "status": final_status,
        "logs": [
            make_log(
                agent="reviewer",
                level=log_level,
                iteration=iteration,
                message=log_msg,
                details=report,
            )
        ],
    }
