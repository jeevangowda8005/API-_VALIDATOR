"""Agent 3: Tester Agent — generates a pytest suite and executes it in the workspace."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents import (
    get_llm,
    invoke_structured,
    make_log,
    read_workspace_files,
    strip_code_fences,
    write_workspace_file,
)
from agents.state import AgentSDLCState, GeneratedTests

TESTER_SYSTEM_PROMPT = """You are a Staff QA Automation Engineer writing pytest integration tests for a FastAPI service.

Requirements for `test_main.py`:
1. Import the FastAPI app using `from main import app` and create a `TestClient(app)` from `fastapi.testclient`.
2. Write thorough, independent, deterministic pytest tests covering:
   - `GET /health` returns 200.
   - Happy-path behavior for every planned endpoint (status codes, JSON payload shape, persisted/returned fields).
   - Input validation errors (422 Unprocessable Entity) for missing/invalid fields.
   - Error & edge-case behavior (404 Not Found, 400/409 conflict or bad request where applicable).
3. Ensure tests do NOT depend on hard-coded state from previous test runs if run multiple times, or clean up / use unique identifiers per test.
4. When testing HTTP redirect endpoints (301/302/307/308), ALWAYS pass `follow_redirects=False` to `client.get(...)` so TestClient does not attempt external network calls.
5. Keep code clean so it passes `ruff check` (no unused imports, no unused variables, clean formatting, line length <= 100 chars, use `StrEnum` if needed).
6. Ensure every decorator (such as `@pytest.fixture(autouse=True)`) is immediately followed by a complete, valid `def ...():` function definition. Verify Python syntax carefully.
7. Only assert behavior that aligns with the Architectural Plan and the actual implemented endpoints in `main.py` and `schemas.py`.
8. Never include markdown code fences inside `test_main_py`.
"""


def _parse_pytest_counts(output: str, returncode: int) -> dict[str, Any]:
    """Extract passed/failed/error counts from pytest summary output."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "returncode": returncode}
    for key, pattern in (
        ("passed", r"(\d+)\s+passed"),
        ("failed", r"(\d+)\s+failed"),
        ("errors", r"(\d+)\s+error(?:s)?"),
        ("skipped", r"(\d+)\s+skipped"),
    ):
        match = re.search(pattern, output)
        if match:
            counts[key] = int(match.group(1))
    counts["total"] = counts["passed"] + counts["failed"] + counts["errors"]
    return counts


def run_pytest_in_workspace(workspace_dir: str, timeout_seconds: int = 30) -> tuple[bool, str, dict[str, Any]]:
    """Execute pytest inside the isolated workspace directory and return results."""
    ws_path = Path(workspace_dir).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ws_path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "--tb=short", "test_main.py"],
            cwd=str(ws_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        combined = combined.strip()
        summary = _parse_pytest_counts(combined, proc.returncode)
        passed = proc.returncode == 0 and summary["passed"] > 0
        return passed, combined, summary
    except subprocess.TimeoutExpired as exc:
        msg = (
            f"Pytest timed out after {timeout_seconds}s. "
            "Likely cause: a thread deadlock (e.g. nested `with threading.Lock():` — use `threading.RLock()` "
            "or avoid nested lock acquisition) or an infinite loop.\n"
            f"{exc.stdout or ''}\n{exc.stderr or ''}"
        ).strip()
        return False, msg, {"passed": 0, "failed": 0, "errors": 1, "skipped": 0, "total": 1, "returncode": -1}


def _validate_python_syntax(code: str) -> str | None:
    """Return None if Python syntax is valid, otherwise a concise error string."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg} ({exc.text!r})"


def tester_node(state: AgentSDLCState) -> dict[str, Any]:
    """Generate test_main.py from the plan and generated code, then run pytest."""
    iteration = state.get("iteration", 1)
    workspace_dir = state["workspace_dir"]
    requirement = state["requirement"]
    plan_markdown = state.get("plan_markdown", "")
    files = state.get("generated_files") or read_workspace_files(workspace_dir)

    schemas_code = files.get("schemas.py", "")
    main_code = files.get("main.py", "")

    previous_context = ""
    if iteration > 1 and (
        state.get("test_output") or state.get("review_feedback") or state.get("ruff_output")
    ):
        previous_context = (
            f"\n\n## Previous Iteration Context (Iteration {iteration - 1})\n"
            f"Previous test output:\n```\n{(state.get('test_output') or '')[:2000]}\n```\n"
            f"Ruff lint output:\n```\n{(state.get('ruff_output') or '')[:1500]}\n```\n"
            f"Reviewer feedback:\n{state.get('review_feedback') or 'None'}\n"
        )

    tests: GeneratedTests = invoke_structured(
        GeneratedTests,
        [
            SystemMessage(content=TESTER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"## Product Owner Requirement\n{requirement}\n\n"
                    f"## Architectural Plan\n{plan_markdown}\n\n"
                    f"## `schemas.py`\n```python\n{schemas_code}\n```\n\n"
                    f"## `main.py`\n```python\n{main_code}\n```"
                    f"{previous_context}\n\n"
                    "Generate a complete, syntactically valid `test_main.py`."
                )
            ),
        ],
        llm_factory=get_llm,
    )

    test_code = strip_code_fences(tests.test_main_py)
    syntax_err = _validate_python_syntax(test_code)
    if syntax_err:
        repaired: GeneratedTests = invoke_structured(
            GeneratedTests,
            [
                SystemMessage(content=TESTER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Your previous `test_main.py` failed Python syntax parsing:\n{syntax_err}\n\n"
                        f"Broken code:\n```python\n{test_code}\n```\n\n"
                        "Return the complete, fixed, syntactically valid `test_main.py`."
                    )
                ),
            ],
            llm_factory=get_llm,
        )
        test_code = strip_code_fences(repaired.test_main_py)

    write_workspace_file(workspace_dir, "test_main.py", test_code)

    subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--line-length", "100", "test_main.py"],
        cwd=workspace_dir,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    test_code = read_workspace_files(workspace_dir).get("test_main.py", test_code)

    passed, test_output, summary = run_pytest_in_workspace(workspace_dir)
    updated_files = read_workspace_files(workspace_dir)

    log_level = "success" if passed else "warning"
    log_msg = (
        f"Pytest {'PASSED' if passed else 'FAILED'}: "
        f"{summary['passed']} passed, {summary['failed']} failed, {summary['errors']} error(s)."
    )

    return {
        "test_code": test_code,
        "test_passed": passed,
        "test_output": test_output,
        "test_summary": summary,
        "generated_files": updated_files,
        "logs": [
            make_log(
                agent="tester",
                level=log_level,
                iteration=iteration,
                message=log_msg,
                details=summary,
            )
        ],
    }
