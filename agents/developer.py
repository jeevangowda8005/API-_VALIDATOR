"""Agent 2: Developer Agent — writes and refines production FastAPI code."""

from __future__ import annotations

import subprocess
import sys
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
from agents.state import AgentSDLCState, GeneratedCodeBundle

DEVELOPER_SYSTEM_PROMPT = """You are a Senior Backend Python Engineer specializing in FastAPI and Pydantic v2.
Your job is to implement (or fix) a production-ready FastAPI microservice inside an isolated workspace.

Strict Coding & Security Standards:
1. Files to produce:
   - `main.py`: Must expose `app = FastAPI(...)`, import models using `from schemas import ...` (top-level import, NOT relative `.schemas`), and implement all planned endpoints plus `GET /health`.
   - `schemas.py`: Pydantic v2 models (`BaseModel`, `Field`, `ConfigDict`, `field_validator` where appropriate).
   - `requirements.txt`: Minimal runtime dependencies (`fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `pydantic>=2.9.0`, `pytest>=8.3.0`, `httpx>=0.27.0`).
   - `readme_md`: Clear README with setup, run (`uvicorn main:app --reload`), and curl examples.
2. Compatibility & Code Quality:
   - Place ALL `import` / `from ... import ...` statements strictly at the very top of each file before any constants or code (`ruff` E402).
   - Use Python 3.12+ standard typing (`list[...]`, `dict[...]`, `str | None`).
   - For string enums, ALWAYS use `from enum import StrEnum` (`class MyEnum(StrEnum):`) instead of `(str, Enum)` so `ruff` UP042 passes.
   - NEVER shadow imported type names with Pydantic field names (a classic Pydantic v2 crash): e.g. if a field is named `date` or `datetime`, NEVER write `from datetime import date` followed by `date: date`! Instead use `import datetime as dt` and annotate `date: dt.date` (and `created_at: dt.datetime`).
   - Do NOT use `pydantic` v1 syntax (`@validator`, `.dict()`, `class Config:`). Use `model_dump()`, `model_config = ConfigDict(...)`, `@field_validator`.
   - Do NOT use `datetime.utcnow()` (deprecated); use `dt.datetime.now(UTC)` (`from datetime import UTC`).
   - In FastAPI, ALWAYS register static routes (e.g. `/expenses/summary`, `/items/search`) BEFORE parameterized routes (e.g. `/expenses/{expense_id}`, `/items/{item_id}`) so static paths are never swallowed by path parameters.
   - Must pass `ruff check` cleanly: no unused imports, no unused variables, clean formatting, line lengths <= 100 chars.
   - Must pass `bandit` security checks cleanly: NEVER import or use `random` (Bandit B311) — use `secrets.choice` / `secrets.token_urlsafe` / `uuid.uuid4` instead; use `hashlib.sha256` (never `md5`/`sha1`); NO `assert` statements in `main.py` or `schemas.py`; NO `eval`/`exec`/`pickle`; NO `subprocess` with `shell=True`; NO hardcoded secrets; NO binding to `0.0.0.0` in code; NO SQL string concatenation.
   - Make storage self-contained and thread-safe using `threading.RLock()` (NEVER non-reentrant `threading.Lock()`, which deadlocks if a locked function calls a helper that also acquires the lock) so tests run deterministically without external services.
   - Never leave markdown code fences inside the file strings.
"""


def developer_node(state: AgentSDLCState) -> dict[str, Any]:
    """Generate or revise the FastAPI service files in the run workspace."""
    iteration = state.get("iteration", 0) + 1
    workspace_dir = state["workspace_dir"]
    requirement = state["requirement"]
    plan_markdown = state.get("plan_markdown", "")

    feedback_sections: list[str] = []
    if iteration > 1:
        if state.get("test_passed") is False and state.get("test_output"):
            feedback_sections.append(
                "### Failing Pytest Output from Previous Iteration\n"
                f"```\n{state['test_output'][:4000]}\n```"
            )
        if state.get("review_feedback"):
            feedback_sections.append(
                "### Reviewer / Static Analysis Feedback\n"
                f"{state['review_feedback']}"
            )
        if state.get("ruff_passed") is False and state.get("ruff_output"):
            feedback_sections.append(
                f"### Ruff Lint Errors\n```\n{state['ruff_output'][:2000]}\n```"
            )
        if state.get("bandit_passed") is False and state.get("bandit_output"):
            feedback_sections.append(
                f"### Bandit Security Issues\n```\n{state['bandit_output'][:2000]}\n```"
            )

        existing_files = state.get("generated_files") or {}
        if existing_files:
            code_context = []
            for fname in ("schemas.py", "main.py", "test_main.py"):
                if fname in existing_files:
                    code_context.append(
                        f"#### Current `{fname}`\n```python\n{existing_files[fname]}\n```"
                    )
            if code_context:
                feedback_sections.append("\n\n".join(code_context))

    prompt_parts = [
        f"Iteration: {iteration}",
        f"## Product Owner Requirement\n{requirement}",
        f"## Architectural Plan\n{plan_markdown}",
    ]
    if feedback_sections:
        prompt_parts.append(
            "## Issues to Fix in This Iteration\n"
            + "\n\n".join(feedback_sections)
            + "\n\nFix ALL reported errors, test failures, lint errors, and security findings."
        )
    else:
        prompt_parts.append(
            "Implement the complete FastAPI application cleanly from the architectural plan."
        )

    bundle: GeneratedCodeBundle = invoke_structured(
        GeneratedCodeBundle,
        [
            SystemMessage(content=DEVELOPER_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(prompt_parts)),
        ],
        llm_factory=get_llm,
    )

    files_to_write = {
        "schemas.py": strip_code_fences(bundle.schemas_py),
        "main.py": strip_code_fences(bundle.main_py),
        "requirements.txt": strip_code_fences(bundle.requirements_txt),
        "README.md": strip_code_fences(bundle.readme_md),
    }

    for filename, content in files_to_write.items():
        write_workspace_file(workspace_dir, filename, content)

    subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--line-length", "100", "main.py", "schemas.py"],
        cwd=workspace_dir,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    generated_files = read_workspace_files(workspace_dir)
    action_word = "Implemented" if iteration == 1 else "Revised"

    return {
        "iteration": iteration,
        "generated_files": generated_files,
        "implementation_notes": bundle.implementation_notes,
        "logs": [
            make_log(
                agent="developer",
                level="info",
                iteration=iteration,
                message=(
                    f"{action_word} FastAPI codebase ({', '.join(files_to_write.keys())}). "
                    f"{bundle.implementation_notes}".strip()
                ),
            )
        ],
    }
