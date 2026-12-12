"""Shared agent utilities, environment loading, and Gemini LLM factory."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARENT_ROOT = PROJECT_ROOT.parent


def load_environment() -> None:
    """Load environment variables from local and parent .env files."""
    for env_path in (PROJECT_ROOT / ".env", PARENT_ROOT / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)


def get_gemini_api_key() -> str:
    """Resolve the Gemini API key from supported environment variable names."""
    load_environment()
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value:
            return value
    raise RuntimeError(
        "Missing Gemini API key. Set GEMINI_API_KEY (or API_KEY) in .env."
    )


DEFAULT_MODEL = "gemini-3.5-flash-lite"


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    load_environment()
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_llm(temperature: float | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model instance."""
    api_key = get_gemini_api_key()
    kwargs: dict[str, Any] = {
        "model": get_model_name(),
        "google_api_key": api_key,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def invoke_structured(
    schema: type[Any],
    messages: list[Any],
    retries: int = 2,
    llm_factory: Any = None,
) -> Any:
    """Invoke the configured LLM with structured output and retry on transient parse errors."""
    factory = llm_factory or get_llm
    llm = factory().with_structured_output(schema)
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            last_exc = exc
            if attempt >= retries:
                raise
    raise last_exc  # pragma: no cover


def make_log(
    agent: str,
    message: str,
    level: str = "info",
    iteration: int = 0,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured log entry for streaming to the Product Owner UI."""
    entry: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "agent": agent,
        "level": level,
        "iteration": iteration,
        "message": message,
    }
    if details is not None:
        entry["details"] = details
    return entry


def strip_code_fences(text: str) -> str:
    """Remove accidental markdown code fences around generated file contents."""
    cleaned = text.strip()
    fence_match = re.match(
        r"^```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)\n```$",
        cleaned,
        flags=re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).rstrip() + "\n"
    return cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")


def write_workspace_file(workspace_dir: str, rel_path: str, content: str) -> Path:
    """Safely write a file inside the isolated run workspace directory."""
    base = Path(workspace_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = (base / rel_path).resolve()
    if base != target and base not in target.parents:
        raise ValueError(f"Unsafe workspace path rejected: {rel_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def read_workspace_files(workspace_dir: str) -> dict[str, str]:
    """Read generated text files from the run workspace directory."""
    base = Path(workspace_dir).resolve()
    if not base.is_dir():
        return {}
    files: dict[str, str] = {}
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        if "__pycache__" in rel or ".pytest_cache" in rel or rel.endswith(".pyc"):
            continue
        try:
            files[rel] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return files
