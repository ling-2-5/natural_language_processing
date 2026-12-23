"""Project configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load the project-root .env explicitly so the result does not depend on the
# current working directory. Existing shell environment variables take priority.
load_dotenv(dotenv_path=ENV_PATH)


@dataclass(frozen=True)
class Config:
    """Runtime settings for the Zero-shot baseline."""

    api_key: str
    base_url: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def load_config() -> Config:
    """Read and validate configuration from the environment.

    Raises a clear error when DEEPSEEK_API_KEY is missing instead of failing
    later inside the API client.
    """

    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not configured. Set your real DeepSeek API key "
            f"in {ENV_PATH} (copy .env.example to .env if needed)."
        )

    return Config(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        temperature=_get_float("TEMPERATURE", 0.0),
        top_p=_get_float("TOP_P", 1.0),
        max_tokens=_get_int("MAX_TOKENS", 20),
    )
