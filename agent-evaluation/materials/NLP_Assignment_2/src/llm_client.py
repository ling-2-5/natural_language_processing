"""DeepSeek chat model client used by the Zero-shot baseline."""

from __future__ import annotations

from typing import Any

from langchain_deepseek import ChatDeepSeek

from src.config import Config

# The model is created once and reused for every question.
_llm: ChatDeepSeek | None = None


def create_llm(config: Config) -> ChatDeepSeek:
    """Create a ChatDeepSeek instance using explicit settings from config.

    Parameter names are the ones supported by the installed
    langchain-deepseek package (api_key, base_url, model, temperature,
    top_p, max_tokens).
    """

    try:
        return ChatDeepSeek(
            api_key=config.api_key,
            base_url=config.base_url,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )
    except Exception as exc:  # pragma: no cover - depends on installed package
        raise RuntimeError(f"Failed to create ChatDeepSeek model: {exc}") from exc


def get_llm(config: Config) -> ChatDeepSeek:
    """Return the shared model instance, creating it on first use."""

    global _llm
    if _llm is None:
        _llm = create_llm(config)
    return _llm


def generate_response(llm: ChatDeepSeek, prompt: str) -> str:
    """Send one prompt to the model and return the raw text response."""

    try:
        message: Any = llm.invoke(prompt)
    except Exception as exc:
        raise RuntimeError(f"DeepSeek API request failed: {exc}") from exc

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)
