from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProviderConfig:
    """Provider configuration shared by the agents."""

    provider: str
    model_name: str
    temperature: float
    api_key: str | None = None
    base_url: str | None = None


def normalize_provider(value: str) -> str:
    """Normalize supported provider names and a few common aliases."""

    normalized = (value or "openai").strip().lower().replace("-", "_")
    aliases = {
        "anthorpic": "anthropic",
        "claude": "anthropic",
        "google": "gemini",
        "google_genai": "gemini",
        "open_router": "openrouter",
        "openai_compatible": "custom",
        "local": "ollama",
    }
    normalized = aliases.get(normalized, normalized)
    supported = {"openai", "custom", "gemini", "anthropic", "ollama", "openrouter"}
    if normalized not in supported:
        raise ValueError(f"Unsupported provider '{value}'. Supported providers: {sorted(supported)}")
    return normalized


def build_chat_model(config: ProviderConfig):
    """Instantiate a LangChain chat model for the selected provider.

    Imports are intentionally lazy so the offline lab and tests can run without
    every optional provider SDK installed.
    """

    provider = normalize_provider(config.provider)

    if provider in {"openai", "custom", "openrouter"}:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError("Install langchain-openai to use OpenAI-compatible providers.") from exc

        base_url = config.base_url
        if provider == "openrouter":
            base_url = base_url or "https://openrouter.ai/api/v1"
        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if provider in {"custom", "openrouter"} and base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError("Install langchain-google-genai to use Gemini.") from exc
        kwargs = {"model": config.model_name, "temperature": config.temperature}
        if config.api_key:
            kwargs["google_api_key"] = config.api_key
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ImportError("Install langchain-anthropic to use Anthropic.") from exc
        kwargs = {"model": config.model_name, "temperature": config.temperature}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        return ChatAnthropic(**kwargs)

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ImportError("Install langchain-ollama to use Ollama.") from exc
        kwargs = {"model": config.model_name, "temperature": config.temperature}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOllama(**kwargs)

    raise ValueError(f"Unsupported provider '{config.provider}'.")
