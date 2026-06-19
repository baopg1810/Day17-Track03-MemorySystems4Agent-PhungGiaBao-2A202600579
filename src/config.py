from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from model_provider import ProviderConfig, normalize_provider


@dataclass
class LabConfig:
    """Shared configuration for paths, compaction, and model providers."""

    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Load environment variables and return a complete lab configuration."""

    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    env_path = root / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
        except ImportError:
            pass
        else:
            load_dotenv(env_path)

    state_dir = Path(os.getenv("LAB_STATE_DIR", root / "state")).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)

    provider = normalize_provider(os.getenv("LLM_PROVIDER", "openai"))
    model_name = os.getenv("LLM_MODEL", _default_model_for(provider))
    judge_provider = normalize_provider(os.getenv("JUDGE_LLM_PROVIDER", provider))
    judge_model_name = os.getenv("JUDGE_LLM_MODEL", _default_model_for(judge_provider))

    return LabConfig(
        base_dir=root,
        data_dir=root / "data",
        state_dir=state_dir,
        compact_threshold_tokens=int(os.getenv("COMPACT_THRESHOLD_TOKENS", "900")),
        compact_keep_messages=int(os.getenv("COMPACT_KEEP_MESSAGES", "6")),
        model=_provider_config(provider, model_name, "LLM"),
        judge_model=_provider_config(judge_provider, judge_model_name, "JUDGE_LLM"),
    )


def _default_model_for(provider: str) -> str:
    defaults = {
        "openai": "gpt-4o-mini",
        "custom": "gpt-4o-mini",
        "gemini": "gemini-1.5-flash",
        "anthropic": "claude-3-5-haiku-latest",
        "ollama": "llama3.1",
        "openrouter": "openai/gpt-4o-mini",
    }
    return defaults[provider]


def _provider_config(provider: str, model_name: str, prefix: str) -> ProviderConfig:
    provider_keys = {
        "openai": "OPENAI_API_KEY",
        "custom": "CUSTOM_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "ollama": "OLLAMA_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    provider_base_urls = {
        "custom": "CUSTOM_BASE_URL",
        "ollama": "OLLAMA_BASE_URL",
        "openrouter": "OPENROUTER_BASE_URL",
    }
    return ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=float(os.getenv(f"{prefix}_TEMPERATURE", os.getenv("LLM_TEMPERATURE", "0.2"))),
        api_key=os.getenv(f"{prefix}_API_KEY") or os.getenv(provider_keys.get(provider, "")),
        base_url=os.getenv(f"{prefix}_BASE_URL") or os.getenv(provider_base_urls.get(provider, "")),
    )
