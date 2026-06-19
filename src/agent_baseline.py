from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-thread memory only, with no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None if force_offline else self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Simple deterministic behavior with memory scoped to one thread."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        answer = self._offline_response_from_thread(session.messages, message)
        session.messages.append({"role": "assistant", "content": answer})
        session.token_usage += estimate_tokens(answer)

        return {
            "agent": "baseline",
            "mode": "offline",
            "thread_id": thread_id,
            "answer": answer,
            "response": answer,
            "token_usage": session.token_usage,
            "prompt_tokens_processed": session.prompt_tokens_processed,
            "compactions": 0,
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Call the configured chat model while keeping memory scoped to one thread."""

        session = self.sessions.setdefault(thread_id, SessionState())
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "You are BaselineAgent. Remember only the messages in this current thread. "
                    "Do not claim to know facts from other sessions or persistent memory."
                ),
            },
            *session.messages,
            {"role": "user", "content": message},
        ]
        prompt_tokens = sum(estimate_tokens(msg["content"]) for msg in prompt_messages)

        try:
            response = self.langchain_agent.invoke(_as_langchain_messages(prompt_messages))
            answer = _response_text(response)
            mode = "live"
            live_error = None
        except Exception as exc:
            temp_messages = [*session.messages, {"role": "user", "content": message}]
            answer = self._offline_response_from_thread(temp_messages, message)
            mode = "offline_fallback"
            live_error = str(exc)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": answer})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(answer)

        result = {
            "agent": "baseline",
            "mode": mode,
            "thread_id": thread_id,
            "answer": answer,
            "response": answer,
            "token_usage": session.token_usage,
            "prompt_tokens_processed": session.prompt_tokens_processed,
            "compactions": 0,
        }
        if live_error:
            result["live_error"] = live_error
        return result

    def _maybe_build_langchain_agent(self):
        """Build a provider model when dependencies and credentials are available."""

        try:
            return build_chat_model(self.config.model)
        except Exception:
            return None

    def _offline_response_from_thread(self, messages: list[dict[str, str]], message: str) -> str:
        facts: dict[str, str] = {}
        for msg in messages:
            if msg["role"] == "user":
                facts.update(extract_profile_updates(msg["content"]))

        requested = _requested_fact_keys(message)
        if requested:
            available = [f"{_label_for(key)}: {facts[key]}" for key in requested if key in facts]
            if available:
                return "Mình chỉ nhớ trong thread này: " + "; ".join(available) + "."
            return "Mình chưa có thông tin đó trong thread hiện tại."

        updates = extract_profile_updates(message)
        if updates:
            return "Mình đã ghi nhớ tạm trong thread này."
        return "Mình đã nhận được. Baseline chỉ giữ ngữ cảnh trong thread hiện tại."


def _requested_fact_keys(message: str) -> list[str]:
    text = message.casefold()
    keys: list[str] = []
    checks = [
        ("name", ("tên", "name", "who am i", "biết")),
        ("profession", ("nghề", "công việc", "profession", "job")),
        ("location", ("ở đâu", "nơi ở", "location", "live", "based")),
        ("favorite_drink", ("đồ uống", "drink")),
        ("favorite_food", ("món ăn", "food")),
        ("pet", ("nuôi", "pet", "corgi")),
        ("response_style", ("style", "kiểu trả lời", "trả lời", "bullet")),
        ("technical_interests", ("quan tâm", "interest", "python", "ai")),
    ]
    for key, needles in checks:
        if any(needle in text for needle in needles):
            keys.append(key)
    return keys


def _label_for(key: str) -> str:
    return {
        "name": "tên",
        "profession": "nghề nghiệp",
        "location": "nơi ở",
        "favorite_drink": "đồ uống yêu thích",
        "favorite_food": "món ăn yêu thích",
        "pet": "thú cưng",
        "response_style": "style trả lời",
        "technical_interests": "mối quan tâm",
    }.get(key, key)


def _as_langchain_messages(messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    role_map = {"system": "system", "user": "human", "assistant": "ai"}
    return [(role_map.get(message["role"], "human"), message["content"]) for message in messages]


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()
