from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: short-term memory + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None if force_offline else self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a response using the deterministic offline path."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced lifecycle for tests and offline benchmark."""

        for key, value in extract_profile_updates(message).items():
            self.profile_store.upsert_fact(user_id, key, value, confidence=0.9)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        answer = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(answer)

        return {
            "agent": "advanced",
            "mode": "offline",
            "thread_id": thread_id,
            "memory_path": str(self.profile_store.path_for(user_id)),
            "answer": answer,
            "response": answer,
            "token_usage": self.thread_tokens[thread_id],
            "prompt_tokens_processed": self.thread_prompt_tokens[thread_id],
            "memory_growth_bytes": self.memory_file_size(user_id),
            "compactions": self.compaction_count(thread_id),
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Call the configured chat model with User.md and compact memory context."""

        for key, value in extract_profile_updates(message).items():
            self.profile_store.upsert_fact(user_id, key, value, confidence=0.9)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        prompt_messages = self._build_live_messages(user_id, thread_id)

        try:
            response = self.langchain_agent.invoke(_as_langchain_messages(prompt_messages))
            answer = _response_text(response)
            mode = "live"
            live_error = None
        except Exception as exc:
            answer = self._offline_response(user_id, thread_id, message)
            mode = "offline_fallback"
            live_error = str(exc)

        self.compact_memory.append(thread_id, "assistant", answer)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(answer)

        result = {
            "agent": "advanced",
            "mode": mode,
            "thread_id": thread_id,
            "memory_path": str(self.profile_store.path_for(user_id)),
            "answer": answer,
            "response": answer,
            "token_usage": self.thread_tokens[thread_id],
            "prompt_tokens_processed": self.thread_prompt_tokens[thread_id],
            "memory_growth_bytes": self.memory_file_size(user_id),
            "compactions": self.compaction_count(thread_id),
        }
        if live_error:
            result["live_error"] = live_error
        return result

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate profile + compact summary + recent message context."""

        profile_text = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)
        messages = context["messages"]
        assert isinstance(messages, list)
        recent_text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)
        combined = "\n".join([profile_text, str(context.get("summary", "")), recent_text])
        return estimate_tokens(combined)

    def _build_live_messages(self, user_id: str, thread_id: str) -> list[dict[str, str]]:
        profile_text = self.profile_store.read_text(user_id).strip() or "(No persistent profile yet.)"
        context = self.compact_memory.context(thread_id)
        messages = context["messages"]
        assert isinstance(messages, list)
        summary = str(context.get("summary", "")).strip() or "(No compact summary yet.)"
        system_prompt = (
            "You are AdvancedAgent. Use three memory layers carefully:\n"
            "1. Persistent user profile from User.md.\n"
            "2. Compact summary of older thread context.\n"
            "3. Recent thread messages.\n\n"
            "Use persistent facts for cross-session recall, but do not invent facts. "
            "If a fact is missing or uncertain, say so briefly.\n\n"
            f"User.md:\n{profile_text}\n\n"
            f"Compact summary:\n{summary}"
        )
        return [{"role": "system", "content": system_prompt}, *messages]

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Answer recall questions from User.md and acknowledge normal turns."""

        facts = self.profile_store.facts(user_id)
        requested = _requested_fact_keys(message)
        if requested:
            available = [f"{_label_for(key)}: {facts[key]}" for key in requested if key in facts]
            if available:
                return "Mình nhớ được: " + "; ".join(available) + "."
            return "Mình chưa thấy fact đủ chắc trong User.md cho câu hỏi này."

        updates = extract_profile_updates(message)
        if updates:
            changed = ", ".join(_label_for(key) for key in updates)
            return f"Mình đã cập nhật User.md cho các mục: {changed}."

        if facts:
            style = facts.get("response_style", "ngắn gọn")
            return f"Mình đã nhận được. Mình sẽ giữ câu trả lời theo style: {style}."
        return "Mình đã nhận được và sẽ lưu các fact ổn định khi đủ chắc."

    def _maybe_build_langchain_agent(self):
        """Build a provider model when optional dependencies are available."""

        try:
            return build_chat_model(self.config.model)
        except Exception:
            return None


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
        ("technical_interests", ("quan tâm", "mối quan tâm", "interest", "python", "ai")),
        ("learning_goal", ("mục tiêu", "goal")),
        ("priority", ("ưu tiên", "priority")),
    ]
    for key, needles in checks:
        if any(needle in text for needle in needles):
            keys.append(key)
    if ("tóm tắt" in text or "summary" in text) and not keys:
        keys.extend(["name", "profession", "location", "technical_interests", "response_style"])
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
        "learning_goal": "mục tiêu học tập",
        "priority": "ưu tiên",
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
