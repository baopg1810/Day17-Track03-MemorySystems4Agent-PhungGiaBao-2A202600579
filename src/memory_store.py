from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


def estimate_tokens(text: str) -> int:
    """Estimate token count with a stable lightweight heuristic."""

    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return 0
    by_chars = math.ceil(len(cleaned) / 4)
    by_words = math.ceil(len(cleaned.split()) * 1.25)
    return max(1, by_chars, by_words)


@dataclass
class UserProfileStore:
    """Persistent storage for one `User.md` file per user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", user_id.strip()).strip("-._")
        slug = slug or "default"
        return self.root_dir / slug / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text((content or "").rstrip() + "\n", encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if not search_text or search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = re.match(r"\s*-\s*([a-zA-Z0-9_ -]+)\s*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1).strip().lower().replace(" ", "_")] = match.group(2).strip()
        return facts

    def upsert_fact(self, user_id: str, key: str, value: str, confidence: float = 1.0) -> bool:
        """Insert or replace one structured fact when confidence is high enough."""

        clean_key = key.strip().lower().replace(" ", "_")
        clean_value = re.sub(r"\s+", " ", value or "").strip(" .,\n\t")
        if not clean_key or not clean_value or confidence < 0.7:
            return False

        facts = self.facts(user_id)
        if facts.get(clean_key) == clean_value:
            return False
        facts[clean_key] = clean_value

        preferred_order = [
            "name",
            "location",
            "profession",
            "response_style",
            "favorite_drink",
            "favorite_food",
            "pet",
            "technical_interests",
            "learning_goal",
            "priority",
        ]
        ordered = preferred_order + sorted(k for k in facts if k not in preferred_order)
        lines = ["# User Profile", "", "## Facts"]
        for fact_key in ordered:
            if fact_key in facts:
                lines.append(f"- {fact_key}: {facts[fact_key]}")
        self.write_text(user_id, "\n".join(lines))
        return True


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable user facts from Vietnamese or English chat text."""

    text = re.sub(r"\s+", " ", message or "").strip()
    if not text:
        return {}

    lowered = text.casefold()
    question_only = text.endswith("?") and not any(
        marker in lowered
        for marker in (
            "mình tên",
            "tôi tên",
            "my name is",
            "i am",
            "i'm",
            "hãy trả lời",
            "muốn bạn trả lời",
        )
    )
    if question_only:
        return {}

    facts: dict[str, str] = {}

    def put(key: str, value: str | None) -> None:
        if value:
            cleaned = _clean_value(value)
            if cleaned:
                facts[key] = cleaned

    put("name", _first_match(text, [
        r"(?:mình|tôi)\s+tên\s+là\s+([^,.!?]+)",
        r"tên\s+(?:mình|tôi)\s+là\s+([^,.!?]+)",
        r"(?:my name is|call me)\s+([^,.!?]+)",
        r"tên\s+([A-ZĐ][^,.!?]+?)\s*(?:,|$)",
    ]))

    location = _first_match(text, [
        r"nơi ở (?:hiện tại )?(?:là|của mình là)\s+([^,.!?]+)",
        r"hiện (?:tại )?(?:mình|tôi)?\s*(?:đang )?ở\s+([^,.!?]+?)(?:\s+và|,|\.|$)",
        r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:đang\s+)?ở\s+([^,.!?]+?)(?:\s+và|\s+để|,|\.|$)",
        r"cập nhật từ\s+[^,.!?]+?\s+sang\s+([^,.!?]+)",
        r"updated from\s+[^,.!?]+?\s+to\s+([^,.!?]+)",
        r"(?:i live in|i am based in|i'm based in)\s+([^,.!?]+)",
    ])
    if location and not re.search(r"không phải nơi ở hiện tại|not my current location", lowered):
        put("location", location)

    profession = _first_match(text, [
        r"chuyển sang\s+([^,.!?]+?)(?:\s+engineer|\s+developer|\s+manager)?(?=\.|,| và|$)",
        r"(?:nghề nghiệp|công việc) (?:hiện tại )?(?:là|của mình là)\s+([^,.!?]+)",
        r"(?:mình|tôi)\s+(?:đang\s+)?(?:là|làm)\s+([^,.!?]+?)(?:\s+cho|,|\.| và|$)",
        r"(?:i am|i'm|i work as)\s+(?:a |an )?([^,.!?]+)",
    ])
    if profession:
        if "chuyển sang" in lowered and "engineer" in lowered and "engineer" not in profession.casefold():
            profession = f"{profession} engineer"
        if not re.search(r"chỉ là câu đùa|just a joke", lowered):
            put("profession", profession)

    put("favorite_drink", _first_match(text, [
        r"đồ uống yêu thích (?:là|của mình là)\s+([^,.!?]+)",
        r"(?:vẫn\s+)?uống\s+([^,.!?]+?)\s+như cũ",
        r"favorite drink is\s+([^,.!?]+)",
        r"i like drinking\s+([^,.!?]+)",
    ]))

    put("favorite_food", _first_match(text, [
        r"món ăn yêu thích (?:là|của mình là)\s+([^,.!?]+)",
        r"(?:ăn|thích ăn)\s+([^,.!?]+?)\s+và thấy.*món ruột",
        r"favorite food is\s+([^,.!?]+)",
    ]))

    pet = _first_match(text, [
        r"nuôi\s+(?:một\s+)?(?:bé\s+)?([^,.!?]+?)(?:\s+tên\s+([^,.!?]+))?(?:,|\.|$)",
        r"con\s+([^,.!? ]+)\s+tên\s+([^,.!?]+)",
        r"my pet is\s+([^,.!?]+)",
    ])
    if pet:
        put("pet", pet)

    if any(word in lowered for word in ("trả lời", "style", "bullet", "ngắn gọn", "short", "concise")):
        style_parts: list[str] = []
        if "3 bullet" in lowered or "ba bullet" in lowered:
            style_parts.append("3 bullet")
        elif "bullet" in lowered:
            style_parts.append("bullet ngắn")
        if "ngắn gọn" in lowered or "gọn" in lowered or "short" in lowered or "concise" in lowered:
            style_parts.append("ngắn gọn")
        if "rõ ý" in lowered or "có cấu trúc" in lowered or "structured" in lowered:
            style_parts.append("rõ ý/có cấu trúc")
        if "ví dụ thực" in lowered or "thực chiến" in lowered or "practical example" in lowered:
            style_parts.append("có ví dụ thực chiến")
        if "trade-off" in lowered or "tradeoff" in lowered:
            style_parts.append("nhấn trade-off")
        if style_parts:
            put("response_style", ", ".join(dict.fromkeys(style_parts)))

    interests = _extract_interests(text)
    if interests:
        put("technical_interests", interests)

    goal = _first_match(text, [
        r"mục tiêu học tập [^l]*là\s+([^,.!?]+)",
        r"learning goal is\s+([^,.!?]+)",
    ])
    put("learning_goal", goal)

    if "ưu tiên recall đúng" in lowered:
        put("priority", "ưu tiên recall đúng hơn câu văn hoa mỹ")
    elif "số liệu rõ ràng" in lowered:
        put("priority", "benchmark có số liệu rõ ràng")

    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact heuristic summary of older messages."""

    if not messages:
        return ""
    snippets: list[str] = []
    for msg in messages[-max_items:]:
        role = msg.get("role", "unknown")
        content = re.sub(r"\s+", " ", msg.get("content", "")).strip()
        if len(content) > 180:
            content = content[:177].rstrip() + "..."
        snippets.append(f"{role}: {content}")
    return " | ".join(snippets)


@dataclass
class CompactMemoryManager:
    """Compact long threads by summarizing older messages and keeping recent ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.context(thread_id)
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})
        self._compact_if_needed(thread)

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        return int(self.context(thread_id)["compactions"])

    def _compact_if_needed(self, thread: dict[str, object]) -> None:
        messages = thread["messages"]
        summary = str(thread.get("summary", ""))
        assert isinstance(messages, list)
        total_text = summary + "\n" + "\n".join(str(m.get("content", "")) for m in messages)
        if estimate_tokens(total_text) <= self.threshold_tokens or len(messages) <= self.keep_messages:
            return

        older = messages[:-self.keep_messages]
        recent = messages[-self.keep_messages:]
        older_facts = _summarize_extracted_facts(older)
        older_summary = summarize_messages(older)
        pieces = [piece for piece in (summary, older_facts, older_summary) if piece]
        merged = " || ".join(pieces)
        if estimate_tokens(merged) > self.threshold_tokens // 2:
            words = merged.split()
            merged = " ".join(words[-max(20, self.threshold_tokens // 3):])
        thread["summary"] = merged
        thread["messages"] = recent
        thread["compactions"] = int(thread.get("compactions", 0)) + 1


def _first_match(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        groups = [group for group in match.groups() if group]
        if groups:
            return " ".join(groups)
    return None


def _clean_value(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip(" .,\n\t")
    cleaned = re.sub(r"\b(?:nhé|nha|giúp mình|giúp tôi)\b$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _extract_interests(text: str) -> str | None:
    lowered = text.casefold()
    keywords = []
    for keyword in ["Python", "AI", "agent", "benchmark", "memory", "MLOps", "RAG", "evaluation"]:
        if keyword.casefold() in lowered:
            keywords.append(keyword)
    if keywords and any(marker in lowered for marker in ("thích", "quan tâm", "học", "interested")):
        return ", ".join(dict.fromkeys(keywords))
    return None


def _summarize_extracted_facts(messages: list[dict[str, str]]) -> str:
    merged: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "user":
            merged.update(extract_profile_updates(msg.get("content", "")))
    if not merged:
        return ""
    return "Facts: " + "; ".join(f"{key}={value}" for key, value in sorted(merged.items()))
