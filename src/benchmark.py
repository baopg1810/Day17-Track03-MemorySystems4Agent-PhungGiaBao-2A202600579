from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read benchmark conversations from JSON."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations.")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return the fraction of expected facts that appear in the answer."""

    if not expected:
        return 1.0
    haystack = _normalize(answer)
    matched = sum(1 for item in expected if _normalize(item) in haystack)
    return matched / len(expected)


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight quality score for deterministic offline responses."""

    if not answer.strip():
        return 0.0
    recall = recall_points(answer, expected)
    concise_bonus = 0.15 if len(answer.split()) <= 80 else 0.0
    structure_bonus = 0.10 if any(mark in answer for mark in (";", "-", ":", "\n")) else 0.0
    return min(1.0, recall * 0.75 + concise_bonus + structure_bonus)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations and fresh recall threads."""

    user_ids = sorted({conv["user_id"] for conv in conversations})
    start_sizes = {user_id: _memory_size(agent, user_id) for user_id in user_ids}
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        thread_id = conv["id"]
        thread_ids.append(thread_id)
        for turn in conv.get("turns", []):
            agent.reply(user_id, thread_id, turn)

        for index, question in enumerate(conv.get("recall_questions", [])):
            recall_thread_id = f"{thread_id}-recall-{index}"
            thread_ids.append(recall_thread_id)
            result = agent.reply(user_id, recall_thread_id, question["question"])
            answer = result.get("answer") or result.get("response") or ""
            expected = question.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    end_sizes = {user_id: _memory_size(agent, user_id) for user_id in user_ids}
    memory_growth = sum(max(0, end_sizes[user_id] - start_sizes[user_id]) for user_id in user_ids)
    unique_threads = sorted(set(thread_ids))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in unique_threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in unique_threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=memory_growth,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in unique_threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    body = [
        [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for row in body:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]

    def fmt(row: list[str]) -> str:
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([fmt(headers), separator, *(fmt(row) for row in body)])


def main() -> None:
    """Run standard and long-context stress benchmarks."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(Path(__file__).resolve().parent.parent)
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    with tempfile.TemporaryDirectory(prefix="memory-lab-benchmark-") as tmp:
        tmp_root = Path(tmp)
        for suite_name, conversations in [("Standard Benchmark", standard), ("Long-Context Stress Benchmark", stress)]:
            baseline_config = replace(config, state_dir=tmp_root / suite_name.replace(" ", "_") / "baseline")
            advanced_config = replace(config, state_dir=tmp_root / suite_name.replace(" ", "_") / "advanced")
            baseline_config.state_dir.mkdir(parents=True, exist_ok=True)
            advanced_config.state_dir.mkdir(parents=True, exist_ok=True)

            rows = [
                run_agent_benchmark("Baseline", BaselineAgent(baseline_config, force_offline=True), conversations, baseline_config),
                run_agent_benchmark("Advanced", AdvancedAgent(advanced_config, force_offline=True), conversations, advanced_config),
            ]
            print(f"\n## {suite_name}")
            print(format_rows(rows))

    print("\n## Trade-off Analysis")
    print("- Advanced tốn thêm prompt ở hội thoại ngắn vì luôn nạp User.md và xử lý extraction.")
    print("- Ở hội thoại dài, compact memory giảm prompt tokens processed bằng cách giữ summary + recent turns.")
    print("- User.md giúp recall qua session mới nhưng có rủi ro phình file hoặc lưu fact sai nếu thiếu guardrail.")


def _memory_size(agent, user_id: str) -> int:
    if hasattr(agent, "memory_file_size"):
        return int(agent.memory_file_size(user_id))
    return 0


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


if __name__ == "__main__":
    main()
