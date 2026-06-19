from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeResponse(self.content)


def make_config(tmp_path: Path):
    """Build an isolated config for tests."""

    config = load_config(Path(__file__).resolve().parent.parent)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=4,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md can be created, updated, and edited."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""

    path = store.write_text("alice", "# User Profile\n\n- name: Alice")
    assert path.name == "User.md"
    assert "Alice" in store.read_text("alice")
    assert store.file_size("alice") > 0

    assert store.edit_text("alice", "Alice", "Linh") is True
    assert "Linh" in store.read_text("alice")
    assert store.edit_text("alice", "missing", "value") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction."""

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    for index in range(8):
        manager.append("thread-a", "user", f"message {index} " + ("long context " * 20))

    context = manager.context("thread-a")
    assert manager.compaction_count("thread-a") > 0
    assert len(context["messages"]) <= 2
    assert context["summary"]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    fact = "My name is Linh and my favorite drink is green tea."
    baseline.reply("user-1", "session-1", fact)
    advanced.reply("user-1", "session-1", fact)

    baseline_answer = baseline.reply("user-1", "session-2", "What is my name and favorite drink?")["answer"]
    advanced_answer = advanced.reply("user-1", "session-2", "What is my name and favorite drink?")["answer"]

    assert "Linh" not in baseline_answer
    assert "green tea" not in baseline_answer
    assert "Linh" in advanced_answer
    assert "green tea" in advanced_answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        message = (
            f"Turn {index}: I am adding a long benchmark note about memory systems, "
            "token costs, prompt history, compact summaries, and practical AI agent trade-offs. "
            "Please keep the stable facts but do not need every exact old sentence."
        )
        baseline.reply("user-2", "long-thread", message)
        advanced.reply("user-2", "long-thread", message)

    assert advanced.compaction_count("long-thread") > 0
    assert advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_live_path_uses_configured_chat_model(tmp_path: Path) -> None:
    """Verify agents use a configured live model when one is available."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=False)
    advanced = AdvancedAgent(config, force_offline=False)
    baseline.langchain_agent = FakeChatModel("baseline live answer")
    advanced.langchain_agent = FakeChatModel("advanced live answer")

    baseline_result = baseline.reply("user-live", "thread-live", "Hello from live path")
    advanced_result = advanced.reply("user-live", "thread-live", "My name is Linh.")

    assert baseline_result["mode"] == "live"
    assert baseline_result["answer"] == "baseline live answer"
    assert advanced_result["mode"] == "live"
    assert advanced_result["answer"] == "advanced live answer"
    assert baseline.langchain_agent.calls
    assert advanced.langchain_agent.calls
