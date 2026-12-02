from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    format_recall_answer,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent `User.md`, and compact memory."""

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
        self._thread_scopes: dict[str, set[str]] = {}
        self._user_steps: dict[str, int] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _scope_id(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between deterministic offline mode and optional live mode."""

        if self.langchain_agent is not None:
            raise NotImplementedError("Live mode is optional and not enabled for offline core.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return 0
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path integrating extraction, `User.md`, and compaction."""

        updates = extract_profile_updates(message, min_confidence=self.config.confidence_threshold)
        step = self._user_steps.get(user_id, 0) + 1
        self._user_steps[user_id] = step
        if updates:
            self.profile_store.upsert_facts(user_id, updates, step=step)

        scoped = self._scope_id(user_id, thread_id)
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        self.compact_memory.append(scoped, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message, updated=bool(updates))

        self.compact_memory.append(scoped, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {"response": response_text, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into the current turn: profile + compact summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._scope_id(user_id, thread_id))
        messages_tokens = sum(estimate_tokens(m.get("content", "")) for m in ctx["messages"])  # type: ignore[union-attr]
        return estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"])) + messages_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str, *, updated: bool = False) -> str:
        """Generate a deterministic answer grounded in persisted `User.md` facts."""

        persisted_facts = self.profile_store.facts(user_id)
        recalled = format_recall_answer(message, persisted_facts)
        if recalled is not None:
            return recalled

        if "?" in message or any(
            cue in message.casefold() for cue in ("tên gì", "ở đâu", "nghề gì", "là gì", "con gì", "nhắc lại")
        ):
            return "Mình chưa tìm thấy thông tin đó trong hồ sơ hiện tại."
        if updated:
            return "Mình đã cập nhật hồ sơ của bạn."
        return "Mình đã ghi nhận thông tin."

    def _maybe_build_langchain_agent(self):
        """Optional bonus live mode setup."""

        return build_chat_model(self.config.model)
