from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates, format_recall_answer
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn."""

        if self.langchain_agent is not None:
            raise NotImplementedError("Live mode is optional and not enabled for offline core.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count for one thread."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt tokens processed across all turns in one thread."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _within_thread_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(msg.get("content", ""), min_confidence=self.config.confidence_threshold)
            for key, value in updates.items():
                facts[key] = value
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline baseline isolated strictly to `thread_id`."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        thread_facts = self._within_thread_facts(session.messages[:-1])
        recalled = format_recall_answer(message, thread_facts)
        if recalled is not None:
            response_text = recalled
        elif "?" in message or any(
            cue in message.casefold() for cue in ("tên gì", "ở đâu", "nghề gì", "là gì", "con gì", "nhắc lại")
        ):
            response_text = "Mình chưa có thông tin đó trong phiên trò chuyện hiện tại."
        else:
            response_text = "Mình đã ghi nhận thông tin trong phiên trò chuyện hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        return {"response": response_text, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """Optional bonus live mode setup."""

        return build_chat_model(self.config.model)
