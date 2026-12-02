from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent_baseline import _FIELD_QUERY_PATTERNS, _GENERAL_RECALL_PATTERN, _is_question_text
from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    fact_decay_weight,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: kết hợp within-session memory, persistent User.md và compact memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_half_life_turns: int | None = None,
        decay_min_weight: float = 0.25,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_half_life_turns = decay_half_life_turns
        self.decay_min_weight = decay_min_weight
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self._user_turn: dict[str, int] = {}
        self._fact_last_turn: dict[str, dict[str, int]] = {}
        self.langchain_agent = None

    def _apply_memory_decay(self, user_id: str) -> list[str]:
        """Xóa các fact không được nhắc/truy xuất có trọng số suy giảm < decay_min_weight."""
        if self.decay_half_life_turns is None:
            return []
        cur_turn = self._user_turn.get(user_id, 0)
        last_map = self._fact_last_turn.setdefault(user_id, {})
        expired: set[str] = set()
        for key, seen_turn in list(last_map.items()):
            weight = fact_decay_weight(cur_turn - seen_turn, self.decay_half_life_turns)
            if weight < self.decay_min_weight:
                expired.add(key)
        if expired:
            self.profile_store.remove_facts(user_id, expired)
            for key in expired:
                last_map.pop(key, None)
        return sorted(expired)

    def _scoped_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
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
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(s) for s in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Tăng bộ đếm lượt theo user và áp dụng memory decay (nếu bật B2)
        cur_turn = self._user_turn.get(user_id, 0) + 1
        self._user_turn[user_id] = cur_turn
        self._apply_memory_decay(user_id)

        # 1-2. Trích fact đạt ngưỡng confidence_threshold (B1) và lưu bền vững vào User.md
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates)
            last_map = self._fact_last_turn.setdefault(user_id, {})
            for key in updates:
                last_map[key] = cur_turn

        # 3. Thêm tin nhắn user vào compact memory (tách biệt theo user_id + thread_id)
        scoped = self._scoped_thread(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        # 4. Ước lượng prompt tokens (profile + summary + recent, gồm tin nhắn hiện tại đúng 1 lần)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh câu trả lời xác định từ hồ sơ bền vững và ngữ cảnh thread
        response = self._offline_response(user_id, thread_id, message)

        # 6. Lưu câu trả lời assistant và cập nhật các bộ đếm token
        self.compact_memory.append(scoped, "assistant", response)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        scoped = self._scoped_thread(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped)
        summary = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in recent_messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        if not _is_question_text(message):
            return "Mình đã ghi nhận thông tin của bạn."

        facts = self.profile_store.facts(user_id)
        low = normalize_text(message).casefold()

        matched_keys = [
            key for key, pattern in _FIELD_QUERY_PATTERNS if re.search(pattern, low, flags=re.IGNORECASE)
        ]

        if not matched_keys and _GENERAL_RECALL_PATTERN.search(low):
            matched_keys = [k for k in PROFILE_FIELDS if k in facts]

        if matched_keys:
            parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in matched_keys if k in facts]
            if parts:
                if self.decay_half_life_turns is not None:
                    cur_turn = self._user_turn.get(user_id, 0)
                    last_map = self._fact_last_turn.setdefault(user_id, {})
                    for k in matched_keys:
                        if k in facts:
                            last_map[k] = cur_turn
                return "Theo hồ sơ của bạn: " + "; ".join(parts) + "."

        # Fallback: tìm thêm trong summary / recent của thread hiện tại nếu hỏi chi tiết hội thoại
        scoped = self._scoped_thread(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        summary = str(ctx["summary"]).strip()
        if facts:
            parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in PROFILE_FIELDS if k in facts]
            return "Theo hồ sơ của bạn: " + "; ".join(parts) + "."
        if summary:
            return f"Theo tóm tắt hội thoại: {summary}"
        return "Mình chưa có thông tin này trong hồ sơ của bạn."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError("Live mode is optional bonus.")