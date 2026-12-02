from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text

_FIELD_QUERY_PATTERNS: list[tuple[str, str]] = [
    ("name", r"\b(tên|gọi mình|mình là ai|tôi là ai|name)\b"),
    ("location", r"\b(ở đâu|sống ở|đang sống|nơi ở|thành phố|chỗ ở|địa điểm sống|location)\b"),
    ("profession", r"\b(nghề|công việc|làm việc gì|làm nghề gì|làm gì|vị trí|profession|job)\b"),
    ("response_style", r"\b(style|phong cách|cách trả lời|trả lời kiểu|trả lời thế nào|định dạng trả lời)\b"),
    ("interests", r"\b(quan tâm|hứng thú|đang học|chủ đề|kỹ thuật|interest)\b"),
    ("favorite_drink", r"\b(đồ uống|thức uống|uống gì|thích uống|cà phê|trà|drink)\b"),
    ("favorite_food", r"\b(món ăn|món gì|thích ăn|đồ ăn|food)\b"),
    ("pet", r"\b(thú cưng|nuôi con gì|nuôi gì|chó|mèo|pet)\b"),
]

_GENERAL_RECALL_PATTERN = re.compile(
    r"\b(nhớ gì về|hồ sơ|thông tin của mình|thông tin của tôi|tóm tắt về mình|nhắc lại thông tin|biết gì về mình)\b",
    re.IGNORECASE,
)


def _is_question_text(text: str) -> bool:
    low = normalize_text(text).casefold()
    if low.endswith("?"):
        return True
    return bool(
        re.search(
            r"\b(bạn có nhớ|nhắc lại|cho hỏi|ở đâu|tên gì|nghề gì|làm gì|thích gì|nhớ không|style|phong cách)\b",
            low,
        )
    )


def _answer_from_facts(message: str, facts: dict[str, str], empty_reply: str) -> str:
    if not _is_question_text(message):
        return "Mình đã ghi nhận thông tin bạn vừa chia sẻ."

    low = normalize_text(message).casefold()
    matched_keys = [
        key for key, pattern in _FIELD_QUERY_PATTERNS if re.search(pattern, low, flags=re.IGNORECASE)
    ]

    if not matched_keys and _GENERAL_RECALL_PATTERN.search(low):
        matched_keys = [k for k in PROFILE_FIELDS if k in facts]

    if matched_keys:
        parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in matched_keys if k in facts]
        if parts:
            return "Theo thông tin mình nhớ: " + "; ".join(parts) + "."
        return empty_reply

    if facts:
        parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in PROFILE_FIELDS if k in facts]
        return "Theo thông tin mình nhớ: " + "; ".join(parts) + "."
    return empty_reply


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread, không có hồ sơ bền vững."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt tokens gồm toàn bộ lịch sử trong thread + tin nhắn hiện tại đúng 1 lần
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        # Chỉ trích fact từ các lượt user trong chính thread này (không lưu bền vững)
        thread_facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))

        response = _answer_from_facts(
            message,
            thread_facts,
            empty_reply="Mình chưa có thông tin này trong phiên trò chuyện hiện tại.",
        )

        session.messages.append({"role": "assistant", "content": response})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError("Live mode is optional bonus.")