from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Ước lượng số token ổn định từ độ dài chuỗi (0 nếu rỗng)."""
    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Lưu trữ bền vững hồ sơ `User.md` riêng cho từng user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        uid = user_id.strip()
        if any(sep in uid for sep in ("/", "\\", "\x00")) or ".." in uid or uid in (".", ".."):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", uid):
            raise ValueError(f"Invalid characters in user_id: {user_id!r}")

        root = self.root_dir.resolve()
        target = (root / uid / "User.md").resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Path escapes root_dir: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các fact dạng `- key: value` từ User.md."""
        text = self.read_text(user_id)
        result: dict[str, str] = {}
        for line in text.splitlines():
            m = re.match(r"^\s*-\s*([a-z_]+)\s*:\s*(.+?)\s*$", line)
            if m and m.group(1) in PROFILE_FIELDS:
                result[m.group(1)] = m.group(2).strip()
        return result

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Cập nhật hoặc thêm mới fact vào User.md (fact mới ghi đè fact cũ)."""
        current = self.facts(user_id)
        for k, v in updates.items():
            if k in PROFILE_FIELDS and v and v.strip():
                current[k] = normalize_text(v)

        lines = [f"# User Profile: {user_id}", ""]
        for key, label in PROFILE_FIELDS.items():
            if key in current:
                lines.append(f"- {key}: {current[key]}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)

    def remove_facts(self, user_id: str, keys_to_remove: set[str]) -> Path | None:
        """Xóa các fact đã hết hạn/suy giảm khỏi User.md."""
        if not keys_to_remove:
            return None
        current = self.facts(user_id)
        remaining = {k: v for k, v in current.items() if k not in keys_to_remove}
        if len(remaining) == len(current):
            return None
        lines = [f"# User Profile: {user_id}", ""]
        for key in PROFILE_FIELDS:
            if key in remaining:
                lines.append(f"- {key}: {remaining[key]}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)


_QUESTION_PREFIXES = (
    "bạn có nhớ",
    "ban co nho",
    "nhắc lại",
    "nhac lai",
    "cho hỏi",
    "cho hoi",
    "hỏi chút",
    "mình ở đâu",
    "tôi ở đâu",
    "mình tên gì",
    "tôi tên gì",
    "tôi làm nghề gì",
    "mình làm nghề gì",
    "tôi thích gì",
    "mình thích gì",
)

_JOKE_HINTS = ("nói đùa", "câu đùa", "đùa thôi", "đùa đấy", "trêu thôi", "joking", "just kidding")
_TEMP_LOCATION_HINTS = (
    "đi họp",
    "công tác",
    "nơi đi họp",
    "ghé qua",
    "du lịch",
    "đi chơi",
    "chuyến đi",
    "tạm ghé",
    "ra đó họp",
    "vào đó họp",
)


def _is_question(sentence: str) -> bool:
    low = sentence.casefold().strip()
    if low.endswith("?"):
        return True
    if any(low.startswith(p) for p in _QUESTION_PREFIXES):
        return True
    if re.search(r"\b(ở đâu|tên gì|nghề gì|làm gì|thích gì|nhớ không|phải không|đúng không)\b", low):
        return True
    return False


def _clean_value(val: str) -> str:
    val = normalize_text(val)
    val = re.split(
        r"\b(?:chứ không|không còn|chứ chẳng|nhưng|nên|vì|còn trước|trước đây|hồi trước)\b",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return val.strip(" .,;:!?\"'()")


_UNCERTAIN_HINTS = (
    "có lẽ",
    "hình như",
    "chắc là",
    "không chắc",
    "chưa chắc",
    "đang cân nhắc",
    "dự định",
    "tính chuyển",
    "maybe",
    "probably",
    "might",
    "thinking about",
)


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Trích xuất fact kèm điểm tin cậy trong [0.0, 1.0] (Bonus B1)."""
    scored: dict[str, tuple[str, float]] = {}
    for sent in split_sentences(message):
        if not sent or _is_question(sent):
            continue
        low = sent.casefold()
        is_joke = any(h in low for h in _JOKE_HINTS)
        is_uncertain = any(h in low for h in _UNCERTAIN_HINTS)
        base_conf = 0.45 if is_uncertain else 0.90

        # 1. Name
        if not is_joke:
            m_name = re.search(
                r"(?:[Mm]ình|[Tt]ôi|[Ee]m|[Aa]nh|[Cc]hị)\s+(?:tên là|tên|là)\s+([A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ]+){0,3})",
                sent,
            )
            if m_name:
                cand = _clean_value(m_name.group(1))
                if cand and cand.casefold() not in {"kỹ sư", "lập trình viên", "sinh viên", "bác sĩ", "giáo viên"}:
                    if not find_known_locations(cand):
                        scored["name"] = (cand, base_conf)

        # 2. Location
        locs = find_known_locations(sent)
        if locs and not is_joke:
            is_temp = any(h in low for h in _TEMP_LOCATION_HINTS)
            has_live_cue = bool(
                re.search(
                    r"\b(đang ở|đang sống|sống ở|sống tại|ở tại|chuyển về|chuyển ra|chuyển vào|chuyển sang|chuyển đến|chuyển tới|dọn về|dọn sang|định cư|hiện ở|giờ ở|giờ mình ở|giờ tôi ở|mình ở|tôi ở)\b",
                    low,
                )
            )
            if has_live_cue and not is_temp:
                chosen_loc = None
                neg_match = re.search(r"(?:không còn|không ở|rời khỏi|chuyển khỏi|trước đây|hồi trước)", low)
                pos_match = re.search(
                    r"(?:chuyển về|chuyển ra|chuyển vào|chuyển sang|chuyển đến|chuyển tới|dọn về|dọn sang|giờ(?: mình| tôi)? ở|hiện(?: tại)?(?: mình| tôi)?(?: đang)? (?:ở|sống)|đang (?:ở|sống)|sống (?:ở|tại)|mình ở|tôi ở)",
                    low,
                )
                if pos_match:
                    after_pos = [loc for loc, idx in locs if idx >= pos_match.start()]
                    if neg_match and neg_match.start() > pos_match.start():
                        before_neg = [loc for loc, idx in locs if pos_match.start() <= idx < neg_match.start()]
                        if before_neg:
                            chosen_loc = before_neg[0]
                    if not chosen_loc and after_pos:
                        chosen_loc = after_pos[0]
                if not chosen_loc:
                    chosen_loc = locs[-1][0]
                loc_conf = 0.45 if is_uncertain else (0.95 if neg_match else 0.90)
                scored["location"] = (chosen_loc, loc_conf)

        # 3. Profession
        if not is_joke:
            m_prof = re.search(
                r"(?:hiện tại|giờ|mình|tôi|em)?\s*(?:đang làm|làm nghề|chuyển sang làm|đổi sang làm|vẫn làm|làm|là một|là)\s+([^.,;!?]+)",
                sent,
                flags=re.IGNORECASE,
            )
            if m_prof and re.search(
                r"\b(làm nghề|đang làm|chuyển sang làm|đổi sang làm|kỹ sư|lập trình|developer|engineer|backend|frontend|fullstack|devops|software|data|ai|ml|product|manager|designer|giảng viên|sinh viên|nghiên cứu|bác sĩ|giáo viên|phân tích|kiến trúc sư|chuyên viên)\b",
                low,
            ):
                prof_val = _clean_value(m_prof.group(1))
                prof_val = re.sub(r"^(?:nghề|công việc|vị trí)\s+", "", prof_val, flags=re.IGNORECASE).strip()
                if prof_val and len(prof_val) <= 80:
                    scored["profession"] = (prof_val, base_conf)

        # 4. Response style
        if re.search(r"\b(trả lời|phong cách|style|giải thích|ngắn gọn|chi tiết|gạch đầu dòng|bullet|ví dụ|trực tiếp|súc tích)\b", low):
            m_style = re.search(
                r"(?:trả lời|giải thích|viết|ưu tiên|thích kiểu|phong cách|style)[^.,;!?]*",
                sent,
                flags=re.IGNORECASE,
            )
            if m_style:
                style_val = _clean_value(m_style.group(0))
                if style_val:
                    scored["response_style"] = (style_val, base_conf)

        # 5. Interests
        if re.search(r"\b(quan tâm|hứng thú|đang tìm hiểu|đang học|nghiên cứu về|tập trung vào)\b", low):
            m_int = re.search(
                r"(?:quan tâm(?: đến| tới)?|hứng thú(?: với)?|đang tìm hiểu(?: về)?|đang học(?: về)?|nghiên cứu(?: về)?|tập trung vào)\s+([^.,;!?]+)",
                sent,
                flags=re.IGNORECASE,
            )
            if m_int:
                int_val = _clean_value(m_int.group(1))
                if int_val:
                    scored["interests"] = (int_val, base_conf)

        # 6. Favorite drink
        if re.search(r"\b(đồ uống|thức uống|uống|cà phê|cafe|trà|matcha|latte|espresso|bạc xỉu|nước ép)\b", low):
            m_drink = re.search(
                r"(?:thích uống|mê uống|ghiền|thích nhất là|đồ uống yêu thích là|hay uống|chuyển sang uống)\s+([^.,;!?]+)",
                sent,
                flags=re.IGNORECASE,
            )
            if m_drink:
                drink_val = _clean_value(m_drink.group(1))
                if drink_val:
                    scored["favorite_drink"] = (drink_val, base_conf)

        # 7. Favorite food
        if re.search(r"\b(món ăn|món|ăn|phở|bún|cơm|mì|bánh|lẩu|sushi|pizza|ramen)\b", low):
            m_food = re.search(
                r"(?:thích ăn|mê món|món(?: ăn)? yêu thích là|thích nhất món|chuyển sang thích ăn|hay ăn)\s+([^.,;!?]+)",
                sent,
                flags=re.IGNORECASE,
            )
            if m_food:
                food_val = _clean_value(m_food.group(1))
                if food_val:
                    scored["favorite_food"] = (food_val, base_conf)

        # 8. Pet
        if re.search(r"\b(thú cưng|nuôi|chó|mèo|cún|corgi|poodle|husky|mèo anh|mèo mướp)\b", low):
            m_pet = re.search(
                r"(?:nuôi(?: một)?|có(?: một)?\s+(?:bé|con|chú)?\s*(?:chó|mèo|cún)|thú cưng là)\s*([^.,;!?]+)",
                sent,
                flags=re.IGNORECASE,
            )
            if m_pet:
                pet_val = _clean_value(m_pet.group(0))
                if pet_val:
                    scored["pet"] = (pet_val, base_conf)

    return scored


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Trích xuất các fact ổn định đạt ngưỡng tin cậy tối thiểu."""
    scored = extract_profile_updates_with_confidence(message)
    return {k: v for k, (v, conf) in scored.items() if conf >= min_confidence}


def fact_decay_weight(age_turns: int, half_life_turns: int) -> float:
    """Tính trọng số suy giảm theo số lượt chưa được nhắc lại (Bonus B2)."""
    if half_life_turns <= 0:
        return 0.0
    if age_turns <= 0:
        return 1.0
    return 0.5 ** (age_turns / half_life_turns)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tạo bản tóm tắt ngắn gọn từ danh sách tin nhắn cũ."""
    if not messages or max_items <= 0:
        return ""

    items: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        snippet = content[:90] + ("..." if len(content) > 90 else "")
        entry = f"{role}: {snippet}"
        key = entry.casefold()
        if key not in seen:
            seen.add(key)
            items.append(entry)

    if len(items) > max_items:
        # Giữ phần đầu (fact sớm) và phần cuối (cập nhật gần hơn)
        head_n = max(1, max_items // 2)
        tail_n = max_items - head_n
        items = items[:head_n] + items[-tail_n:]

    return " | ".join(items)


@dataclass
class CompactMemoryManager:
    """Quản lý bộ nhớ nén cho hội thoại dài theo từng thread độc lập."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        st = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = st["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(st) > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages:]
            else:
                older = list(messages)
                recent = []

            if older:
                prev_summary = str(st["summary"]).strip()
                new_part = summarize_messages(older, max_items=4)
                if prev_summary and new_part:
                    merged_parts = [p.strip() for p in (prev_summary + " | " + new_part).split("|") if p.strip()]
                    # Giữ tối đa 6 mục để summary không phình to vô hạn nhưng vẫn kế thừa memory cũ
                    if len(merged_parts) > 6:
                        merged_parts = merged_parts[:3] + merged_parts[-3:]
                    st["summary"] = " | ".join(dict.fromkeys(merged_parts))
                else:
                    st["summary"] = prev_summary or new_part

                st["messages"] = recent
                st["compactions"] = int(st["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        st = self.state[thread_id]
        messages: list[dict[str, str]] = st["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(st["summary"]),
            "compactions": int(st["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])