from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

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


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách hội thoại từ file JSON (UTF-8)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "conversations" in data:
        return list(data["conversations"])
    return list(data)


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm recall: đủ hết = 1.0, một phần = 0.5, không có hoặc expected rỗng = 0.0."""
    targets = [_norm(x).strip() for x in (expected or []) if str(x).strip()]
    if not targets:
        return 0.0
    ans = _norm(answer)
    hits = sum(1 for t in targets if t in ans)
    if hits == len(targets):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic đánh giá chất lượng offline trong thang 0–5.

    Công thức:
    - 3.5 * recall_points (độ phủ dữ kiện kỳ vọng)
    - +1.0 nếu câu trả lời không rỗng và dài >= 10 ký tự
    - +0.5 nếu câu trả lời ngắn gọn (<= 400 ký tự) và không phải câu từ chối rỗng khi có recall
    """
    text = (answer or "").strip()
    if not text:
        return 0.0
    pts = recall_points(text, expected)
    score = 3.5 * pts
    if len(text) >= 10:
        score += 1.0
    if len(text) <= 400 and (pts > 0 or "chưa có thông tin" not in _norm(text)):
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def _extract_turn_text(turn: Any) -> str:
    if isinstance(turn, str):
        return turn
    if isinstance(turn, dict):
        for key in ("content", "message", "text", "user"):
            if key in turn and turn[key] is not None:
                return str(turn[key])
    return str(turn)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy benchmark một agent theo đúng giao thức thống nhất."""
    users: list[str] = []
    before_sizes: dict[str, int] = {}
    used_threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv.get("user_id", f"user_{conv_idx}"))
        if user_id not in before_sizes:
            users.append(user_id)
            before_sizes[user_id] = int(agent.memory_file_size(user_id))

        train_thread = str(conv.get("thread_id") or f"train_{conv_idx}")
        used_threads.add(train_thread)

        # 1. Nạp toàn bộ turns của conversation vào training thread
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, _extract_turn_text(turn))

        # 2. Hỏi ngay các câu recall, mỗi câu dùng một thread mới riêng
        recalls = conv.get("recall_questions") or conv.get("recalls") or []
        for q_idx, q in enumerate(recalls):
            recall_thread = f"{train_thread}__recall_{conv_idx}_{q_idx}"
            used_threads.add(recall_thread)

            if isinstance(q, dict):
                question_text = str(q.get("question", ""))
                expected = list(q.get("expected_contains", []))
            else:
                question_text = str(q)
                expected = []

            result = agent.reply(user_id, recall_thread, question_text)
            answer = str(result["response"]) if isinstance(result, dict) else str(result)

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(t)) for t in used_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(t)) for t in used_threads)
    compactions = sum(int(agent.compaction_count(t)) for t in used_threads)
    memory_growth_bytes = sum(
        max(0, int(agent.memory_file_size(u)) - before_sizes[u]) for u in users
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng bảng kết quả đủ 6 chỉ số chuẩn."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline_state")
        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced_state")

        baseline_agent = BaselineAgent(baseline_cfg, force_offline=True)
        advanced_agent = AdvancedAgent(advanced_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline_agent, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced_agent, conversations, advanced_cfg),
        ]
    return f"### {title}\n\n{format_rows(rows)}"


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    raw_dir = root / "lab" / "raw-data"

    standard_section = _run_suite(
        "Standard Benchmark (conversations.json)",
        raw_dir / "conversations.json",
        config,
    )
    stress_section = _run_suite(
        "Long-Context Stress Benchmark (advanced_long_context.json)",
        raw_dir / "advanced_long_context.json",
        config,
    )

    print(standard_section)
    print()
    print(stress_section)


if __name__ == "__main__":
    main()