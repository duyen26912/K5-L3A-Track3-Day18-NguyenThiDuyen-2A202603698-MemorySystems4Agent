from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Tạo cấu hình độc lập dùng tmp_path và ngưỡng compact nhỏ cho test."""
    base = load_config()
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=60,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Kiểm tra CRUD trên User.md: tạo, đọc, sửa đúng 1 lần, không tìm thấy -> False, tách biệt user."""
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# Profile\n- location: Đà Nẵng\n- note: Đà Nẵng\n")
    assert path.exists()
    assert store.file_size("alice") > 0

    # edit_text chỉ thay lần xuất hiện đầu tiên
    changed = store.edit_text("alice", "Đà Nẵng", "Huế")
    assert changed is True
    updated = store.read_text("alice")
    assert "- location: Huế" in updated
    assert "- note: Đà Nẵng" in updated

    # Chuỗi không tồn tại trả về False
    assert store.edit_text("alice", "Không tồn tại", "X") is False

    # Tách biệt user
    assert store.read_text("bob") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    """Kiểm tra thread dài kích hoạt compact, giữ recent messages và kế thừa summary."""
    manager = CompactMemoryManager(threshold_tokens=40, keep_messages=2)
    long_msg_1 = "Mình đang làm dự án AI Agent với hệ thống bộ nhớ dài hạn và đánh giá hiệu năng."
    long_msg_2 = "Hôm nay mình thử nghiệm nén lịch sử hội thoại để giảm lượng token xử lý mỗi lượt."
    long_msg_3 = "Tin nhắn gần nhất số 3 cần được giữ nguyên văn sau khi nén lịch sử cũ."
    long_msg_4 = "Tin nhắn gần nhất số 4 cũng phải được giữ nguyên văn trong danh sách recent."

    manager.append("t1", "user", long_msg_1)
    manager.append("t1", "assistant", long_msg_2)
    manager.append("t1", "user", long_msg_3)
    manager.append("t1", "assistant", long_msg_4)

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] >= 1
    assert isinstance(ctx["summary"], str) and len(ctx["summary"]) > 0
    assert len(ctx["messages"]) <= 2
    assert ctx["messages"][-1]["content"] == long_msg_4
    assert manager.compaction_count("other_thread") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua phiên mới (kể cả sau khi tạo instance mới), Baseline thì quên."""
    cfg = make_config(tmp_path)

    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("u1", "thread_1", "Mình tên là Lan Anh. Mình đang sống ở Huế.")
    base_ans = baseline.reply("u1", "thread_2", "Mình tên gì và đang sống ở đâu?")["response"].casefold()
    assert "lan anh" not in base_ans and "huế" not in base_ans

    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("u1", "thread_1", "Mình tên là Lan Anh. Mình đang sống ở Huế.")
    assert advanced.memory_file_size("u1") > 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_ans = restarted.reply("u1", "thread_2", "Mình tên gì và đang sống ở đâu?")["response"].casefold()
    assert "lan anh" in adv_ans and "huế" in adv_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Trên thread dài, Advanced có compact xử lý ít prompt tokens hơn Baseline."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for i in range(10):
        msg = (
            f"Lượt trao đổi số {i}: đây là đoạn hội thoại kỹ thuật khá dài về kiến trúc bộ nhớ "
            f"cho AI agent, bao gồm lưu trữ bền vững và tóm tắt ngữ cảnh cũ để tối ưu chi phí."
        )
        baseline.reply("long_user", "long_thread", msg)
        advanced.reply("long_user", "long_thread", msg)

    assert advanced.compaction_count("long_thread") >= 1
    assert advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")