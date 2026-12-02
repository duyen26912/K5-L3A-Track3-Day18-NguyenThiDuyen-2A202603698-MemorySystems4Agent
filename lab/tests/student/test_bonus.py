from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_with_confidence, fact_decay_weight


def _cfg(tmp_path: Path, name: str, confidence_threshold: float = 0.7):
    return replace(
        load_config(),
        state_dir=tmp_path / name,
        confidence_threshold=confidence_threshold,
    )


def test_b1_confidence_threshold_blocks_uncertain_facts(tmp_path: Path) -> None:
    """B1: Đối chứng confidence_threshold thấp (0.3) vs chuẩn (0.7) trên câu phỏng đoán."""
    uncertain_msg = "Có lẽ mình sẽ chuyển sang sống ở Đà Lạt."
    confirmed_msg = "Mình đang sống ở Huế."
    strong_update = "Giờ mình chuyển sang sống ở Đà Lạt."

    scored_uncertain = extract_profile_updates_with_confidence(uncertain_msg)
    scored_confirmed = extract_profile_updates_with_confidence(confirmed_msg)
    assert scored_uncertain["location"][1] < 0.7
    assert scored_confirmed["location"][1] >= 0.7

    # Trường hợp 1: Ngưỡng thấp (0.3) -> chấp nhận cả câu phỏng đoán, ghi đè Huế thành Đà Lạt
    loose_agent = AdvancedAgent(_cfg(tmp_path, "loose", confidence_threshold=0.3), force_offline=True)
    loose_agent.reply("u1", "t1", confirmed_msg)
    loose_agent.reply("u1", "t1", uncertain_msg)
    loose_ans = loose_agent.reply("u1", "t2", "Mình đang sống ở đâu?")["response"].casefold()
    assert "đà lạt" in loose_ans

    # Trường hợp 2: Ngưỡng chuẩn (0.7) -> chặn câu phỏng đoán, giữ nguyên Huế; chỉ đổi khi khẳng định rõ
    strict_agent = AdvancedAgent(_cfg(tmp_path, "strict", confidence_threshold=0.7), force_offline=True)
    strict_agent.reply("u1", "t1", confirmed_msg)
    strict_agent.reply("u1", "t1", uncertain_msg)
    strict_ans = strict_agent.reply("u1", "t2", "Mình đang sống ở đâu?")["response"].casefold()
    assert "huế" in strict_ans and "đà lạt" not in strict_ans

    strict_agent.reply("u1", "t3", strong_update)
    updated_ans = strict_agent.reply("u1", "t4", "Mình đang sống ở đâu?")["response"].casefold()
    assert "đà lạt" in updated_ans and "huế" not in updated_ans


def test_b2_memory_decay_prunes_stale_but_keeps_refreshed_facts(tmp_path: Path) -> None:
    """B2: Đối chứng không decay vs có decay xác định theo lượt."""
    assert fact_decay_weight(0, 3) == 1.0
    assert fact_decay_weight(3, 3) == 0.5
    assert fact_decay_weight(6, 3) == 0.25
    assert fact_decay_weight(7, 3) < 0.25

    # Không bật decay -> sau 8 lượt không liên quan vẫn nhớ cả nghề và món ăn
    no_decay = AdvancedAgent(_cfg(tmp_path, "no_decay"), force_offline=True, decay_half_life_turns=None)
    no_decay.reply("u1", "t1", "Mình làm backend engineer. Mình thích ăn phở bò.")
    for i in range(8):
        no_decay.reply("u1", "t1", f"Hôm nay trời đẹp quá, lượt trò chuyện số {i}.")
    ans_keep = no_decay.reply("u1", "t2", "Mình làm nghề gì và thích ăn gì?")["response"].casefold()
    assert "backend engineer" in ans_keep and "phở bò" in ans_keep

    # Bật decay (half_life=3, min_weight=0.25 -> hết hạn sau >6 lượt không nhắc tới)
    # Fact `profession` được hỏi lại ở lượt 4 nên được làm mới; `favorite_food` không nhắc tới nên bị quên
    with_decay = AdvancedAgent(
        _cfg(tmp_path, "with_decay"),
        force_offline=True,
        decay_half_life_turns=3,
        decay_min_weight=0.25,
    )
    with_decay.reply("u1", "t1", "Mình làm backend engineer. Mình thích ăn phở bò.")
    for i in range(3):
        with_decay.reply("u1", "t1", f"Trao đổi chung số {i}.")
    # Truy xuất profession ở lượt 5 để làm mới mốc thời gian của nó
    mid_ans = with_decay.reply("u1", "t_mid", "Mình làm nghề gì?")["response"].casefold()
    assert "backend engineer" in mid_ans
    for i in range(4):
        with_decay.reply("u1", "t1", f"Trao đổi tiếp theo số {i}.")

    final_ans = with_decay.reply("u1", "t2", "Mình làm nghề gì và thích ăn gì?")["response"].casefold()
    assert "backend engineer" in final_ans
    assert "phở bò" not in final_ans