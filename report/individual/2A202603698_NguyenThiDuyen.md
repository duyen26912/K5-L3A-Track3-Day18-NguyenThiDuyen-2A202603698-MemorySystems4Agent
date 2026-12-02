# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

**Họ tên:** Nguyễn Thị Duyên \
**MSSV:** 2A202603698 \
**Repo:** https://github.com/duyen26912/K5-L3A-Track3-Day18-NguyenThiDuyen-2A202603698-MemorySystems4Agent \
**Commit đã chạy:** `[điền kết quả của git rev-parse --short HEAD sau khi commit]` \
**Môi trường:** Windows, Python 3.11, chạy offline (`lab/config/requirements.txt`).

Cách tái hiện (từ root repo):

```powershell
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
```

---

## 1. Thiết kế (CP1–CP3)

Agent có ba lớp nhớ tách biệt:

| Lớp | Nơi lưu | Đặc điểm |
|---|---|---|
| Trong thread | `BaselineAgent` — RAM theo `thread_id` | Nhớ trong thread đang dùng, sang thread mới là quên hết, không tạo `User.md` |
| Bền vững | `UserProfileStore` — `profiles/<user_id>/User.md` | Mỗi user một file, đọc lại được sau khi tạo instance mới |
| Nén lịch sử | `CompactMemoryManager` | Khi `summary + messages` vượt ngưỡng token: nén tin cũ vào `summary` (kế thừa summary trước), giữ nguyên các tin gần nhất |

Các quyết định chính:

- **Một estimator duy nhất:** `estimate_tokens()` trả 0 cho chuỗi rỗng, `max(1, (len+3)//4)` cho chuỗi có nội dung; Baseline, Advanced và manager đều dùng chung.
- **An toàn đường dẫn:** `user_id` chỉ nhận `[A-Za-z0-9._-]+`, từ chối `/`, `\`, `..`, và kiểm tra `is_relative_to(root)` nên không ghi ra ngoài thư mục profile.
- **Chỉ lưu fact ổn định:** `extract_profile_updates()` bỏ câu hỏi, câu đùa và địa điểm tạm thời (đi họp, công tác).
- **Correction:** fact mới ghi đè theo khóa trong `User.md`, nên câu trả lời không liệt kê cả giá trị cũ lẫn mới. Ví dụ "không còn ở Đà Nẵng, giờ sống ở Huế" → `location: Huế`.
- **Luồng một lượt của Advanced:** trích fact → cập nhật hồ sơ → thêm tin user → đo prompt (hồ sơ + summary + recent) → sinh response → thêm tin assistant → cộng counter. Khóa thread là `user_id::thread_id` nên hai user không lẫn nhau.

## 2. Benchmark (CP4)

Chạy `python lab/src/benchmark.py` hai lần với state sạch cho kết quả giống hệt nhau. Log: `lab/results/benchmark.txt`.

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3073 | 13758 | 0.00 | 1.07 | 0 | 0 |
| Advanced | 3024 | 20291 | 0.57 | 3.50 | 313 | 0 |

**Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2758 | 22304 | 0.00 | 1.17 | 0 | 0 |
| Advanced | 2773 | 8614 | 0.50 | 3.25 | 289 | 8 |

**Cách đo:**

- Recall chấm 1.0 nếu đủ mọi chuỗi mong đợi, 0.5 nếu có một phần, 0 nếu không có. Hai bên đều so khớp sau khi chuẩn hóa Unicode NFC và `casefold()`.
- Công thức quality (0–5): `quality = min(5, 3.5 × recall + 1.0 nếu len ≥ 10 + 0.5 nếu len ≤ 400 và không phải câu từ chối rỗng)`. Đây là điểm heuristic, không thay được đánh giá của LLM thật.
- Sau mỗi conversation, mỗi câu recall chạy trên một thread mới riêng, và token của các lượt recall đều được tính. Đáp án mong đợi chỉ đưa vào hàm chấm điểm, không đưa vào agent.
- Mỗi suite dùng một thư mục state tạm mới nên kết quả lặp lại được.

## 3. Phân tích

- **Hội thoại ngắn thì Advanced tốn prompt hơn:** 20291 so với 13758 (+47,5%), vì chưa vượt ngưỡng nén (Compactions = 0) mà mỗi lượt vẫn phải nạp `User.md`. Đổi lại recall từ 0.00 lên 0.57.
- **Hội thoại dài thì compact có lợi:** Advanced nén 8 lần, prompt giảm từ 22304 xuống 8614 (−61,4%), trong khi agent tokens gần bằng nhau (2758 và 2773).
- **Memory growth nhỏ** (313 và 289 bytes) vì chỉ lưu fact key-value ngắn.
- **Giới hạn và rủi ro:**
  - Nếu rule trích nhầm nhiễu thành fact, fact sai sẽ tồn tại qua nhiều phiên.
  - Summary bị cắt ngắn nên có thể rơi chi tiết ít gặp.
  - Chấm recall bằng so khớp chuỗi không phát hiện câu trả lời dài dòng hay nhồi cả fact cũ lẫn mới.
  - Offline không phản ánh chi phí API hay chất lượng suy luận của LLM thật.
  - Recall 0.57 và 0.50 còn thấp vì bộ trích xuất theo luật chưa phủ hết cách diễn đạt trong dataset.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`), đều có assertion kiểm tra kết quả:

1. `test_user_markdown_read_write_edit`: đọc/ghi/sửa `User.md`, edit chỉ thay lần đầu, trả `False` khi không khớp, hai user tách biệt.
2. `test_compact_trigger`: vượt ngưỡng thì `compactions ≥ 1`, summary không rỗng, giữ recent messages, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: Baseline quên ở thread mới, Advanced nhớ sau khi tạo lại instance từ cùng `state_dir`.
4. `test_compact_reduces_prompt_load_on_long_thread`: thread dài 10 lượt, Advanced có prompt nhỏ hơn Baseline.

**Lỗi đã gặp và cách sửa:** lúc đầu 4 test CP2/CP3 fail vì regex trích tên không bắt được "Mình" đầu câu, regex nghề nghiệp bỏ sót "làm …", và mẫu nhận diện câu hỏi nơi ở thiếu cụm "đang sống". Tôi sửa hai regex trong `memory_store.py` và thêm "đang sống" vào `agent_baseline.py`, sau đó chạy lại thì đạt 27/27.

**Bằng chứng log (chạy lại ngày 02/12/2026):**

- `check_frozen.py`: `FROZEN OK: 39/39`
- Autograder: 27 passed
- `tests/student`: 6 passed (4 test cốt lõi và 2 test bonus)
- Toàn bộ suite: 53 passed

## 4. Bonus

| Mã | Nội dung | Kết quả |
|---|---|---|
| B1 | **Confidence threshold:** `extract_profile_updates_with_confidence()` gán độ tin cậy (0.90–0.95 cho câu khẳng định, 0.45 cho câu phỏng đoán như "có lẽ", "hình như"). Agent lọc theo `confidence_threshold` (mặc định 0.7). | Có test đối chứng: câu "Có lẽ mình sẽ chuyển sang sống ở Đà Lạt." ở ngưỡng 0.3 thì ghi đè Huế; ở ngưỡng 0.7 thì giữ Huế. |
| B2 | **Memory decay:** `fact_decay_weight = 0.5^(age/half_life)`, mặc định tắt. Fact được làm mới mỗi khi cập nhật hoặc truy xuất. | Có test đối chứng: tắt decay thì giữ cả hai fact; bật `half_life=3` thì fact được hỏi lại ở giữa vẫn còn, fact không nhắc bị gỡ. Rủi ro: có thể quên fact dài hạn còn đúng (tên, nơi ở). Nên chỉ decay các trường như `interests` và `favorite_food`. |
| B3 | Live mode | **Chưa làm** (0/4) |

Log: `lab/results/pytest-bonus.txt` (2 passed, chạy offline, không có secret).

**Tự đánh giá:** bắt buộc 100/100 (C1–C10 đều có code, test và log), bonus 6/10 (B1 3, B2 3, B3 0). Phần điểm do người chấm quyết định.

## 5. AI và tài liệu

- **AI hỗ trợ:** `gemini` để giải thích đề, gợi ý cấu trúc code và chẩn đoán lỗi test. Tôi tự chạy lại toàn bộ lệnh kiểm chứng và đối chiếu log trước khi sửa.
- **Tài liệu:** `README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `lab/src/vi_text.py`.
- - **Cách tự kiểm chứng:** Tự chạy toàn bộ lệnh `check_frozen.py`, `pytest` (autograder + student + bonus + toàn suite) và chạy `benchmark.py` hai lần trên máy local, kiểm tra trực tiếp file log trong `lab/results/` và đối chiếu từng dòng fail trước khi sửa.

