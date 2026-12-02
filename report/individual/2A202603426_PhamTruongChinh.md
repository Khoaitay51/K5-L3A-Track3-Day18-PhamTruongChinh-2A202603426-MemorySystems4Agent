# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Phạm Trường Chinh
- **MSSV:** 2A202603426
- **Link repo và commit nền:** `https://github.com/Khoaitay51/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent` (commit nền `fab9df1`; bài làm nằm ở commit nộp tiếp theo trên nhánh `main`)
- **Môi trường chạy thực tế:** Python 3.12.3 trên Linux 6.6.87.2-microsoft-standard-WSL2
- **Lệnh cài đặt và chạy kiểm chứng từ root repo:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Tách 3 lớp memory và bộ đếm token dùng chung
- **Estimator (`estimate_tokens` trong `lab/src/memory_store.py`):** Chuẩn hóa khoảng trắng đầu/cuối; chuỗi rỗng trả `0`, chuỗi có nội dung trả `max(1, (len(cleaned) + 3) // 4)`. Hàm này được dùng thống nhất ở `CompactMemoryManager`, `BaselineAgent` và `AdvancedAgent` để đảm bảo phép đo công bằng giữa hai kiến trúc.
- **Lớp 1 — Within-session memory:**
  - `BaselineAgent` (`lab/src/agent_baseline.py`) lưu danh sách message theo từng `thread_id` trong `self.sessions`, tuyệt đối không đọc/ghi `User.md`. Khi sang thread mới, toàn bộ ngữ cảnh trước đó bị bỏ lại.
  - `AdvancedAgent` (`lab/src/agent_advanced.py`) dùng `CompactMemoryManager` để giữ nguyên văn `keep_messages` tin nhắn gần nhất theo phạm vi `user_id::thread_id`.
- **Lớp 2 — Persistent `User.md` (`UserProfileStore`):**
  - Lưu một file Markdown riêng cho mỗi người dùng tại `<state_dir>/profiles/<safe_user_id>/User.md` dưới định dạng `- **{Label}**: {value}` theo schema `PROFILE_FIELDS`.
  - Bảo vệ đường dẫn (`path_for`): từ chối (`ValueError`) nếu `user_id` rỗng, chứa `..`, `/`, `\`, `:`, null byte hoặc bắt đầu bằng `.`; với ID chứa ký tự đặc biệt hợp lệ, tạo slug kèm hash SHA-256 rút gọn (`<slug>-<sha256[:8]>`) để hai user khác nhau không bao giờ dùng chung file, đồng thời kiểm tra `resolve().is_relative_to(root_dir.resolve())`.
  - Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng lần xuất hiện đầu tiên, trả `bool`), `file_size`, `facts`, `upsert_facts` và `apply_decay`.
- **Lớp 3 — Compact memory (`CompactMemoryManager` & `summarize_messages`):**
  - Khi `estimate_tokens(summary) + sum(estimate_tokens(m)) > threshold_tokens` và số message vượt `keep_messages`, phần tin nhắn cũ hơn được gộp cùng `summary` trước đó qua `summarize_messages` (trích và ghim các `- [Fact] ...` bền vững + tối đa `max_items` tóm tắt ngắn gọn khử trùng lặp), giữ lại nguyên vẹn `keep_messages` tin nhắn gần nhất và tăng bộ đếm `compactions` riêng của thread đó.

### 2. Trích xuất fact, xử lý correction, nhiễu và cô lập user
- `extract_profile_updates_with_confidence` & `extract_profile_updates` dùng `vi_text.split_sentences`, `vi_text.normalize_text`, `vi_text.find_known_locations`.
- **Loại câu hỏi & meta-instruction:** Bỏ các câu kết thúc bằng `?`/`？`, chứa từ hỏi (`là gì`, `ở đâu`, `tên gì`, `làm nghề gì`, `nuôi con gì`, `phải không`, `có/còn ... không`, ...) hoặc cảnh báo ví dụ cũ (`như ví dụ cũ`, `đừng lấy nó làm`, `vì đó là thông tin cũ`).
- **Xử lý theo mệnh đề & loại nhiễu:** Tách mệnh đề theo dấu `,`, `;`, `nhưng`, `chứ`, `tuy nhiên`, `dù` (tránh tách ở `"không còn"`). Loại bỏ mệnh đề chứa nhiễu nơi ở (`chỉ là nơi`, `đi họp`, `bay ra họp`, `không còn ở`, `không sống ở`, `lúc đầu mình nói`) và nhiễu nghề nghiệp (`câu đùa`, `đùa với`, `hay là chuyển sang`, `không còn làm`).
- **Correction:** `upsert_facts` ghi đè trực tiếp các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) bằng giá trị mới nhất khi câu khẳng định/đính chính xuất hiện, và gộp khử trùng lặp cho các trường đa thành phần (`response_style`, `interests`).
- **Cô lập user & thread:** `AdvancedAgent` scope key của `CompactMemoryManager` thành `f"{user_id}::{thread_id}"`, nên hai user khác nhau dù trùng `thread_id` vẫn không bao giờ lẫn summary hay lịch sử, và mỗi user đọc/ghi từ `User.md` riêng.
- **Thứ tự xử lý một lượt của `AdvancedAgent._reply_offline`:** trích fact -> cập nhật `User.md` -> append message user vào compact memory -> tính `prompt_tokens` từ `User.md + summary + recent` (mỗi thành phần tính đúng 1 lần) -> sinh câu trả lời từ fact hiện hành trong `User.md` -> append assistant reply -> cập nhật `thread_tokens` và `thread_prompt_tokens`.

---

## Hai bảng benchmark CP4

Kết quả thu được trực tiếp từ `python lab/src/benchmark.py` (lưu nguyên văn tại [benchmark.txt](file:///home/user_kma_chinh/AI_thucchien/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent/lab/results/benchmark.txt)):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3423 | 15325 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2910 | 24525 | 1.00 | 5.00 | 627 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2794 | 22708 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2912 | 11363 | 1.00 | 5.00 | 456 | 21 |

### Định nghĩa phép đo, công thức quality và tính lặp lại
- **Chuẩn hóa Recall (`recall_points`):** Chuẩn hóa Unicode về NFC và `casefold()` cả `answer` lẫn từng phần tử trong `expected_contains`. Đủ toàn bộ chuỗi = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
- **Công thức `heuristic_quality(answer, expected)` (thang 0–5):**
  - Nếu `answer.strip()` rỗng -> `0.0`.
  - Ngược lại: `min(5.0, 3.5 * recall + conciseness + completeness)`, trong đó `conciseness = 1.0` nếu độ dài ký tự nằm trong `[10, 320]` (ngược lại `0.5`), và `completeness = 0.5` nếu `recall == 1.0`, `0.25` nếu `0 < recall < 1.0`, `0.0` nếu `recall == 0.0`.
  - **Giới hạn của công thức:** Đây là heuristic tất định cho mô phỏng offline (đo độ phủ từ khóa và độ gọn câu trả lời), **không phải** đánh giá ngữ nghĩa tự nhiên hay độ trung thực diễn đạt của một LLM thật.
- **Phạm vi cộng token/prompt/compact:** Cộng toàn bộ các training threads lẫn mọi recall threads (mỗi câu recall chạy trên một thread mới độc lập). `Agent tokens only` cộng `estimate_tokens(user) + estimate_tokens(assistant)` đúng một lần mỗi lượt; `Prompt tokens processed` cộng toàn bộ ngữ cảnh thực tế đi vào từng lượt; `Memory growth (bytes)` là tổng chênh lệch kích thước `User.md` của các user trong suite sau trừ trước.
- **State sạch & đối chiếu 2 lần chạy:** Mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng qua `dataclasses.replace(config, state_dir=...)` nên không giữ rác từ lần chạy trước. Chạy `python lab/src/benchmark.py` 2 lần liên tiếp và kiểm tra bằng `diff -u` cho kết quả giống nhau hoàn toàn (0 dòng khác biệt).

---

## Phân tích và test CP5

### 1. Phân tích trade-off ngắn/dài, memory growth và giới hạn heuristic
- **Recall qua instance mới:** `BaselineAgent` đạt `0.00` ở cả Standard và Stress vì mỗi câu hỏi recall nằm trên một thread mới không kế thừa dữ liệu thread cũ. `AdvancedAgent` đọc lại `User.md` từ ổ đĩa mỗi lượt trả lời nên đạt `1.00` dù khởi tạo lại instance.
- **Vì sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard):** Mỗi conversation trong Standard chỉ dài 10–11 lượt (thấp hơn ngưỡng `compact_threshold_tokens = 600`), nên `compactions = 0` và Advanced không cắt bớt lịch sử; đồng thời ở **mọi lượt** (kể cả 14 lượt recall), Advanced đều nạp thêm `User.md` vào prompt (`24,525` vs `15,325` token, tăng ~60%).
- **Hiệu quả của Compact trên thread dài (Stress):** Ở Stress, các lượt dài vượt ngưỡng 600 token liên tục nên Advanced thực hiện `21` lần compact, giữ lại tối đa 4 message gần nhất + bản tóm tắt ngắn + `User.md`. Nhờ đó `Prompt tokens processed` giảm từ `22,708` xuống `11,363` (giảm **~50.0%**) trong khi recall vẫn giữ `1.00`.
- **Memory growth & rủi ro sai lệch:** `User.md` tăng lên `627` bytes (Standard) và `456` bytes (Stress). Nếu hệ thống extraction lưu nhầm câu đùa, câu hỏi hoặc tin tức tạm thời vào `User.md`, chi phí này sẽ tích tụ vĩnh viễn và gây nhiễu ở mọi phiên sau. Tương tự, summary khi compact nhiều lần có nguy cơ làm mất chi tiết phụ nếu không có cơ chế ghim `[Fact]`; còn phép chấm recall bằng so khớp chuỗi có thể cho `1.0` giả tạo nếu agent liệt kê cả fact cũ lẫn fact mới (do đó cần kiểm tra phủ định đối với giá trị cũ như trong `test_correction_questions_and_noise`).

### 2. Bốn test cá nhân, test mở rộng và một lỗi đã tìm/sửa
- File [test_agents.py](file:///home/user_kma_chinh/AI_thucchien/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent/lab/tests/student/test_agents.py) gồm 4 test cốt lõi (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`) và 3 test bổ sung (`test_out_of_dataset_correction_and_noise` với tên/thành phố/nghề nghiệp ngoài dataset, cùng 2 test cho bonus B1 & B2).
- **Bằng chứng log chạy thật:**
  - Autograder core (`27 passed`): [pytest-core.txt](file:///home/user_kma_chinh/AI_thucchien/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent/lab/results/pytest-core.txt)
  - Student tests (`7 passed`): [pytest-student.txt](file:///home/user_kma_chinh/AI_thucchien/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent/lab/results/pytest-student.txt)
  - Benchmark 2 suite: [benchmark.txt](file:///home/user_kma_chinh/AI_thucchien/K5-L3A-Track3-Day18-PhamTruongChinh-2A202603426-MemorySystems4Agent/lab/results/benchmark.txt)
- **Lỗi thực tế đã phát hiện và khắc phục trong quá trình làm bài:**
  1. *Lỗi câu đính chính `"Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế."` bị bỏ qua:* Ban đầu `"còn ở"` nằm trong danh sách dấu hiệu câu hỏi (`_QUESTION_MARKERS`) và `\bcòn\b` nằm trong regex tách mệnh đề (`_split_clauses`), khiến câu đính chính bị nhận nhầm là câu hỏi (bỏ qua `Huế`) hoặc bị tách giữa `"không"` và `"còn ở Đà Nẵng"`. Sau khi chỉ xem `"còn ... không"` là câu hỏi và bỏ tách đơn lẻ ở `\bcòn\b`, test `test_correction_questions_and_noise` và benchmark đính chính nơi ở đều pass.
  2. *Lỗi khớp chuỗi con `"cá"` trong `"cách trình bày"` khi phân loại món ăn:* Việc dùng `keyword in item` khiến `"cách trình bày có ví dụ thực chiến"` bị nhận nhầm thành `favorite_food`. Đổi sang regex biên từ `(?<!\w)...(?!\w)` đã loại bỏ hoàn toàn nhận nhầm này và đưa Standard recall từ `0.96` lên `1.00`.

---

## Bonus và tự đánh giá

### Phần bonus đã thực hiện
- **B1 — Confidence threshold có tác dụng (`+3`):** Triển khai `extract_profile_updates_with_confidence` gán độ tin cậy `0.90–0.95` cho câu khẳng định/đính chính và `0.45` cho câu do dự (`"có lẽ"`, `"đang cân nhắc"`, `"chưa chắc"`, ...). `AdvancedAgent` lọc qua `config.confidence_threshold` (mặc định `0.7`). Test đối chứng `test_bonus_confidence_threshold_filtering` kiểm chứng cùng câu `"Có lẽ mình sẽ chuyển sang sống ở Vũng Tàu."` bị chặn ở ngưỡng `0.7` (giữ `Quy Nhơn`) nhưng được ghi nhận ở ngưỡng `0.3`. *Rủi ro:* Ngưỡng quá cao dễ bỏ sót thông tin khi người dùng nói khiêm tốn; ngưỡng quá thấp dễ lưu nhầm dự định chưa chắc chắn.
- **B2 — Memory decay có kiểm soát (`+3`):** Triển khai `UserProfileStore.apply_decay(user_id, current_step, max_age_steps, min_mentions, pinned_fields)` theo dõi số lần nhắc (`mentions`) và bước cập nhật gần nhất (`last_step`). Test `test_bonus_memory_decay_controlled` kiểm chứng trên lịch trình bước thời gian xác định: `favorite_food` (nhắc 1 lần tại bước 1) bị xóa ở bước 10 với `max_age_steps=5`, trong khi `name` (được ghim) và `location` (được nhắc lại ở bước 8) được bảo toàn. *Tác động & rủi ro:* Giúp chặn tăng trưởng kích thước `User.md` dài hạn, nhưng có nguy cơ làm giảm recall nếu xóa các fact ít nhắc nhưng vẫn còn hiệu lực (ví dụ tên thú cưng hoặc sở thích ít khi lặp lại).
- **B3 — Live mode:** Không thực hiện (giữ 100% offline theo yêu cầu core để không cần API key).

### Tự đánh giá theo Rubric
- **Phần bắt buộc (C1–C10):** `100/100` (đã pass toàn bộ `27/27` core tests, `7/7` student tests, `39/39` file khóa hợp lệ, benchmark tái hiện 100%).
- **Phần bonus (B1–B3):** `6/10` (hoàn thành B1 `+3` và B2 `+3`, không làm B3).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và mức độ hỗ trợ:** Sử dụng trợ lý AI (Gemini 4 Neon) để hỗ trợ rà soát hợp đồng giao diện (`contracts.md`), thiết kế bộ rule trích xuất/nén ngữ cảnh, viết test cá nhân ngoài dataset và kiểm chứng lại logic sửa lỗi. Toàn bộ code, test và benchmark đều được chạy trực tiếp trên máy cá nhân, đọc hiểu từng hàm và kiểm chứng lại bằng `pytest`, `benchmark.py` và `diff`.
- **Tài liệu tham khảo:** Các tài liệu nội bộ trong `docs/` (`RULES.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `contracts.md`, `SUBMISSION.md`, `student_guide.md`).
- **Lưu ý kỹ thuật về Git:** Vì `.gitignore` nằm trong danh sách file khóa (`lab/config/FROZEN.sha256`), các file nháp cá nhân (`SPEC.md`, `PLAN.md`) được loại trừ khỏi Git qua `.git/info/exclude` thay vì sửa `.gitignore`, đảm bảo `check_frozen.py` luôn khớp `39/39`.
