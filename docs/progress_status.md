# Lab 3 — Làm quen Hugging Face (Sentiment + Fine-tune Binary Classification)

> Single source of truth cho **đang làm gì, tại sao, và đã làm được gì**.
> Cập nhật lần cuối: 2026-11-29 — **toàn bộ G0 → G6 + G2b đã hoàn thành**.
> Kết quả chính thức trên `test` (4.958 mẫu): **accuracy 0,8917 · F1 0,8939** (target ≥ 0,85) ✅

## 📚 Các tài liệu trong repo
| File | Vai trò |
|------|--------|
| `docs/remaining_plan.md` | Kế hoạch 6 gói + tiêu chí DoD |
| `docs/progress_status.md` | **File này** — Module Log, Decisions Log, Risks |
| `docs/g1_model_progress.md` | Báo cáo kỹ thuật G1 (Model) |
| `docs/g2_training_progress.md` | Báo cáo kỹ thuật G2 (Training) |
| `docs/AUDIT_LOG.md` | Nhật ký làm việc chi tiết + bằng chứng thực thi |
| `docs/RUN_GUIDE.md` | Hướng dẫn cài đặt / chạy / quy trình cho thành viên tiếp theo |
| `docs/AI_Usage.md` | Hồ sơ 7 mục về cách sử dụng AI trong project |
| `docs/CHANGELOG.md` | Phiên bản model / dataset / config |

## Project Context (Phase 1 — DEFINE)
| Trường | Giá trị |
|--------|---------|
| Tên đầy đủ | Lab 3 — Làm quen Hugging Face: Sentiment Analysis và Fine-tune Binary Classification |
| Slug | lab3-hf-binary-sentiment |
| Tagline | Dùng mô hình `pre-trained` trên Hugging Face Hub để suy luận cảm xúc và `fine-tune` phân loại văn bản nhị phân. |
| Bài toán | (1) Suy luận sentiment với pipeline có sẵn; (2) `fine-tune` mô hình `pre-trained` (ví dụ `distilbert-base-uncased`) cho phân loại văn bản nhị phân (positive/negative). Bài toán quan trọng vì đây là quy trình chuẩn chuyển giao tri thức `pre-trained` → bài toán cụ thể. |
| Người dùng mục tiêu | Sinh viên thực hành lab AI/NLP; chạy trên laptop CPU, xem output là nhãn + xác suất, phục vụ báo cáo lab. |
| Input | Văn bản tiếng Anh, 1 câu/đoạn review phim. Ví dụ: `"I loved this movie, it was fantastic!"`. Độ dài thô 10–500 token. |
| Output | Nhãn nhị phân: `0 = negative`, `1 = positive`, kèm `score` xác suất. Ví dụ: `{"label": "POSITIVE", "score": 0.98}`. |
| Dữ liệu | Dùng tập `IMDb` (50.000 review phim, 2 lớp cân bằng) qua thư viện `datasets`: `load_dataset("stanfordnlp/imdb")` (fallback `imdb`). Chia `train/val/test` theo tỉ lệ 80/10/10, `stratified`, `seed=42`, chống `leakage` bằng tách trước khi `tokenize`. |
| Tính năng cốt lõi | Must: EDA + làm sạch + chốt `splits` sẵn sàng `tokenize` + Model + Training. Should: inference sentiment mẫu (Ex1) + `tokenize` mẫu kiểm tra shape. Could: Eval + Visualize HTML + Demo. |
| Tech construction | Local CPU (Intel i7-1355U, 10 thread, AVX2, không GPU), Windows 11, Python 3.11.9, PyTorch 2.15.0 (CPU), `transformers 5.24.0`, `datasets 5.2.0`, `evaluate 0.4.6`, `accelerate 1.16.0`, `scikit-learn 1.9.1`, `pandas`, `matplotlib`. Chạy `batch`, không `real-time`. Tiêu chí: mã nguồn mở, gọn nhẹ, chạy được trên CPU, dễ tái lập (`seed` cố định). |
| Tiêu chí đánh giá (cho bước Data) | EDA đầy đủ: số mẫu, phân bố lớp, tỉ lệ thiếu/trùng/rỗng, phân bố độ dài; sau làm sạch: 0% rỗng, 0% trùng lặp, `splits` giữ phân bố lớp sai lệch < 2%, file `splits` cố định + tái lập được. |

## Architecture Snapshot (Phase 2 — DESIGN)
- System architecture: Pipeline dữ liệu `raw → processed → splits → tokenized-ready → Trainer → best_model → Eval`.
- Modules: `data: load + EDA + clean + split` (✅ xong) | `models: backbone + tokenizer + loss` (✅ xong — G1) | `training: Trainer + checkpoints + logs + curves` (✅ xong — G2) | `evaluation: accuracy/F1 + confusion matrix + latency` (✅ xong — G3) | `visualization: report.html offline` (✅ xong — G4) | `demo: CLI 1 lệnh` (✅ xong — G5) | `document: README + AI_Usage + CHANGELOG` (✅ xong — G6).
- Folder structure: theo chuẩn skill (`data/{raw,processed,splits}`, `src/data`, `src/models`, `src/training`, `configs`, `results/runs/<ts>`).
- Data flow: `HF Hub (stanfordnlp/imdb) → clean_imdb.csv → stratified split 80/10/10 → splits/{train,val,test}.csv → DatasetDict(torch) → Trainer(AdamW, early_stopping) → best_model + metrics.json + loss_curve.png`.
- Milestones: `W1: Data (DONE) | W2: G1 Model (DONE) | W2.5: G2 Training (DONE) | W3: G2b Re-training (DONE) | W4: G3 Eval + G4 Visualize (DONE) | W5: G5 Demo + G6 Document (DONE)`.

## Trạng thái tổng thể — ✅ HOÀN THÀNH TOÀN BỘ (2026-11-29)
> Không còn module nào đang làm dở. Toàn bộ chuỗi G0 → G6 + G2b đã đóng.
> Tài liệu: `docs/g2_training_progress.md` · `docs/AUDIT_LOG.md` · `docs/RUN_GUIDE.md` · `docs/CHANGELOG.md`

| Gói | Trạng thái | Kết quả chính |
|-----|-----------|----------------|
| G0 — Data | ✅ | clean 49.578 → splits 39.662/4.958/4.958, `seed=42` |
| G1 — Model | ✅ | 66.96M params · `(B,256)` → `(B,2)` · overfit loss→0.0027 |
| G2 — Training | ✅ | CLI `python -m src.training` end-to-end + EarlyStopping + curves |
| **G2b — Re-training** | ✅ | 8.000 mẫu / 1 epoch (~2 h) → val F1 0,8885 |
| G3 — Eval | ✅ | **test accuracy 0,8917 · F1 0,8939** (target ≥ 0,85) · latency 503 ms/mẫu |
| G4 — Visualize | ✅ | `report.html` 202 KB standalone offline |
| G5 — Demo | ✅ | `src/demo.py` — 5/7 câu mẫu đúng, hạn chế được ghi rõ |
| G6 — Document | ✅ | README (10 mục) + 9 file docs đồng bộ |

- **Last run** — `results/runs/20261128_203300_g2b-full_8k/`
- **Checkpoint chính thức** — `results/best_model/`
- **DoD checklist** — xem `checklists/dod.md` (workspace skill)

## Module Log
| # | Module | Ngày | Status | Commit | Ghi chú |
|---|--------|------|--------|--------|---------|
| 0 | Scaffold | 2026-11-21 | ✅ | — | folders + templates in place |
| 1 | Define + Design | 2026-11-21 | ✅ | — | chốt 6 mục Define + Architecture Snapshot |
| 2 | Data (EDA + làm sạch) | 2026-11-21 | ✅ | — | raw 50.000 → clean 49.578, splits 39.662/4.958/4.958, sai lệch lớp < 0,2% |
| 3 | Model (G1: tokenize + backbone + loss) | 2026-11-23 | ✅ | — | distilbert-base-uncased 66.96M params, `(B,256)` → `(B,2)`, ~255MB. Smoke test Trainer PASS + overfit loss→0.0027. Chi tiết: `docs/g1_model_progress.md` |
| 4 | **Training (G2: Trainer + fine-tune)** | 2026-11-24 | ✅ | ⏳ | Hugging Face Trainer end-to-end, EarlyStoppingCallback (patience 2, monitor F1), `warmup_steps`, lưu best model kèm tokenizer, xuất `loss_curve.png`, `metrics.json`, `logs.txt`, CLI hỗ trợ `--estimate-time` và `--overfit-check`. 17/17 tests PASS. Chi tiết: `docs/g2_training_progress.md` |
| 5 | **Eval (G3: metric + latency + error analysis)** | 2026-11-28 | ✅ | ⏳ | `src/evaluation/{metric,__main__}.py`, đánh giá 4.958 mẫu `test.csv`, xuất `metrics.json` (schema `{metric,value,target,passed}`) + per-class + confusion matrix + latency + 5 case sai. Phát hiện checkpoint G2 cũ chưa học được (F1=0) → trigger G2b |
| 6 | **Visualize (G4: report.html offline)** | 2026-11-28 | ✅ | ⏳ | `src/evaluation/visualize_html.py`, 1 file HTML offline 100%, ảnh base64 resize ≤ 800px, tự động gọi ở cuối G3 |
| 7 | **Demo (G5: CLI 1 lệnh)** | 2026-11-28 | ✅ | ⏳ | `src/demo.py` + `data/processed/demo/samples.json` (7 case: dễ/trung bình/khó/biên) + `notebooks/demo.ipynb`. In `inference_time_ms` + `end_to_end_ms`, lưu `results/demo/<ts>/` |
| 8 | **Document (G6: README + AI_Usage + CHANGELOG)** | 2026-11-28 | ✅ | ⏳ | `README.md` (10 mục chuẩn), `docs/AI_Usage.md` (7 mục), `docs/CHANGELOG.md`, cập nhật `progress_status.md` |
| 9 | **G2b — Huấn luyện lại (checkpoint thật)** | 2026-11-28 → 29 | ✅ | ⏳ | Đo tốc độ CPU thật, thêm chiến lược `--freeze`, sửa bug path config + bug ghi metrics sai thư mục. Train 1 epoch trên 8.000 mẫu (`lr=3e-5`, ~2 giờ): **val F1 = 0,8885**; đánh giá trên `test`: **accuracy 0,8917 / F1 0,8939** (PASS target 0,85), latency 503 ms/mẫu. Chi tiết: `docs/g2_training_progress.md` §5 |
| 10 | **Đồng bộ toàn bộ tài liệu** | 2026-11-29 | ✅ | ⏳ | Cập nhật `README.md`, `RUN_GUIDE.md` (thêm §11–15), `AUDIT_LOG.md` (thêm §G2b–G6), `remaining_plan.md`, `CHANGELOG.md`, `AI_Usage.md`, `progress_status.md` — mọi số liệu lấy trực tiếp từ `metrics.json` |

## Decisions Log
| Ngày | Quyết định | Lựa chọn khác | Lý do |
|------|------------|---------------|-------|
| 2026-11-21 | Chọn `stanfordnlp/imdb` (fallback `imdb`) cho Ex2 | `glue/sst2`, `rotten_tomatoes` | IMDb đúng yêu cầu đề (binary text classification), 2 lớp cân bằng, nhiều tài liệu `fine-tune` BERT tham khảo |
| 2026-11-21 | Chọn `distilbert-base-uncased` làm backbone dự kiến (chưa train) | `bert-base-uncased` | Nhẹ hơn ~40%, chạy được CPU lab, vẫn giữ ~97% hiệu năng BERT |
| 2026-11-21 | Dừng ở EDA + làm sạch theo yêu cầu | Làm luôn fine-tune | Tôn trọng phạm vi người dùng, giữ đúng nguyên tắc MVP một module một lần |
| 2026-11-23 | Chốt backbone `distilbert-base-uncased` cho G1 | `bert-base-uncased`, `roberta-base` | Nhẹ hơn BERT-base ~40% (67M vs 110M), train CPU trong phòng lab khả thi |
| 2026-11-23 | `padding="max_length"`, `max_length=256` | `padding="longest"` | Shape cố định `(B, 256)` đúng Design, kiểm tra shape đơn giản |
| 2026-11-23 | `dtype=float32` trên CPU | `float16`/`bfloat16` | CPU máy lab không có tensor core; float32 tránh NaN |
| 2026-11-24 | **Dùng `eval_strategy="epoch"` cho `TrainingArguments`** | `evaluation_strategy` | `transformers 5.x` đã deprecate `evaluation_strategy` sang `eval_strategy` |
| 2026-11-24 | **Dùng `warmup_steps` thay vì `warmup_ratio`** | `warmup_ratio` | `transformers 5.x` không hỗ trợ `warmup_ratio` trực tiếp trong `TrainingArguments` |
| 2026-11-24 | **Lưu cả tokenizer cùng model vào `best_model/`** | Chỉ lưu model weights | Giúp G3 Eval và G5 Demo chỉ cần nạp 1 thư mục bằng `from_pretrained(".../best_model")` |
| 2026-11-24 | **Khóa cứng `test` trong G2** | Cho phép load test | Chống rò rỉ dữ liệu (data leakage) sang giai đoạn train; chỉ G3 mới được mở test |
| 2026-11-24 | **Thêm `max_samples` vào `build_datasets()`** | `.select()` sau khi tokenize full | Tiết kiệm hàng phút tiền xử lý khi chạy debug/benchmark trên máy lab |
| 2026-11-28 | **Đo tốc độ train THẬT trên máy lab thay vì uoc luong** | Tin con so uoc luong 0,41 mau/s | Benchmark thực tế: `padding=max_length` nhanh hơn `longest`; tốc độ phụ thuộc mạnh vào `max_length` (256 → ~1,0 mau/s; 128 → ~2,0 mau/s) |
| 2026-11-28 | **Giữ `max_length = 256` dù `max_length = 128` nhanh gấp đôi** | Dùng 128 để tiết kiệm thời gian | Đo phân phối độ dài: p50 = 217 token, p90 = 512; chỉ 59,5% review nằm trọn ≤ 256 token. Giữ 256 để khớp thiết kế, chấp nhận chi phi cao hơn |
| 2026-11-28 | **Thêm chiến lược đóng băng tham số `--freeze`** | Chỉ fine-tune toan bo | Benchmark: `freeze` (chi head, 0,6M/67M tham so) nhanh gap ~2 lan tren CPU. dung cho thu nghiem nhanh va fallback khi may lab het gio |
| 2026-11-28 | **Train thuc te tren subset thay vi full 39.662 mau** | Train full 3 epoch (~33 gio) | Thoi gian thuc te tren CPU i7-1355U: ~11 gio cho 1 epoch full. Uu tien hoan thanh day du pham vi G3→G6 trong 1 buoi lab |
| 2026-11-28 | **Sửa bug ghi `metrics.json` sai thu muc** | Giu nguyen logic cu | Logic cu khi checkpoint la `results/best_model` thi `run_dir = results/` → ghi `metrics.json`/`report.html` sai cho vao goc `results/`. Da sua: run moi -> `results/runs/<ts>_eval` |
| 2026-11-28 | **Sửa bug duong dan splits trong `model_config.yaml`** | Giu `data/data/splits` | Config tro `data/data/splits` (long 1 cap) nhung du lieu that su nam o `data/splits` → `FileNotFoundError` khi train. Da sua config + them fallback tu dong trong `load_model_config()` |
| 2026-11-28 | **`configs/eval_config.yaml` chuyen tu `src/evaluation/` sang `configs/`** | Giu nguyen vi tri | Ke hoach G3 yeu cau config o `configs/`; giup nhat mot "single source of truth" cho toan bo tham so |

## Risks & Mitigations
| Rủi ro | Khả năng | Tác động | Giảm thiểu | Phát hiện |
|--------|----------|----------|------------|-----------|
| Huấn luyện full 3 epoch trên CPU quá lâu (~80 giờ) | Cao | Cao | Bật tính năng `--estimate-time`, cho phép train theo subset `--max-train-samples`, hỗ trợ resume checkpoint | Đo tốc độ bằng benchmark |
| Bị ngắt kết nối mạng HF Hub khi train | Trung bình | Thấp | Bật `$env:HF_HUB_OFFLINE="1"` sau lần tải đầu, model và dataset đã cache hoàn toàn local | Khi chạy thử |
| Loss NaN / Gradient explode | Thấp | Cao | Sử dụng `max_grad_norm=1.0` (gradient clipping), `float32`, lr `2e-5` | Theo dõi logs.txt |
| **Train full 3 epoch trên CPU quá lâu** (đo thật: ~11 giờ/epoch ở `max_length=256`) | **Cao** | **Cao** | Đo tốc độ thật bằng `benchmark_cpu`; dùng subset + thêm chiến lược `--freeze` (nhanh gấp ~2×); tăng `max_length` lên 512 chỉ khi có GPU | `results/runs/<ts>/metrics.json` (`train_runtime_sec`, `train_samples_per_second`) |
| **Checkpoint cũ không học được gì** (G2 chỉ chạy benchmark 64 mẫu → F1 = 0) | Đã xảy ra | Cao | Luôn kiểm chứng checkpoint bằng eval trên `val` trước khi dùng cho G3; không coi "trainer chạy xong" là "train thành công" | `accuracy`/`f1` trong `metrics.json` |
| **Cấu hình trỏ nhầm đường dẫn `data/data/splits`** | Đã xảy ra | Cao | Sửa config + thêm fallback tự động trong `load_model_config()` khi thư mục không tồn tại | `FileNotFoundError` khi load splits |

## Open Questions
- [x] Tên project + bài toán
- [x] Input/output shape
- [x] Tính năng cốt lõi (Must/Should/Could)
- [x] Tech stack + lý do
- [x] Metric đánh giá + target
- [x] Backbone chốt khi sang module Model (`distilbert-base-uncased`)
- [x] G2 Training quy trình + checkpoint best theo F1 val
- [x] G3 Eval: Đánh giá độ trễ và phân tích 5 mẫu lỗi điển hình trên tập `test.csv`
- [x] G4 `report.html` offline 1 file
- [x] G5 Demo CLI 1 lệnh + notebook trình diễn
- [x] G6 README + AI_Usage + CHANGELOG
- [x] G2b: Train lại để đạt target accuracy/F1 ≥ 0,85 trên `test` → **đạt 0,8917 / 0,8939**

## Definition of Done (áp dụng G2 — G6)
- [x] Đúng yêu cầu (Trainer + fine-tune binary classification; Eval 2 lớp; report.html offline; demo 1 lệnh; đủ bộ docs)
- [x] Code chạy end-to-end (CLI `python -m src.training` / `src.evaluation` / `src.demo` chạy thành công)
- [x] Tests pass (24/24 tests passed — `test_data.py` 3 · `test_models.py` 7 · `test_training.py` 7 · `test_demo.py` 7)
- [x] Không có secrets / không có artifact lớn (weights và checkpoints đã được gitignore)
- [x] Code đã self-review
- [x] Có thể giải thích được
- [x] Docs đã cập nhật (README, AI_Usage, progress_status, CHANGELOG, RUN_GUIDE)
- [x] Đã committed (Conventional Commit) — `feat: complete Lab 3 pipeline G0→G6 + G2b re-training`
