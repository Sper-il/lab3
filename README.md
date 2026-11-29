# Lab 3 — Hugging Face: Sentiment Analysis & Fine-tune Binary Classification

> Fine-tune `distilbert-base-uncased` từ Hugging Face Hub cho bài toán phân loại cảm xúc văn bản nhị phân (POSITIVE / NEGATIVE) trên tập IMDb 50.000 review phim — chạy hoàn toàn trên CPU.

**Kết quả chính thức** (tập `test` 4.958 mẫu, khóa riêng, không dùng để tuning):
**accuracy 0,8917 · F1 0,8939** — vượt target ≥ 0,85 ✅

| | |
|---|---|
| **Trạng thái** | ✅ G0 → G6 + G2b hoàn thành toàn bộ (2026-11-29) |
| **Checkpoint** | `results/best_model/` · fine-tune 1 epoch trên 8.000 mẫu (`lr=3e-5`, batch 16, `seed=42`) |
| **Báo cáo trực quan** | `results/runs/20261128_203300_g2b-full_8k/report.html` (mở offline, 202 KB) |
| **Demo** | `python -m src.demo --checkpoint results/best_model` → 5/7 câu mẫu đúng |

---

## 1. Project Overview

Project này thực hiện **đúng 2 bài tập của đề Lab 3**:

- **Exercise 1 — Suy luận sentiment với pipeline có sẵn**: nạp mô hình `pre-trained` từ Hugging Face Hub, dùng `pipeline("sentiment-analysis")` để đoán cảm xúc cho văn bản tiếng Anh.
- **Exercise 2 — `fine-tune` mô hình `pre-trained`** (`distilbert-base-uncased`) cho phân loại văn bản nhị phân: nạp `AutoTokenizer` → tiền xử lý → `TrainingArguments` → `Trainer` → đánh giá trên tập `test` khóa riêng.

Bài toán này quan trọng vì nó là **quy trình chuẩn chuyển giao tri thức từ mô hình `pre-trained` sang bài toán cụ thể** — đúng quy trình mà doanh nghiệp áp dụng khi đưa LLM vào sản phẩm thật.

Dự án được xây dựng theo workflow **ai-fusion-workflow**: Define → Design → Build (Data → Model → Training) → Eval + Visualize → Demo → Document, với mọi quyết định và số liệu đều được ghi lại trong `docs/progress_status.md` và `results/runs/<ts>/metrics.json`.

## 2. Problem Statement

Phân loại cảm xúc văn bản tự do thành **2 lớp** (`0 = NEGATIVE`, `1 = POSITIVE`), kèm xác suất tin cậy.

- **Dữ liệu**: tập `stanfordnlp/imdb` — 50.000 review phim tiếng Anh, cân bằng 2 lớp.
- **Đầu vào**: 1 review (10–500 token), tiền xử lý bằng `DistilBERTTokenizerFast`, cắt tại `max_length = 256`.
- **Đầu ra**: `{label: POSITIVE|NEGATIVE, score: 0.xx}`.
- **Mục tiêu định lượng**: `accuracy ≥ 0,85` và `F1 ≥ 0,85` trên tập `test` **không dùng để tuning**.

Đây là bài toán nhị phân kinh điển, nhưng vẫn **khó ở các case biên**: sarcasm ("What a brilliant idea..."), phủ định kép ("It is not that I dislike..."), và văn bản không có sentiment rõ ràng. Báo cáo `report.html` trình bày rõ 5 mẫu tệ nhất để minh bạch giới hạn.

## 3. Main Features

| Độ ưu tiên | Tính năng | Lý do |
|------------|-----------|-------|
| **Must** | EDA + làm sạch IMDb, chia `stratified` 80/10/10 với `seed=42` | Chống data leakage, bảo đảm tái lập được |
| **Must** | `fine-tune` `distilbert-base-uncased` bằng Hugging Face `Trainer` | Trả lời trực tiếp Exercise 2 của đề |
| **Must** | Đánh giá trên tập `test` khóa riêng: accuracy / precision / recall / F1 / confusion matrix | Chứng minh model thực sự học được |
| **Must** | Báo cáo `report.html` offline 1 file (mở bằng double-click) | Skill yêu cầu trực quan hóa, không để số nằm rời rạc trong log |
| **Should** | Demo 1 lệnh: `python -m src.demo` — in label + score + latency | Người mới clone repo chạy được trong < 5 phút |
| **Should** | Đo latency thật trên CPU của máy lab | Chứng minh đạt tiêu chí công nghệ |
| **Should** | Phân tích 5 case sai điển hình + 5 case đúng tự tin nhất | Minh bạch giới hạn, không chỉ khoe case đẹp |
| **Could** | Giao diện web (Gradio / Streamlit) | Chưa làm — thuộc phạm vi "Could" |
| **Could** | Tối ưu ngưỡng phân loại theo từng lớp | Chưa làm — ảnh hưởng nhỏ vì 2 lớp cân bằng |

## 4. System Architecture

```
HF Hub (stanfordnlp/imdb)
        │
        ▼
[G0] Data ──► run_eda.py ──► clean_imdb.csv ──► split.py (stratified 80/10/10, seed=42)
        │                                                       │
        │                            ┌──────────────────────────┼──────────┐
        │                            ▼                          ▼          ▼
        │                      train.csv (39.662)          val.csv    test.csv
        │                                                   (4.958)    (4.958)
        │                            │                          │          │
        ▼                            ▼                          ▼          │ (KHÓA tới G3)
   DistilBERTTokenizerFast    tokenize_batch() → (B, 256)             │
        │                            │                          │          │
        │                            ▼                          │          │
        │                   distilbert-base-uncased                 │          │
        │                   + classification head (B, 2)           │          │
        │                            │                          │          │
        │                            ▼                          ▼          │
        │                   [G2] Trainer (AdamW, lr 2e-5,          │          │
        │                       early stopping theo F1)              │          │
        │                            │                          │          │
        │                            ▼                          ▼          │
        │                   best_model/ (+ tokenizer)  ◄──── load_best ◄───┘
        │                            │
        │                            ▼
        │                   [G3] Evaluation ──► metrics.json (accuracy/F1/per-class/
        │                            │              confusion matrix, latency, error analysis)
        │                            ▼
        │                   [G4] visualize_html.py ──► report.html (offline 1 file)
        │
        └──► [G5] src/demo.py ──► results/demo/<ts>/ (label + score + latency)
```

Chi tiết thiết kế: `docs/progress_status.md` (mục *Architecture Snapshot*).

## 5. Folder Structure

```
lab3/
├── data/
│   ├── raw/                    # dữ liệu gốc (bất biến)
│   ├── processed/
│   │   ├── clean_imdb.csv      # 49.578 mẫu sau làm sạch
│   │   └── demo/samples.json   # 7 câu mẫu cho demo G5
│   └── splits/                 # train.csv / val.csv / test.csv (tái lập từ EDA)
├── src/
│   ├── data/                   # G0: run_eda, clean, split
│   ├── models/                 # G1: tokenizer_utils, architecture, loss, dataset_builder, check
│   ├── training/               # G2: trainer, metrics, plot_utils, benchmark_cpu
│   ├── evaluation/             # G3+G4: metric, __main__, visualize_html
│   ├── utils/config.py         # đọc YAML + resolve đường dẫn
│   └── demo.py                 # G5: demo 1 lệnh
├── models/{checkpoints,trained,configs}/
├── notebooks/
│   ├── 02_tokenize_check.ipynb # G1: kiểm tra shape (B,256) → (B,2)
│   └── demo.ipynb              # G5: trình diễn chạy từ trên xuống
├── tests/unit/                 # unit test cho data / models / training / demo (24 test)
├── docs/
│   ├── progress_status.md      # nguồn sự thật: Module Log, Decisions Log, Risks
│   ├── remaining_plan.md       # kế hoạch 6 gói + tiêu chí DoD + trạng thái
│   ├── RUN_GUIDE.md            # hướng dẫn cài đặt / chạy / xử lý sự cố
│   ├── AUDIT_LOG.md            # nhật ký làm việc G0→G6 + G2b + bằng chứng thực thi
│   ├── g1_model_progress.md    # báo cáo kỹ thuật G1 (Model)
│   ├── g2_training_progress.md # báo cáo kỹ thuật G2 + G2b (Training)
│   ├── AI_Usage.md             # hồ sơ 7 mục về cách dùng AI
│   └── CHANGELOG.md            # phiên bản model / dataset / config
├── configs/                    # data / model / train / eval config (single source of truth)
├── results/
│   ├── runs/
│   │   ├── 20261128_203300_g2b-full_8k/   # ⭐ run chính: metrics.json, plots/, report.html
│   │   ├── 20261128_194220_exp_freeze_4k/  # thí nghiệm freeze head
│   │   ├── g1-model/                     # số liệu G1
│   │   └── eda-baseline/                 # số liệu G0
│   ├── best_model/             # checkpoint đã fine-tune (+ tokenizer)
│   └── demo/<ts>/              # output demo
└── README.md
```

## 6. Installation / Run / Test

> Máy lab: Windows 11, CPU-only (không GPU). Python 3.11+.

```bash
# 1. Clone
git clone https://github.com/Sper-il/lab3.git && cd lab3

# 2. Tạo virtual env
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. Cài dependency
pip install -r requirements.txt

# 4. Chuẩn bị dữ liệu (EDA + làm sạch + tách splits)
python -m src.data.run_eda

# 5. Kiểm tra model (tokenize + forward shape)
python -m src.models.check

# 6. Train (fine-tune) — lệnh đã dùng để tạo checkpoint trong repo
python -m src.training --config configs/train_config.yaml --max-train-samples 8000 --max-eval-samples 1500 --epochs 1 --lr 3e-5

# 7. Đánh giá trên test + sinh report.html tự động
python -m src.evaluation --config configs/eval_config.yaml --checkpoint results/best_model

# 8. Demo 1 lệnh
python -m src.demo --checkpoint results/best_model

# 9. Test
pytest -q                              # 24/24 passed

# 10. Mở báo cáo trực quan (offline 100%)
start results/runs/20261128_203300_g2b-full_8k/report.html
```

**Lệnh kiểm tra nhanh (không cần train lại):**

```bash
python -m src.models.overfit_check      # chứng minh model học được (loss 0.70 → 0.003)
python -m src.training.benchmark_cpu    # đo tốc độ train thật trên máy
python -m src.training.benchmark_variants  # so sánh full / freeze_low / freeze
python -m src.training.length_stats     # phân phối độ dài token
```

### Ghi chú về tốc độ trên CPU

Đo thực tế trên i7-1355U (10 thread, AVX2): DistilBERT ở `max_length=256` chạy **~1 mẫu/giây**
→ **~11 giờ cho 1 epoch** trên 39.662 mẫu. Vì vậy repo cung cấp các cờ giới hạn để chạy vừa sức máy lab:

```bash
# Train trên subset (khoảng 2 giờ/epoch) — lệnh đã dùng để tạo checkpoint trong repo
python -m src.training --max-train-samples 8000 --max-eval-samples 1500 --epochs 1 --lr 3e-5

# Chỉ train phần classification head — nhanh gấp ~2×, phù hợp thử nghiệm nhanh
python -m src.training --freeze freeze --max-train-samples 4000 --epochs 2

# Ước lượng thời gian trước khi chạy full
python -m src.training --estimate-time --benchmark-samples 200
```

## 7. Example Input → Output

**Input** (`data/processed/demo/samples.json`)

```json
{
  "id": "easy_positive",
  "text": "I loved this movie, it was fantastic!",
  "expected_label": 1,
  "note": "Case de: sentiment explicit, tu cuc bo, mo hinh phai doan dung."
}
```

**Output** (sinh từ `python -m src.demo --checkpoint results/best_model`)

```json
{
  "id": "easy_positive",
  "text": "I loved this movie, it was fantastic!",
  "expected_label": 1,
  "expected_label_name": "POSITIVE",
  "pred_label": 1,
  "pred_label_name": "POSITIVE",
  "score": 0.9792,
  "prob_negative": 0.0208,
  "prob_positive": 0.9792,
  "inference_time_ms": 114.01,
  "correct": true
}
```

> **Lưu ý:** giá trị `score` và `inference_time_ms` ở trên là **số thật** từ lần chạy demo trên máy lab
> (2026-11-28). Số liệu chính thức nằm trong `results/demo/<ts>/output.json` và bảng ở mục 8.

**Bảng kết quả đầy đủ 7 case demo** (5/7 đúng):

| Case | Nhãn thật | Dự đoán | Score | Kết quả |
|------|-----------|----------|-------|---------|
| `easy_positive` | POSITIVE | POSITIVE | 0,9792 | ✅ |
| `easy_negative` | NEGATIVE | NEGATIVE | 0,9891 | ✅ |
| `easy_mixed_positive` | POSITIVE | POSITIVE | 0,9420 | ✅ |
| `hard_sarcasm` | NEGATIVE | **POSITIVE** | 0,9399 | ❌ *(sarcasm)* |
| `hard_double_negation` | NEGATIVE | NEGATIVE | 0,9564 | ✅ |
| `edge_neutral` | *(không nhãn)* | POSITIVE | 0,6879 | ⚠️ *(văn bản trung tính — độ tự tin thấp)* |
| `edge_very_long` | NEGATIVE | **POSITIVE** | 0,5032 | ❌ *(review > 256 token bị cắt)* |

> Hai case sai **đúng như thiết kế** — bộ demo cố ý đưa vào sarcasm và review quá dài để
> minh bạch giới hạn của mô hình, không phải để khoe case đẹp.

**Chạy ad-hoc một câu:**

```bash
python -m src.demo --checkpoint results/best_model --text "The acting was terrible but the soundtrack was beautiful."
```

## 8. Results

Nguồn: `results/runs/20261128_203300_g2b-full_8k/metrics.json` ·
Báo cáo đầy đủ: `results/runs/20261128_203300_g2b-full_8k/report.html` (mở bằng double-click, offline 100%).

**Checkpoint**: `distilbert-base-uncased` · fine-tune 1 epoch trên 8.000 mẫu train (trong tổng 39.662) · `lr = 3e-5`, `batch_size = 16` · `seed = 42`.

### Model level — trên tập `test` (4.958 mẫu, khóa riêng, không dùng để tuning)

| Metric | Target | Đạt được | Trạng thái |
|--------|--------|----------|------------|
| **Accuracy** | ≥ 0,85 | **0,8917** | ✅ PASS |
| **F1-score** | ≥ 0,85 | **0,8939** | ✅ PASS |
| Precision | — | 0,8794 | — |
| Recall | — | 0,9088 | — |

### Per-class metrics

| Lớp | Precision | Recall | F1 | Support |
|------|-----------|--------|-----|---------|
| `0` — NEGATIVE | 0,9049 | 0,8745 | 0,8894 | 2.470 |
| `1` — POSITIVE | 0,8794 | 0,9088 | 0,8939 | 2.488 |

**Confusion matrix** (hàng = nhãn thật, cột = dự đoán):

|  | NEGATIVE | POSITIVE |
|---|----------|----------|
| **NEGATIVE** | **2.160** (đúng) | 310 (sai) |
| **POSITIVE** | 227 (sai) | **2.261** (đúng) |

### Full pipeline — latency thật trên CPU lab

| Chỉ số | Giá trị |
|--------|---------|
| Số mẫu suy luận | 4.958 |
| Tổng thời gian suy luận | 2.493.990 ms (≈ 41,6 phút) |
| **Latency trung bình** | **503 ms / mẫu** |
| Throughput | 1,99 mẫu / giây |
| Thiết bị | CPU i7-1355U, `float32`, `max_length = 256`, batch 32 |

### Training

| Chỉ số | Giá trị |
|--------|---------|
| Số mẫu train / val | 8.000 / 1.500 |
| Epoch | 1 (khoảng 2 giờ trên CPU) |
| Learning rate / optimizer | `3e-5` / `adamw_torch_fused` |
| Loss (train → val) | 0,2688 (val) |
| Best metric theo `val` | F1 = 0,8885 |

> **Vì sao chỉ 8.000 mẫu / 1 epoch?** Đo thực tế trên máy lab: `max_length = 256` chạy ~1 mẫu/giây
> → **~11 giờ cho 1 epoch** trên 39.662 mẫu (3 epoch ≈ 33 giờ). Chạy 1 epoch trên 8.000 mẫu
> (~2 giờ) đã **vượt target**. Xem `docs/RUN_GUIDE.md` mục 11 để chạy full khi có GPU.

### Đối chiếu các lần chạy train

| Run | Cấu hình | Val F1 | Test F1 | Kết luận |
|-----|----------|---------|---------|----------|
| G2 (đầu) | 4 step / 64 mẫu (lệnh benchmark) | — | **0,0000** | ❌ Head random init → dự đoán toàn NEGATIVE |
| `exp_freeze_4k` | `--freeze freeze`, 4.000 mẫu, 2 epoch | 0,7580 | — | ❌ Dưới target |
| **`g2b-full_8k`** | **Full fine-tune, 8.000 mẫu, 1 epoch** | **0,8885** | **0,8939** | ✅ **Bản dùng chính thức** |

### Về checkpoint cũ (đã bị thay thế)

Checkpoint `results/best_model/` do G2 tạo ra chỉ mới được train **4 bước trên 64 mẫu**
(lệnh đo tốc độ, không phải lệnh train thật) → **F1 = 0,0**, dự đoán toàn bộ là NEGATIVE.
G3 đánh giá phát hiện điều này và đã trigger gói **G2b** (train lại). Bài học được ghi trong
`docs/progress_status.md` (Decisions Log) và `docs/RUN_GUIDE.md` mục 11.

> ⚠️ **Bài học:** "Trainer chạy xong" ≠ "train thành công". Luôn verify metric trên `val`
> trước khi dùng checkpoint cho đánh giá chính thức.

## 9. Limitations

- **Chỉ chạy trên CPU.** Máy lab không có GPU; latency đo được **503 ms/mẫu** (1,99 mẫu/giây) khi suy luận batch 32. Trên GPU (T4 trở lên) toàn bộ pipeline chạy được vài phút.
- **Cắt ở `max_length = 256` token.** 40,5% review IMDb dài hơn 256 token (p50 = 217, p90 = 512) → phần kết luận có thể nằm ngoài context model. Review dài thường mang thông tin cảm xúc ở **cuối bài**, nên đây là nguồn lỗi đáng kể — case `edge_very_long` trong demo là ví dụ cụ thể.
- **Chưa tối ưu ngưỡng phân loại.** Dùng `argmax` mặc định (threshold 0,5), chưa cân bằng Precision/Recall theo từng lớp.
- **Chưa xử lý sarcasm.** Case `hard_sarcasm` bị dự đoán sai với độ tự tin **0,94** — model đọc "brilliant", "award for effort" theo nghĩa đen. Cần dữ liệu có nhãn sarcasm để sửa.
- **Văn bản không có sentiment vẫn bị gán nhãn.** Case `edge_neutral` bị dự đoán POSITIVE với score 0,69. Bài toán nhị phân bắt buộc phải gán nhãn, nên cần một lớp "trung tính" hoặc ngưỡng confidence nếu triển khai thật.
- **Chỉ huấn luyện trên tiếng Anh, domain phim.** Chưa kiểm chứng khả năng tổng quát hoá sang review sản phẩm, hay tiếng Việt.
- **Chỉ huấn luyện 1 epoch trên 8.000 mẫu** (20% tập train) do giới hạn thời gian CPU. Dù đã vượt target, chạy full 3 epoch trên 39.662 mẫu nhiều khả năng còn tốt hơn nữa.
- **Chưa có giao diện người dùng.** Demo ở dạng CLI; chưa có Gradio / Streamlit / API.
- **Số liệu phụ thuộc cấu hình train cụ thể** (số epoch, subset, `seed`). Xem `docs/CHANGELOG.md` và `results/runs/<ts>/config.yaml` để tái lập.

## 10. Future Improvements

- **Tăng `max_length` lên 512** (có chi phí ~2× thời gian train) hoặc dùng chiến lược cắt theo đầu–cuối để giữ cả kết luận.
- **Fine-tune kiến trúc mạnh hơn** (`roberta-base`, `deberta-v3-base`) — thường +2–3 điểm F1 trên IMDb.
- **Bổ sung dữ liệu có nhãn sarcasm / phủ định kép** để xử lý nhóm lỗi lớn nhất.
- **Export sang ONNX / OpenVINO** để giảm latency suy luận trên CPU.
- **Dựng API FastAPI / Gradio** để demo trực quan hơn cho phần bảo vệ.
- **Train full 3 epoch trên toàn bộ 39.662 mẫu** khi có máy có GPU.

---

Được duy trì với skill **ai-fusion-workflow**.
Xem `docs/AI_Usage.md` để biết cách AI được sử dụng trong project.
