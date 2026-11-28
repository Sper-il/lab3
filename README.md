# Lab 3 — Hugging Face: Sentiment Analysis & Fine-tune Binary Classification

> Fine-tune `distilbert-base-uncased` từ Hugging Face Hub cho bài toán phân loại cảm xúc văn bản nhị phân (POSITIVE / NEGATIVE) trên tập IMDb 50.000 review phim — chạy hoàn toàn trên CPU.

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
├── tests/unit/                 # unit test cho data / models / training / demo
├── docs/
│   ├── progress_status.md      # nguồn sự thật: Module Log, Decisions Log, Risks
│   ├── remaining_plan.md       # kế hoạch 6 gói + tiêu chí DoD
│   ├── RUN_GUIDE.md            # hướng dẫn cài đặt / chạy cho thành viên sau
│   ├── AUDIT_LOG.md            # nhật ký làm việc + bằng chứng thực thi
│   ├── AI_Usage.md             # hồ sơ 7 mục về cách dùng AI
│   └── CHANGELOG.md            # phiên bản model / dataset / config
├── configs/                    # data / model / train / eval config (single source of truth)
├── results/
│   ├── runs/<ts>/              # metrics.json, logs.txt, plots/, report.html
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

# 6. Train (fine-tune)
python -m src.training --config configs/train_config.yaml

# 7. Đánh giá trên test + sinh report.html tự động
python -m src.evaluation --config configs/eval_config.yaml --checkpoint results/best_model

# 8. Demo 1 lệnh
python -m src.demo --checkpoint results/best_model

# 9. Test
pytest -q
```

**Lệnh kiểm tra nhanh (không cần train lại):**

```bash
python -m src.models.overfit_check   # chứng minh model học được (loss 0.70 → 0.003)
python -m src.training.benchmark_cpu # đo tốc độ train thật trên máy
```

### Ghi chú về tốc độ trên CPU

Đo thực tế trên i7-1355U (10 thread, AVX2): DistilBERT ở `max_length=256` chạy **~1 mẫu/giây**
→ **~11 giờ cho 1 epoch** trên 39.662 mẫu. Vì vậy repo cung cấp các cờ giới hạn để chạy vừa sức máy lab:

```bash
# Train trên subset (khoảng 1,7 giờ/epoch)
python -m src.training --max-train-samples 6000 --epochs 3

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
  "score": 0.9998,
  "prob_negative": 0.0002,
  "prob_positive": 0.9998,
  "inference_time_ms": 1032.19,
  "correct": true
}
```

> **Lưu ý:** giá trị `score` và `inference_time_ms` ở trên là **ví dụ minh hoạ định dạng**. Số liệu thật của lần chạy trên máy lab nằm trong `results/demo/<ts>/output.json` và bảng ở mục 8.

**Chạy ad-hoc một câu:**

```bash
python -m src.demo --checkpoint results/best_model --text "The acting was terrible but the soundtrack was beautiful."
```

## 8. Results

Nguồn: `results/runs/<ts>/metrics.json` · Báo cáo đầy đủ: `results/runs/<ts>/report.html` (mở bằng double-click, offline 100%).

<!-- RESULTS_TABLE -->

## 9. Limitations

- **Chỉ chạy trên CPU.** Máy lab không có GPU; mỗi mẫu cần ~1 giây. Trên GPU (T4 trở lên) toàn bộ pipeline chạy được vài phút.
- **Cắt ở `max_length = 256` token.** 40,5% review IMDb dài hơn 256 token (p50 = 217, p90 = 512) → phần kết luận có thể nằm ngoài context model. Review dài thường mang thông tin cảm xúc ở **cuối bài**, nên đây là nguồn lỗi đáng kể.
- **Chưa tối ưu ngưỡng phân loại.** Dùng `argmax` mặc định (threshold 0,5), chưa cân bằng Precision/Recall theo từng lớp.
- **Chưa xử lý sarcasm, phủ định kép, hay văn bản không có sentiment.** Bộ case demo cố ý đưa 2 loại lỗi này vào để minh bạch.
- **Chỉ huấn luyện trên tiếng Anh, domain phim.** Chưa kiểm chứng khả năng tổng quát hoá sang review sản phẩm, hay tiếng Việt.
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
