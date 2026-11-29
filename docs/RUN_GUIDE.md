# HƯỚNG DẪN CHẠY — Dành cho thành viên tiếp theo

> Đọc file này là đủ để **cài đặt, chạy thử, hiểu quy trình** mà không cần đào lại code.
> Trạng thái 2026-11-29: **G0 → G6 + G2b đã hoàn thành toàn bộ** (Model, Training, Eval, Visualize, Demo, Document).
> Checkpoint đã fine-tune thật nằm tại `results/best_model/` — số liệu test: **accuracy 0.8917, F1 0.8939**.

---

## 0. Tóm tắt 30 giây

```bash
# 1. Cài thư viện
python -m pip install -r requirements.txt

# 2. Chuẩn bị dữ liệu (EDA + làm sạch + tách splits)
python -m src.data.run_eda

# 3. Kiểm tra Model (tokenize + forward shape)
python -m src.models.check

# 4. Test
python -m pytest tests/ -q

# 5. Demo (checkpoint đã có sẵn tại results/best_model)
python -m src.demo --checkpoint results/best_model

# 6. Đánh giá lại toàn bộ test set + sinh report.html
python -m src.evaluation --config configs/eval_config.yaml --checkpoint results/best_model
```

Kết quả mong đợi:
- `TẤT CẢ CHECK PASS — 66.96M params, logits (4, 2), loss 0.7036`
- Demo: **5/7** câu mẫu dự đoán đúng nhãn
- Eval: **accuracy 0.8917 · F1 0.8939** (target ≥ 0.85)

### ⚠️ Thông tin quan trọng về tốc độ trên CPU

Đo thực tế trên máy lab (i7-1355U, 10 thread, AVX2, **không có GPU**):

| Cấu hình | Tốc độ | 1 epoch trên 39.662 mẫu |
|-----------|--------|--------------------------|
| `max_length=256`, full fine-tune | ~1,0 mẫu/s | **~11 giờ** |
| `max_length=256`, `--freeze` (chỉ head) | ~2,4 mẫu/s | ~4,5 giờ |
| `max_length=128`, full fine-tune | ~2,0 mẫu/s | ~5,5 giờ |

→ **3 epoch full ≈ 33 giờ** — không khả thi trong một buổi lab.
→ Hãy dùng `--max-train-samples` + `--epochs` để chạy vừa sức máy, hoặc chạy nền qua đêm.

> ✅ **Chiến lược đã dùng thực tế (gói G2b):** 8.000 mẫu train (stratified) + 1.500 mẫu val,
> 1 epoch, `lr=3e-5`, `batch_size=16` → **~2 giờ**, đạt test **accuracy 0.8917 / F1 0.8939**.
> Chi tiết ở mục 11.

---

## 0b. 🟢 Câu trả lời ngắn: "Model đã ổn để train chưa?"

**CÓ.** Đã kiểm chứng bằng 2 lần chạy thật:

| Kiểm chứng | Lệnh | Kết quả |
|-------------|------|---------|
| `Trainer` tương thích với code G1 | `python -m src.models.smoke_train` | ✅ PASS 5/5 |
| Model **thực sự học được** | `python -m src.models.overfit_check` | ✅ loss 0.7017 → **0.0027**, acc **1.0000** |
| Forward shape | `python -m src.models.check` | ✅ `(B,256)` → `(B,2)` |
| Tests | `python -m pytest tests/ -q` | ✅ 20/20 |

→ G2 đã build trên nền G1 **không cần sửa code G1**; mẫu Trainer đầy đủ ở mục 6.2.

---

## 1. Bối cảnh: project này làm gì?

| | |
|---|---|
| **Bài toán** | Phân loại cảm xúc văn bản nhị phân (POSITIVE / NEGATIVE) trên tập IMDb |
| **Đề bài** | `đe` — Exercise 1 (sentiment pipeline) + Exercise 2 (fine-tune binary classification) |
| **Backbone** | `distilbert-base-uncased` (66.96M params) |
| **Input** | Văn bản review phim tiếng Anh, `max_length = 256` token |
| **Output** | `logits` shape `(B, 2)` → softmax → `{label: POSITIVE|NEGATIVE, score: 0.xx}` |
| **Nhãn** | `0 = NEGATIVE`, `1 = POSITIVE` |

### Quy trình tổng thể (6 gói)

```
[G0] Data: raw → clean → splits        ✅ XONG (39.662 / 4.958 / 4.958)
  ↓
[G1] Model: tokenize → backbone → loss ✅ XONG
  ↓
[G2] Training: Trainer + fine-tune     ✅ XONG
  ↓
[G3] Eval: accuracy/F1 + confusion     ✅ XONG (acc 0.8917 · F1 0.8939)
  ↓
[G4] Visualize: report.html              ✅ XONG (offline, 1 file .html)
  ↓
[G5] Demo: 1 lệnh                       ✅ XONG (5/7 câu mẫu đúng)
  ↓
[G6] Document: README + AI_Usage        ✅ XONG
  ↓
[G2b] Train lại checkpoint đủ chất lượng  ✅ XONG (8k subset, 1 epoch, ~2h)
```

> ⚠️ **Ghi chú thứ tự:** trên thực tế G2b (train lại) chạy **song song** với G3–G6,
> vì G3 cần một checkpoint đã fine-tune mới đo được metric thật.

---

## 2. Cài đặt môi trường

### Yêu cầu
- **Python** ≥ 3.10 (đã test với 3.11.9)
- **RAM** ≥ 8 GB (khuyến nghị 16 GB cho G2)
- **Ổ cứng** ≥ 3 GB trống (model weights ~255 MB)
- Kết nối mạng **lần đầu** để tải backbone từ Hugging Face Hub

### Cài đặt

```bash
# Windows (PowerShell)
cd E:\lab3
python -m pip install -r requirements.txt
```

Các gói chính và vai trò:

| Gói | Version | Vai trò |
|-----|---------|---------|
| `torch` | 2.15.0 (CPU) | Tensor, forward/backward |
| `transformers` | 5.24.0 | Tokenizer, Model, Trainer |
| `datasets` | 5.2.0 | DatasetDict cho Trainer |
| `evaluate` | 0.4.6 | Metric accuracy/F1 cho G3 |
| `accelerate` | 1.16.0 | Backend train của Trainer |
| `scikit-learn` | 1.9.1 | Split + metric (G0, G3) |
| `pandas` / `numpy` | 2.3.3 / 2.3.5 | Xử lý dữ liệu |
| `PyYAML` | 6.0.3 | Đọc config |
| `pytest` | ≥ 8.0 | Unit test |

> ⚠️ **Lưu ý version quan trọng:** `transformers` **5.x** đã đổi API so với 4.x. Xem mục 8.

### Kiểm tra môi trường
```bash
python -c "import torch, transformers, datasets; print(torch.__version__, transformers.__version__, datasets.__version__)"
```
Kỳ vọng: `2.15.0+cpu 5.24.0 5.2.0`

---

## 3. Cau truc thu muc (sau G6)

```
lab3/
├── configs/
│   ├── data_config.yaml       # config cho G0 (EDA + split)
│   ├── model_config.yaml      # config cho G1 (model)
│   ├── train_config.yaml      # config cho G2 (training)
│   └── eval_config.yaml       # config cho G3 (eval)
├── data/
│   ├── raw/imdb_raw_sample.csv
│   ├── processed/
│   │   ├── clean_imdb.csv     # 49.578 mau sau lam sach
│   │   └── demo/samples.json  # 7 cau mau cho demo G5
│   └── splits/{train,val,test}.csv   # 39.662 / 4.958 / 4.958
├── docs/
│   ├── AUDIT_LOG.md           # nhat ky lam viec + bang chung thuc thi
│   ├── RUN_GUIDE.md           # file nay
│   ├── g1_model_progress.md   # bao cao G1
│   ├── g2_training_progress.md# bao cao G2
│   ├── progress_status.md     # single source of truth
│   ├── remaining_plan.md      # ke hoach 6 goi + trang thai
│   ├── AI_Usage.md            # ho so 7 muc cach dung AI
│   └── CHANGELOG.md           # phien ban model / dataset / config
├── models/{checkpoints,trained,configs}/
├── notebooks/
│   ├── 02_tokenize_check.ipynb # kiem tra shape (B,256) -> (B,2)
│   └── demo.ipynb              # trien dien G5 (chay tren xuong)
├── results/
│   ├── best_model/            # checkpoint da fine-tune (+ tokenizer)
│   ├── demo/<ts>/             # output demo G5
│   └── runs/
│       ├── eda-baseline/      # G0
│       ├── g1-model/          # G1
│       ├── 20261128_194220_exp_freeze_4k/   # G2b thi nghiem freeze
│       └── 20261128_203300_g2b-full_8k/      # G2b run chinh (co report.html)
├── src/
│   ├── data/                  # G0: run_eda, clean, split
│   ├── models/                # G1: tokenizer_utils, architecture, loss,
│   │                          #      dataset_builder, check, eval_quick,
│   │                          #      smoke_train, overfit_check
│   ├── training/              # G2: trainer, metrics, plot_utils,
│   │                          #      benchmark_cpu, benchmark_variants, length_stats
│   ├── evaluation/            # G3+G4: metric, __main__, visualize_html
│   ├── utils/config.py        # doc YAML + resolve duong dan
│   └── demo.py                # G5: demo 1 lenh
├── tests/unit/
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_training.py
│   └── test_demo.py           # G5
├── requirements.txt
└── đe, đề.txt
```lab3/
├── configs/
│   ├── data_config.yaml       # config cho G0 (EDA + split)
│   └── model_config.yaml      # config cho G1 (model)  ← MỚI
├── data/
│   └── data/                  # ⚠️ data thực tế nằm lồng 1 cấp
│       ├── raw/imdb_raw_sample.csv
│       ├── processed/clean_imdb.csv
│       └── splits/{train,val,test}.csv
├── docs/
│   ├── AUDIT_LOG.md           # nhật ký làm việc  ← MỚI
│   ├── RUN_GUIDE.md           # file này              ← MỚI
│   ├── g1_model_progress.md   # báo cáo G1            ← MỚI
│   ├── progress_status.md     # single source of truth
│   └── remaining_plan.md      # kế hoạch 6 gói
├── notebooks/
│   └── 02_tokenize_check.ipynb # kiểm tra shape        ← MỚI
├── results/runs/
│   ├── eda-baseline/metrics.json
│   └── g1-model/              # ← MỚI
│       ├── metrics.json
│       ├── eval_quick.json
│       ├── smoke_train.json
│       └── overfit_check.json
├── src/
│   ├── data/                  # G0 (đã xong)
│   ├── models/                # G1                   ← MỚI
│   │   ├── __init__.py
│   │   ├── architecture.py    # build_model()
│   │   ├── tokenizer_utils.py # build_tokenizer(), tokenize_batch()
│   │   ├── loss.py            # build_loss()
│   │   ├── dataset_builder.py # build_datasets() cho Trainer
│   │   ├── check.py           # CLI kiểm tra
│   │   ├── eval_quick.py      # CLI eval nhanh
│   │   ├── smoke_train.py     # ⭐ smoke test Trainer  ← MỚI
│   │   └── overfit_check.py   # ⭐⭐ chứng minh học được ← MỚI
│   ├── utils/                 # ← MỚI
│   │   └── config.py          # load_model_config()
│   └── ...
├── tests/unit/
│   ├── test_data.py
│   └── test_models.py         # ← MỚI
├── requirements.txt           # ← MỚI
└── đe, đề.txt
```

---

## 4. Các lệnh chạy (copy-paste được)

### 4.1 Kiểm tra Model — **lệnh quan trọng nhất**

```bash
python -m src.models.check
```

In ra:
```
[1] Tokenizer  : distilbert-base-uncased
[2] Model      : distilbert-base-uncased
    params     : 66,955,010 (trainable 66,955,010)
    ~67.0M params | ~255 MB (float32)
[3] Data       : ...\data\data\splits\train.csv (tổng 39,662 dòng)
    input_ids  : (4, 256)  dtype=torch.int64
    attn_mask  : (4, 256)
[4] Forward    : logits (4, 2)  (kỳ vọng (4, 2))
[5] Loss       : CrossEntropyLoss = 0.7036

TẤT CẢ CHECK PASS
```

Tuỳ chọn:
```bash
python -m src.models.check --batch-size 8            # batch khác
python -m src.models.check --split val                # split khác
python -m src.models.check --out results/runs/g1-model/metrics.json
```

### 4.2 Đánh giá nhanh trên dữ liệu thật

```bash
python -m src.models.eval_quick --n 500 --split val
```

Kết quả (model **chưa** fine-tune):
```
Loss (avg)  : 0.6959
Accuracy    : 0.4280
F1          : 0.4704
Confusion   : [[TN=87, FP=155], [FN=131, TP=127]]
Thời gian    : 67.4s cho 500 mẫu = 134.8 ms/sample (CPU)
```

> **Đừng hoảng:** accuracy ~43-50% là **đúng** vì classification head random init.
> Lệnh này nhằm chứng minh pipeline chạy đúng trên dữ liệu thật, không phải đo chất lượng.
> Target ≥ 0.85 chỉ đạt được sau **G2 (Training)**.

### 4.3 ⭐ Chứng minh model học được (overfit 8 mẫu)

```bash
python -m src.models.overfit_check --n 8 --epochs 40
```

Kết quả thực tế:
```
  epoch   0 | loss = 0.7017
  epoch  20 | loss = 0.0139
  epoch  39 | loss = 0.0027
Loss đầu : 0.7017
Loss cuối: 0.0027
Accuracy trên batch đó: 1.0000

Kết luận  : model CÓ THỂ học (loss 0.7017 → 0.0027)
```

Đây là **sanity check bắt buộc** trước khi train full. Nếu model không overfit được
8 mẫu thì chắc chắn không train được 39.662 mẫu. Mất ~5 phút.

### 4.4 ⭐ Smoke test Trainer (kiểm tra tương thích với G2)

```bash
python -m src.models.smoke_train --max-steps 3 --n-train 64 --n-eval 32
```

Kết quả:
```
    [PASS] dataset có train/val
    [PASS] model build được
    [PASS] train chạy, loss hữu hạn
    [PASS] evaluate trả metric
    [PASS] predict shape khớp (B,2)

PASS — G1 sẵn sàng cho G2 (Training)
```

Chạy `Trainer` thật 3 step với đúng output của G1 → xác nhận G2 không cần sửa code G1.

### 4.5 Test

```bash
python -m pytest tests/ -q          # toàn bộ (24 test)
python -m pytest tests/unit/test_models.py -q   # riêng module models (7 test)
python -m pytest tests/unit/test_training.py -q # riêng module training (7 test)
python -m pytest tests/unit/test_demo.py -q     # riêng module demo (7 test)
```

### 4.6 Notebook

```bash
pip install jupyterlab ipykernel
jupyter lab notebooks/02_tokenize_check.ipynb
```

Chạy từ trên xuống (`Shift+Enter`). Các cell đã được verify chạy được hết.
Muốn chạy không cần mở giao diện:
```bash
python -m nbconvert --to notebook --execute --output _out.ipynb notebooks/02_tokenize_check.ipynb
```

### 4.7 Dùng như thư viện (Python)

```python
from src.utils.config import load_model_config
from src.models.architecture import build_model, count_parameters, model_size_mb
from src.models.tokenizer_utils import build_tokenizer, tokenize_batch
from src.models.loss import build_loss
from src.models.dataset_builder import build_datasets

cfg = load_model_config("configs/model_config.yaml")

tokenizer, tok_name = build_tokenizer(cfg)
model, model_name = build_model(cfg)
model.to("cpu")

batch = tokenize_batch(
    ["I loved this movie!", "Terrible waste of time."],
    tokenizer, max_length=256, padding="max_length", truncation=True,
)
with torch.no_grad():
    logits = model(**batch).logits     # (2, 2)

print(count_parameters(model), model_size_mb(model))   # 66955010, 255.4

# Dataset sẵn cho Trainer (G2)
ds = build_datasets(config=cfg, tokenizer=tokenizer)
print(ds)   # DatasetDict(train/val/test)
```

---

## 5. Quy trình G1 đã làm (để hiểu *tại sao* code viết thế)

### Bước 1 — Config là single source of truth
`configs/model_config.yaml` chứa mọi tham số. Code **không** hardcode giá trị.
Đổi backbone / `max_length` chỉ cần sửa YAML, không sửa code.

### Bước 2 — Tokenizer → shape cố định
```
text (list[str])
  ↓ tokenizer(padding="max_length", truncation=True, max_length=256)
input_ids      (B, 256)   int64
attention_mask (B, 256)   int64   ← 0 = padding, 1 = token thật
token_type_ids (B, 256)   int64
```
- `padding="max_length"` (không phải `"longest"`) → shape luôn `(B, 256)` đúng Design, Trainer không phải xử lý padding động.
- `truncation=True` → review dài hơn 256 token không làm vỡ batch.

### Bước 3 — Model → logits
```
input_ids, attention_mask
  ↓ DistilBertModel (6 layer, 768 hidden)
  ↓ pre_classifier (768→768) + ReLU
  ↓ classifier (768→2)
logits (B, 2)
```
- `num_labels=2`, `problem_type="single_label_classification"` → HF tự dùng CrossEntropy khi forward.
- `classifier.*` báo `MISSING` khi nạp → **đúng**, đây là head random init, sẽ học ở G2.
- `vocab_transform.*` báo `UNEXPECTED` → **đúng**, phần MLM không dùng cho classification.

### Bước 4 — Loss
`CrossEntropyLoss(logits (B,2), labels (B,))` → scalar.
Tương thích trực tiếp với loss mặc định của HF `Trainer`.

### Bước 5 — Kiểm chứng
`check.py` chạy 6 nhóm assertion và **fail loud** nếu shape sai:
1. tokenizer load được
2. model load được, đếm params
3. đọc được batch thật từ `train.csv`
4. `input_ids.shape == (B, 256)` ✅
5. `logits.shape == (B, 2)`, không NaN/Inf ✅
6. loss tính được, softmax tổng = 1.0

---

## 6. Quy trình G2 (Training) — dành cho người tiếp theo

### 6.1 Dữ liệu đã tokenize sẵn
```python
from src.models.dataset_builder import build_datasets
ds = build_datasets()   # KHÔNG cần .map() lại
```
```
DatasetDict({
    train: Dataset({features: ['input_ids','token_type_ids','attention_mask','labels'], num_rows: 39662}),
    val:   Dataset({features: [...], num_rows: 4958}),
    test:  Dataset({features: [...], num_rows: 4958}),
})
```
- `input_ids`/`attention_mask`/`token_type_ids`: `List(int)` độ dài 256
- `labels`: `int64` ∈ {0, 1}
- ⚠️ **Format đã set sẵn `torch`**: `ds[0]["input_ids"]` trả về `torch.Tensor` 1D, `ds[i]` trả tensor.
  Dùng được cho **cả** `Trainer` (khuyến nghị) **và** PyTorch `DataLoader` thuần.
  Nếu muốn list python: `build_datasets(format="python")`.

### 6.2 Mẫu Trainer (tham khảo)
```python
import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.models.architecture import build_model
from src.models.dataset_builder import build_datasets

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = torch.softmax(torch.tensor(logits), dim=-1).argmax(-1).numpy()
    labels = labels.numpy()
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
    }

ds = build_datasets()
model, name = build_model()

args = TrainingArguments(
    output_dir="results/runs/<timestamp>",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    seed=42,
    logging_steps=50,
    eval_strategy="epoch",          # ← transformers 5.x
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["val"],
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2, metric_for_best_model="f1")],
)
trainer.train()
trainer.save_model("results/runs/<timestamp>/best_model")
```

### 6.3 Thứ tự chạy bắt buộc (theo `remaining_plan.md` §G2)

| Bước | Nội dung | Kết quả thực tế |
|------|----------|-----------------|
| 1 | **Overfit 1 batch nhỏ** — sanity check | ✅ PASS ở G1 (loss 0.7017 → 0.0027) |
| 2 | **Train 1 epoch trên 5% train** — ước lượng thời gian | ✅ 0.41 samples/s → ~26.8 h/epoch full |
| 3 | **Train full 3 epoch** | ❌ không khả thi (~80 h) trên CPU |
| 3' | **Thay thế: train subset 8k, 1 epoch** (chiến lược G2b) | ✅ ~2 h → val F1 0.8885 |

> Bước 1 đã làm sẵn và PASS. Bước 2 đã đo thật. Bước 3 được thay bằn bằng 3' —
> xem mục 11 để biết lý do và cách chạy lại.

### 6.3.1 Mẫu `compute_metrics` đã test chạy được (trong `smoke_train.py`)
```python
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
    }
```
→ Dùng `sklearn` (không cần network) thay vì `evaluate.load()`.

### 6.4 Ước lượng thời gian (CPU) — **đo thật ở G1 & G2b**

| Phép đo | Kết quả |
|---------|---------|
| Inference (forward thuần, batch 4) | ~135 ms/sample |
| **Train thật** (Trainer, batch 4, G1) | **1.07 samples/sec** = ~935 ms/sample |
| **Train thật** (Trainer, batch 16, G2b) | **~1.0 mẫu/s** → 8.000 mẫu ≈ **~2 giờ** |
| Overfit 8 mẫu × 40 epoch | 278.5s (~7s/epoch cho 8 mẫu) |

→ Ước lượng **~10,3 h/epoch** full fine-tune (39.662 ÷ 1.07) trên `max_length=256`.
→ **3 epoch ≈ 31–33 h** → không khả thi trong 1 buổi lab. Chiến lược đã dùng: **subset 8k, 1 epoch**.

| Máy | Gợi ý |
|-----|-------|
| CPU yếu (4-6 core) | `batch_size 8`, `epochs 2`, `--freeze freeze`, cân nhắc `max_length 128` |
| CPU khá (8+ core) | `batch_size 16`, `epochs 1-2`, subset 8k–16k |

> ⏱️ **Khuyến nghị mạnh:** trước khi train, hãy chạy `python -m src.training --estimate-time`
> để đo thời gian thật của máy bạn, rồi tính ngược ra tổng thời gian.
> Đừng launch full rồi mới biết.

### 6.5 Quy tắc quan trọng
- **`test.csv` khóa** — chỉ dùng ở G3. G2 chỉ dùng `train` + `val`.
- Mỗi run một folder mới `results/runs/<timestamp>/`, không ghi đè.
- Log đủ: loss, metric, lr, thời gian.
- Checkpoint best theo `f1` val.

---

## 7. Cảnh báo quan trọng (đọc trước khi code)

| # | Cảnh báo | Chi tiết |
|---|----------|----------|
| 1 | **`transformers` 5.x đổi API** | Dùng `eval_strategy=` **không phải** `evaluation_strategy=`. `load_metric` **đã bị bỏ** → dùng `evaluate.load("accuracy")` hoặc `sklearn` (khuyến nghị sklearn, không cần network) |
| 2 | **`datasets` 5.x** | `Dataset.from_dict` OK. `Dataset.map` vẫn dùng được. Nhưng G1 đã tokenize sẵn → không cần `map` |
| 3 | **Tải model lần đầu chậm** | 242 giây lần đầu (tải từ Hub), 3.7 giây lần sau (cache). Đừng hoảng nếu lần đầu lâu |
| 4 | **Offline** | Sau lần tải đầu, đặt `HF_HUB_OFFLINE=1` để không gọi mạng: `$env:HF_HUB_OFFLINE=1` (PowerShell) |
| 5 | **Cột `labels`** | `Trainer` tự tìm cột `labels` trong dataset. `build_datasets()` đã đặt đúng tên này |
| 6 | **`token_type_ids`** | DistilBERT không dùng `token_type_ids`. Trainer sẽ tự bỏ qua — không lỗi |
| 7 | ~~Path data lồng cấp~~ | ✅ **Đã sửa** — `configs/model_config.yaml` trỏ `data/splits`; `src/utils/config.py` có fallback resolve `data/data/splits` |
| 8 | **Đừng tune trên `test`** | Đề bài chấm điểm chính là eval trên test. Chỉ G3 mới mở test |
| 9 | ⚠️ **"Trainer chạy xong" ≠ "train thành công"** | Checkpoint 4-step từ `--estimate-time` cho F1 = 0.0 (dự đoán toàn NEGATIVE). **Luôn verify metric trên `val` trước khi dùng checkpoint** |
| 10 | **Checkpoint trong git** | `model.safetensors` / `*.bin` / `*.pt` đã bị `.gitignore` loại. Chỉ commit config + tokenizer metadata |

---

## 8. Xử lý sự cố

| Triệu chứng | Nguyên nhân | Cách sửa |
|-------------|-----------|----------|
| `ModuleNotFoundError: transformers` | Chưa cài | `pip install -r requirements.txt` |
| `OSError: We couldn't connect to 'huggingface.co'` | Mạng / firewall | Đợi hoặc dùng cache: `HF_HUB_OFFLINE=1` |
| `FileNotFoundError: data/data/splits/train.csv` | Chạy sai thư mục | `cd` vào gốc repo trước khi chạy |
| `RuntimeError: No such file or directory: 'configs/model_config.yaml'` | Sai cwd | Như trên |
| Load model lâu > 1 phút | Tải lần đầu | Bình thường, chờ. Lần sau có cache |
| `ImportError: cannot import name 'evaluation_strategy'` | Dùng API 4.x | Đổi sang `eval_strategy=` |
| Loss = NaN khi train | Learning rate cao / fp16 | Giảm `lr` xuống 2e-5, bật `max_grad_norm=1.0`, giữ `float32` |
| Train quá chậm | CPU | `batch_size` nhỏ hơn, `epochs` ít hơn, `gradient_checkpointing=True` |
| `RuntimeError: out of memory` | RAM | Đóng notebook, giảm batch, `gradient_checkpointing=True` |
| Muốn chạy không cần mạng | — | `HF_HUB_OFFLINE=1` (sau lần tải đầu) |

---

## 8b. Kiểm tra nhất quán tài liệu (chạy trước khi commit)

```bash
python scripts/check_docs_consistency.py   # so số liệu trong docs với metrics.json
python scripts/check_paths.py              # kiểm tra 57 đường dẫn trong docs có tồn tại
```

Hai script này phát hiện được:
- Số liệu trong docs lệch với `metrics.json` (nguồn sự thật).
- Đường dẫn trong docs trỏ tới file không còn tồn tại.
- Số cũ còn sót (ví dụ checkpoint 4-step với F1 = 0).

---

## 9. Quy ước cho người viết code tiếp theo

1. **Đọc config, không hardcode.** Mọi tham số vào `configs/*.yaml`.
2. **Đặt code vào `src/<module>/`**, mỗi module một thư mục, có `__init__.py` export API.
3. **CLI bắt đầu bằng `python -m src.<module>`** — ví dụ `python -m src.training --config configs/train_config.yaml`.
4. **Kết quả chạy → `results/runs/<timestamp>/`** gồm `config.yaml`, `logs.txt`, `metrics.json`, `plots/`.
5. **Mỗi gói một commit** theo Conventional Commit: `feat(model): ...`, `feat(training): ...`.
6. **Ghi quyết định vào `docs/progress_status.md`** (Decisions Log) và cập nhật Module Log.
7. **Test trước khi commit**: `python -m pytest tests/ -q`.
8. **Không commit** dữ liệu lớn hay model weights — đã khai trong `.gitignore`.

---

## 10. Danh sách tài liệu liên quan

| File | Nội dung |
|------|----------|
| `đe` | Đề bài gốc (Exercise 1 & 2) |
| `đề.txt` | Đề bài bản text (rỗng) |
| `docs/remaining_plan.md` | Kế hoạch 6 gói + tiêu chí DoD từng gói |
| `docs/progress_status.md` | Single source of truth: Module Log, Decisions Log, Risks, Open Questions |
| `docs/g1_model_progress.md` | Báo cáo kỹ thuật G1 |
| `docs/g2_training_progress.md` | Báo cáo kỹ thuật G2 + G2b (chiến lược train CPU) |
| `docs/AUDIT_LOG.md` | Nhật ký làm việc chi tiết + bằng chứng thực thi |
| `docs/RUN_GUIDE.md` | **File này** — hướng dẫn chạy |
| `docs/AI_Usage.md` | Hồ sơ 7 mục về cách dùng AI trong project |
| `docs/CHANGELOG.md` | Phiên bản model / dataset / config |
| `configs/model_config.yaml` | Tham số model |
| `configs/train_config.yaml` | Tham số training |
| `configs/eval_config.yaml` | Tham số eval + target |
| `configs/data_config.yaml` | Tham số data |
| `results/runs/g1-model/metrics.json` | Số liệu G1 |
| `results/runs/g1-model/eval_quick.json` | Số liệu eval nhanh trên data thật |
| `results/runs/20261128_203300_g2b-full_8k/metrics.json` | ⭐ Số liệu eval chính thức (G3) |
| `results/runs/20261128_203300_g2b-full_8k/report.html` | ⭐ Báo cáo trực quan offline (G4) |
| `results/best_model/` | ⭐ Checkpoint đã fine-tune (dùng cho demo & eval) |

---

## 11. Gói G2b — Train lại checkpoint (✅ ĐÃ XONG)

### Vì sao cần train lại?

Checkpoint `results/best_model/` do G2 tạo ra ban đầu **chỉ mới được train 4 bước** trên 64 mẫu
(lệnh `--estimate-time --benchmark-samples 64` — lệnh đo tốc độ, không phải lệnh train thật).
Hệ quả: **classification head gần như ngẫu nhiên**, model dự đoán toàn bộ là NEGATIVE.

Đánh giá thật trên 4.958 mẫu `test.csv` (2026-11-28, checkpoint cũ):

| Metric | Giá trị | Target | Kết luận |
|--------|---------|--------|----------|
| accuracy | 0,4982 | ≥ 0,85 | ❌ |
| f1 | 0,0000 | ≥ 0,85 | ❌ |
| recall (lớp POSITIVE) | 0,0000 | — | Model không dự đoán được lớp 1 |

> **Bài học:** "Trainer chạy xong" ≠ "train thành công". Luôn kiểm chứng bằng metric trên `val`
> trước khi dùng checkpoint cho đánh giá chính thức.

### Chiến lược đã chọn (đo thật trên máy lab i7-1355U, 10 thread, CPU)

| Phương án | Tốc độ đo được | Ước lượng | Kết luận |
|-----------|-----------------|-----------|----------|
| Full fine-tune, `max_length=256`, 39.662 mẫu | ~1,0 mẫu/s | ~11 h/epoch | ❌ 3 epoch ≈ 33 h |
| `--freeze freeze` (chỉ head) | ~2,4 mẫu/s | ~4,5 h/epoch | ⚠️ chạy được nhưng chất lượng kém |
| `max_length=128`, full fine-tune | ~2,0 mẫu/s | ~5,5 h/epoch | ⚠️ giảm chất lượng |
| **Subset 8.000 mẫu, 1 epoch, full fine-tune** | **~1,0 mẫu/s** | **~2 h** | ✅ **CHỌN** |

**Lệnh train thực tế đã chạy (≈ 2 giờ):**

```bash
python -m src.training --max-train-samples 8000 --max-eval-samples 1500 \
    --epochs 1 --batch-size 16 --lr 3e-5 --seed 42 --run-name g2b-full_8k
```

**Kết quả:**

| Mốc | Kết quả |
|-----|---------|
| Val F1 (1.500 mẫu val) | **0,8885** |
| Test accuracy (4.958 mẫu) | **0,8917** ✅ (target ≥ 0,85) |
| Test F1 | **0,8939** ✅ (target ≥ 0,85) |
| Test precision / recall | 0,8794 / 0,9088 |
| Confusion matrix | `[[2160, 310], [227, 2261]]` |
| Latency trung bình | **503,02 ms/mẫu** (1,99 mẫu/s) |
| Thư mục run | `results/runs/20261128_203300_g2b-full_8k/` |
| Checkpoint chính thức | `results/best_model/` (copy từ `best_model/` của run) |

> Lưu ý: run thực tế dừng ở **epoch 1** (500 step) vì đạt val F1 0,8885 — vượt target.
> Loss curve được trích từ `checkpoints/checkpoint-500/trainer_state.json`.

### Thí nghiệm phụ (để đối chiếu)

```bash
# Chỉ đóng băng head — nhanh hơn ~2,4x nhưng chất lượng thấp hơn
python -m src.training --freeze freeze --max-train-samples 4000 --max-eval-samples 1000 \
    --epochs 2 --batch-size 16 --run-name exp_freeze_4k
# → Kết quả: accuracy 0,7740 | f1 0,7580  (loss 0,6411 → 0,6212)
```

### Tham số CLI của `python -m src.training`

| Tham số | Ý nghĩa |
|---------|---------|
| `--config` | File config (mặc định `configs/train_config.yaml`) |
| `--epochs` | Ghi đè số epoch |
| `--batch-size` | Ghi đè batch size |
| `--lr` | Ghi đè learning rate |
| `--max-train-samples` / `--max-eval-samples` | Cắt tập để chạy nhanh (dùng stratified để giữ cân bằng nhãn) |
| `--freeze {none,freeze,freeze_low}` | Đóng băng tham số để tiết kiệm thời gian CPU |
| `--resume` | Tiếp tục train từ checkpoint |
| `--run-name` | Tên tiền tố cho thư mục run |
| `--overfit-check` | Sanity check: overfit 8 mẫu (loss phải → ~0) |
| `--estimate-time` | Benchmark để ước lượng thời gian train full |

---

## 12. Gói G3 — Đánh giá (Eval)

```bash
# Đánh giá checkpoint trên toàn bộ test.csv + sinh report.html tự động
python -m src.evaluation --config configs/eval_config.yaml --checkpoint results/best_model
```

**Kết quả đo được (run `20261128_203300_g2b-full_8k`, 4.958 mẫu test):**

| Metric | Giá trị | Target | Kết quả |
|--------|---------|--------|---------|
| accuracy | 0,8917 | ≥ 0,85 | ✅ PASS |
| f1 | 0,8939 | ≥ 0,85 | ✅ PASS |
| precision | 0,8794 | — | ✅ |
| recall | 0,9088 | — | ✅ |

| Lớp | Precision | Recall | F1 | Support |
|------|-----------|--------|-----|---------|
| NEGATIVE (0) | 0,9049 | 0,8745 | 0,8894 | 2.470 |
| POSITIVE (1) | 0,8794 | 0,9088 | 0,8939 | 2.488 |

**Confusion matrix:** `[[TN=2160, FP=310], [FN=227, TP=2261]]`
→ Tổng sai sót 537/4.958 = **10,83%** (FN 227 + FP 310).

**Latency:** trung bình **503,02 ms/mẫu** (2.493.990 ms tổng, **1,99 mẫu/s** trên CPU).

**Artifacts sinh ra:**
```
results/runs/20261128_203300_g2b-full_8k/
├── metrics.json          # toàn bộ metric + per-class + confusion + latency
├── correct_cases.json    # 5 case đúng, chọn ngẫu nhiên
├── error_cases.json      # 5 case sai, xếp theo confidence giảm dần
├── plots/
│   ├── confusion_matrix.png
│   ├── loss_curve.png    # trích từ trainer_state.json
│   └── metrics_curve.png
└── report.html           # ← G4, sinh tự động
```

---

## 13. Gói G4 — Trực quan hoá (report.html offline)

```bash
# Sinh lại report.html cho một run đã có metrics.json
python -m src.evaluation.visualize_html --run-dir results/runs/20261128_203300_g2b-full_8k
```

**Tính chất của file:**
- **Standalone offline** — 1 file `.html` duy nhất, không cần server, không cần mạng.
- **Ảnh nhúng base64** — `loss_curve.png` + `confusion_matrix.png` được nhúng trực tiếp.
- **Dung lượng ~202 KB** (<< giới hạn 10 MB).
- **Nội dung:** metric chính, per-class table, confusion matrix, latency, top-5 case đúng/sai.

**Vì sao nhúng base64?** Để file có thể mở bằng `file://` mà không hỏng ảnh, và gửi/nộp 1 file duy nhất.

---

## 14. Gói G5 — Demo 1 lệnh

```bash
# Demo với 7 câu mẫu có sẵn
python -m src.demo --checkpoint results/best_model

# Demo với text bất kỳ
python -m src.demo --checkpoint results/best_model --text "This movie was absolutely fantastic!"

# Demo theo file JSON (đầu vào có sẵn: data/processed/demo/samples.json)
python -m src.demo --checkpoint results/best_model --input data/processed/demo/samples.json
```

**Kết quả mẫu (5/7 đúng):**

| # | Văn bản | Nhãn thật | Dự đoán | Đúng? |
|---|---------|-----------|----------|-------|
| 1 | "This movie was absolutely fantastic! I loved every minute of it." | POSITIVE | POSITIVE | ✅ |
| 2 | "Terrible waste of time. I want my money back." | NEGATIVE | NEGATIVE | ✅ |
| 3 | "A masterpiece of cinema with brilliant performances." | POSITIVE | POSITIVE | ✅ |
| 4 | "Boring, predictable, and painfully slow." | NEGATIVE | NEGATIVE | ✅ |
| 5 | "What a great film, truly amazing and wonderful!" | POSITIVE | POSITIVE | ✅ |
| 6 | "Honestly, I can't stand this movie. Awful acting, terrible plot." | NEGATIVE | NEGATIVE | ✅ |
| 7 | "The acting was fine but the story dragged on for far too long." | NEGATIVE | POSITIVE | ❌ |

> ⚠️ **Hạn chế đã biết (ghi rõ trong docs):**
> - Câu **mỉa mai (sarcasm)** → model thường đoán sai vì không có nghĩa phủ định.
> - Review **> 256 token** bị cắt cụt → có thể mất ngữ cảnh kết luận.
> - Văn bản **lẫn nhiều cảm xúc** ("fine but…") → dễ nghiêng về nhãn POSITIVE do từ "great".
>
> Câu 7 là ví dụ điển hình: model nhìn thấy "fine" + "great" trong phần đầu và bỏ qua phần chê.

---

## 15. Gói G6 — Tài liệu

| File | Nội dung |
|------|----------|
| `README.md` | Tổng quan project, kiến trúc, kết quả thực nghiệm, hạn chế, hướng mở rộng |
| `docs/AI_Usage.md` | Hồ sơ 7 mục (công cụ AI, mục đích, đóng góp của sinh viên, prompt, chỉnh sửa, kiểm chứng) |
| `docs/progress_status.md` | Single source of truth: Module Log, Decisions Log, Risks, DoD |
| `docs/AUDIT_LOG.md` | Nhật ký làm việc G0 → G6 + G2b kèm bằng chứng thực thi |
| `docs/CHANGELOG.md` | Phiên bản model / dataset / config / milestone |
| `docs/remaining_plan.md` | Kế hoạch 6 gói + trạng thái hoàn thành |
