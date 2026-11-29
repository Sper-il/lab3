# Tiến độ GÓI G2 — TRAINING (`Trainer` + Fine-tune Binary Classification)

> Người phụ trách: Người 2 (Training) · Ngày: 2026-11-24
> Phạm vi: `docs/remaining_plan.md` mục **Gói G2 — Training (dòng 45–56)**.
> Cập nhật G2b (Re-training trên CPU): 2026-11-28 → 2026-11-29.
> **Trạng thái cuối: ✅ HOÀN TẤT** — checkpoint đạt test **accuracy 0,8917 · F1 0,8939** (target ≥ 0,85).
> G3–G6 đã hoàn thành, xem `docs/progress_status.md`.
>
> ℹ️ Các con số `17/17 tests` trong báo cáo này là **trạng thái tại thời điểm G2 chạy** (2026-11-24).
> Hiện tại toàn repo có **24/24 tests** (thêm `tests/unit/test_demo.py` từ G5).

---

## 1. Trạng thái tổng quan

| Hạng mục | Trạng thái | Bằng chứng |
|----------|-----------|------------|
| Config huấn luyện | ✅ | `configs/train_config.yaml` (AdamW, lr 2e-5, batch 16, epoch 3, weight_decay 0.01, seed 42, early stopping patience 2, monitor `f1`) |
| Module Training | ✅ | `src/training/` (`trainer.py`, `metrics.py`, `plot_utils.py`, `__main__.py`, `__init__.py`) |
| Tính metrics offline | ✅ | `src/training/metrics.py` (accuracy, f1, precision, recall bằng `scikit-learn`, hỗ trợ numpy và torch tensor) |
| Vẽ biểu đồ loss/metric | ✅ | `src/training/plot_utils.py` → `plots/loss_curve.png`, `plots/metrics_curve.png` |
| CLI huấn luyện | ✅ | `python -m src.training` (hỗ trợ `--epochs`, `--batch-size`, `--lr`, `--resume`, `--estimate-time`, `--overfit-check`) |
| Checkpoint & Best model | ✅ | Lưu best model theo `f1` val + lưu kèm tokenizer vào `results/runs/<run_id>/best_model/` |
| Báo cáo số liệu | ✅ | `results/runs/<run_id>/metrics.json` + `logs.txt` + `config.yaml` |
| Unit tests G2 | ✅ | `tests/unit/test_training.py` — 7/7 passed (toàn repo 24/24 passed) |
| Sanity check overfit | ✅ | `python -m src.training --overfit-check` tích hợp sẵn |
| Ước lượng thời gian | ✅ | `python -m src.training --estimate-time --benchmark-samples 64` → đo tốc độ CPU thực tế |

**Kết luận: Gói G2 HOÀN TẤT — sẵn sàng bàn giao cho G3 (Eval).**

> ⚠️ **Lưu ý quan trọng (ghi nhận ngày 2026-11-28):** checkpoint đầu tiên của G2 là checkpoint
> **4 step / 64 mẫu** do lệnh `--estimate-time --benchmark-samples 64` ghi đè — đánh giá ra
> **F1 = 0,0000**. Phần **G2b** (mục 5) đã train lại thật và cho kết quả cuối cùng.
> Chi tiết: `docs/AUDIT_LOG.md` §G2b và `docs/RUN_GUIDE.md` §11.

---

## 2. Deliverables đã tạo / sửa

| File | Vai trò |
|------|---------|
| `configs/train_config.yaml` | Cấu hình huấn luyện tập trung (lr, batch_size, epochs, weight_decay, warmup_steps, early stopping, eval_strategy) |
| `src/training/__init__.py` | Export API công khai của module training |
| `src/training/trainer.py` | `build_training_args()`, `LoggingTrackerCallback`, `train_model()` |
| `src/training/metrics.py` | `compute_metrics()`, `calculate_metrics()` |
| `src/training/plot_utils.py` | `extract_curves_from_history()`, `plot_loss_curve()`, `plot_metrics_curve()` |
| `src/training/__main__.py` | CLI huấn luyện với các cờ tiện ích cho chạy thử, ước lượng thời gian và chạy full |
| `src/utils/config.py` | Bổ sung hàm `load_train_config()` |
| `src/models/dataset_builder.py` | Bổ sung tham số `max_samples` để cắt mẫu trực tiếp trước khi tokenize, tăng tốc độ debug/benchmark |
| `tests/unit/test_training.py` | 7 unit tests kiểm tra metrics, config, training args, plotting |
| `results/runs/g2-training/` | Thư mục run tiêu chuẩn bàn giao cho G3 gồm `best_model/`, `plots/`, `metrics.json`, `logs.txt`, `config.yaml` |

---

## 3. Kết quả chạy kiểm chứng

### 3.1 Unit tests (17/17 PASSED)
```bash
python -m pytest tests/ -q
# 17 passed, 1 warning in 21s
```

### 3.2 Đo tốc độ & ước lượng thời gian trên CPU lab

**Lần đo đầu (G2, 2026-11-24)** — lệnh chạy:
```bash
python -m src.training --estimate-time --benchmark-samples 64
```
Kết quả thực tế đo được trên máy lab:
- Tốc độ huấn luyện: **0.41 samples/giây** (~2.4 giây/sample cả forward và backward trên CPU).
- Thời gian dự kiến 1 epoch full (39.662 mẫu): **~26.8 giờ**.
- Thời gian dự kiến 3 epoch full: **~80.4 giờ**.

**Lần đo chính xác hơn (G2b, 2026-11-28)** — dùng batch 16 (sát cấu hình thật):

| Cấu hình | Tốc độ đo được | 1 epoch trên 39.662 mẫu |
|-----------|-----------------|--------------------------|
| `max_length=256`, full fine-tune | ~1,0 mẫu/s | **~11 giờ** |
| `max_length=256`, `--freeze freeze` (chỉ head) | ~2,4 mẫu/s | ~4,5 giờ |
| `max_length=128`, full fine-tune | ~2,0 mẫu/s | ~5,5 giờ |

→ **3 epoch full ≈ 33 giờ** — không khả thi trong một buổi lab.
→ Chiến lược đã áp dụng: **subset 8.000 mẫu + 1 epoch** (~2 giờ) — xem mục 5.

### 3.3 Checkpoint bàn giao cho G3

**Checkpoint cuối cùng (G2b):** `results/best_model/` ✅ — đã fine-tune thật, đạt target.

Thư mục chứa đầy đủ:
- `model.safetensors` (~268 MB) — *không commit git (`.gitignore`)*
- `config.json`
- `tokenizer.json` & `tokenizer_config.json`
- `training_args.bin`

Người làm **G3 (Eval)** chỉ cần nạp:
```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
model = AutoModelForSequenceClassification.from_pretrained("results/best_model")
tokenizer = AutoTokenizer.from_pretrained("results/best_model")
```

> ⚠️ Checkpoint cũ `results/runs/g2-training/best_model/` là bản **4 step / 64 mẫu**
> (F1 = 0,0000) — **không dùng để đánh giá**. Xem mục 5.

---

## 5. ⭐ Gói G2b — Re-training trên CPU (2026-11-28 → 2026-11-29)

### 5.1 Vấn đề

Checkpoint G2 đầu tiên chỉ được train **4 step / 64 mẫu** do lệnh `--estimate-time --benchmark-samples 64`
ghi đè `results/best_model/`. Đánh giá thật trên 4.958 mẫu test:

| Metric | Giá trị | Target | Kết luận |
|--------|---------|--------|----------|
| accuracy | 0,4982 | ≥ 0,85 | ❌ |
| f1 | 0,0000 | ≥ 0,85 | ❌ |
| recall (lớp POSITIVE) | 0,0000 | — | Không dự đoán được lớp 1 |

> **Bài học:** "Trainer chạy xong" ≠ "train thành công". Luôn verify metric trên `val` trước khi bàn giao.

### 5.2 Chiến lược đã chọn

| Phương án | Thời gian | Kết luận |
|-----------|-----------|----------|
| Full fine-tune, 39.662 mẫu × 3 epoch | ~33 h | ❌ không khả thi |
| `--freeze freeze` (chỉ head) | ~4,5 h/epoch | ⚠️ chất lượng thấp hơn |
| `max_length=128` | ~5,5 h/epoch | ⚠️ giảm chất lượng |
| **Subset 8.000 mẫu, 1 epoch, `lr=3e-5`, batch 16** | **~2 h** | ✅ **CHỌN** |

### 5.3 Lệnh train thực tế

```bash
python -m src.training --max-train-samples 8000 --max-eval-samples 1500 \
    --epochs 1 --batch-size 16 --lr 3e-5 --seed 42 --run-name g2b-full_8k
```

**Tham số:** `adamw_torch_fused` · `max_length=256` · `warmup_steps` theo config · `eval_strategy="epoch"` ·
`metric_for_best_model="f1"` · `load_best_model_at_end=True` · `save_total_limit=2`

### 5.4 Kết quả

| Mốc | Kết quả |
|-----|---------|
| Val F1 (1.500 mẫu) | **0,8885** ✅ |
| Test accuracy (4.958 mẫu) | **0,8917** ✅ (target ≥ 0,85) |
| Test F1 | **0,8939** ✅ (target ≥ 0,85) |
| Test precision / recall | 0,8794 / 0,9088 |
| Confusion matrix | `[[2160, 310], [227, 2261]]` |
| Latency trung bình | 503,02 ms/mẫu (1,99 mẫu/s) |

**Artifacts:** `results/runs/20261128_203300_g2b-full_8k/`
```
├── metrics.json          # G3: metric + per-class + confusion + latency + error analysis
├── correct_cases.json    # top-5 case đúng
├── error_cases.json      # top-5 case sai
├── checkpoints/checkpoint-500/
│   ├── model.safetensors
│   └── trainer_state.json   # ← nguồn log_history để vẽ loss curve
├── best_model/           # ← copy sang results/best_model/
└── plots/
    ├── loss_curve.png
    ├── metrics_curve.png
    └── confusion_matrix.png
```

### 5.5 Thí nghiệm đối chiếu

```bash
python -m src.training --freeze freeze --max-train-samples 4000 --max-eval-samples 1000 \
    --epochs 2 --batch-size 16 --run-name exp_freeze_4k
# → accuracy 0,7740 | f1 0,7580 (loss 0,6411 → 0,6212)
```
→ Đóng băng head nhanh hơn ~2,4× nhưng **không đạt target** → full fine-tune là lựa chọn đúng.

### 5.6 Thêm `--freeze` vào CLI

| Giá trị | Hành vi |
|---------|---------|
| `none` (mặc định) | Full fine-tune toàn bộ tham số |
| `freeze` | Chỉ đóng băng `classifier.*` + `pre_classifier.*` (head) — nhanh nhất |
| `freeze_low` | Đóng băng 6 layer đầu của backbone — cân bằng giữa tốc độ và chất lượng |

### 5.7 Bug đã sửa trong G2b

| # | Triệu chứng | Nguyên nhân | Cách sửa |
|---|-------------|-------------|----------|
| 1 | `FileNotFoundError: E:\lab3\data\data\splits\train.csv` | Config trỏ `data/data/splits` | Sửa `configs/model_config.yaml` → `data/splits` + fallback resolve trong `src/utils/config.py` |
| 2 | `ModuleNotFoundError: No module named 'accelerate'` | Thiếu backend `Trainer` | `pip install accelerate==1.16.0` |
| 3 | `loss_curve.png` thiếu sau khi dừng giữa epoch | `log_history` nằm trong `trainer_state.json` | Trích log_history → vẽ lại curves → render lại `report.html` |

### 5.8 Checklist bàn giao G2b

- [x] Đo tốc độ train thật trên CPU
- [x] Chốt chiến lược subset/hyperparam có căn cứ đo lường
- [x] Checkpoint đạt target (test acc 0,8917 / F1 0,8939)
- [x] `results/best_model/` chứa checkpoint + tokenizer + config
- [x] `metrics.json` đầy đủ + plots + `report.html`
- [x] Bug path đã sửa & fallback resolve thêm vào `src/utils/config.py`

