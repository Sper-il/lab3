# CHANGELOG

> Ghi nhat phien ban cua model, dataset va config theo quy uoc "Edition rule" cua skill `ai-fusion-workflow`.

## Model

| Version | Backbone | Task | Fine-tune | Ghi chu |
|---------|----------|------|-----------|---------|
| `v1.0.0` | `distilbert-base-uncased` | binary sentiment (POSITIVE/NEGATIVE) | IMDb, stratified 80/10/10, `seed=42` | **Checkpoint hỏng** — chỉ train 4 step / 64 mẫu (lệnh đo tốc độ), F1 = 0,0. Đã bị thay thế bởi `v1.1.0`. |
| `v1.1.0` | `distilbert-base-uncased` | binary sentiment (POSITIVE/NEGATIVE) | 1 epoch trên 8.000 mẫu train (từ tập 39.662), `lr = 3e-5`, `batch_size = 16`, `seed = 42` | **Bản dùng chính thức.** `test`: accuracy **0,8917**, F1 **0,8939** (target 0,85 → PASS). Checkpoint tại `results/best_model/`. |

## Dataset

| Version | Nguon | So mau | Split | Ghi chu |
|---------|-------|--------|-------|---------|
| `v1.0.0` | `stanfordnlp/imdb` (fallback `imdb`) | 50.000 raw -> 49.578 clean | 39.662 / 4.958 / 4.958 | Da loai 422 mau rong/ trung; sai lech phan bo lop < 0,2%. |

## Config

| Version | Thay doi | Breaking? |
|---------|----------|-----------|
| `v1.0.0` | `configs/data_config.yaml`, `configs/model_config.yaml`, `configs/train_config.yaml`, `src/evaluation/eval_config.yaml` | — |
| `v1.1.0` | `configs/eval_config.yaml` chuyển từ `src/evaluation/eval_config.yaml` → `configs/eval_config.yaml` (gộp về cùng thư mục `configs/` như 3 file kia) | Không |
| `v1.2.0` | Xoá bản trùng `src/evaluation/eval_config.yaml` (đã chuyển sang `configs/` từ v1.1.0) — tránh 2 nguồn cấu hình cùng nội dung | Không |

### Thay doi dang chu y

- **`transformers` 5.x**: `TrainingArguments.evaluation_strategy` -> `eval_strategy`; `warmup_ratio` -> `warmup_steps`.
- **`build_datasets()`** them `max_samples` de cat mau truoc khi tokenize (debug/benchmark khong ton tai gio).
- **`build_datasets()`** doi kieu du lieu sang `torch` bang `set_format()` — dung duoc cho ca `Trainer` va PyTorch thuan.
- **`load_model_config()`** them fallback tu dong khi `paths.splits_dir` khong ton tai (sua bug config tro nham `data/data/splits`).
- **`src/evaluation/__main__.py`** sua logic chon `run_dir` — truoc do ghi `metrics.json` / `report.html` sai vao goc `results/`.
- **Them chien luoc dong bang `--freeze`** (`none` | `freeze` | `freeze_low`) trong `python -m src.training`.
- **Khoi luong checkpoint**: `model.safetensors` ~268 MB, khong commit truc tiep vao git (`.gitignore` chan `*.safetensors`).
- **`v1.0.0` -> `v1.1.0`**: **breaking** — checkpoint cu khong co gia tri, phai train lai.

## Milestone

| Ngay | Su kien |
|-----|---------|
| 2026-11-21 | G0 — Define, Design, Data (EDA + lam sach + splits) |
| 2026-11-23 | G1 — Model (tokenize + backbone + head + loss) |
| 2026-11-24 | G2 — Training (Trainer + early stopping + checkpoint) |
| 2026-11-28 | G3 — Eval tren `test.csv` · G4 — `report.html` |
| 2026-11-28 | **G2b** — Train lai checkpoint: `v1.0.0` (F1 = 0,0) -> **`v1.1.0`** (accuracy 0,8917 / F1 0,8939) |
| 2026-11-29 | G5 — Demo (`src/demo.py`, 5/7 cau mau dung) · G6 — Document (README + docs dong bo) |

## Ket qua thuc nghiem (chinh thuc)

Run: `results/runs/20261128_203300_g2b-full_8k/` · Split: `test` · 4.958 mau

| Metric | Gia tri | Target | Ket qua |
|--------|---------|--------|---------|
| accuracy | **0,8917** | ≥ 0,85 | PASS |
| f1 | **0,8939** | ≥ 0,85 | PASS |
| precision | 0,8794 | — | — |
| recall | 0,9088 | — | — |
| latency | 503,02 ms/mau (1,99 mau/s) | — | — |

Confusion matrix: `[[2160, 310], [227, 2261]]`

## Han che da biet

| Han che | Anh huong |
|---------|-----------|
| Review > 256 token bi cat | Mat ngu canh ket luan → du doan sai |
| Mua mai (sarcasm) | Model doc thang nhan tu cam xuc → du doan sai |
| Nhan lan cam xuc ("fine but...") | Thien lech POSITIVE vi tu tich cuc |

Chi tiet: `README.md` §9 · `docs/RUN_GUIDE.md` §14 · `docs/AUDIT_LOG.md` §G5
