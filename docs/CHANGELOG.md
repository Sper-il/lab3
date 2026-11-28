# CHANGELOG

> Ghi nhat phien ban cua model, dataset va config theo quy uoc "Edition rule" cua skill `ai-fusion-workflow`.

## Model

| Version | Backbone | Task | Fine-tune | Ghi chu |
|---------|----------|------|-----------|---------|
| `v1.0.0` | `distilbert-base-uncased` | binary sentiment (POSITIVE/NEGATIVE) | IMDb 50.000 review, stratified 80/10/10, `seed=42` | Ban fine-tune dau tien. Checkpoint tai `results/best_model/`. |

## Dataset

| Version | Nguon | So mau | Split | Ghi chu |
|---------|-------|--------|-------|---------|
| `v1.0.0` | `stanfordnlp/imdb` (fallback `imdb`) | 50.000 raw -> 49.578 clean | 39.662 / 4.958 / 4.958 | Da loai 422 mau rong/ trung; sai lech phan bo lop < 0,2%. |

## Config

| Version | Thay doi | Breaking? |
|---------|----------|-----------|
| `v1.0.0` | `configs/data_config.yaml`, `configs/model_config.yaml`, `configs/train_config.yaml`, `src/evaluation/eval_config.yaml` | — |

### Thay doi dang chu y

- **`transformers` 5.x**: `TrainingArguments.evaluation_strategy` -> `eval_strategy`; `warmup_ratio` -> `warmup_steps`.
- **`build_datasets()`** them `max_samples` de cat mau truoc khi tokenize (debug/benchmark khong ton tai gio).
- **`build_datasets()`** doi kieu du lieu sang `torch` bang `set_format()` — dung duoc cho ca `Trainer` va PyTorch thuan.
- **Khoi luong checkpoint**: `model.safetensors` ~268 MB, khong commit truc tiep vao git (`.gitignore` chan `*.safetensors`).

## Milestone

| Ngay | Su kien |
|-----|---------|
| 2026-11-21 | G0 — Define, Design, Data (EDA + lam sach + splits) |
| 2026-11-23 | G1 — Model (tokenize + backbone + head + loss) |
| 2026-11-24 | G2 — Training (Trainer + early stopping + checkpoint) |
| 2026-11-28 | G3 — Eval tren `test.csv` · G4 — `report.html` · G5 — Demo · G6 — Document |
