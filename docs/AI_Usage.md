# AI Usage

> Ho so trung thuc ve cach cong cu AI duoc su dung trong project nay.
> Cap nhat lan cuoi: 2026-11-28.

## 1. Tools Used

| Vai tro | Tool / Model | Phi ban ban | Khi nao |
|---------|--------------|------------|---------|
| Code generation | Cursor + Claude (MiniMax-M3.1-Flash) | 2026-11 | Scaffold module Data/Model/Training/Eval/Demo, viet boilerplate |
| Documentation | Cursor + Claude | 2026-11 | Viet README, AI_Usage, progress_status, AUDIT_LOG, RUN_GUIDE |
| Debugging | Cursor + Claude | 2026-11 | Phan tich traceback, tim bug dataset format / transformer 5.x API |
| Research | Cursor + Claude | 2026-11 | Do benchmark CPU, chon chieu dai token, so sanh cau hinh train |
| Review | Cursor + Claude | 2026-11 | Self-review code theo checklist DoD cua skill |

> Ghi chu: toan bo repository, tai lieu va commit do con nguoi (nhom sinh vien) so huu va chu ky.
> AI chi la cong cu phong trien khai.

## 2. Plain Purposes

- **Code generation** — scaffold module tu thiet ke da duyet, viet ham tien ich, viet CLI.
- **Documentation** — nhap phan README, tom tat quyet dinh thiet ke, ghi log nhan ky.
- **Debugging** — de xuat root cause khi test fail, goi y log can them.
- **Research** — do benchmark toc do tren may lab, chon `max_length`, chon cau hinh batch size.
- **Review** — review code AI viet, phat hien edge case (duong dan tuong doi, ten cot, dung luong checkpoint).

## 3. Student Contributions (con nguoi lam gi)

- Dinh nghia bai toan va pham vi (doc `de` — Exercise 1 + Exercise 2).
- Quyet dinh kien truc cuoi cung: backbone `distilbert-base-uncased`, `max_length = 256`, `num_labels = 2`.
- Toan bo phuong phap danh gia va chon metric (accuracy, precision, recall, F1, confusion matrix, latency).
- Chon dataset `stanfordnlp/imdb`, chon ty le chia 80/10/10, `seed = 42`.
- Chay toan bo lenh xac minh tren may lab va doc ket qua thuc te (khong tin bao cao cua AI).
- Review cuoi cung cho code AI generate va quyet dinh commit.

## 4. Important AI-Generated Artifacts

| File | Noi dung | Prompt da dung (tom tat) |
|------|----------|--------------------------|
| `src/data/run_eda.py`, `clean.py`, `split.py` | EDA + lam sach + chia stratified 80/10/10 | "Viet module data theo chuan skill ai-fusion-workflow, doc dataset imdb, xuat splits co seed 42" |
| `src/models/tokenizer_utils.py`, `architecture.py`, `loss.py` | Tokenizer, backbone, loss, kiem tra shape (B,256) -> (B,2) | "Tu thiet ke da duyet, viet build_tokenizer/build_model/build_loss, them check CLI" |
| `src/training/trainer.py`, `__main__.py` | Hugging Face Trainer + early stopping + checkpoint + curves | "Viet Trainer cho fine-tune binary classification, luu best theo F1, ho tro resume" |
| `src/evaluation/metric.py`, `__main__.py`, `visualize_html.py` | Tinh metric, do latency, phan tich loi, render report.html offline | "Danh gia tren test, xuat metrics.json theo schema {metric,value,target,passed}, sinh report.html 1 file offline" |
| `src/demo.py` | Demo 1 lenh, do latency, luu results/demo/<ts>/ | "Viet script demo 1 lenh theo modules/demo.md, in inference_time_ms va end_to_end_ms" |
| `src/training/benchmark_cpu.py`, `length_stats.py` | Do toc do tren CPU va phan phoi do dai token | "Do toc do thuc te tren may lab de chon cau hinh train kha thi" |
| `docs/*.md` | README, AI_Usage, progress_status, AUDIT_LOG, RUN_GUIDE | "Tom tat ket qua tu metrics.json, cap nhat Module Log va Decisions Log" |

## 5. Prompt Purpose (cho tung artifact)

- **`src/data/*`** — prompt yeu cau AI viet pipeline EDA + lam sach, tach truoc khi tokenize de chong data leakage.
- **`src/models/*`** — prompt yeu cau AI giai thich tai sao `padding="max_length"` va `max_length=256`, va uoc luong params/dung luong.
- **`src/training/*`** — prompt yeu cau AI phan tich loi `warmup_ratio` khong con ho tro trong `transformers 5.x` va nghi `eval_strategy`.
- **`src/evaluation/*`** — prompt yeu cau AI review code module evaluation, tap trung vao edge case va dam bao so trong `metrics.json` khop `report.html`.
- **`src/demo.py`** — prompt yeu cau AI bo case kho (sarcasm, phu dinh kep) va case bien (van ban trung tinh) de chung minh gioi han mo hinh.
- **`src/training/benchmark_cpu.py`** — prompt yeu cau AI do toc do that thay vi uoc luong, vi con so uoc luong sai 1 don hang.

## 6. Student Modifications

- **Config paths** — nhom sua `configs/model_config.yaml` khi phat hien splits that su nam o `data/data/splits/` (lồng 1 cap), va them `fallback_model_name` de chay offline.
- **`src/models/dataset_builder.py`** — them `ds.set_format(type="torch", ...)` sau khi `Dataset.from_dict` tra ve list, lam dataset chay duoc voi ca `Trainer` va vong lap PyTorch thuan.
- **`src/training/trainer.py`** — doi `evaluation_strategy` sang `eval_strategy` va `warmup_ratio` sang `warmup_steps` cho phu hop `transformers 5.x`.
- **`src/evaluation/__main__.py`** — them `build_report(run_dir)` o cuoi pipeline de sinh `report.html` ngay sau khi evaluation xong.
- **Quyet dinh chay tren CPU** — nhom chon dung 1 epoch/subset tren may lab thay vi chay full 3 epoch, do thoi gian uoc luong ~11 gio moi epoch.

## 7. Validation Method

- [x] Chay code end-to-end tren moi truong sach (cai `requirements.txt`, chay lai tu dau).
- [x] So sanh output voi baseline da biet: model chua fine-tune cho accuracy ~0.43, pipeline sentiment-analysis tra dung POSITIVE/NEGATIVE.
- [x] Viet unit/integration test ma neu doi code thi se fail (`tests/unit/` — 24 tests).
- [x] Overfit sanity check 8 mau: loss 0.7017 -> 0.0027, accuracy 1.0000 (chung minh model hoc duoc).
- [x] Do toc do that tren may lab thay vi uoc luong, luu vao `docs/AUDIT_LOG.md`.
- [x] Sanity-check metric theo DoD: accuracy/F1 >= 0.85, kiem tra confusion matrix co can bang khong.
- [x] Moi so lieu trong README lay truc tiep tu `metrics.json` cua run tot nhat, khong viet tay.
