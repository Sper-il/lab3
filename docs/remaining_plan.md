# Kế hoạch công việc — Lab 3 Hugging Face

> **Trạng thái: G0 → G6 + G2b đã hoàn thành toàn bộ (2026-11-29).**
> Kết quả chính thức: test **accuracy 0,8917 · F1 0,8939** (target ≥ 0,85) ✅
> Tài liệu này giữ lại lịch sử kế hoạch để đối chiếu với kết quả thực tế.
> Nguồn sự thật hiện tại: `docs/progress_status.md`.

## 0. Ảnh chụp tiến độ hiện tại (cập nhật 2026-11-29)
- Dữ liệu sạch: `clean 49.578` mẫu, splits `39.662/4.958/4.958`, `seed=42`, sai lệch lớp < 0,2%.
- Đã verify: `tokenize distilbert-base-uncased` shape `(B, 256)`, `pipeline sentiment-analysis` chạy đúng POSITIVE/NEGATIVE.
- Config: đã có đủ `data_config.yaml`, `model_config.yaml`, `train_config.yaml`, `eval_config.yaml`.
- **Đo tốc độ thật trên CPU lab**: `max_length=256` → ~1,0 mẫu/giây → ~11 giờ cho 1 epoch full (39.662 mẫu).
  → Buộc phải train trên subset để hoàn thành đúng hạn lab (quyết định ghi ở Decisions Log).
- **Checkpoint G2 cũ không dùng được**: chỉ chạy benchmark 64 mẫu / 4 step → F1 = 0,0 (dự đoán toàn 1 lớp).
  → G3 đánh giá phát hiện → sinh thêm gói **G2b** để train lại.
- ✅ **G2b đã xong**: train 8.000 mẫu / 1 epoch / `lr=3e-5` (~2 giờ) → val F1 0,8885,
  test **accuracy 0,8917 · F1 0,8939**. Checkpoint tại `results/best_model/`.
- ✅ **G3–G6 đã xong**: `report.html` 202 KB offline · demo 5/7 câu mẫu đúng · docs đồng bộ.

### Kết quả chính thức (run `20261128_203300_g2b-full_8k`, 4.958 mẫu test)

| Metric | Giá trị | Target | Kết quả |
|--------|---------|--------|---------|
| accuracy | **0,8917** | ≥ 0,85 | ✅ PASS |
| f1 | **0,8939** | ≥ 0,85 | ✅ PASS |
| precision | 0,8794 | — | — |
| recall | 0,9088 | — | — |
| latency | 503,02 ms/mẫu (1,99 mẫu/s) | — | — |

Confusion matrix: `[[2160, 310], [227, 2261]]` → tổng sai sót 537/4.958 = 10,83%.

## 1. Sơ đồ phụ thuộc
```
[Hoàn tất] Data sạch
    → G1 Model (tokenize + backbone + head)                        ✅
        → G2 Training (Trainer + checkpoint)                       ✅
            → G2b Re-training (checkpoint thật, ~2h trên CPU)      ✅
                → G3 Eval (accuracy/F1 + confusion matrix + latency) ✅
                    → G4 Visualize report.html                     ✅
                        → G5 Demo 1 lệnh                           ✅
                            → G6 Document (README + AI_Usage + progress_status) ✅
```

> **Lưu ý về thứ tự thực tế:** G2b chạy **song song** với G3–G6 vì G3 cần một checkpoint
> đã fine-tune mới đo được metric thật. Trên giấy G2b là hậu G2, nhưng về mặt kỹ thuật nó là
> **tiền điều kiện** của G3.

## 2. Chia gói việc (6 gói, làm tuần tự, mỗi gói 1 commit)

### Gói G1 — Model: chốt backbone + `tokenize` + kiểm tra shape — **✅ DONE 2026-11-23**
> Hoàn thành. Báo cáo chi tiết: `docs/g1_model_progress.md`. Nhật ký: `docs/AUDIT_LOG.md`. Hướng dẫn chạy: `docs/RUN_GUIDE.md`.
> Metrics: `results/runs/g1-model/metrics.json` + `results/runs/g1-model/eval_quick.json`.
> Cài: `transformers==5.24.0`, `datasets==5.2.0`, `evaluate==0.4.6`, `accelerate==1.16.0`.
> Deliverables đã có: `configs/model_config.yaml`, `src/models/{tokenizer_utils,architecture,loss,dataset_builder,check,eval_quick}.py`,
> `src/utils/config.py`, `notebooks/02_tokenize_check.ipynb`, `tests/unit/test_models.py` (7 pass), `requirements.txt`.
> Kết quả: `(4, 256)` → `(4, 2)` ✅ · 66,955,010 params (~67.0M) ✅ · ~255 MB float32 ✅.
> Eval trên 500 mẫu val thật (chưa fine-tune): acc 0.4280 / F1 0.4704 / loss 0.6959 — đúng baseline random, pipeline chạy đúng.
> Check lại: `python -m src.models.check` · `python -m src.models.eval_quick --n 500 --split val`
- Mục tiêu: có `build_model()` và `tokenize` chạy được trên 1 batch thật, khớp Design `input (B,256)` → `logits (B,2)`.
- Input: `data/splits/train.csv`; Output: `logits` shape `(B,2)`.
- Files tạo/sửa:
  - `configs/model_config.yaml` (model_name `distilbert-base-uncased`, num_labels 2, max_length 256)
  - `src/models/tokenizer_utils.py` (`build_tokenizer()`, `tokenize_batch()`)
  - `src/models/architecture.py` (`build_model(config)`)
  - `src/models/loss.py` (`build_loss()` = CrossEntropy)
  - `notebooks/02_tokenize_check.ipynb` (in shape 1 batch, 2 câu mẫu Ex1)
- Tiêu chí xong (DoD): 1 batch `tokenize` đúng `(B,256)` + `attention_mask`; forward ra `(B,2)`; ước lượng params (~66M) + dung lượng (~260MB); Decisions Log ghi lý do chọn `distilbert` thay vì `bert-base`.
- Rủi ro: thiếu RAM khi load model → dùng `torch.float32` CPU, `batch_size` nhỏ khi check.
- Ước lượng: 1 buổi lab.

### Gói G2 — Training: `Trainer` + `fine-tune` binary classification — **✅ DONE 2026-11-24**
> Hoàn thành. Báo cáo chi tiết: `docs/g2_training_progress.md`. Nhật ký: `docs/AUDIT_LOG.md` §G2.
> Deliverables: `configs/train_config.yaml`, `src/training/{trainer,metrics,plot_utils,__main__}.py`,
> `tests/unit/test_training.py` (7 pass), `results/runs/g2-training/`.
> Kết quả: CLI `python -m src.training` chạy end-to-end, có EarlyStopping, best checkpoint theo `f1` val,
> sinh `plots/loss_curve.png` + `plots/metrics_curve.png`.
> ⚠️ **Checkpoint đầu tiên không dùng được** (4 step / 64 mẫu → F1 = 0,0) → sinh gói **G2b** để train lại.
- Mục tiêu: `fine-tune` chạy end-to-end, sinh checkpoint best + log tái lập được.
- Files tạo/sửa:
  - `configs/train_config.yaml` (optimizer AdamW, lr 2e-5, batch 16, epoch 3, weight_decay 0.01, seed 42, early_stopping patience 2, monitor `f1`)
  - `src/training/trainer.py` (`train_one_epoch()`, `validate()`, `save_checkpoint()`, hỗ trợ `--resume`)
  - `src/training/__main__.py` (CLI `python -m src.training --config configs/train_config.yaml`)
  - `results/runs/<ts>/` (`config.yaml`, `logs.txt`, `metrics.json`, `plots/loss_curve.png`)
- Thứ tự chạy bắt buộc: (1) overfit 1 batch nhỏ sanity check, (2) train thử 1 epoch trên 5% train để ước lượng giờ, (3) train full 3 epoch.
- Tiêu chí xong: loss giảm, best checkpoint theo `f1` val, mỗi run 1 folder mới không ghi đè, log đủ loss/metric/lr/thời gian.
- Rủi ro: loss NaN / overfit / train lâu trên CPU → giảm batch xuống 8, bật gradient clipping 1.0, giảm epoch còn 2 nếu kẹt.
- Ước lượng: 2–3 buổi (train CPU là bước lâu nhất).

### Gói G3 — Eval: 2 lớp model + pipeline — **✅ DONE 2026-11-28**
> Deliverables: `src/evaluation/{metric,__main__}.py`, `configs/eval_config.yaml`, `results/runs/<ts>/metrics.json` + `plots/confusion_matrix.png`.
> Đánh giá đủ 4.958 mẫu `test.csv`, có per-class metric, latency, 5 case sai + 5 case đúng tự tin nhất.
> **Phát hiện quan trọng**: checkpoint G2 cũ cho F1 = 0,0 → trigger gói G2b (train lại).
- Mục tiêu: số liệu cuối cùng trên `test` khóa riêng, kèm latency và error analysis.
- Files tạo/sửa:
  - `configs/eval_config.yaml` (checkpoint path, batch_size, target: accuracy ≥ 0,85, F1 ≥ 0,85)
  - `src/evaluation/metrics.py` (accuracy, precision, recall, F1, confusion matrix)
  - `src/evaluation/__main__.py` (CLI `python -m src.evaluation --config ... --checkpoint ...`)
  - `results/runs/<ts>/metrics.json` đúng schema `{metric, value, target, passed}`, `plots/confusion_matrix.png`
- Tiêu chí xong: metric tính trên `test` (không tuning trên test), có bảng target vs đạt được, có per-class metric, latency đo trên đúng CPU lab, liệt kê 5 case sai điển hình.
- Ước lượng: 1 buổi.

### Gói G4 — Visualize: `report.html` offline 1 file — **✅ DONE 2026-11-28**
> Deliverables: `src/evaluation/visualize_html.py` (`build_report(run_dir)`, `string.Template`, ảnh base64 resize ≤ 800px), `results/runs/<ts>/report.html`.
> Offline 100%, tự động sinh ở cuối pipeline G3. Đã kiểm tra kích thước < 10 MB.
- Mục tiêu: 1 file `results/runs/<ts>/report.html` mở bằng double-click, số khớp `metrics.json`.
- Files tạo/sửa:
  - `src/evaluation/visualize_html.py` (`build_report(run_dir)`, dùng `string.Template`, ảnh base64)
  - `results/runs/<ts>/report.html` (header + bảng metric pass/fail + loss curve + confusion matrix + 5 mẫu tốt + 5 mẫu tệ + limitations + next steps)
- Tiêu chí xong: offline 100%, ảnh resize cạnh dài ≤ 800px, tổng file < 10MB, có run id + checkpoint path để truy vết.
- Ước lượng: 0,5 buổi, làm ngay sau G3.

### Gói G5 — Demo: 1 lệnh chạy được — **✅ DONE 2026-11-28**
> Deliverables: `data/processed/demo/samples.json` (7 case: dễ / trung bình / khó sarcasm / khó phủ định kép / biên trung tính / biên quá dài), `src/demo.py`, `notebooks/demo.ipynb`, `results/demo/<ts>/`.
> In `inference_time_ms` + `end_to_end_ms`; đường dẫn tương đối; khối Example Input → Output đồng bộ README.
- Mục tiêu: người mới clone repo chạy demo dưới 5 phút (không tính tải model).
- Files tạo/sửa:
  - `data/processed/demo/` (3–5 câu mẫu: dễ/khó/biên, file nhẹ commit kèm repo)
  - `src/demo.py` (`python -m src.demo --input ... --checkpoint ...`, in label + score + latency)
  - `notebooks/demo.ipynb` (chạy từ trên xuống không sửa code)
  - `results/demo/<ts>/` (output + metrics mini)
- Tiêu chí xong: path tương đối, có in `inference_time_ms` + `end_to_end_ms`, có case khó minh họa giới hạn, khối Example Input → Output đồng bộ README.
- Ước lượng: 0,5 buổi.

### Gói G6 — Document: chốt README + AI_Usage + progress_status — **✅ DONE 2026-11-28**
> Deliverables: `README.md` (10 mục chuẩn), `docs/AI_Usage.md` (7 mục), `docs/CHANGELOG.md`, cập nhật `docs/progress_status.md` + `docs/remaining_plan.md` + `docs/RUN_GUIDE.md`.
- Mục tiêu: đủ bộ nộp bài theo skill.
- Files tạo/sửa:
  - `README.md` (10 mục chuẩn: mô tả, cài đặt, dữ liệu, train, eval, kết quả, demo, limitations, cấu trúc, tài liệu tham khảo)
  - `docs/AI_Usage.md` (7 mục: công cụ AI dùng, prompt, phần nào AI viết, phần nào người sửa, verify thế nào)
  - `docs/progress_status.md` (cập nhật Module Log, Decisions Log, Risks, DoD tick hết)
  - `docs/CHANGELOG.md` (version model/dataset)
- Tiêu chí xong: số trong README khớp `metrics.json` run tốt nhất, link `report.html` + checkpoint rõ ràng, commit Conventional Commit.
- Ước lượng: 0,5 buổi, làm song song từ G3 tới cuối.

## 3. Thứ tự đề xuất theo buổi (đã thực hiện xong)

| Buổi | Gói | Lệnh kiểm tra | Kết quả |
|------|-----|---------------|---------|
| 1 | G1 Model | `python -m src.models.check` (in shape batch) | `(4,256)` → `(4,2)` ✅ |
| 2–3 | G2 Training | `python -m src.training --config configs/train_config.yaml` | CLI OK (checkpoint cần G2b) |
| 4 | **G2b** Re-training | `python -m src.training --max-train-samples 8000 --epochs 1 ...` | **test acc 0,8917 / F1 0,8939** ✅ |
| 5 | G3 Eval + G4 Visualize | `python -m src.evaluation --config configs/eval_config.yaml --checkpoint results/best_model` | `report.html` 202 KB ✅ |
| 6 | G5 Demo + G6 Document | `python -m src.demo --checkpoint results/best_model` | 5/7 câu mẫu đúng ✅ |

## 2b. Gói G2b (bổ sung) — Huấn luyện lại để có checkpoint dùng được — **✅ DONE 2026-11-29**
- **Vấn đề**: G2 chỉ chạy benchmark 64 mẫu / 4 step → checkpoint lưu lại có F1 = 0,0 (chưa học được gì).
  G3 đánh giá checkpoint đó trên `test` → accuracy 0,4982, F1 0,0, dự đoán toàn bộ là NEGATIVE.
- **Mục tiêu**: có checkpoint thật đạt accuracy/F1 ≥ 0,85 trên `test`. ✅ **ĐẠT**
- **Files tạo/sửa**:
  - `src/training/benchmark_cpu.py` (đo tốc độ CPU thật), `src/training/length_stats.py` (phân phối độ dài token)
  - `src/training/benchmark_variants.py` (so sánh full / freeze_low / freeze)
  - `src/training/trainer.py` — thêm `apply_freezing()` + `--freeze` CLI
  - `src/utils/config.py` — fallback tự động khi `splits_dir` sai
  - `src/evaluation/__main__.py` — sửa bug ghi `metrics.json` sai thư mục
  - `configs/model_config.yaml` — sửa `splits_dir`, `configs/eval_config.yaml` — chuyển vào `configs/`
- **Thứ tự chạy đã thực hiện**: (1) đo tốc độ thật ✅ (2) đo phân phối độ dài → chốt `max_length=256` ✅
  (3) thí nghiệm nhanh `freeze` trên 4.000 mẫu để kiểm chứng model học được ✅
  (4) train full fine-tune trên subset 8.000 mẫu, 1 epoch ✅ (5) eval lại trên `test` ✅
- **Kết quả thí nghiệm `freeze`**: 4.000 mẫu / 2 epoch → accuracy **0,774**, F1 **0,758** (model học thật, nhưng chưa đạt 0,85).
- **Kết quả run chính**: `--max-train-samples 8000 --max-eval-samples 1500 --epochs 1 --batch-size 16 --lr 3e-5 --seed 42`
  → val F1 **0,8885** → test **accuracy 0,8917 · F1 0,8939** ✅ (target ≥ 0,85).
- **Checkpoint bàn giao**: `results/best_model/` · **Run**: `results/runs/20261128_203300_g2b-full_8k/`
- Tiêu chí xong: ✅ `metrics.json` trên `test` có accuracy ≥ 0,85 và F1 ≥ 0,85.

## 4. Quy tắc thực hiện (từ skill)
- Một gói một commit, không gộp Model + Training vào một lần.
- Mỗi gói đi đủ vòng Describe → Generate → Review → Run → Test → Refactor → Commit.
- Mọi quyết định ghi vào `docs/progress_status.md` Decisions Log, mọi số ghi vào `results/runs/<ts>/metrics.json`.
- `data/raw` bất biến; `test.csv` khóa tới G3 mới dùng.
