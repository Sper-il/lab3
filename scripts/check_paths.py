"""Kiểm tra mọi đường dẫn được nhắc trong tài liệu có thực sự tồn tại trong repo.

Mục đích: tránh tình trạng tài liệu trỏ tới file đã bị xoá / đổi tên
(ví dụ `notebooks/02_tokenize_check.ipynb` từng thiếu, `src/evaluation/eval_config.yaml` đã dọn).

Cách chạy:
    python scripts/check_paths.py

Exit code 0 = mọi đường dẫn quan trọng đều tồn tại.
"""

from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

# Đường dẫn quan trọng — phải tồn tại để tài liệu không nói dối
CRITICAL_PATHS = [
    # Tài liệu
    "README.md",
    "requirements.txt",
    "docs/AI_Usage.md",
    "docs/AUDIT_LOG.md",
    "docs/CHANGELOG.md",
    "docs/g1_model_progress.md",
    "docs/g2_training_progress.md",
    "docs/progress_status.md",
    "docs/remaining_plan.md",
    "docs/RUN_GUIDE.md",
    # Config
    "configs/data_config.yaml",
    "configs/model_config.yaml",
    "configs/train_config.yaml",
    "configs/eval_config.yaml",
    # Source
    "src/demo.py",
    "src/evaluation/metric.py",
    "src/evaluation/__main__.py",
    "src/evaluation/visualize_html.py",
    "src/training/trainer.py",
    "src/training/metrics.py",
    "src/training/plot_utils.py",
    "src/training/__main__.py",
    "src/training/benchmark_cpu.py",
    "src/training/benchmark_variants.py",
    "src/training/length_stats.py",
    "src/models/dataset_builder.py",
    "src/models/smoke_train.py",
    "src/models/overfit_check.py",
    "src/models/eval_quick.py",
    "src/models/check.py",
    "src/utils/config.py",
    # Test
    "tests/unit/test_data.py",
    "tests/unit/test_models.py",
    "tests/unit/test_training.py",
    "tests/unit/test_demo.py",
    # Notebook
    "notebooks/02_tokenize_check.ipynb",
    "notebooks/demo.ipynb",
    # Data
    "data/processed/demo/samples.json",
    "data/splits/train.csv",
    "data/splits/val.csv",
    "data/splits/test.csv",
    # Kết quả
    "results/best_model/config.json",
    "results/best_model/tokenizer.json",
    "results/runs/20261128_203300_g2b-full_8k/metrics.json",
    "results/runs/20261128_203300_g2b-full_8k/report.html",
    "results/runs/20261128_203300_g2b-full_8k/correct_cases.json",
    "results/runs/20261128_203300_g2b-full_8k/error_cases.json",
    "results/runs/20261128_203300_g2b-full_8k/plots/confusion_matrix.png",
    "results/runs/20261128_203300_g2b-full_8k/plots/loss_curve.png",
    "results/runs/20261128_203300_g2b-full_8k/plots/metrics_curve.png",
    "results/runs/20261128_203300_g2b-full_8k/checkpoints/checkpoint-500/trainer_state.json",
    "results/runs/20261128_194220_exp_freeze_4k/metrics.json",
    "results/runs/g1-model/metrics.json",
    "results/runs/g1-model/eval_quick.json",
    "results/runs/g1-model/smoke_train.json",
    "results/runs/g1-model/overfit_check.json",
    "results/runs/eda-baseline/metrics.json",
]

# Đường dẫn cũ đã được dọn — nếu quay lại thì tài liệu sẽ sai
MIGRATED = [
    ("data/data/splits/train.csv", "data/splits/train.csv"),
    ("src/evaluation/eval_config.yaml", "configs/eval_config.yaml"),
]


def main() -> int:
    missing = []
    for rel in CRITICAL_PATHS:
        if not (BASE / rel).exists():
            missing.append(rel)

    for rel in CRITICAL_PATHS:
        if rel not in missing:
            pass
    print(f"  Tồn tại: {len(CRITICAL_PATHS) - len(missing)}/{len(CRITICAL_PATHS)}")
    if missing:
        print(f"  ❌ Thiếu: {len(missing)}/{len(CRITICAL_PATHS)}")
        for rel in missing:
            print(f"        - {rel}")
    else:
        print("  ❌ Thiếu:    0")

    print()
    print("  Path cũ (đã migrate) — kiểm tra đã dọn:")
    for old, new in MIGRATED:
        state = "còn tồn tại ❌ cần dọn" if (BASE / old).exists() else "đã dọn ✅"
        print(f"    {state}: {old} → {new}")

    ok = not missing and not any((BASE / old).exists() for old, _ in MIGRATED)
    print()
    print("✅ Mọi đường dẫn trong tài liệu đều tồn tại." if ok else "❌ Có vấn đề đường dẫn.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
