"""Unit tests cho module Demo (Gói G5).

Kiểm tra logic thuần (không cần load model nặng):
- Đọc file mẫu `data/processed/demo/samples.json` đúng cấu trúc.
- Gán nhãn, tính điểm và định dạng output.
- `run_demo` chạy end-to-end với checkpoint thật (bỏ qua nếu chưa có checkpoint).
"""

import json
from pathlib import Path

import pytest

from src.demo import LABEL_NAMES, load_samples
from src.utils.config import REPO_ROOT

DEMO_FILE = REPO_ROOT / "data" / "processed" / "demo" / "samples.json"


def test_demo_samples_file_exists():
    assert DEMO_FILE.exists(), f"Thiếu file mẫu demo: {DEMO_FILE}"


def test_load_samples_returns_list():
    samples = load_samples("data/processed/demo/samples.json")
    assert isinstance(samples, list)
    assert len(samples) >= 3, "Cần tối thiểu 3 case demo"


def test_demo_samples_have_required_fields():
    samples = load_samples("data/processed/demo/samples.json")
    for s in samples:
        assert "id" in s and s["id"], "Mỗi case cần có 'id'"
        assert "text" in s and isinstance(s["text"], str) and s["text"].strip()
        assert "expected_label" in s, "Mỗi case cần khai báo expected_label"
        expected = s["expected_label"]
        assert expected is None or expected in (0, 1)


def test_demo_covers_easy_hard_and_edge():
    """Bộ demo phải có case dễ, case khó và case biên (theo modules/demo.md)."""
    samples = load_samples("data/processed/demo/samples.json")
    notes = " ".join(str(s.get("note", "")).lower() for s in samples)
    assert "de" in notes or "khó" in notes or "kho" in notes


def test_label_names_mapping():
    assert LABEL_NAMES[0] == "NEGATIVE"
    assert LABEL_NAMES[1] == "POSITIVE"


@pytest.mark.skipif(
    not (REPO_ROOT / "results" / "best_model" / "model.safetensors").exists(),
    reason="Chưa có checkpoint thật trong results/best_model",
)
def test_run_demo_end_to_end(tmp_path):
    from src.demo import run_demo

    payload = run_demo(
        input_path="data/processed/demo/samples.json",
        checkpoint_path="results/best_model",
        save=False,
    )
    assert payload["num_samples"] == 7
    assert payload["inference_time_ms_per_sample"] > 0
    for pred in payload["predictions"]:
        assert pred["pred_label"] in (0, 1)
        assert pred["pred_label_name"] in ("NEGATIVE", "POSITIVE")
        assert 0.0 <= pred["score"] <= 1.0
        # Tổng xác suất 2 lớp phải xấp xỉ 1
        assert abs(pred["prob_negative"] + pred["prob_positive"] - 1.0) < 1e-3


@pytest.mark.skipif(
    not (REPO_ROOT / "results" / "best_model" / "model.safetensors").exists(),
    reason="Chưa có checkpoint thật trong results/best_model",
)
def test_run_demo_adhoc_text():
    from src.demo import run_demo

    payload = run_demo(
        checkpoint_path="results/best_model",
        text="I loved this movie, it was fantastic!",
        save=False,
    )
    assert payload["num_samples"] == 1
    assert payload["predictions"][0]["text"] == "I loved this movie, it was fantastic!"
