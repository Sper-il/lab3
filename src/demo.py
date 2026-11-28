"""Demo 1 lenh cho Lab 3 (Goi G5).

Chay toan bo pipeline tren cac cau mau trong `data/processed/demo/samples.json`:
    load checkpoint -> tokenize -> forward -> softmax -> label + score -> do latency.

Cach chay:
    # Dung mau co san
    python -m src.demo --checkpoint results/best_model

    # Tu do vao cau mau
    python -m src.demo --text "I loved this movie, it was fantastic!"

    # Chi dinh file input khac
    python -m src.demo --input data/processed/demo/samples.json --checkpoint results/best_model

Ket qua duoc luu vao `results/demo/<timestamp>/` (output.json + metrics.json)
va in ra khoi `Example Input -> Output` de dan vao README.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.config import repo_path

DEFAULT_DEMO_INPUT = "data/processed/demo/samples.json"
DEFAULT_CHECKPOINT = "results/best_model"
LABEL_NAMES = {0: "NEGATIVE", 1: "POSITIVE"}


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Nap model + tokenizer tu thu muc checkpoint (Hugging Face format)."""
    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = repo_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {path}")

    if path.is_dir():
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
    else:
        raise ValueError(
            "Checkpoint phai la thu muc chua model.safetensors + tokenizer "
            "(vi du: results/best_model hoac results/runs/<ts>/best_model)."
        )

    model.to(device)
    model.eval()
    return model, tokenizer


def load_samples(input_path: str) -> List[Dict[str, Any]]:
    """Doc danh sach cau mau tu file JSON."""
    path = Path(input_path)
    if not path.is_absolute():
        path = repo_path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file input: {path}")

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "samples" in payload:
        return payload["samples"]
    raise ValueError(f"Khong doc duoc danh sach mau tu {path}")


def predict_batch(
    texts: List[str],
    model,
    tokenizer,
    device: torch.device,
    max_length: int = 256,
) -> List[Dict[str, Any]]:
    """Tokenize + forward + softmax, tra ve ket qua cho tung cau."""
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.inference_mode():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)

    results = []
    for i, text in enumerate(texts):
        prob_row = probs[i]
        pred = int(torch.argmax(prob_row).item())
        results.append(
            {
                "text": text,
                "pred_label": pred,
                "pred_label_name": LABEL_NAMES.get(pred, str(pred)),
                "score": round(float(prob_row[pred].item()), 4),
                "prob_negative": round(float(prob_row[0].item()), 4),
                "prob_positive": round(float(prob_row[1].item()), 4),
            }
        )
    return results


def run_demo(
    input_path: str = DEFAULT_DEMO_INPUT,
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    text: Optional[str] = None,
    max_length: int = 256,
    save: bool = True,
) -> Dict[str, Any]:
    """Chay demo, do latency, luu ket qua va tra ve payload."""
    device = torch.device("cpu")
    model, tokenizer = load_checkpoint(checkpoint_path, device)

    if text is not None:
        samples = [{"id": "adhoc", "text": text, "expected_label": None, "note": "Chay ad-hoc"}]
    else:
        samples = load_samples(input_path)

    texts = [str(s.get("text", "")) for s in samples]

    # Latency end-to-end: gom thoi gian tokenize + forward + softmax cho ca batch.
    t0 = time.perf_counter()
    predictions = predict_batch(texts, model, tokenizer, device, max_length=max_length)
    end_to_end_ms = (time.perf_counter() - t0) * 1000

    # Latency suy luan cho 1 cau (gia su dong deu) de hien thi.
    per_sample_inference_ms = end_to_end_ms / max(len(texts), 1)

    records = []
    for sample, pred in zip(samples, predictions):
        expected = sample.get("expected_label")
        record = {
            "id": sample.get("id"),
            "text": pred["text"],
            "note": sample.get("note"),
            "expected_label": expected,
            "expected_label_name": LABEL_NAMES.get(expected) if expected is not None else None,
            "pred_label": pred["pred_label"],
            "pred_label_name": pred["pred_label_name"],
            "score": pred["score"],
            "prob_negative": pred["prob_negative"],
            "prob_positive": pred["prob_positive"],
            "inference_time_ms": round(per_sample_inference_ms, 2),
        }
        if expected is not None:
            record["correct"] = bool(expected == pred["pred_label"])
        records.append(record)

    payload = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "checkpoint": str(checkpoint_path),
        "input_path": str(input_path) if text is None else "(ad-hoc text)",
        "device": str(device),
        "max_length": max_length,
        "num_samples": len(records),
        "end_to_end_ms": round(end_to_end_ms, 2),
        "inference_time_ms_per_sample": round(per_sample_inference_ms, 2),
        "predictions": records,
    }

    if save:
        out_dir = repo_path("results/demo") / payload["timestamp"]
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "output.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        graded = [r for r in records if "correct" in r]
        correct_n = sum(1 for r in graded if r["correct"])
        mini_metrics = {
            "run_id": payload["timestamp"],
            "checkpoint": payload["checkpoint"],
            "num_samples": len(records),
            "num_graded": len(graded),
            "demo_accuracy": round(correct_n / len(graded), 4) if graded else None,
            "inference_time_ms_per_sample": payload["inference_time_ms_per_sample"],
            "end_to_end_ms": payload["end_to_end_ms"],
            "device": payload["device"],
        }
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(mini_metrics, f, ensure_ascii=False, indent=2)
        payload["output_dir"] = str(out_dir)

    return payload


def print_report(payload: Dict[str, Any]) -> None:
    """In bang Example Input -> Output de dan vao README."""
    print("=" * 78)
    print(f"DEMO LAB 3 — SENTIMENT BINARY CLASSIFICATION")
    print("=" * 78)
    print(f"Checkpoint   : {payload['checkpoint']}")
    print(f"Input        : {payload['input_path']}")
    print(f"Device       : {payload['device']} | max_length = {payload['max_length']}")
    print(
        f"Latency      : inference {payload['inference_time_ms_per_sample']} ms/mau "
        f"| end-to-end {payload['end_to_end_ms']} ms cho {payload['num_samples']} mau"
    )
    print("=" * 78)

    for i, r in enumerate(payload["predictions"], start=1):
        text = r["text"]
        shown = text if len(text) <= 160 else text[:160] + "..."
        print(f"\n[Case {i}] id = {r['id']}")
        print(f"  Input     : \"{shown}\"")
        if r.get("note"):
            print(f"  Note      : {r['note']}")
        print(f"  Output    : label = {r['pred_label_name']} | score = {r['score']:.4f}")
        print(f"              P(negative) = {r['prob_negative']:.4f} | P(positive) = {r['prob_positive']:.4f}")
        if r.get("expected_label_name"):
            mark = "DUNG" if r.get("correct") else "SAI"
            print(f"  Expected  : {r['expected_label_name']} -> {mark}")

    print("\n" + "=" * 78)
    print("KET QUA JSON (Example Input -> Output)")
    print("=" * 78)
    print(json.dumps(payload["predictions"][0], ensure_ascii=False, indent=2))
    if "output_dir" in payload:
        print(f"\nDa luu ket qua vao: {payload['output_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo 1 lenh — Lab 3 sentiment classification")
    parser.add_argument("--input", default=DEFAULT_DEMO_INPUT, help="File JSON chua cac cau mau")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Thu muc checkpoint da fine-tune")
    parser.add_argument("--text", default=None, help="Chay ad-hoc mot cau van ban thay vi file mau")
    parser.add_argument("--max-length", type=int, default=256, help="Do dai chuoi toi da (token)")
    parser.add_argument("--no-save", action="store_true", help="Khong luu ket qua vao results/demo/")
    args = parser.parse_args()

    payload = run_demo(
        input_path=args.input,
        checkpoint_path=args.checkpoint,
        text=args.text,
        max_length=args.max_length,
        save=not args.no_save,
    )
    print_report(payload)


if __name__ == "__main__":
    main()
