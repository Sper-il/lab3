"""Benchmark tốc độ train DistilBERT trên CPU máy lab.

Mục đích: chọn cấu hình (max_length, padding, batch size, subset) khả thi trên CPU
trước khi chạy train thật cho G2b.

Cách chạy:
    python -m src.training.benchmark_cpu --samples 128
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.architecture import build_model
from src.models.tokenizer_utils import build_tokenizer
from src.utils.config import load_model_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_texts(n: int) -> list[str]:
    df = pd.read_csv(REPO_ROOT / "data" / "splits" / "train.csv")
    return df["text"].fillna("").astype(str).tolist()[:n]


def bench(seq_len: int, batch_size: int, padding: str, texts: list[str], model, tok, repeats: int = 2):
    """Đo thời gian 1 bước train (forward + backward) trung bình."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_sec = 0.0
    n_steps = 0

    for r in range(repeats):
        chunk = texts[r * batch_size : (r + 1) * batch_size]
        if len(chunk) < batch_size:
            break
        enc = tok(
            chunk,
            padding=padding,
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )
        labels = torch.tensor([r % 2] * len(chunk))
        optimizer.zero_grad()
        t0 = time.perf_counter()
        out = model(**enc, labels=labels)
        out.loss.backward()
        optimizer.step()
        total_sec += time.perf_counter() - t0
        n_steps += 1

    if n_steps == 0:
        return None
    per_step = total_sec / n_steps
    samples_per_sec = batch_size / per_step
    return {
        "seq_len": seq_len,
        "padding": padding,
        "batch_size": batch_size,
        "sec_per_step": round(per_step, 3),
        "samples_per_sec": round(samples_per_sec, 2),
        "est_hours_per_epoch_39662": round(39662 / samples_per_sec / 3600, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tốc độ train CPU cho DistilBERT")
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()

    torch.set_num_threads(min(10, torch.get_num_threads()))
    cfg = load_model_config("configs/model_config.yaml")
    tok, tok_name = build_tokenizer(cfg)
    model, model_name = build_model(cfg)
    model.train()

    texts = load_texts(args.samples)
    print(f"Model: {model_name} | Tokenizer: {tok_name} | Threads: {torch.get_num_threads()}")
    print(f"Số mẫu dùng để benchmark: {len(texts)}\n")

    configs = [
        (256, 16, "max_length"),
        (256, 32, "max_length"),
        (256, 8, "max_length"),
        (192, 32, "max_length"),
        (128, 32, "max_length"),
    ]

    rows = []
    for seq_len, bs, padding in configs:
        res = bench(seq_len, bs, padding, texts, model, tok)
        if res:
            rows.append(res)
            print(
                f"seq_len={res['seq_len']:>3} | padding={res['padding']:<9} | bs={res['batch_size']:>2} "
                f"| {res['sec_per_step']:.2f}s/step | {res['samples_per_sec']:.2f} mẫu/s "
                f"| ~{res['est_hours_per_epoch_39662']} giờ/epoch (full 39.662 mẫu)"
            )

    print("\n--- Kết luận ---")
    best = max(rows, key=lambda r: r["samples_per_sec"])
    print(f"Cấu hình nhanh nhất: seq_len={best['seq_len']}, padding={best['padding']}, "
          f"batch={best['batch_size']} → {best['samples_per_sec']} mẫu/s")


if __name__ == "__main__":
    main()
