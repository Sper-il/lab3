"""So sanh toc do train voi cac bien the toi uu tren CPU.

Bien the:
  - full      : fine-tune tat ca tham so (mac dinh)
  - freeze    : dong bang encoder, chi train classification head (reLU/DistilBERT)
  - freeze_low: dong bang 3 layer dau, train 3 layer cuoi + head

Muc dich: tim cau hinh vua nhanh vua dat duoc accuracy >= 0.85 tren may lab CPU.

Cach chay:
    python -m src.training.benchmark_variants --samples 256
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.architecture import build_model
from src.models.tokenizer_utils import build_tokenizer
from src.utils.config import load_model_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_batches(tokenizer, n: int, batch_size: int, max_length: int):
    df = pd.read_csv(REPO_ROOT / "data" / "splits" / "train.csv")
    texts = df["text"].fillna("").astype(str).tolist()[:n]
    labels = df["label"].astype(int).tolist()[:n]
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def freeze_variant(model, variant: str):
    """Dong bang tham so theo bien the yeu cau. Tra ve so tham so train duoc."""
    if variant == "full":
        pass
    elif variant == "freeze":
        for param in model.distilbert.parameters():
            param.requires_grad = False
    elif variant == "freeze_low":
        layers = model.distilbert.transformer.layer
        for layer in layers[:3]:
            for param in layer.parameters():
                param.requires_grad = False
    elif variant != "none":
        raise ValueError(f"Bien tham la khong hop le: {variant}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def bench(variant: str, tokenizer, batch_size: int, max_length: int, n: int, steps: int):
    model, _ = build_model(load_model_config("configs/model_config.yaml"))
    model.train()
    trainable, total = freeze_variant(model, variant)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-5
    )
    loader = load_batches(tokenizer, n, batch_size, max_length)

    # Warm-up 1 step (không tính) để loại bỏ ảnh hưởng khởi tạo lazy của MKL.
    warm_input_ids, warm_attn, warm_labels = next(iter(loader))
    optimizer.zero_grad()
    model(input_ids=warm_input_ids, attention_mask=warm_attn, labels=warm_labels).loss.backward()
    optimizer.step()

    elapsed = 0.0
    done = 0
    for input_ids, attn_mask, labels in loader:
        t0 = time.perf_counter()
        optimizer.zero_grad()
        out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        out.loss.backward()
        optimizer.step()
        elapsed += time.perf_counter() - t0
        done += 1
        if done >= steps:
            break
    return trainable, total, done


def main() -> None:
    parser = argparse.ArgumentParser(description="So sanh bien the train tren CPU")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    cfg = load_model_config("configs/model_config.yaml")
    tokenizer, _ = build_tokenizer(cfg)

    for variant in ["full", "freeze_low", "freeze"]:
        for bs in ([16, 32] if variant == "freeze" else [16]):
            t0 = time.perf_counter()
            trainable, total, steps = bench(
                variant,
                tokenizer,
                batch_size=bs,
                max_length=256,
                n=args.samples,
                steps=args.steps,
            )
            elapsed = time.perf_counter() - t0
            per_step = elapsed / max(steps, 1)
            sps = bs / per_step
            print(
                f"{variant:<12} bs={bs:<3} | trainable {trainable / 1e6:6.1f}M / {total / 1e6:.1f}M "
                f"| {per_step:6.2f}s/step | {sps:5.2f} mau/s "
                f"| ~{39662 / sps / 3600:5.2f} gio/epoch"
            )


if __name__ == "__main__":
    main()
