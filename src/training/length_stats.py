"""Đo phân phối độ dài token của review IMDb (để chọn max_length hợp lý)."""

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.utils.config import load_model_config

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def main() -> None:
    cfg = load_model_config("configs/model_config.yaml")
    tok, _ = __import__(
        "src.models.tokenizer_utils", fromlist=["build_tokenizer"]
    ).build_tokenizer(cfg)

    df = pd.read_csv(REPO_ROOT / "data" / "splits" / "train.csv")
    texts = df["text"].fillna("").astype(str).tolist()[:4000]
    lengths = [len(tok(t, truncation=True)["input_ids"]) for t in texts]
    arr = np.array(lengths)

    print(f"Số mẫu đo: {len(arr)}")
    for p in [50, 75, 90, 95, 99]:
        print(f"  p{p:<3} = {int(np.percentile(arr, p))} token")
    print(f"  max  = {arr.max()} token")
    print(f"  mean = {arr.mean():.1f} token")
    for cut in (128, 192, 256, 320, 512):
        kept = (arr <= cut).mean()
        print(f"  Tỉ lệ review nằm trọn <= {cut:>3} token: {kept * 100:.1f}%")


if __name__ == "__main__":
    main()
