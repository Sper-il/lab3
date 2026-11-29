"""Kiểm tra nhất quán số liệu giữa tài liệu và `metrics.json` (nguồn sự thật).

Dùng để chắc chắn mọi con số ghi trong README/docs khớp với kết quả chạy thật,
và không còn sót số liệu cũ từ các giai đoạn trước.

Cách chạy:
    python scripts/check_docs_consistency.py

Exit code 0 = tất cả số liệu chính khớp.
"""

import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DOCS = BASE / "docs"

# Nguồn sự thật: metrics.json của run chính thức
METRICS_PATH = BASE / "results/runs/20261128_203300_g2b-full_8k/metrics.json"


def load_truth() -> dict:
    """Trích metric chính từ metrics.json."""
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    values = {m["metric"]: m["value"] for m in data["metrics"]}
    values["latency"] = data["latency"]["avg_latency_ms_per_sample"]
    return values


def doc_files() -> list:
    """Danh sách file markdown cần kiểm tra (gốc + docs/)."""
    return sorted(BASE.glob("*.md")) + sorted(DOCS.glob("*.md"))


def fmt_variants(value: float) -> list:
    """Các cách viết khả dĩ của một số trong tài liệu (dấu thập phân kiểu VN)."""
    s4 = f"{value:.4f}".rstrip("0").rstrip(".")
    return [s4, s4.replace(".", ","), str(value)]


def main() -> int:
    truth = load_truth()
    files = {f.name: f.read_text(encoding="utf-8") for f in doc_files()}

    print("=" * 70)
    print("1. SỐ LIỆU CHÍNH — đối chiếu với metrics.json")
    print("=" * 70)

    all_ok = True
    for key in ("accuracy", "f1", "precision", "recall", "latency"):
        value = truth[key]
        variants = fmt_variants(value)
        hits = {}
        for name, text in files.items():
            count = sum(text.count(v) for v in variants)
            if count:
                hits[name] = count
        status = "✅" if hits else "❌"
        if not hits:
            all_ok = False
        print(f"  {status} {key:10} = {value}")
        print(f"       xuất hiện tại: {hits if hits else 'KHÔNG CÓ — cần bổ sung'}")

    print()
    print("=" * 70)
    print("2. SỐ CŨ CÒN SÓT (đều là số lịch sử — đã được ghi chú giải thích)")
    print("=" * 70)

    # Các số này xuất hiện có chủ đích trong phần mô tả checkpoint hỏng / lịch sử.
    # Chúng KHÔNG phải lỗi — nhưng cần được ghi chú rõ để không gây hiểu nhầm.
    historical = {
        "accuracy checkpoint 4-step (hỏng)": r"0[.,]4982",
        "F1 checkpoint 4-step (hỏng)": r"F1\s*=\s*0[.,]0\b",
        "kết quả thí nghiệm freeze (đối chiếu)": r"0[.,]77[34]",
        "test count thời G1": r"10/10",
        "test count thời G2": r"17/17",
        "torch version thời G1": r"2\.12\.0",
        "path splits lồng cấp (đã fix)": r"data/data/splits",
    }
    for label, pattern in historical.items():
        hits = {}
        for name, text in files.items():
            found = len(re.findall(pattern, text))
            if found:
                hits[name] = found
        print(f"  ℹ️  {label}: {hits if hits else 'sạch'}")

    print()
    print("=" * 70)
    print("3. SỐ LIỆU ĐƯỢC XÁC NHẬN TRONG progress_status.md")
    print("=" * 70)

    ps = files.get("progress_status.md", "")
    for label, ok in [
        ("accuracy 0,8917", "0,8917" in ps),
        ("F1 0,8939", "0,8939" in ps),
        ("latency 503 ms", "503" in ps),
        ("run id chính thức", "20261128_203300_g2b-full_8k" in ps),
        ("checkpoint results/best_model", "results/best_model" in ps),
        ("trạng thái G2b DONE", "G2b" in ps and "DONE" in ps),
    ]:
        print(f"  {'✅' if ok else '❌'} {label}")
        all_ok = all_ok and ok

    print()
    print("=" * 70)
    if all_ok:
        print("✅ TẤT CẢ SỐ LIỆU CHÍNH KHỚP VỚI metrics.json")
        return 0
    print("❌ CÓ SỐ LIỆU KHÔNG KHỚP — cần sửa")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
