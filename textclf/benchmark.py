"""Compare every model variant on the same texts: accuracy, size on disk, latency and throughput.

    python -m textclf.benchmark                       # dev split, all CPU threads
    python -m textclf.benchmark --threads 1           # one thread, like a small cloud instance
    python -m textclf.benchmark --split test          # the held-out test set: run once, at the end

Latency is one text at a time (what an API request sees): median and 95th percentile over --latency-n texts,
after a warm-up. Throughput is texts per second when scoring the whole split in batches of 32.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from textclf import data
from textclf.metrics import scores

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

Predict = Callable[[list[str]], list[int]]


def tfidf() -> tuple[Predict, int]:
    import joblib

    path = MODEL_DIR / "tfidf.joblib"
    model = joblib.load(path)
    return (lambda texts: model.predict(texts).tolist()), path.stat().st_size


def torch_model(quantized: bool) -> tuple[Predict, int]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    src = MODEL_DIR / "minilm"
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    tokenizer = AutoTokenizer.from_pretrained(src)
    if quantized:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        size = buffer.tell()
    else:
        size = (src / "model.safetensors").stat().st_size

    @torch.inference_mode()
    def predict(texts: list[str]) -> list[int]:
        enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        return model(**enc).logits.argmax(-1).tolist()

    return predict, size


def onnx_model(file: str, threads: int) -> tuple[Predict, int]:
    from textclf.predictor import OnnxClassifier

    folder = MODEL_DIR / "minilm-onnx"
    clf = OnnxClassifier(folder, file, threads=threads)
    return (lambda texts: clf.logits(texts).argmax(-1).tolist()), (folder / file).stat().st_size


def measure(name: str, load: Callable[[], tuple[Predict, int]], texts: list[str], labels: list[int],
            latency_n: int, batch: int = 32, lengths: list[int] | None = None) -> dict:
    predict, size = load()
    for t in texts[:10]:  # warm-up
        predict([t])
    times = []
    for t in texts[:latency_n]:
        start = time.perf_counter()
        predict([t])
        times.append((time.perf_counter() - start) * 1000)
    # With lengths (MiniLM token counts), batches hold texts of similar length, so less padding. Sorting by
    # characters instead gained less (200 against 251 texts/s for ONNX int8 on dev).
    order = sorted(range(len(texts)), key=lambda i: lengths[i]) if lengths else list(range(len(texts)))
    start = time.perf_counter()
    preds = [0] * len(texts)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        for j, p in zip(idx, predict([texts[k] for k in idx]), strict=True):
            preds[j] = p
    seconds = time.perf_counter() - start
    s = scores(labels, preds)
    row = {"model": name, "accuracy": round(s["accuracy"], 4), "macro_f1": round(s["macro_f1"], 4),
           "size_mb": round(size / 1e6, 1), "latency_p50_ms": round(statistics.median(times), 2),
           "latency_p95_ms": round(float(np.percentile(times, 95)), 2),
           "texts_per_s": round(len(texts) / seconds, 1), "f1": s["f1"], "confusion": s["confusion"],
           "predictions": preds}
    print(f"{name:<22} acc {row['accuracy']:.4f}  {row['size_mb']:>6.1f} MB  p50 {row['latency_p50_ms']:>6.2f} ms  "
          f"p95 {row['latency_p95_ms']:>6.2f} ms  {row['texts_per_s']:>7.1f} texts/s", flush=True)
    return row


VARIANTS = ("tfidf", "pytorch-fp32", "pytorch-int8", "onnx-fp32", "onnx-int8")


def table(rows: list[dict]) -> str:
    lines = ["| Model | Accuracy | Macro-F1 | Size (MB) | Latency p50 (ms) | p95 (ms) | Texts/s (batch 32) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | {r['size_mb']} | "
                     f"{r['latency_p50_ms']} | {r['latency_p95_ms']} | {r['texts_per_s']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--threads", type=int, default=os.cpu_count() // 2 or 1)
    parser.add_argument("--latency-n", type=int, default=300)
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--sorted", action="store_true", help="batch texts of similar length together")
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    df = data.load(args.split)
    texts, labels = df.text.tolist(), df.label.tolist()
    loaders = {"tfidf": tfidf, "pytorch-fp32": lambda: torch_model(False), "pytorch-int8": lambda: torch_model(True),
               "onnx-fp32": lambda: onnx_model("model.onnx", args.threads),
               "onnx-int8": lambda: onnx_model("model.int8.onnx", args.threads)}
    print(f"{args.split}: {len(texts):,} texts, {args.threads} thread(s)", flush=True)
    lengths = None
    if args.sorted:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(MODEL_DIR / "minilm-onnx" / "tokenizer.json"))
        tok.no_padding()  # the saved tokenizer pads every text to the same length, which would hide the lengths
        tok.enable_truncation(128)
        lengths = [len(e.ids) for e in tok.encode_batch(texts)]
    rows = [measure(name, loaders[name], texts, labels, args.latency_n, lengths=lengths) for name in args.only]

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"benchmark-{args.split}-{args.threads}t{'-sorted' if args.sorted else ''}.json"
    out.write_text(json.dumps({"split": args.split, "threads": args.threads, "n": len(texts), "sorted": args.sorted,
                               "cpu": "AMD Ryzen 7 4750U (8 cores), 16 GB RAM, Windows 11", "rows": rows},
                              indent=1))
    print("\n" + table(rows) + f"\n\nSaved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
