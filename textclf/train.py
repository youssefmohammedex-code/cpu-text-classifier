"""Fine-tune a small pretrained transformer on the CPU.

    python -m textclf.train                       # MiniLM-L6, 2 epochs, scores dev after each
    python -m textclf.train --epochs 3 --lr 1e-4

A plain PyTorch loop: dynamic padding (each batch is padded only to its longest text), linear warm-up and decay,
and the checkpoint with the best dev accuracy is kept in models/<name>/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from textclf import data
from textclf.data import LABELS
from textclf.metrics import scores

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
BASE = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 128


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(texts: list[str], labels: list[int] | None, tokenizer, size: int, shuffle: bool, seed: int = 0):
    order = list(range(len(texts)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        enc = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[j] for j in idx])
        yield enc


@torch.inference_mode()
def predict(model, tokenizer, texts: list[str], size: int = 64) -> list[int]:
    model.eval()
    out: list[int] = []
    for enc in batches(texts, None, tokenizer, size, shuffle=False):
        out.extend(model(**enc).logits.argmax(-1).tolist())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=BASE, help="Hugging Face model to start from")
    parser.add_argument("--name", default="minilm", help="folder under models/ to save to")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-size", type=int, default=None, help="use only the first N training rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=os.cpu_count() // 2 or 1, help="physical cores")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    train, dev = data.load("train"), data.load("dev")
    if args.train_size:
        train = train.sample(n=args.train_size, random_state=args.seed)
    texts, labels = train.text.tolist(), train.label.tolist()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)})
    steps_per_epoch = math.ceil(len(texts) / args.batch_size)
    total = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    out_dir = MODEL_DIR / args.name
    print(f"{args.base}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{len(texts):,} texts, {total} steps, {args.threads} threads", flush=True)

    history, best, start = [], -1.0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(batches(texts, labels, tokenizer, args.batch_size, True, args.seed + epoch), 1):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {running / 50:.4f} "
                      f"{time.perf_counter() - start:.0f}s", flush=True)
                running = 0.0
        s = scores(dev.label, predict(model, tokenizer, dev.text.tolist()))
        elapsed = time.perf_counter() - start
        history.append({"epoch": epoch, "dev_accuracy": s["accuracy"], "dev_macro_f1": s["macro_f1"],
                        "minutes": round(elapsed / 60, 1)})
        print(f"epoch {epoch}: dev accuracy {s['accuracy']:.4f} macro-F1 {s['macro_f1']:.4f} "
              f"({elapsed / 60:.1f} min)", flush=True)
        if s["accuracy"] > best:
            best = s["accuracy"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    (out_dir / "training.json").write_text(json.dumps({**vars(args), "history": history, "best_dev": best},
                                                      indent=2))
    print(f"Best dev accuracy {best:.4f}, saved {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
