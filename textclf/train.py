"""Fine-tune a small pretrained transformer on the CPU.

    python -m textclf.train                       # MiniLM-L6, 2 epochs, scores dev after each
    python -m textclf.train --epochs 3 --lr 1e-4
    python -m textclf.train --data train_full --name minilm-full        # hours; run it again to continue
    python -m textclf.train --short-copies --name minilm-short          # also learn from headlines alone

A plain PyTorch loop: each batch holds texts of similar length and is padded only to its longest one, linear warm-up
and decay, and the model with the best dev accuracy is kept in models/<name>/. Progress is saved in
models/<name>/resume.pt every --save-every steps; the same command continues from there, with the same result as a run
that was never interrupted.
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


def save_atomically(state: dict, path: Path) -> None:
    """A crash while writing leaves the previous file in place."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


@torch.inference_mode()
def predict(model, tokenizer, texts: list[str], size: int = 64) -> list[int]:
    model.eval()
    out: list[int] = []
    for start in range(0, len(texts), size):
        enc = tokenizer(texts[start:start + size], padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt")
        out.extend(model(**enc).logits.argmax(-1).tolist())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=BASE, help="Hugging Face model to start from")
    parser.add_argument("--name", default="minilm", help="folder under models/ to save to")
    parser.add_argument("--data", choices=("train", "train_full", "train_wikinews", "train_full_wikinews"), default="train")
    parser.add_argument("--short-copies", action="store_true",
                        help="add a copy of every article cut to its first 4 to 12 words, cut anew each epoch")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-size", type=int, default=None, help="use only the first N training rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=os.cpu_count() // 2 or 1, help="physical cores")
    parser.add_argument("--save-every", type=int, default=200, help="steps between saves of the progress")
    parser.add_argument("--stop-after", type=int, default=None, help="save and stop after this many steps in total")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    train, dev = data.load(args.data), data.load("dev")
    if args.train_size:
        train = train.sample(n=args.train_size, random_state=args.seed)
    texts, labels = train.text.tolist(), train.label.tolist()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)})
    full = tokenizer(texts, truncation=True, max_length=MAX_LEN)["input_ids"]
    if args.short_copies:
        labels = labels * 2
    steps_per_epoch = math.ceil(len(labels) / args.batch_size)
    total = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    out_dir = MODEL_DIR / args.name
    print(f"{args.base}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{len(labels):,} texts, {total} steps, {args.threads} threads", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    resume = out_dir / "resume.pt"
    settings = {k: v for k, v in vars(args).items() if k not in ("threads", "save_every", "stop_after")}
    history, best, before, done = [], -1.0, 0.0, 0  # before: seconds spent in earlier runs; done: steps
    if resume.exists():
        state = torch.load(resume, weights_only=True)
        if state["settings"] != settings:
            raise SystemExit(f"{resume} is from a run with other settings: {state['settings']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        history, best, before, done = state["history"], state["best"], state["seconds"], state["done"]
        print(f"continuing after step {done} of {total}", flush=True)
    start = time.perf_counter() - before

    def save_progress() -> None:
        save_atomically({"settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "schedule": schedule.state_dict(), "rng": torch.get_rng_state(), "history": history,
                         "best": best, "seconds": time.perf_counter() - start, "done": done}, resume)

    for epoch in range(done // steps_per_epoch + 1, args.epochs + 1):
        model.train()
        running = 0.0
        encoded = full
        if args.short_copies:
            encoded = full + tokenizer(data.first_words(texts, args.seed + epoch))["input_ids"]
        lengths = [len(ids) for ids in encoded]
        order = data.batch_order(lengths, args.batch_size, args.seed + epoch)
        for step, idx in enumerate(order, 1):
            if (epoch - 1) * steps_per_epoch + step <= done:
                continue  # done before the interruption
            batch = tokenizer.pad({"input_ids": [encoded[i] for i in idx]}, return_tensors="pt")
            loss = model(**batch, labels=torch.tensor([labels[i] for i in idx])).loss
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
            done += 1
            if step < steps_per_epoch and (done % args.save_every == 0 or done == args.stop_after):
                save_progress()
            if done == args.stop_after:
                print(f"stopped after step {done}")
                return 0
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
        save_progress()

    (out_dir / "training.json").write_text(json.dumps({**vars(args), "history": history, "best_dev": best},
                                                      indent=2))
    print(f"Best dev accuracy {best:.4f}, saved {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
