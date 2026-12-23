"""Does the classifier warn about texts that aren't English news, and only about those? Is its confidence honest?

    python -m eval.run_unusual                    # tuning texts and dev articles
    python -m eval.run_unusual --split test       # held-out texts and the test articles: run once, at the end

Saves results/unusual-<split>.json with every text's answer.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from textclf import data
from textclf.calibrate import calibration_error
from textclf.predictor import OnnxClassifier, softmax

ROOT = Path(__file__).resolve().parent.parent
BANDS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)


def bands(probs: np.ndarray, y: np.ndarray) -> list[dict]:
    confidence, right = probs.max(axis=1), probs.argmax(axis=1) == y
    rows = []
    for low, high in zip(BANDS, BANDS[1:], strict=False):
        k = (confidence >= low) & (confidence < high)
        if k.any():
            rows.append({"from": low, "to": min(high, 1.0), "n": int(k.sum()),
                         "mean_confidence": round(float(confidence[k].mean()), 4),
                         "accuracy": round(float(right[k].mean()), 4)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("tuning", "test"), default="tuning")
    parser.add_argument("--model", default="minilm-onnx", help="folder under models/")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="folder for the results")
    args = parser.parse_args(argv)
    clf = OnnxClassifier(ROOT / "models" / args.model)
    if clf.check is None:
        raise SystemExit("newscheck.npz is missing: run `python -m textclf.calibrate` first")

    lines = (ROOT / "eval" / "unusual_texts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [r for r in map(json.loads, lines) if r["split"] == args.split]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        p = clf.predict([r["text"]])[0]  # one at a time, as /predict does
        r.update(answer=p.label, confidence=p.confidence, warned=p.warning is not None)
        by_kind[r["kind"]].append(r["warned"])
    headlines = [r for r in rows if r["news"]]

    news = data.load("dev" if args.split == "tuning" else "test")
    y = news.label.to_numpy()
    logits, _ = clf.forward(news.text.tolist())
    before, after = softmax(logits), softmax(logits / clf.check.temperature)
    doubted = np.array([p.warning is not None for p in clf.predict(news.text.tolist())])
    right = after.argmax(axis=1) == y

    result = {
        "split": args.split,
        "not_news_warned": [sum(r["warned"] for r in rows if not r["news"]), len(rows) - len(headlines)],
        "headlines_warned": [sum(r["warned"] for r in headlines), len(headlines)],
        "headlines_right": [sum(r["answer"] == r["label"] for r in headlines), len(headlines)],
        "warned_by_kind": {k: [sum(v), len(v)] for k, v in by_kind.items()},
        "articles": len(news),
        "articles_warned": int(doubted.sum()),
        "accuracy": round(float(right.mean()), 4),
        "accuracy_where_warned": round(float(right[doubted].mean()), 4) if doubted.any() else None,
        "calibration_error": {"before": round(calibration_error(before, y), 4),
                              "after": round(calibration_error(after, y), 4)},
        "confidence_bands": {"before": bands(before, y), "after": bands(after, y)},
        "texts": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"unusual-{args.split}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "texts"}, indent=1))
    for r in rows:
        if r["warned"] == r["news"] or (r["news"] and r["answer"] != r["label"]):
            print(f"{'doubted' if r['warned'] else 'missed ' if not r['news'] else 'wrong  '} {r['kind']:14} "
                  f"{r['answer']:8} {r['confidence']:.2f}  {ascii(r['text'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
