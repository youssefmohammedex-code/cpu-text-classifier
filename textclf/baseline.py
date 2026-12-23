"""Baseline: TF-IDF word and bigram features with logistic regression.

    python -m textclf.baseline            # fit on train, score on dev
    python -m textclf.baseline --test     # score the saved model on the held-out test set
    python -m textclf.baseline --data train_full      # the same, on all 117,835 articles
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from textclf import data
from textclf.metrics import scores

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
PATHS = {"train": MODEL_DIR / "tfidf.joblib", "train_full": MODEL_DIR / "tfidf-full.joblib"}


def build(c: float = 10.0) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(alpha=1.0 / c, max_iter=2000),  # alpha = 1/C, the old regularization strength
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the saved model on the held-out test set")
    parser.add_argument("--c", type=float, nargs="+", default=[1.0, 3.0, 10.0, 30.0],
                        help="regularization strengths to try on dev")
    parser.add_argument("--data", choices=tuple(PATHS), default="train")
    args = parser.parse_args(argv)
    path = PATHS[args.data]

    if args.test:
        model = joblib.load(path)
        test = data.load("test")
        result = scores(test.label, model.predict(test.text))
        print(json.dumps({k: v for k, v in result.items() if k != "confusion"}, indent=2))
        return 0

    train, dev = data.load(args.data), data.load("dev")
    best = None
    for c in args.c:
        start = time.perf_counter()
        model = build(c).fit(train.text, train.label)
        s = scores(dev.label, model.predict(dev.text))
        print(f"C={c:<5} dev accuracy {s['accuracy']:.4f}  macro-F1 {s['macro_f1']:.4f}  "
              f"fit {time.perf_counter() - start:.1f}s")
        if best is None or s["accuracy"] > best[0]:
            best = (s["accuracy"], c, model)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best[2], path)
    print(f"Kept C={best[1]} (dev accuracy {best[0]:.4f}), saved {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
