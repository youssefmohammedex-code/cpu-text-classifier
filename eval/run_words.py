"""Are the words that `explain` points at really the ones the model used?

    python -m eval.run_words                  # dev: compares ways to weigh words, about a minute
    python -m eval.run_words --split test     # the served way only, on other articles: run once, at the end

Two checks, each against words picked at random (from words of 4 letters or more, so not "the" and "of"):
- remove the 3 heaviest words: how often does the answer change?
- keep only the 5 heaviest words: how often does the answer stay the same?
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from textclf import data
from textclf.predictor import OnnxClassifier, log_odds

ROOT = Path(__file__).resolve().parent.parent
REMOVE, KEEP = 3, 5


def words_of(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def leave_out(clf: OnnxClassifier, text: str, rng: np.random.Generator) -> np.ndarray:
    """What the API does."""
    return np.array([w.weight for w in clf.explain(text)[1]])


def mask_out(clf: OnnxClassifier, text: str, rng: np.random.Generator) -> np.ndarray:
    """Like leave_out, but each word is replaced with the [MASK] token."""
    words = words_of(text)
    logits = clf.logits([text] + [" ".join(words[:i] + ["[MASK]"] + words[i + 1:]) for i in range(len(words))])
    odds = log_odds(logits, int(logits[0].argmax()))
    return odds[0] - odds[1:]


def random_halves(clf: OnnxClassifier, text: str, rng: np.random.Generator) -> np.ndarray:
    """Score twice as many texts as there are words, each with a random half of them; fit a ridge regression."""
    words = words_of(text)
    kept = rng.random((2 * len(words), len(words))) < 0.5
    logits = clf.logits([text] + [" ".join(w for w, k in zip(words, row, strict=True) if k) for row in kept])
    odds = log_odds(logits, int(logits[0].argmax()))[1:]
    x = kept - kept.mean(axis=0)
    return np.linalg.solve(x.T @ x + np.eye(len(words)), x.T @ (odds - odds.mean()))


def random_words(clf: OnnxClassifier, text: str, rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(words_of(text))) + np.array([sum(c.isalpha() for c in w) >= 4 for w in words_of(text)])


def score(clf: OnnxClassifier, method, texts: list[str]) -> dict:
    rng = np.random.default_rng(0)
    before = clf.logits(texts).argmax(axis=1)
    without, only, start = [], [], time.perf_counter()
    for text in texts:
        words = words_of(text)
        order = np.argsort(-method(clf, text, rng), kind="stable")
        without.append(" ".join(words[i] for i in sorted(order[REMOVE:])))
        only.append(" ".join(words[i] for i in sorted(order[:KEEP])))
    ms = (time.perf_counter() - start) / len(texts) * 1000
    return {"changed_without_top_3": round(float((clf.logits(without).argmax(axis=1) != before).mean()), 4),
            "same_with_only_top_5": round(float((clf.logits(only).argmax(axis=1) == before).mean()), 4),
            "ms_per_text": round(ms, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", default="minilm-onnx", help="folder under models/")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="folder for the results")
    args = parser.parse_args(argv)
    clf = OnnxClassifier(ROOT / "models" / args.model)
    n = 100 if args.split == "dev" else 400
    sample = data.load(args.split).text.sample(n, random_state=0)
    texts = [" ".join(words_of(clf.read_part(t))) for t in sample]
    methods = [leave_out, random_words] if args.split == "test" else [leave_out, mask_out, random_halves, random_words]
    result = {"split": args.split, "articles": n, "words_per_article": round(np.mean([len(words_of(t)) for t in texts])),
              "methods": {m.__name__: score(clf, m, texts) for m in methods}}
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"words-{args.split}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
