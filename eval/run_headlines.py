"""How well does the model do on bare headlines? A second set of Wikinews headlines, none of them in recent_news.jsonl.

    python -m eval.run_headlines                  # the 160 tuning headlines, and dev articles cut to 4 to 12 words
    python -m eval.run_headlines --split test     # the 240 held-out ones: run once per final model

Several models can be given to --model; the first one is the one the others are compared with.
Saves results/headlines-<split>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.run_recent import score
from textclf import data
from textclf.predictor import OnnxClassifier

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("headline", "headline_and_lead")

# Held-out headlines filed under a topic that a reader of our four topics wouldn't pick. Listed before any model was run
# on them, and kept in the main score; the score without them is reported next to it.
DOUBTFUL_LABELS = (
    "Supreme Court of the United States contemplates same-sex marriage",
    "Hidden treasure worth billions of dollars discovered in Indian temple",
    "Texas continues to suffer record-breaking drought",
    "USDA says mad cow disease found in cow in California",
    "Facebook founder Mark Zuckerberg marries girlfriend Priscilla Chan",
    "Several episodes of 'Orange is the New Black' released prematurely by hacker",
    "Wikinews Shorts: May 5, 2012",
    "After visa snags, all-girl Afghan team honored for 'courageous achievement' at international robotics competition",
)


def answers(clf: OnnxClassifier, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ps = {"headline": clf.predict([r["title"]])[0],  # one at a time, as /predict does
              "headline_and_lead": clf.predict([f"{r['title']} {r['lead']}"])[0]}
        out.append({"title": r["title"], "url": r["url"], "label": r["label"],
                    **{k: {"answer": p.label, "confidence": p.confidence, "right": p.label == r["label"],
                           "warned": p.warning is not None} for k, p in ps.items()}})
    return out


def difference(old: list[dict], new: list[dict], key: str, topics: list[str]) -> dict:
    """Macro accuracy of new minus old on the same articles, with a 95% interval (articles resampled within topics)."""
    gains = [np.array([int(b[key]["right"]) - int(a[key]["right"])
                       for a, b in zip(old, new, strict=True) if a["label"] == t]) for t in topics]
    rng = np.random.default_rng(0)
    samples = [np.mean([rng.choice(g, len(g)).mean() for g in gains]) for _ in range(5000)]
    every = np.concatenate(gains)
    return {"macro_accuracy": round(float(np.mean([g.mean() for g in gains])), 4),
            "interval_95": [round(float(q), 4) for q in np.quantile(samples, [0.025, 0.975])],
            "fixed": int((every > 0).sum()), "broken": int((every < 0).sum())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("tuning", "test"), default="tuning")
    parser.add_argument("--model", nargs="+", default=["minilm-onnx"], help="folders under models/")
    args = parser.parse_args(argv)
    lines = (ROOT / "eval" / "headlines.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [r for r in map(json.loads, lines) if r["split"] == args.split]

    result: dict = {"split": args.split, "from": min(r["date"] for r in rows), "to": max(r["date"] for r in rows),
                    "models": {}}
    first = None
    for name in args.model:
        clf = OnnxClassifier(ROOT / "models" / name)
        found = answers(clf, rows)
        entry = {k: score(found, k, clf.labels) for k in KEYS}
        if args.split == "test":
            clear = [r for r in found if r["title"] not in DOUBTFUL_LABELS]
            entry["without_doubtful_labels"] = {k: score(clear, k, clf.labels) for k in KEYS}
        if args.split == "tuning":
            dev = data.load("dev")
            short = clf.logits(data.first_words(dev.text.tolist(), seed=0)).argmax(axis=1)
            entry["dev_first_words_accuracy"] = round(float((short == dev.label.to_numpy()).mean()), 4)
        if first is None:
            first = found
        else:
            entry["against_first"] = {k: difference(first, found, k, clf.labels) for k in KEYS}
        print(name, json.dumps(entry, indent=1))
        result["models"][name] = {**entry, "answers": found}
    out = ROOT / "results" / f"headlines-{args.split}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
