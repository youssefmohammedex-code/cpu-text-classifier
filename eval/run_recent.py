"""How well does a model trained on 2004-era news do on news from 2018 to 2026?

    python -m eval.run_recent                 # writes results/recent.json

The main number is macro accuracy (the average of the four topics' accuracies, since Business has fewer articles) on
headline + first sentence, the form the model was trained on. Headlines alone are scored too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from textclf.predictor import OnnxClassifier

ROOT = Path(__file__).resolve().parent.parent

# Filed by the editors under a topic that a reader of our four topics wouldn't pick. Listed from the headlines before
# the model was run, and kept in the main score; the score without them is reported next to it.
DOUBTFUL_LABELS = (
    "Explosion occurs near railway offices in Athens, Greece",
    "England: Staffordshire town celebrates LGBTQ+ pride despite funding issues",
    "Shooting injures three at Kennywood amusement park in Pennsylvania, US",
    "Three injured in drive-by shooting at Six Flags amusement park",
    "New Zealand court overturns Whakaari Management Limited conviction",
    "West Midlands, UK Metro stops open at Pipers Row, Wolverhampton Railway Station",
    "Prosecutors charge man with attempted assassination of former US President Donald Trump",
)


def score(rows: list[dict], key: str, topics: list[str]) -> dict:
    by_topic = {t: [r[key]["right"] for r in rows if r["label"] == t] for t in topics}
    right = np.array([r[key]["right"] for r in rows])
    warned = np.array([r[key]["warned"] for r in rows])
    rng = np.random.default_rng(0)  # 95% interval: resample the articles within each topic
    samples = [np.mean([rng.choice(v, len(v)).mean() for v in by_topic.values()]) for _ in range(5000)]
    return {
        "articles": len(rows),
        "macro_accuracy": round(float(np.mean([np.mean(v) for v in by_topic.values()])), 4),
        "macro_accuracy_95": [round(float(q), 4) for q in np.quantile(samples, [0.025, 0.975])],
        "accuracy": round(float(right.mean()), 4),
        "right_by_topic": {t: [int(sum(v)), len(v)] for t, v in by_topic.items()},
        "mean_confidence": round(float(np.mean([r[key]["confidence"] for r in rows])), 4),
        "warned": int(warned.sum()),
        "right_where_warned": int(right[warned].sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="minilm-onnx", help="folder under models/")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="folder for the results")
    args = parser.parse_args(argv)
    clf = OnnxClassifier(ROOT / "models" / args.model)
    lines = (ROOT / "eval" / "recent_news.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    missing = set(DOUBTFUL_LABELS) - {r["title"] for r in rows}
    if missing:
        raise SystemExit(f"not in the data: {missing}")
    for r in rows:
        for key, text in (("headline_and_lead", f"{r['title']} {r['lead']}"), ("headline", r["title"])):
            p = clf.predict([text])[0]  # one at a time, as /predict does
            r[key] = {"answer": p.label, "confidence": p.confidence, "right": p.label == r["label"],
                      "warned": p.warning is not None}

    keys = ("headline_and_lead", "headline")
    clear = [r for r in rows if r["title"] not in DOUBTFUL_LABELS]
    result = {
        "from": min(r["date"] for r in rows), "to": max(r["date"] for r in rows),
        **{k: score(rows, k, clf.labels) for k in keys},
        "without_doubtful_labels": {k: score(clear, k, clf.labels) for k in keys},
        "articles": [{k: v for k, v in r.items() if k != "lead"} for r in rows],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "recent.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "articles"}, indent=1))
    for r in rows:
        p = r["headline_and_lead"]
        if not p["right"]:
            print(f"{r['label']:8} -> {p['answer']:8} {p['confidence']:.2f} {'warned' if p['warned'] else '      '} "
                  f"{r['date'][:4]} {ascii(r['title'][:110])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
