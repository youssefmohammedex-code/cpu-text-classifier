"""Draw docs/tradeoff.png from a saved benchmark: accuracy against single-text latency, sized by file size.

    python -m textclf.plot results/benchmark-test-8t.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"tfidf": "#8c8c8c", "pytorch-fp32": "#2a6fdb", "pytorch-int8": "#7aa6ec",
          "onnx-fp32": "#d9480f", "onnx-int8": "#f08c00"}
# The three neural points sit close together: put some labels below their point instead of beside it.
OFFSETS = {"onnx-fp32": (0, -30), "pytorch-fp32": (0, 14), "pytorch-int8": (0, -30), "onnx-int8": (0, 14)}


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else ROOT / "results" / "benchmark-dev-8t.json"
    bench = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    for r in bench["rows"]:
        ax.scatter(r["latency_p50_ms"], r["accuracy"] * 100, s=40 + r["size_mb"] * 6, color=COLORS[r["model"]],
                   alpha=0.85, edgecolor="white", linewidth=1, zorder=3)
        ax.annotate(f"{r['model']}\n{r['size_mb']:g} MB", (r["latency_p50_ms"], r["accuracy"] * 100),
                    textcoords="offset points", xytext=OFFSETS.get(r["model"], (9, -4)), fontsize=8,
                    color="#333333", ha="center" if r["model"] in OFFSETS else "left")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Latency for one text, median (ms, log scale)")
    ax.set_ylabel(f"Accuracy on {bench['split']} (%)")
    ax.set_title(f"Accuracy against speed: {bench['n']:,} AG News texts, {bench['threads']} CPU thread(s)",
                 fontsize=10, loc="left")
    ax.grid(True, which="both", color="#e6e6e6", linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    accs = [r["accuracy"] * 100 for r in bench["rows"]]
    ax.set_ylim(min(accs) - 0.3, max(accs) + 0.5)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax * 3)  # room for the labels
    fig.tight_layout()
    out = ROOT / "docs" / "tradeoff.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
