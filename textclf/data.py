"""AG News: news headlines + first sentence, 4 topics.

The splits are fixed so every model is compared on the same data:

- train: 20,000 articles from AG News' training set, 5,000 per topic (a CPU can fine-tune on this in minutes).
- dev:   2,000 other training articles, 500 per topic. Every choice (epochs, learning rate) is made on dev.
- test:  the official 7,600-article test set, held out: each final model is scored on it once.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LABELS = ("World", "Sports", "Business", "Sci/Tech")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HF_NAME = "fancyzhx/ag_news"
TRAIN_PER_LABEL = 5_000
DEV_PER_LABEL = 500
SEED = 0


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame


def clean(text: str) -> str:
    """AG News text has broken HTML escapes (" #39;s" for "'s", " quot;" for a quote) and stray backslashes."""
    text = re.sub(r" ?#(\d+);", lambda m: chr(int(m.group(1))), text)
    text = re.sub(r" ?(&|\b)quot;", '"', text)
    text = html.unescape(text.replace("\\", " "))
    return " ".join(text.split())


def sample_splits(full_train: pd.DataFrame, test: pd.DataFrame) -> Splits:
    """Pick the balanced train and dev subsets. Deterministic: the same input always gives the same rows."""
    shuffled = full_train.sample(frac=1.0, random_state=SEED)
    per_label = shuffled.groupby("label", sort=True)
    train = per_label.head(TRAIN_PER_LABEL)
    rest = shuffled.drop(train.index)
    dev = rest.groupby("label", sort=True).head(DEV_PER_LABEL)
    return Splits(train.reset_index(drop=True), dev.reset_index(drop=True), test.reset_index(drop=True))


def download() -> None:
    """Fetch AG News from Hugging Face and save the three splits as Parquet files in data/."""
    from datasets import load_dataset

    ds = load_dataset(HF_NAME)
    frames = {}
    for name in ("train", "test"):
        df = ds[name].to_pandas()[["text", "label"]]
        df["text"] = df["text"].map(clean)
        frames[name] = df
    splits = sample_splits(frames["train"], frames["test"])
    DATA_DIR.mkdir(exist_ok=True)
    for name in ("train", "dev", "test"):
        getattr(splits, name).to_parquet(DATA_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(getattr(splits, name)):,} rows")


def load(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m textclf.data` first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    download()
