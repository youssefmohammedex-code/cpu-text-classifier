"""AG News: news headlines + first sentence, 4 topics.

The splits are fixed so every model is compared on the same data:

- train: 20,000 articles from AG News' training set, 5,000 per topic (a CPU can fine-tune on this in minutes).
- train_full: every other training article that isn't in dev, and whose text isn't in dev or test (about 118,000).
- train_wikinews: train plus newer articles from Wikinews, each with and without its first sentence (optional).
- train_full_wikinews: train_full plus the same Wikinews articles (optional).
- dev:   2,000 other training articles, 500 per topic. Every choice (epochs, learning rate) is made on dev.
- test:  the official 7,600-article test set, held out: each final model is scored on it once.
"""

from __future__ import annotations

import html
import json
import random
import re
import sys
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


def all_but(full_train: pd.DataFrame, *held_out: pd.DataFrame) -> pd.DataFrame:
    """The training articles whose text isn't in any held-out split, each text once."""
    seen = set().union(*(set(df.text) for df in held_out))
    return full_train[~full_train.text.isin(seen)].drop_duplicates("text").reset_index(drop=True)


def first_words(texts: list[str], seed: int, low: int = 4, high: int = 12) -> list[str]:
    """The first 4 to 12 words of each text, roughly its headline: AG News doesn't mark where the headline ends."""
    rng = random.Random(seed)
    return [" ".join(t.split()[:rng.randint(low, high)]) for t in texts]


def batch_order(lengths: list[int], size: int, seed: int, chunk: int = 50) -> list[list[int]]:
    """Random batches of texts of similar length, so little work goes into padding.

    The texts are shuffled and cut into chunks of `chunk` batches; each chunk is sorted by length and cut into batches,
    and the batches are shuffled. The same seed always gives the same batches.
    """
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), size * chunk):
        part = sorted(order[start:start + size * chunk], key=lambda i: lengths[i])
        batches += [part[i:i + size] for i in range(0, len(part), size)]
    rng.shuffle(batches)
    return batches


def download() -> None:
    """Fetch AG News from Hugging Face and save the splits as Parquet files in data/."""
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
    train_full = all_but(frames["train"], splits.dev, splits.test)
    train_full.to_parquet(DATA_DIR / "train_full.parquet", index=False)
    print(f"train_full: {len(train_full):,} rows")


def with_wikinews(train: pd.DataFrame, articles: list[dict]) -> pd.DataFrame:
    """train plus every Wikinews article twice: headline and first sentence (AG News' form), and headline alone."""
    rows = [{"text": clean(text), "label": LABELS.index(a["label"])}
            for a in articles for text in (f"{a['title']} {a['lead']}", a["title"])]
    both = pd.concat([train, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("text")
    return both.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def add_wikinews() -> None:
    """Needs data/wikinews.jsonl, from eval/collect_training.py."""
    lines = (DATA_DIR / "wikinews.jsonl").read_text(encoding="utf-8").splitlines()
    for name in ("train", "train_full"):
        both = with_wikinews(load(name), [json.loads(line) for line in lines])
        both.to_parquet(DATA_DIR / f"{name}_wikinews.parquet", index=False)
        print(f"{name}_wikinews: {len(both):,} rows")


def load(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m textclf.data` first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    add_wikinews() if sys.argv[1:] == ["--wikinews"] else download()
