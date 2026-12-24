import numpy as np
import pandas as pd
import pytest

from textclf.data import (
    DEV_PER_LABEL,
    TRAIN_PER_LABEL,
    all_but,
    batch_order,
    clean,
    first_words,
    sample_splits,
    with_wikinews,
)
from textclf.metrics import confusion, scores
from textclf.predictor import softmax


@pytest.mark.parametrize("raw, expected", [
    ("the world #39;s first", "the world's first"),
    ("saying  quot;thousands quot; of", 'saying "thousands" of'),
    ("AT&amp;T cuts jobs", "AT&T cuts jobs"),
    ("Oil hits \\$50   a barrel", "Oil hits $50 a barrel"),
])
def test_clean(raw, expected):
    assert clean(raw) == expected


def fake_train(per_label: int = TRAIN_PER_LABEL + DEV_PER_LABEL + 50) -> pd.DataFrame:
    rows = [{"text": f"text {label}-{i}", "label": label} for label in range(4) for i in range(per_label)]
    return pd.DataFrame(rows)


def test_splits_are_balanced_disjoint_and_repeatable():
    full = fake_train()
    a = sample_splits(full, full.head(10))
    b = sample_splits(full, full.head(10))
    assert a.train.label.value_counts().tolist() == [TRAIN_PER_LABEL] * 4
    assert a.dev.label.value_counts().tolist() == [DEV_PER_LABEL] * 4
    assert not set(a.train.text) & set(a.dev.text)
    assert a.train.equals(b.train) and a.dev.equals(b.dev)


def test_all_but_leaves_out_held_out_texts_and_repeats():
    full = pd.DataFrame({"text": ["a", "b", "b", "c", "d"], "label": [0, 1, 1, 2, 3]})
    left = all_but(full, full[full.text == "a"], pd.DataFrame({"text": ["d", "z"]}))
    assert left.text.tolist() == ["b", "c"] and left.label.tolist() == [1, 2]


def test_batch_order_uses_every_text_once_and_saves_padding():
    lengths = np.random.default_rng(0).integers(5, 128, 1003).tolist()
    order = batch_order(lengths, 32, seed=1)
    assert sorted(i for batch in order for i in batch) == list(range(1003))
    assert len(order) == 32 and max(map(len, order)) == 32
    assert order == batch_order(lengths, 32, seed=1) != batch_order(lengths, 32, seed=2)
    padded = sum(len(b) * max(lengths[i] for i in b) for b in order)
    assert padded < 1.05 * sum(lengths)


def test_confusion_and_scores():
    y_true = [0, 0, 1, 1, 2, 3]
    y_pred = [0, 1, 1, 1, 2, 2]
    m = confusion(y_true, y_pred)
    assert m[0, 1] == 1 and m[3, 2] == 1 and m.sum() == 6
    s = scores(y_true, y_pred)
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["f1"]["Sci/Tech"] == 0.0  # never predicted
    assert s["f1"]["Sports"] == pytest.approx(0.8)


def test_perfect_scores():
    s = scores([0, 1, 2, 3], [0, 1, 2, 3])
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0


def test_softmax_rows_sum_to_one_and_survive_large_logits():
    p = softmax(np.array([[1000.0, 0.0, -1000.0, 5.0], [0.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0].argmax() == 0 and np.allclose(p[1], 0.25)


def test_first_words_keeps_the_start_and_is_repeatable():
    texts = [" ".join(f"w{i}" for i in range(n)) for n in (1, 4, 40, 40, 40, 40)]
    cut = first_words(texts, seed=1)
    assert cut == first_words(texts, seed=1) != first_words(texts, seed=2)
    assert cut[:2] == texts[:2]
    assert all(t.startswith(c) and 4 <= len(c.split()) <= 12 for t, c in zip(texts[1:], cut[1:], strict=True))


def test_with_wikinews_adds_each_article_with_and_without_its_first_sentence():
    train = pd.DataFrame({"text": ["old news"], "label": [0]})
    both = with_wikinews(train, [{"label": "Sci/Tech", "title": "Probe lands", "lead": "A probe landed on Mars."}])
    assert set(zip(both.text, both.label, strict=True)) == {
        ("old news", 0), ("Probe lands A probe landed on Mars.", 3), ("Probe lands", 3)}
