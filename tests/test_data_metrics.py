import numpy as np
import pandas as pd
import pytest

from textclf.data import DEV_PER_LABEL, TRAIN_PER_LABEL, clean, sample_splits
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
