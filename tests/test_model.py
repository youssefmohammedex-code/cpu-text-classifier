"""Tests on the real, committed int8 model. Skipped if it hasn't been exported yet."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_classifier
from textclf.data import LABELS

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "minilm-onnx"
SAMPLE = Path(__file__).resolve().parent / "fixtures" / "dev_sample.jsonl"

pytestmark = pytest.mark.skipif(not (MODEL / "model.int8.onnx").exists(), reason="model not exported")

OBVIOUS = [
    ("The striker scored twice as United beat City 3-1 in the derby.", "Sports"),
    ("Serena Williams advanced to the Wimbledon quarterfinals on Tuesday.", "Sports"),
    ("Shares of the retailer fell 8% after quarterly profit missed analyst forecasts.", "Business"),
    ("The central bank raised interest rates by a quarter point to fight inflation.", "Business"),
    ("Microsoft released a security patch for a flaw in Windows that let hackers take control of PCs.", "Sci/Tech"),
    ("NASA's rover found new evidence of ancient water on Mars.", "Sci/Tech"),
    ("Rebels attacked a government convoy near the capital, killing twelve soldiers.", "World"),
    ("The prime minister called an early election after losing a vote in parliament.", "World"),
]


@pytest.fixture(scope="module")
def clf():
    from textclf.predictor import OnnxClassifier

    return OnnxClassifier(MODEL)


def test_labels_match_training(clf):
    assert clf.labels == list(LABELS)


@pytest.mark.parametrize("text, label", OBVIOUS)
def test_obvious_headlines(clf, text, label):
    assert clf.predict([text])[0].label == label


def test_batch_gives_the_same_answers_as_one_at_a_time(clf):
    texts = [t for t, _ in OBVIOUS]
    batched = clf.logits(texts)
    single = np.vstack([clf.logits([t]) for t in texts])
    assert np.allclose(batched, single, atol=1e-3)  # padding must not change the result


def test_scores_are_probabilities(clf):
    p = clf.predict(["Stocks rallied on Wall Street."])[0]
    assert sum(p.scores.values()) == pytest.approx(1.0, abs=1e-3)
    assert p.confidence == max(p.scores.values())


def test_very_long_text_is_truncated_not_rejected(clf):
    assert clf.predict(["The match went to extra time. " * 400])[0].label == "Sports"


@pytest.mark.skipif(not SAMPLE.exists(), reason="no dev sample")
def test_accuracy_on_a_dev_sample(clf):
    rows = [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    preds = [p.label for p in clf.predict([r["text"] for r in rows])]
    accuracy = np.mean([p == LABELS[r["label"]] for p, r in zip(preds, rows, strict=True)])
    assert accuracy >= 0.88, accuracy


def test_api_with_the_real_model():
    app.dependency_overrides.clear()
    get_classifier.cache_clear()
    client = TestClient(app)
    r = client.post("/predict", json={"text": OBVIOUS[0][0]})
    assert r.status_code == 200 and r.json()["label"] == "Sports"
    assert client.get("/health").json()["labels"] == list(LABELS)
