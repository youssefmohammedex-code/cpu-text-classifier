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


def test_padding_does_not_change_the_fp32_model():
    from textclf.predictor import OnnxClassifier

    fp32 = OnnxClassifier(MODEL, "model.onnx") if (MODEL / "model.onnx").exists() else None
    if fp32 is None:
        pytest.skip("fp32 model not exported (it isn't committed)")
    texts = [t for t, _ in OBVIOUS]
    assert np.allclose(fp32.logits(texts), np.vstack([fp32.logits([t]) for t in texts]), atol=1e-4)


def test_batch_gives_the_same_answers_as_one_at_a_time(clf):
    # Dynamic int8 quantization picks one activation scale per batch, so the logits move slightly with the
    # other texts in the batch (up to about 0.05). The predicted topic must not.
    texts = [t for t, _ in OBVIOUS]
    batched = clf.logits(texts)
    single = np.vstack([clf.logits([t]) for t in texts])
    assert (batched.argmax(1) == single.argmax(1)).all()
    assert np.abs(batched - single).max() < 0.2


def test_sorted_batching_keeps_the_input_order():
    from textclf.predictor import OnnxClassifier

    if not (MODEL / "model.onnx").exists():
        pytest.skip("fp32 model not exported (it isn't committed)")
    fp32 = OnnxClassifier(MODEL, "model.onnx")
    texts = [t for t, _ in OBVIOUS] * 3  # 24 texts of mixed lengths, in batches of 5
    assert np.allclose(fp32.logits(texts, batch_size=5), np.vstack([fp32.logits([t]) for t in texts]), atol=1e-4)


def test_sorted_batching_keeps_labels_in_order(clf):
    texts = [t for t, _ in OBVIOUS] * 3
    assert [p.label for p in clf.predict(texts)] == [label for _, label in OBVIOUS] * 3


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
