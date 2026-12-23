"""The "is this English news?" warning and the corrected confidence."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_classifier
from textclf.calibrate import calibration_error, fit_temperature
from textclf.predictor import NOT_NEWS, OnnxClassifier, mostly_latin, softmax

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "minilm-onnx"
TEXTS = [json.loads(line) for line in
         (ROOT / "eval" / "unusual_texts.jsonl").read_text(encoding="utf-8").splitlines()]
NEWS = "Rebels attacked a government convoy near the capital, killing twelve soldiers."
NOT = "I love my cat, she sleeps all day."


@pytest.fixture(scope="module")
def clf():
    return OnnxClassifier(MODEL)


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """The same model without newscheck.npz, as it was served before."""
    folder = tmp_path_factory.mktemp("plain")
    for name in ("model.int8.onnx", "tokenizer.json", "labels.json"):
        shutil.copy(MODEL / name, folder / name)
    return OnnxClassifier(folder)


@pytest.mark.parametrize("text, expected", [
    ("Oil prices rise", True), ("Türkiye'de seçim sonuçları açıklandı", True), ("12345 ?!", True),
    ("فاز الأهلي على الزمالك", False), ("Правительство объявило", False), ("東京で新しい駅", False),
    ("Sony ソニー", True),
])
def test_mostly_latin(text, expected):
    assert mostly_latin(text) is expected


def test_warns_about_odd_text_and_not_about_news(clf):
    news, odd = clf.predict([NEWS, NOT])
    assert news.warning is None
    assert odd.warning == NOT_NEWS


def test_other_alphabets_are_always_warned_about(clf):
    assert clf.predict(["فاز الأهلي على الزمالك في مباراة القمة"])[0].warning == NOT_NEWS


def test_the_check_never_changes_the_topic(clf, plain):
    texts = [t["text"] for t in TEXTS if t["split"] == "tuning"]
    assert np.array_equal(clf.logits(texts), plain.logits(texts))
    assert [p.label for p in clf.predict(texts)] == [p.label for p in plain.predict(texts)]


def test_without_the_file_there_is_no_warning(plain):
    assert plain.check is None
    assert plain.predict([NOT])[0].warning is None


def test_confidence_is_lower_than_before(clf, plain):
    assert clf.check.temperature > 1
    assert clf.predict([NEWS])[0].confidence < plain.predict([NEWS])[0].confidence


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=2, size=(20_000, 4))
    y = np.array([rng.choice(4, p=p) for p in softmax(logits)])
    assert fit_temperature(logits * 2, y) == pytest.approx(2, abs=0.1)
    assert calibration_error(softmax(logits), y) < calibration_error(softmax(logits * 2), y)


def test_text_sets_do_not_overlap():
    split = {s: {t["text"].lower() for t in TEXTS if t["split"] == s} for s in ("tuning", "test")}
    assert len(split["tuning"]) == 56 and len(split["test"]) == 80
    assert not split["tuning"] & split["test"]


def test_api_returns_the_warning():
    app.dependency_overrides.clear()
    get_classifier.cache_clear()
    client = TestClient(app)
    assert client.post("/predict", json={"text": NEWS}).json()["warning"] is None
    assert client.post("/predict", json={"text": NOT}).json()["warning"] == NOT_NEWS
    batch = client.post("/predict/batch", json={"texts": [NOT, NEWS]}).json()["predictions"]
    assert [p["warning"] for p in batch] == [NOT_NEWS, None]
