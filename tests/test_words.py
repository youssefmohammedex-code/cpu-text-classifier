"""Which words drove the answer: the explanation, the endpoint and the page."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_classifier
from textclf.predictor import OnnxClassifier, log_odds, softmax

MODEL = Path(__file__).resolve().parent.parent / "models" / "minilm-onnx"


@pytest.fixture(scope="module")
def clf():
    return OnnxClassifier(MODEL)


@pytest.fixture
def client(clf):
    app.dependency_overrides[get_classifier] = lambda: clf
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_log_odds():
    logits = np.array([[2.0, 1.0, -1.0, 0.0], [30.0, 0.0, 0.0, 0.0]])
    p = softmax(logits)[0, 0]
    odds = log_odds(logits, 0)
    assert odds[0] == pytest.approx(np.log(p / (1 - p)))
    assert odds[1] == pytest.approx(30 - np.log(3))  # finite although p rounds to 1


def test_the_heaviest_word_makes_sense(clf):
    prediction, words = clf.explain("Technology giant Microsoft completes acquisition of GitHub")
    assert prediction == clf.predict(["Technology giant Microsoft completes acquisition of GitHub"])[0]
    assert max(words, key=lambda w: w.weight).word == "GitHub"
    assert next(w for w in words if w.word == "acquisition").weight < 0  # that word says Business


def test_positions_point_into_the_text(clf):
    text = "  Türkiye's   striker 😀 scored\ntwice, 3-1. "
    words = clf.explain(text)[1]
    assert [w.word for w in words] == text.split()
    assert all(text[w.start:w.end] == w.word for w in words)


def test_only_words_the_model_read_are_weighed(clf):
    text = "goal " * 400
    words = clf.explain(text)[1]
    assert 100 < len(words) < 128
    assert clf.read_part("a short text") == "a short text"


@pytest.mark.parametrize("text", ["goal", "?!", "😀"])
def test_very_short_texts(clf, text):
    assert [w.word for w in clf.explain(text)[1]] == [text]


def test_explain_endpoint(client):
    r = client.post("/explain", json={"text": "Rebels attacked the capital"})
    assert r.status_code == 200
    assert r.json()["label"] == "World"
    assert [w["word"] for w in r.json()["words"]] == ["Rebels", "attacked", "the", "capital"]
    assert set(r.json()["words"][0]) == {"word", "start", "end", "weight"}
    assert client.post("/explain", json={"text": " "}).status_code == 422


def test_the_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "News topic classifier" in r.text
