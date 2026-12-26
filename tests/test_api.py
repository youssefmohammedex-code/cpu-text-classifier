import pytest
from fastapi.testclient import TestClient

from api.main import MAX_BATCH, MAX_CHARS, app, get_classifier
from textclf.predictor import Prediction


class FakeClassifier:
    labels = ["World", "Sports", "Business", "Sci/Tech"]

    def __init__(self):
        self.calls: list[list[str]] = []

    def predict(self, texts):
        self.calls.append(texts)
        return [Prediction("Sports" if "goal" in t else "World", 0.9,
                           {"World": 0.05, "Sports": 0.9, "Business": 0.03, "Sci/Tech": 0.02}) for t in texts]


@pytest.fixture
def fake():
    clf = FakeClassifier()
    app.dependency_overrides[get_classifier] = lambda: clf
    yield clf
    app.dependency_overrides.clear()


@pytest.fixture
def client(fake):
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "labels": FakeClassifier.labels}


def test_predict(client, fake):
    r = client.post("/predict", json={"text": "A late goal wins the cup"})
    assert r.status_code == 200
    assert r.json()["label"] == "Sports"
    assert set(r.json()["scores"]) == set(FakeClassifier.labels)
    assert fake.calls == [["A late goal wins the cup"]]


def test_batch_keeps_order(client):
    r = client.post("/predict/batch", json={"texts": ["goal!", "election", "another goal"]})
    assert r.status_code == 200
    assert [p["label"] for p in r.json()["predictions"]] == ["Sports", "World", "Sports"]
    assert r.json()["latency_ms"] >= 0


@pytest.mark.parametrize("body", [
    {}, {"text": ""}, {"text": "   "}, {"text": 42}, {"text": "x" * (MAX_CHARS + 1)},
])
def test_predict_rejects_bad_input(client, fake, body):
    assert client.post("/predict", json=body).status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize("raw", [b'{"text": "\\ud83d"}', b'{"text": NaN}', b'{"text": '])
@pytest.mark.parametrize("path", ["/predict", "/explain"])
def test_input_that_cannot_be_repeated_is_rejected_not_a_crash(client, fake, path, raw):
    r = client.post(path, content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["msg"]
    assert fake.calls == []


@pytest.mark.parametrize("texts", [[], ["ok", ""], ["x"] * (MAX_BATCH + 1)])
def test_batch_rejects_bad_input(client, fake, texts):
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422
    assert fake.calls == []


def test_openapi_lists_the_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/predict", "/explain", "/predict/batch"} <= set(paths)
