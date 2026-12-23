"""HTTP API for the news-topic classifier.

    uvicorn api.main:app --port 8000

Settings come from environment variables:
    MODEL_DIR    folder with the exported model (default models/minilm-onnx)
    MODEL_FILE   model.int8.onnx (default) or model.onnx
    THREADS      ONNX Runtime threads (default: ONNX Runtime decides)
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from textclf.predictor import OnnxClassifier, Prediction

ROOT = Path(__file__).resolve().parent.parent
MAX_CHARS = 5_000
MAX_BATCH = 64

Text = Annotated[str, Field(min_length=1, max_length=MAX_CHARS, pattern=r"\S")]


class PredictRequest(BaseModel):
    text: Text = Field(examples=["Apple shares rose 4% after the company reported record iPhone sales."])


class BatchRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    warning: str | None = Field(None, description="Set when the text does not look like English news")


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]
    model: str
    latency_ms: float


def to_response(p: Prediction) -> PredictResponse:
    return PredictResponse(label=p.label, confidence=p.confidence, scores=p.scores, warning=p.warning)


@lru_cache(maxsize=1)
def get_classifier() -> OnnxClassifier:
    threads = os.environ.get("THREADS")
    return OnnxClassifier(Path(os.environ.get("MODEL_DIR", ROOT / "models" / "minilm-onnx")),
                          os.environ.get("MODEL_FILE", "model.int8.onnx"), threads=int(threads) if threads else None)


Classifier = Annotated[OnnxClassifier, Depends(get_classifier)]

app = FastAPI(title="News topic classifier",
              description="Classifies English news text as World, Sports, Business or Sci/Tech. "
                          "MiniLM fine-tuned on AG News, served with ONNX Runtime on the CPU.",
              version="1.0.0")


@app.get("/health")
def health(clf: Classifier) -> dict:
    return {"status": "ok", "labels": clf.labels}


@app.post("/predict")
def predict(request: PredictRequest, clf: Classifier) -> PredictResponse:
    p = clf.predict([request.text])[0]
    return to_response(p)


@app.post("/predict/batch")
def predict_batch(request: BatchRequest, clf: Classifier) -> BatchResponse:
    start = time.perf_counter()
    preds = clf.predict(request.texts)
    return BatchResponse(predictions=[to_response(p) for p in preds],
                         model=os.environ.get("MODEL_FILE", "model.int8.onnx"),
                         latency_ms=round((time.perf_counter() - start) * 1000, 2))
