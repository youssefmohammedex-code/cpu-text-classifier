"""Inference with ONNX Runtime and the `tokenizers` library only: no PyTorch, no transformers.

This is what the API serves, so its Docker image stays small. A model folder holds:

    model.onnx or model.int8.onnx   the exported network
    tokenizer.json                  the fast tokenizer, saved by transformers
    labels.json                     topic names, in output order
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_LEN = 128


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxClassifier:
    def __init__(self, model_dir: str | Path, file: str = "model.int8.onnx", threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.labels: list[str] = json.loads((model_dir / "labels.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_LEN)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]") or 0)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / file), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def logits(self, texts: list[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encs], dtype=np.int64),
        }
        return self.session.run(["logits"], {k: v for k, v in feed.items() if k in self.inputs})[0]

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        probs = softmax(self.logits(texts))
        return [Prediction(self.labels[int(p.argmax())], round(float(p.max()), 4),
                           {label: round(float(v), 4) for label, v in zip(self.labels, p, strict=True)})
                for p in probs]
