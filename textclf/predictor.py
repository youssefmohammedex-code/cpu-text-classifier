"""Inference with ONNX Runtime and the `tokenizers` library only: no PyTorch, no transformers.

This is what the API serves, so its Docker image stays small. A model folder holds:

    model.onnx or model.int8.onnx   the exported network
    tokenizer.json                  the fast tokenizer, saved by transformers
    labels.json                     topic names, in output order
    newscheck.npz                   optional, from textclf.calibrate: honest confidence and the "is this news?" check
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_LEN = 128
NOT_NEWS = "This does not look like English news, so the topic may be meaningless."


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]
    warning: str | None = None


@dataclass(frozen=True)
class Word:
    """One word of a text (text[start:end]) and how much it pushed the model towards its answer.

    `weight` is how far the answer's log-odds fall when the word is removed. Below zero: it pushed towards another topic.
    """

    word: str
    start: int
    end: int
    weight: float


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_odds(logits: np.ndarray, label: int) -> np.ndarray:
    """log(p / (1 - p)) of one label for each row. Unlike p itself, it still moves when p is close to 1."""
    rest = np.delete(logits, label, axis=1)
    top = rest.max(axis=1)
    return logits[:, label] - top - np.log(np.exp(rest - top[:, None]).sum(axis=1))


def mostly_latin(text: str) -> bool:
    """False if most letters are from another alphabet (Arabic, Cyrillic, Chinese...). True without any letters."""
    letters = [ch for ch in text if ch.isalpha()]
    latin = sum(ch < "\u0250" for ch in letters)  # Basic Latin to Latin Extended-B
    return latin * 2 >= len(letters)


class NewsCheck:
    """How close is a text to real news? Its mean hidden state is compared with 256 typical ones.

    The centers are k-means centers of training articles. A text whose closest center is less similar than
    `threshold` (cosine) is doubted.
    """

    def __init__(self, path: str | Path):
        with np.load(path) as f:
            self.centers = f["centers"].astype(np.float32)
            self.threshold = float(f["threshold"])
            self.temperature = float(f["temperature"])
            self.output = str(f["output"])  # name of the hidden-state tensor in the ONNX graph
            self.graph_patch = f["graph_patch"].tobytes()

    def similarity(self, hidden: np.ndarray) -> np.ndarray:
        unit = hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
        return (unit @ self.centers.T).max(axis=1)


class OnnxClassifier:
    def __init__(self, model_dir: str | Path, file: str = "model.int8.onnx", threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.labels: list[str] = json.loads((model_dir / "labels.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_LEN)
        self.tokenizer.no_padding()  # padding is done per batch in logits()
        self.pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        check = model_dir / "newscheck.npz"
        self.check = NewsCheck(check) if check.exists() else None
        # The check reads the last hidden layer, which the model file doesn't list as an output. Protobuf merges
        # concatenated messages, so appending a small one that names the output is enough: no second model file.
        model = (model_dir / file).read_bytes() + self.check.graph_patch if self.check else str(model_dir / file)
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _run(self, encs: list) -> tuple[np.ndarray, np.ndarray | None]:
        """Logits, and with a news check also each text's hidden state averaged over its tokens."""
        width = max(len(e.ids) for e in encs)
        feed = {name: np.full((len(encs), width), self.pad_id if name == "input_ids" else 0, dtype=np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")}
        for row, e in enumerate(encs):
            feed["input_ids"][row, :len(e.ids)] = e.ids
            feed["attention_mask"][row, :len(e.ids)] = e.attention_mask
            feed["token_type_ids"][row, :len(e.ids)] = e.type_ids
        feed = {k: v for k, v in feed.items() if k in self.inputs}
        if self.check is None:
            return self.session.run(["logits"], feed)[0], None
        logits, hidden = self.session.run(["logits", self.check.output], feed)
        mask = feed["attention_mask"][..., None]
        return logits, (hidden * mask).sum(axis=1) / mask.sum(axis=1)

    def logits(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Logits in the order of `texts`."""
        return self.forward(texts, batch_size)[0]

    def forward(self, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray | None]:
        """Logits and mean hidden states (None without a news check), in the order of `texts`.

        Texts are sorted by length and run in batches of `batch_size`, so short texts aren't padded to the
        length of a long one: on dev this doubles the texts per second (README, "Sorting texts by length").
        """
        encs = self.tokenizer.encode_batch(texts)
        order = sorted(range(len(encs)), key=lambda i: len(encs[i].ids))
        out = np.empty((len(encs), len(self.labels)), dtype=np.float32)
        states = np.empty((len(encs), self.check.centers.shape[1]), dtype=np.float32) if self.check else None
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            out[idx], hidden = self._run([encs[i] for i in idx])
            if states is not None:
                states[idx] = hidden
        return out, states

    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        logits, hidden = self.forward(texts)
        if self.check is None:
            probs, is_news = softmax(logits), [True] * len(texts)
        else:
            probs = softmax(logits / self.check.temperature)
            close = self.check.similarity(hidden) >= self.check.threshold
            is_news = [bool(c) and mostly_latin(t) for c, t in zip(close, texts, strict=True)]
        return [Prediction(self.labels[int(p.argmax())], round(float(p.max()), 4),
                           {label: round(float(v), 4) for label, v in zip(self.labels, p, strict=True)},
                           None if news else NOT_NEWS)
                for p, news in zip(probs, is_news, strict=True)]

    def read_part(self, text: str) -> str:
        """The start of the text that fits in MAX_LEN tokens: all the model reads."""
        return text[:max((end for _, end in self.tokenizer.encode(text).offsets), default=0)]

    def explain(self, text: str) -> tuple[Prediction, list[Word]]:
        """The prediction, and the weight of every word the model read, in text order.

        Each word is left out in turn and the text is scored again, so this costs one inference per word.
        """
        prediction = self.predict([text])[0]
        read = self.read_part(text)
        spans = [m.span() for m in re.finditer(r"\S+", read)]
        logits = self.logits([read] + [read[:start] + read[end:] for start, end in spans])
        odds = log_odds(logits / (self.check.temperature if self.check else 1.0), self.labels.index(prediction.label))
        return prediction, [Word(read[start:end], start, end, round(float(odds[0] - without), 3))
                            for (start, end), without in zip(spans, odds[1:], strict=True)]
