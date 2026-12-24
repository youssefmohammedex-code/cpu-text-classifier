"""Build newscheck.npz: honest confidence, and a check for texts that aren't English news.

    python -m textclf.calibrate               # about 2 minutes; run after textclf.export

- temperature: the logits are divided by it before the softmax. Fitted on dev (lowest negative log-likelihood).
  It never changes which topic wins, only how sure the model says it is.
- centers: 256 k-means centers of the mean hidden states of 10,000 training articles.
- threshold: a text less similar than this to every center is doubted. Set so that 2% of dev articles are.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from textclf import data
from textclf.predictor import OnnxClassifier, softmax

MODELS = Path(__file__).resolve().parent.parent / "models"
CENTERS = 256
TRAIN_TEXTS = 10_000
DOUBTED_NEWS = 0.02


def nll(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    p = softmax(logits / temperature)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    grid = np.arange(0.5, 5.0, 0.01)
    return round(float(grid[np.argmin([nll(logits, y, t) for t in grid])]), 2)


def calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy, over equal-sized bins."""
    confidence, right = probs.max(axis=1), probs.argmax(axis=1) == y
    parts = np.array_split(np.argsort(confidence, kind="stable"), bins)
    return float(sum(len(i) * abs(confidence[i].mean() - right[i].mean()) for i in parts if len(i)) / len(y))


def hidden_output(model_path: Path) -> tuple[str, bytes]:
    """The last hidden layer's name, and the bytes that make it an output when appended to the model file."""
    import onnx

    graph = onnx.load(str(model_path)).graph
    name = next(n.input[0] for n in graph.node if n.op_type == "Gather" and "pooler" in n.name)
    patch = onnx.ModelProto()
    patch.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return name, patch.SerializeToString()


def save(path: Path, centers: np.ndarray, threshold: float, temperature: float, output: str, patch: bytes) -> None:
    np.savez(path, centers=centers.astype(np.float16), threshold=threshold, temperature=temperature,
             output=output, graph_patch=np.frombuffer(patch, dtype=np.uint8))


def main(argv: list[str] | None = None) -> int:
    from sklearn.cluster import MiniBatchKMeans

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="minilm-onnx", help="folder under models/")
    parser.add_argument("--data", default="train", help="the training set the model saw, for the centers")
    args = parser.parse_args(argv)
    model_dir = MODELS / args.model
    path = model_dir / "newscheck.npz"
    output, patch = hidden_output(model_dir / "model.int8.onnx")
    save(path, np.zeros((1, 384)), 0.0, 1.0, output, patch)  # placeholder, so the classifier returns hidden states
    clf = OnnxClassifier(model_dir)
    train, dev = data.load(args.data), data.load("dev")

    _, hidden = clf.forward(train.text.tolist()[:TRAIN_TEXTS])
    hidden /= np.linalg.norm(hidden, axis=1, keepdims=True)
    centers = MiniBatchKMeans(CENTERS, random_state=0, n_init=3, batch_size=2048).fit(hidden).cluster_centers_
    clf.check.centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    logits, hidden = clf.forward(dev.text.tolist())
    y = dev.label.to_numpy()
    temperature = fit_temperature(logits, y)
    threshold = float(np.quantile(clf.check.similarity(hidden), DOUBTED_NEWS))
    save(path, clf.check.centers, threshold, temperature, output, patch)
    print(f"temperature {temperature}, threshold {threshold:.4f}")
    print(f"dev calibration error {calibration_error(softmax(logits), y):.4f} -> "
          f"{calibration_error(softmax(logits / temperature), y):.4f}")
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
