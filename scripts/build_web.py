"""Put the browser demo together in site/, from web/, the served model and ONNX Runtime Web.

    cd web && npm ci && cd ..
    python scripts/build_web.py
    python -m http.server 8080 --directory site      # then open http://127.0.0.1:8080
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "minilm-onnx"
RUNTIME = ROOT / "web" / "node_modules" / "onnxruntime-web"
FONT = ROOT / "web" / "node_modules" / "@fontsource-variable" / "archivo"
SITE = ROOT / "site"


def main() -> int:
    SITE.mkdir(exist_ok=True)
    for name in ("index.html", "style.css", "page.js", "worker.js", "classifier.js", "shared.png"):
        shutil.copy(ROOT / "web" / name, SITE / name)
    shutil.copy(RUNTIME / "dist" / "ort.wasm.bundle.min.mjs", SITE / "ort.js")  # some servers don't know .mjs
    shutil.copy(RUNTIME / "dist" / "ort-wasm-simd-threaded.wasm", SITE / "ort-wasm-simd-threaded.wasm")

    for part in ("latin", "latin-ext"):
        shutil.copy(FONT / "files" / f"archivo-{part}-wdth-normal.woff2", SITE / f"archivo-{part}.woff2")
    shutil.copy(FONT / "LICENSE", SITE / "archivo-LICENSE.txt")

    with np.load(MODEL / "newscheck.npz") as check:
        # The patch makes the last hidden layer an output of the model; see OnnxClassifier in textclf/predictor.py.
        model = (MODEL / "model.int8.onnx").read_bytes() + check["graph_patch"].tobytes()
        (SITE / "model.onnx").write_bytes(model)
        (SITE / "centers.bin").write_bytes(check["centers"].astype("<f4").tobytes())
        config = {"threshold": float(check["threshold"]), "temperature": float(check["temperature"]),
                  "output": str(check["output"]), "modelSize": len(model)}
    vocab = json.loads((MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    config["labels"] = json.loads((MODEL / "labels.json").read_text())
    config["vocab"] = sorted(vocab, key=vocab.get)
    (SITE / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    (SITE / ".nojekyll").touch()
    subprocess.run(["node", "web/answers.js"], cwd=ROOT, check=True)  # headlines.json
    print(f"site/: {sum(f.stat().st_size for f in SITE.iterdir()) / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
