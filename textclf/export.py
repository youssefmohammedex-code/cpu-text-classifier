"""Export the fine-tuned model to ONNX, then quantize its weights to 8-bit integers.

    python -m textclf.export                  # models/minilm -> models/minilm-onnx/

Writes model.onnx (32-bit floats), model.int8.onnx (dynamic int8 quantization: weights stored as int8,
activations quantized on the fly), tokenizer.json and labels.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from textclf.data import LABELS

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def export(src: Path, dst: Path, opset: int = 17) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    tokenizer = AutoTokenizer.from_pretrained(src)
    dst.mkdir(parents=True, exist_ok=True)
    sample = tokenizer(["An example headline", "A second, somewhat longer example headline"],
                       padding=True, return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    axes = {name: {0: "batch", 1: "sequence"} for name in names}
    axes["logits"] = {0: "batch"}
    with torch.inference_mode():
        torch.onnx.export(model, tuple(sample[n] for n in names), str(dst / "model.onnx"), input_names=names,
                          output_names=["logits"], dynamic_axes=axes, opset_version=opset, dynamo=False)
    tokenizer.backend_tokenizer.save(str(dst / "tokenizer.json"))
    (dst / "labels.json").write_text(json.dumps(list(LABELS)))
    shutil.copy(src / "config.json", dst / "config.json")


def quantize(dst: Path, per_channel: bool = False) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # per_channel: one scale per output channel, and unsigned weights. Of six settings compared on dev, this one
    # stayed closest to the 32-bit model. The served model was made before that, with the default.
    quantize_dynamic(str(dst / "model.onnx"), str(dst / "model.int8.onnx"), per_channel=per_channel,
                     weight_type=QuantType.QUInt8 if per_channel else QuantType.QInt8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default=str(MODEL_DIR / "minilm"))
    parser.add_argument("--dst", default=str(MODEL_DIR / "minilm-onnx"))
    parser.add_argument("--per-channel", action="store_true", help="int8 weights closer to fp32 (see quantize)")
    args = parser.parse_args(argv)
    src, dst = Path(args.src), Path(args.dst)
    export(src, dst)
    quantize(dst, args.per_channel)
    for f in ("model.onnx", "model.int8.onnx"):
        print(f"{f}: {(dst / f).stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
