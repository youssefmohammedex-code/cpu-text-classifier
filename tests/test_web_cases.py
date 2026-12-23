"""tests/fixtures/web_cases.json holds the Python version's answers; web/classifier.test.js holds the browser to them.

This test keeps the file true. After a new model or tokenizer: python -m tests.test_web_cases
"""

import json
from pathlib import Path

import pytest

from textclf.predictor import OnnxClassifier

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "fixtures" / "web_cases.json"
TEXTS = [
    "Technology giant Microsoft completes acquisition of GitHub",
    "The striker scored twice as United beat City 3-1 in the derby.",
    "The central bank raised interest rates for the third time this year.",
    "Rebels attacked a government convoy near the capital, killing twelve soldiers.",
    "I love my cat, she sleeps all day.",
    "فاز الأهلي على الزمالك في مباراة القمة",
    "  Türkiye's   striker 😀 scored\ntwice, 3-1.\t(Reuters) ",
    "Café in São Paulo: naïve résumé, Straße, ΟΔΟΣ, İstanbul",
    "東京で新しい駅 opened; カタカナ and 한국어",
    "soft\u00adhyphen zero\u200bwidth non\u00a0breaking \ufeffmark bell\x07 page\x0cbreak combining e\u0301",
    "tokens such as [MASK] and [SEP] or [mask] in the text",
    "x" * 101 + " " + "y" * 100 + " $100m +5% ~3 `code` a^b <tag> “quotes” — dash…",
    "goal " * 200,
    "?!",
]


def answers(clf: OnnxClassifier) -> list[dict]:
    out = []
    for text in TEXTS:
        p = clf.predict([text])[0]
        out.append({"text": text, "ids": clf.tokenizer.encode(text).ids, "read": clf.read_part(text), "label": p.label,
                    "confidence": p.confidence, "warned": p.warning is not None})
    return out


def test_the_file_holds_what_python_answers():
    saved = json.loads(CASES.read_text(encoding="utf-8"))
    now = answers(OnnxClassifier(ROOT / "models" / "minilm-onnx"))
    for a, b in zip(saved, now, strict=True):
        assert a["confidence"] == pytest.approx(b["confidence"], abs=0.1)  # int8 kernels differ between CPUs
        assert {**a, "confidence": 0} == {**b, "confidence": 0}


if __name__ == "__main__":
    cases = answers(OnnxClassifier(ROOT / "models" / "minilm-onnx"))
    CASES.write_text(json.dumps(cases, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(*((c["label"], c["confidence"], c["warned"], len(c["ids"])) for c in cases), sep="\n")
