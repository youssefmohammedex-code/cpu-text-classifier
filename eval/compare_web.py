"""Does the browser demo give the same answers as the Python version?

    python scripts/build_web.py
    pip install playwright                    # drives the Microsoft Edge already on Windows
    python -m eval.compare_web                # writes results/web.json

Three checks: the same tokens for every text we have, the same answers in a real browser, and how long it takes there.
"""

from __future__ import annotations

import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from textclf import data
from textclf.predictor import OnnxClassifier, log_odds

ROOT = Path(__file__).resolve().parent.parent
ARTICLES, EXPLAINED = 500, 40

LOAD = """async () => {
    const ort = await import('./ort.js'), {Classifier} = await import('./classifier.js');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {wasm: new URL('./ort-wasm-simd-threaded.wasm', location.href).href};
    const get = async name => (await fetch(name)).arrayBuffer();
    const config = await (await fetch('config.json')).json();
    const files = [new Uint8Array(await get('model.onnx')), new Float32Array(await get('centers.bin'))];
    const start = performance.now();
    window.clf = await Classifier.load(ort, files[0], config, files[1]);
    return performance.now() - start;
}"""
TOKENS = "texts => texts.map(t => clf.tokenizer.encode(t).ids)"
PREDICT = """async texts => {
    const out = [];
    for (const text of texts) {
        const start = performance.now(), p = await clf.predict(text);
        out.push({...p, ms: performance.now() - start});
    }
    return out;
}"""
WEIGH = """async pairs => {
    const out = [];
    for (const [text, label] of pairs) {
        const start = performance.now(), words = await clf.weigh(text, label);
        out.push({words, ms: performance.now() - start});
    }
    return out;
}"""


class Quiet(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may differ

    def log_message(self, *args) -> None:
        pass


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines()]


def main() -> int:
    clf = OnnxClassifier(ROOT / "models" / "minilm-onnx")
    test = data.load("test")
    recent = [f"{r['title']} {r['lead']}" for r in read("recent_news.jsonl")]
    unusual = [r["text"] for r in read("unusual_texts.jsonl")]
    chosen = test.sample(ARTICLES, random_state=0)
    groups = {"ag_news_test": chosen.text.tolist(), "recent_news": recent, "unusual_texts": unusual}

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "site")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page()
        # A bare page on the same address: the demo's own worker must not compete for the CPU.
        page.goto(f"http://127.0.0.1:{server.server_port}/config.json")
        load_ms = page.evaluate(LOAD)
        everything = test.text.tolist() + recent + unusual
        ids = page.evaluate(TOKENS, everything)
        web = {name: page.evaluate(PREDICT, texts) for name, texts in groups.items()}
        explained = groups["ag_news_test"][:EXPLAINED]
        python_words = [clf.explain(t) for t in explained]
        web_words = page.evaluate(WEIGH, [[t, p.label] for t, (p, _) in zip(explained, python_words, strict=True)])
        browser_name = f"Edge {browser.version}"
        browser.close()
    server.shutdown()

    different = [t for t, a, e in zip(everything, ids, clf.tokenizer.encode_batch(everything), strict=True) if a != e.ids]
    result = {"browser": browser_name, "start_ms": round(load_ms),
              "tokens": {"texts": len(everything), "different": len(different)}, "answers": {}}
    for name, texts in groups.items():
        python = [clf.predict([t])[0] for t in texts]
        gap = np.array([abs(a.confidence - b["scores"][a.label]) for a, b in zip(python, web[name], strict=True)])
        result["answers"][name] = {
            "texts": len(texts),
            "same_topic": sum(a.label == b["label"] for a, b in zip(python, web[name], strict=True)),
            "same_warning": sum((a.warning is None) == (b["warning"] is None)
                                for a, b in zip(python, web[name], strict=True)),
            "confidence_gap_mean": round(float(gap.mean()), 4), "confidence_gap_max": round(float(gap.max()), 4)}
    names = np.array(clf.labels)[chosen.label.to_numpy()]
    result["accuracy_on_ag_news_sample"] = {
        "python": round(float(np.mean([clf.predict([t])[0].label == y
                                       for t, y in zip(chosen.text, names, strict=True)])), 4),
        "browser": round(float(np.mean([b["label"] == y
                                        for b, y in zip(web["ag_news_test"], names, strict=True)])), 4)}
    same_words = [[w.word for w in a] == [w["word"] for w in b["words"]]
                  for (_, a), b in zip(python_words, web_words, strict=True)]
    same_top = [max(a, key=lambda w: w.weight).start == max(b["words"], key=lambda w: w["weight"])["start"]
                for (_, a), b in zip(python_words, web_words, strict=True)]
    result["words"] = {"texts": EXPLAINED, "same_words": sum(same_words), "same_heaviest_word": sum(same_top)}
    # How much of that is only int8's batch dependence? Python itself, in batches of 8 (as in the browser) and of 32.
    batch_8 = []
    for text, (p, words) in zip(explained, python_words, strict=True):
        part = clf.read_part(text)
        logits = clf.logits([part] + [part[:w.start] + part[w.end:] for w in words], batch_size=8)
        weights = -log_odds(logits, clf.labels.index(p.label))[1:]
        batch_8.append(max(words, key=lambda w: w.weight).start == words[int(weights.argmax())].start)
    result["words"]["same_heaviest_word_python_batch_8"] = sum(batch_8)
    result["words"]["weight_correlation"] = round(float(np.corrcoef(
        [w.weight for _, a in python_words for w in a], [w["weight"] for b in web_words for w in b["words"]])[0, 1]), 3)
    ms = [b["ms"] for b in web["ag_news_test"]]
    result["latency_ms"] = {"predict_p50": round(float(np.median(ms)), 1),
                            "predict_p95": round(float(np.quantile(ms, 0.95)), 1),
                            "words_p50": round(float(np.median([b["ms"] for b in web_words])))}
    (ROOT / "results" / "web.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    for text in different[:10]:
        print("different tokens:", ascii(text[:150]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
