// Holds the browser version to the Python version's answers (tests/fixtures/web_cases.json).
//   python scripts/build_web.py && cd web && npm test
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test, {before} from "node:test";
import * as ort from "onnxruntime-web/wasm";
import {Classifier, logOdds, mostlyLatin, softmax} from "./classifier.js";

const site = name => readFileSync(new URL(`../site/${name}`, import.meta.url));
const cases = JSON.parse(readFileSync(new URL("../tests/fixtures/web_cases.json", import.meta.url), "utf8"));
let clf;

before(async () => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = site("ort-wasm-simd-threaded.wasm");
  const centers = new Float32Array(new Uint8Array(site("centers.bin")).buffer);
  clf = await Classifier.load(ort, new Uint8Array(site("model.onnx")), JSON.parse(site("config.json")), centers);
});

test("the same tokens as Python", () => {
  for (const {text, ids, read} of cases) {
    const encoded = clf.tokenizer.encode(text);
    assert.deepEqual(encoded.ids, ids, text);
    assert.equal(text.slice(0, encoded.end), read);
  }
});

test("the same topics and warnings as Python, and close confidence", async () => {
  for (const {text, label, confidence, warned} of cases) {
    const p = await clf.predict(text);
    // A near tie may fall either way: int8 results differ a little between processors.
    if (confidence > 0.6) assert.equal(p.label, label, text);
    assert.ok(Math.abs(p.scores[label] - confidence) < 0.1, `${text}: ${p.scores[label]} instead of ${confidence}`);
    assert.equal(p.warning !== null, warned, text);
  }
});

test("the heaviest word makes sense, and progress reaches 1", async () => {
  const shares = [], text = "Technology giant Microsoft completes acquisition of GitHub";
  const words = await clf.weigh(text, "Sci/Tech", share => shares.push(share));
  assert.deepEqual(words.map(w => w.word), text.split(" "));
  assert.equal(words.reduce((a, b) => (b.weight > a.weight ? b : a)).word, "GitHub");
  assert.ok(words.every(w => text.slice(w.start, w.end) === w.word));
  assert.equal(shares.at(-1), 1);
});

test("the small functions", () => {
  const p = softmax([2, 1, -1, 0]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-12);
  assert.ok(Math.abs(logOdds([2, 1, -1, 0], 0) - Math.log(p[0] / (1 - p[0]))) < 1e-9);
  assert.equal(mostlyLatin("Türkiye'de seçim"), true);
  assert.equal(mostlyLatin("12345 ?!"), true);
  assert.equal(mostlyLatin("Правительство"), false);
});
