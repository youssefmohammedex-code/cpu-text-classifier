// Works out the answers for the demo's ready headlines, so that visitors don't wait for the model to see them.
// Run by scripts/build_web.py. It uses the same code and model as the page.
import {readFileSync, writeFileSync} from "node:fs";
import * as ort from "onnxruntime-web/wasm";
import {Classifier} from "./classifier.js";

const EACH = 6; // the newest held-out headlines of every topic, whether the model gets them right or not
// The page opens with this one, chosen because a single word decides it. It isn't counted among the others.
const FIRST = {title: "Kenya's Brigid Kosgei sets new world record at Chicago Marathon", label: "Sports", url: "https://en.wikinews.org/?curid=2880972"};
const site = name => new URL(`../site/${name}`, import.meta.url);

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = readFileSync(site("ort-wasm-simd-threaded.wasm"));
const config = JSON.parse(readFileSync(site("config.json"), "utf8"));
const centers = new Float32Array(new Uint8Array(readFileSync(site("centers.bin"))).buffer);
const model = await Classifier.load(ort, new Uint8Array(readFileSync(site("model.onnx"))), config, centers);

const round = x => Math.round(x * 1e4) / 1e4;
const short = ({label, confidence, scores, warning}) => ({
  label, confidence: round(confidence), warning: warning !== null,
  scores: Object.fromEntries(Object.entries(scores).map(([topic, share]) => [topic, round(share)])),
});

const heldOut = readFileSync(new URL("../eval/headlines.jsonl", import.meta.url), "utf8").trim().split("\n")
  .map(line => JSON.parse(line)).filter(one => one.split === "test").sort((a, b) => b.date.localeCompare(a.date));
async function work({title, label, url}) {
  const text = title.replaceAll("''", ""); // Wikinews's mark for italics
  const answer = await model.predict(text), words = [];
  for (const {start, end, weight} of await model.weigh(text, answer.label)) {
    words.push({start, end, weight: round(weight), without: short(await model.predict(text.slice(0, start) + text.slice(end)))});
  }
  return {text, filed: label, url, answer: short(answer), words};
}

const headlines = [];
for (const topic of config.labels) {
  for (const one of heldOut.filter(one => one.label === topic).slice(0, EACH)) headlines.push(await work(one));
}
writeFileSync(site("headlines.json"), JSON.stringify({first: await work(FIRST), headlines}));
console.log(`${headlines.filter(h => h.answer.label === h.filed).length} of the ${headlines.length} ready headlines are right`);
