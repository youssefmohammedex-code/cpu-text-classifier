// Loads and runs the model away from the page's own thread, so the page never freezes.
import * as ort from "./ort.js";
import {Classifier} from "./classifier.js";

ort.env.wasm.numThreads = 1; // more need special headers that a static host can't send
ort.env.wasm.wasmPaths = {wasm: new URL("./ort-wasm-simd-threaded.wasm", import.meta.url).href};

async function download(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Could not download ${name} (${response.status})`);
  return response;
}

/** The model's bytes, reporting progress on the way. `size` comes from config.json: servers may not send it. */
async function downloadModel(size) {
  const reader = (await download("model.onnx")).body.getReader(), bytes = new Uint8Array(size);
  let at = 0;
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    bytes.set(part.value, at);
    at += part.value.length;
    postMessage({type: "progress", share: at / size});
  }
  if (at !== size) throw new Error("The model download was cut short");
  return bytes;
}

const ready = (async () => {
  const config = await (await download("config.json")).json();
  const [model, centers] = await Promise.all([downloadModel(config.modelSize), download("centers.bin").then(r => r.arrayBuffer())]);
  return Classifier.load(ort, model, config, new Float32Array(centers));
})();
ready.then(() => postMessage({type: "ready"}), error => postMessage({type: "failed", message: error.message}));

let queue = ready; // one text at a time
// With `weigh`, the prediction is followed by every word's weight. `strike` is only passed back.
onmessage = ({data: {id, strike, text, weigh}}) => {
  queue = queue.then(async () => {
    const classifier = await ready;
    try {
      const prediction = await classifier.predict(text);
      postMessage({type: "prediction", id, strike, prediction});
      if (!weigh) return;
      const words = await classifier.weigh(text, prediction.label, share => postMessage({type: "weighing", id, share}));
      postMessage({type: "words", id, words});
    } catch (error) {
      postMessage({type: "error", id, message: error.message});
    }
  });
  queue.catch(() => {}); // a failed load is reported once, above
};
