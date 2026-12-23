// The browser version of textclf/predictor.py: same tokenizer, model, confidence correction and checks.
// Nothing here touches the page or the network, so Node can test it too.

export const MAX_LEN = 128;
export const NOT_NEWS = "This does not look like English news, so the topic may be meaningless.";

// What Python's str.isspace counts as a space, so that both versions cut a text into the same words.
const SPACE = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WORDS = new RegExp(`[^${SPACE}]+`, "gu");

const SPECIAL = /\[(?:PAD|UNK|CLS|SEP|MASK)\]/g;
const CJK = /[\u4e00-\u9fff\u3400-\u4dbf\u{20000}-\u{2a6df}\u{2a700}-\u{2b73f}\u{2b740}-\u{2b81f}\u{2b920}-\u{2ceaf}\uf900-\ufaff\u{2f800}-\u{2fa1f}]/u;
const PUNCTUATION = /[!-/:-@[-`{-~\p{P}]/u;
const WHITE = /\p{White_Space}/u;
const DROPPED = /(?![\t\n\r])[\ufffd\p{Cc}\p{Cf}\p{Co}]/u;
const ACCENT = /\p{Mn}/u;

/** BERT's uncased WordPiece tokenizer, as configured in tokenizer.json. */
export class Tokenizer {
  constructor(vocab) {
    this.ids = new Map(vocab.map((token, id) => [token, id]));
    [this.pad, this.unk, this.cls, this.sep] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"].map(t => this.ids.get(t));
  }

  /** Token ids, and where in the text the last kept token ends. */
  encode(text) {
    const ids = [], ends = [];
    let at = 0;
    for (const match of text.matchAll(SPECIAL)) {
      this.#encodePlain(text.slice(at, match.index), at, ids, ends);
      at = match.index + match[0].length;
      ids.push(this.ids.get(match[0]));
      ends.push(at);
    }
    this.#encodePlain(text.slice(at), at, ids, ends);
    const kept = Math.min(ids.length, MAX_LEN - 2);
    return {ids: [this.cls, ...ids.slice(0, kept), this.sep], end: ends.slice(0, kept).reduce((a, b) => Math.max(a, b), 0)};
  }

  #encodePlain(text, offset, ids, ends) {
    let word = [], wordEnds = [];
    const flush = () => {
      if (word.length) this.#wordPiece(word, wordEnds, ids, ends);
      word = [];
      wordEnds = [];
    };
    let at = offset;
    for (const original of text) {
      at += original.length;
      if (DROPPED.test(original)) continue;
      if (WHITE.test(original)) {
        flush();
      } else {
        const alone = CJK.test(original);
        if (alone) flush();
        for (const part of original.normalize("NFD")) {
          if (ACCENT.test(part)) continue;
          for (const char of part.toLowerCase()) {
            const single = PUNCTUATION.test(char);
            if (single) flush();
            word.push(char);
            wordEnds.push(at);
            if (single) flush();
          }
        }
        if (alone) flush();
      }
    }
    flush();
  }

  /** Greedy longest match first; a word with any unknown part becomes one [UNK]. */
  #wordPiece(word, wordEnds, ids, ends) {
    const found = [];
    for (let start = 0; start < word.length && word.length <= 100;) {
      let end = word.length, id;
      for (; end > start; end--) {
        id = this.ids.get((start ? "##" : "") + word.slice(start, end).join(""));
        if (id !== undefined) break;
      }
      if (id === undefined) {
        found.length = 0;
        break;
      }
      found.push([id, wordEnds[end - 1]]);
      start = end;
    }
    if (!found.length) found.push([this.unk, wordEnds.at(-1)]);
    for (const [id, end] of found) {
      ids.push(id);
      ends.push(end);
    }
  }
}

export function softmax(logits) {
  const top = Math.max(...logits), e = logits.map(x => Math.exp(x - top)), sum = e.reduce((a, b) => a + b);
  return e.map(x => x / sum);
}

/** log(p / (1 - p)) of one label. */
export function logOdds(logits, label) {
  const rest = logits.filter((_, i) => i !== label), top = Math.max(...rest);
  return logits[label] - top - Math.log(rest.reduce((sum, x) => sum + Math.exp(x - top), 0));
}

/** False if most letters are from another alphabet. True without any letters. */
export function mostlyLatin(text) {
  const letters = text.match(/\p{L}/gu) ?? [];
  return letters.filter(ch => ch < "\u0250").length * 2 >= letters.length;
}

export class Classifier {
  /**
   * @param ort the onnxruntime-web module
   * @param model bytes of the int8 model, with the last hidden layer as an output
   * @param config {labels, vocab, threshold, temperature, output}, from scripts/build_web.py
   * @param centers Float32Array with the news check's centers, one after the other
   */
  static async load(ort, model, config, centers) {
    const session = await ort.InferenceSession.create(model, {executionProviders: ["wasm"]});
    return new Classifier(ort, session, config, centers);
  }

  constructor(ort, session, config, centers) {
    Object.assign(this, {ort, session, centers}, config);
    this.tokenizer = new Tokenizer(config.vocab);
  }

  async #run(encoded) {
    const rows = encoded.length, width = Math.max(...encoded.map(e => e.ids.length));
    const ids = new BigInt64Array(rows * width).fill(BigInt(this.tokenizer.pad)), mask = new BigInt64Array(rows * width);
    encoded.forEach((e, row) => e.ids.forEach((id, i) => {
      ids[row * width + i] = BigInt(id);
      mask[row * width + i] = 1n;
    }));
    const feed = {input_ids: ids, attention_mask: mask, token_type_ids: new BigInt64Array(rows * width)};
    const tensors = Object.fromEntries(Object.entries(feed).filter(([name]) => this.session.inputNames.includes(name))
      .map(([name, data]) => [name, new this.ort.Tensor("int64", data, [rows, width])]));
    const out = await this.session.run(tensors, ["logits", this.output]);
    const logits = out.logits.data, hidden = out[this.output].data, size = out[this.output].dims[2];
    return encoded.map((e, row) => {
      const mean = new Float64Array(size);
      for (let t = 0; t < e.ids.length; t++) {
        for (let k = 0; k < size; k++) mean[k] += hidden[(row * width + t) * size + k] / e.ids.length;
      }
      return {logits: Array.from(logits.slice(row * this.labels.length, (row + 1) * this.labels.length)), hidden: mean};
    });
  }

  /** Sorted by length and run in batches, as in Python, but smaller ones, so that progress can be shown. */
  async forward(texts, onProgress = () => {}, batchSize = 8) {
    const encoded = texts.map(t => this.tokenizer.encode(t)), out = new Array(texts.length);
    const order = [...encoded.keys()].sort((a, b) => encoded[a].ids.length - encoded[b].ids.length);
    for (let start = 0; start < order.length; start += batchSize) {
      const batch = order.slice(start, start + batchSize);
      (await this.#run(batch.map(i => encoded[i]))).forEach((result, k) => { out[batch[k]] = result; });
      onProgress(Math.min(1, (start + batchSize) / order.length));
    }
    return out;
  }

  /** Cosine similarity of a mean hidden state to the closest of the news check's centers. */
  similarity(hidden) {
    const size = hidden.length, norm = Math.max(Math.hypot(...hidden), 1e-12);
    let best = -1;
    for (let c = 0; c < this.centers.length; c += size) {
      let dot = 0;
      for (let k = 0; k < size; k++) dot += this.centers[c + k] * hidden[k];
      best = Math.max(best, dot / norm);
    }
    return best;
  }

  async predict(text) {
    const [{logits, hidden}] = await this.forward([text]);
    const probs = softmax(logits.map(x => x / this.temperature)), confidence = Math.max(...probs);
    const isNews = this.similarity(hidden) >= this.threshold && mostlyLatin(text);
    return {label: this.labels[probs.indexOf(confidence)], confidence,
            scores: Object.fromEntries(this.labels.map((label, i) => [label, probs[i]])), warning: isNews ? null : NOT_NEWS};
  }

  /** How far the log-odds of `label` fall when each word the model read is left out. */
  async weigh(text, label, onProgress) {
    const read = text.slice(0, this.tokenizer.encode(text).end);
    const spans = [...read.matchAll(WORDS)].map(m => [m.index, m.index + m[0].length]);
    const texts = [read, ...spans.map(([start, end]) => read.slice(0, start) + read.slice(end))];
    const results = await this.forward(texts, onProgress);
    const [full, ...without] = results.map(r => logOdds(r.logits.map(x => x / this.temperature), this.labels.indexOf(label)));
    return spans.map(([start, end], i) => ({word: read.slice(start, end), start, end, weight: full - without[i]}));
  }
}
