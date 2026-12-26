const $ = id => document.getElementById(id);

// Below this, leaving the word out barely moves the answer, and int8 rounding alone can move a weight by 0.1 to 0.2.
const MATTERS = 0.5;
const NORMAL = 520; // the headline's font weight

const bands = [...$("sections").children];
const topics = bands.map(band => band.dataset.topic);
let headlines = []; // the ready ones, answered when the page was built (answers.js)
let ready = false, failed = "", loaded = 0;
let textId = 0, strikeId = 0; // the newest requests; answers to older ones are dropped
let text = "", source = null, words = [], answer = null; // words: {start, end, button, weight, without}
let typing = false, busy = false, typed = null; // while you type: one text at a time, always the newest

const percent = p => (p > 0.99 && p < 1 ? ">99%" : p > 0 && p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const sure = ({label, confidence}) => `${label}, ${percent(confidence).replace(">", "over ")} sure`;
const DOUBT = "The model isn’t sure this is English news, so the page is faded and the answer may mean nothing. ";
const struck = () => words.filter(w => w.button.getAttribute("aria-pressed") === "true");
const bare = word => word.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "") || word;
const loading = () => failed || `The model is still loading, ${Math.round(loaded * 100)}% of 19 MB. This happens once.`;

function element(tag, content, properties = {}) {
  return Object.assign(document.createElement(tag), {textContent: content}, properties);
}

/** Open the sections as wide as their topics are likely. Without an answer they share the page. */
function open(prediction) {
  for (const band of bands) {
    const topic = band.dataset.topic, share = prediction?.scores[topic];
    band.style.flexGrow = 100 * (share ?? 1 / topics.length);
    band.querySelector("b").textContent = prediction ? percent(share) : "";
    band.classList.toggle("top", topic === prediction?.label);
  }
  if (prediction) $("paper").dataset.topic = prediction.label; else delete $("paper").dataset.topic;
  $("paper").classList.toggle("doubted", Boolean(prediction?.warning));
}

function size(target, length) {
  target.classList.toggle("large", length > 44 && length <= 90);
  target.classList.toggle("medium", length > 90 && length <= 280);
  target.classList.toggle("long", length > 280);
}

function setHeadline() {
  words = [];
  const parts = [];
  let at = 0;
  for (const match of text.matchAll(/\S+/g)) {
    const start = match.index, end = start + match[0].length;
    const button = element("button", match[0], {type: "button"});
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => strike(button));
    parts.push(text.slice(at, start), button);
    words.push({start, end, button, weight: 0});
    at = end;
  }
  $("headline").replaceChildren(...parts, text.slice(at));
  size($("headline"), text.length);
}

/** Show a ready headline (`from`) or your own text. */
function show(newText, from = null) {
  text = newText.trim();
  source = from;
  answer = null;
  textId++;
  strikeId++;
  setHeadline();
  edit(false);
  $("try").hidden = $("restore").hidden = true;
  $("reading").textContent = "";
  for (const button of document.querySelectorAll(".columns button")) button.setAttribute("aria-current", String(button.dataset.text === text));
  if (from) {
    answer = from.answer;
    weigh(from.words);
    showAnswer();
  } else {
    open(null);
    $("verdict").textContent = ready ? "Reading…" : loading();
    worker.postMessage({id: textId, text, weigh: true});
  }
}

function strike(button) {
  const on = button.getAttribute("aria-pressed") !== "true";
  if (on && struck().length === words.length - 1) return; // leave at least one word to read
  button.setAttribute("aria-pressed", String(on));
  reread();
}

function reread() {
  strikeId++;
  const gone = struck();
  $("restore").hidden = !gone.length;
  $("restore").textContent = gone.length === 1 ? "Put it back" : "Put them back";
  $("try").hidden = gone.length > 0 || !$("try").textContent;
  if (!gone.length) {
    if (answer) showAnswer();
    return;
  }
  if (gone.length === 1 && gone[0].without) return showStruck(gone[0].without);
  let rest = "", at = 0;
  for (const {start, end} of gone) {
    rest += text.slice(at, start);
    at = end;
  }
  if (!ready) $("verdict").textContent = loading();
  worker.postMessage({id: textId, strike: strikeId, text: rest + text.slice(at)});
}

function showAnswer() {
  open(answer);
  $("verdict").replaceChildren(`${sure(answer)}.`);
  if (source) {
    const link = element("a", "Wikinews’s editors", {href: source.url});
    const note = element("span", " ");
    note.append(link, source.filed === answer.label ? " put it there too." : ` put it in ${source.filed} instead.`);
    $("verdict").append(note);
  }
  explain();
}

/** What the weights of the words say, once they are there. */
function explain() {
  if (!words.some(w => w.known)) return;
  const pushed = words.some(w => w.weight >= MATTERS), away = words.some(w => w.weight <= -MATTERS);
  $("reading").textContent = (answer.warning ? DOUBT : "") + (pushed || away
    ? `${pushed ? `Heavy words pushed it towards ${answer.label}. ` : ""}${away ? "Thin words pushed it away. " : ""}Click any word to take it out.`
    : "No single word decided this. Take out a few and see how long the answer holds.");
}

function showStruck(prediction) {
  const gone = struck(), changed = answer && prediction.label !== answer.label;
  open(prediction);
  $("verdict").textContent = `Without ${gone.length === 1 ? `“${bare(gone[0].button.textContent)}”` : `those ${gone.length} words`}, it’s ${changed ? "" : "still "}${sure(prediction)}.`;
  $("reading").textContent = prediction.warning ? DOUBT : "";
}

/** Draw every word as heavy as its push, and offer to take out the one that matters most. */
function weigh(weighed) {
  const found = new Map(weighed.map(w => [w.start, w]));
  const most = Math.max(1, ...weighed.map(w => Math.abs(w.weight)));
  for (const word of words) {
    const {button} = word, {weight, without} = found.get(word.start) ?? {};
    if (weight === undefined) { // past the 128 tokens the model reads
      button.disabled = true;
      button.title = "The model stops reading before this word";
      continue;
    }
    Object.assign(word, {weight, without, known: true});
    if (Math.abs(weight) < MATTERS) continue;
    const share = Math.abs(weight) / most;
    button.style.setProperty("--weight", Math.round(weight > 0 ? 620 + 280 * share : NORMAL - 120 - 220 * share));
    button.style.setProperty("--width", `${Math.round(weight > 0 ? 104 + 21 * share : 92 - 22 * share)}%`);
    button.title = weight > 0 ? `Pushed towards ${answer.label}` : `Pushed away from ${answer.label}`;
  }
  // Best is a word that changes the answer; that is only known in advance for the ready headlines
  const flips = words.filter(w => w.without && w.without.label !== answer.label && !w.without.warning);
  const best = flips.length ? flips.reduce((a, b) => (b.without.confidence > a.without.confidence ? b : a))
    : words.reduce((a, b) => (b.weight > a.weight ? b : a));
  const offer = words.length > 1 && (flips.length || best.weight >= MATTERS);
  $("try").textContent = offer ? `Take out “${bare(best.button.textContent)}”` : "";
  $("try").hidden = !offer || struck().length > 0;
  $("try").onclick = () => {
    strike(best.button);
    $("restore").focus();
  };
}

function edit(on) {
  typing = on;
  $("form").hidden = $("edit").hidden = !on;
  $("headline").hidden = $("read").hidden = on;
  $("verdict").setAttribute("aria-live", on ? "off" : "polite"); // a screen reader would talk over your typing
}

/** Ask for the newest text you typed, one at a time. */
function follow() {
  const now = $("text").value;
  size($("text"), now.length);
  if (!CSS.supports("field-sizing", "content")) {
    $("text").style.height = "auto";
    $("text").style.height = `${$("text").scrollHeight + 5}px`;
  }
  if (!now.trim()) {
    typed = null;
    open(null);
    $("verdict").textContent = "";
    $("reading").textContent = ready ? "The page moves while you type." : loading();
    return;
  }
  typed = now;
  if (!ready) $("reading").textContent = loading();
  else if (!busy) send();
}

function send() {
  busy = true;
  worker.postMessage({id: "typing", text: typed});
  typed = null;
}

const worker = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
worker.onmessage = ({data}) => {
  if (data.type === "progress") {
    loaded = data.share;
    if (typing) $("reading").textContent = loading();
    else if (!source && !answer) $("verdict").textContent = loading();
  } else if (data.type === "failed") {
    fail(`The model could not be loaded: ${data.message}. Check your connection and reload the page.`);
  } else if (data.type === "ready") {
    ready = true;
    $("sort").disabled = false;
    if (typing) follow();
    else if (!source && !answer) $("verdict").textContent = "Reading…";
  } else if (data.id === "typing") {
    busy = false;
    if (!typing) return;
    if (typed) send(); // you have typed more since
    if (data.type === "prediction" && $("text").value.trim()) {
      open(data.prediction);
      $("verdict").textContent = `${sure(data.prediction)}.`;
      $("reading").textContent = data.prediction.warning ? DOUBT : "The page moves while you type.";
    }
  } else if (typing || data.id !== textId) {
    return; // about a headline that was replaced
  } else if (data.type === "error") {
    $("verdict").textContent = `The model could not read this text: ${data.message}`;
  } else if (data.strike) {
    if (data.strike === strikeId) showStruck(data.prediction);
  } else if (data.type === "prediction") {
    answer = data.prediction;
    if (struck().length) return;
    showAnswer();
    $("reading").textContent = "Weighing each word…";
  } else if (data.type === "weighing") {
    if (!struck().length) $("reading").textContent = `Weighing each word, ${percent(data.share)}.`;
  } else if (data.type === "words") {
    weigh(data.words);
    if (!struck().length) explain();
  }
};
worker.onerror = () => fail("This browser can’t run the model. Try a recent Chrome, Edge, Firefox or Safari.");

/** The ready headlines work without the model, so the page only says so when you need it. */
function fail(message) {
  failed = message;
  if (typing) $("reading").textContent = message;
  else if (!source) $("verdict").textContent = message;
}

function fillColumns() {
  for (const headline of headlines) {
    const {text: title, filed, answer: {label}} = headline;
    const button = element("button", title, {type: "button"});
    button.dataset.text = title;
    if (filed !== label) button.append(" ", element("mark", `Belongs in ${filed}`));
    button.addEventListener("click", () => {
      show(title, headline);
      const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
      $("paper").scrollIntoView({behavior: still ? "auto" : "smooth"});
    });
    const item = element("li", "");
    item.append(button);
    document.querySelector(`.columns [data-topic="${label}"] ul`).append(item);
  }
  const right = headlines.filter(h => h.filed === h.answer.label).length;
  $("sorted-title").textContent = `${headlines.length} headlines it had never seen, and where it put them`;
  $("sorted-note").textContent = `These are the newest ${headlines.length / topics.length} of each section from the test set, not the ones it does best on. `
    + `${right} are where Wikinews’s editors put them. Click one to see why it went there.`;
  $("sorted").hidden = $("another").hidden = false;
}

$("form").addEventListener("submit", event => {
  event.preventDefault();
  if (ready && $("text").value.trim()) {
    show($("text").value);
    $("write").focus();
  }
});
$("text").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  } else if (event.key === "Escape") {
    $("cancel").click();
  }
});
$("text").addEventListener("input", follow);
$("write").addEventListener("click", () => {
  $("text").value = source ? "" : text; // start fresh after an example, or go on with your own text
  edit(true);
  $("verdict").textContent = "";
  follow();
  $("text").focus();
});
$("cancel").addEventListener("click", () => {
  show(text, source);
  $("write").focus();
});
$("another").addEventListener("click", () => {
  const now = headlines.indexOf(source), next = headlines[(now + 7) % headlines.length]; // 7 steps change the topic every time
  show(next.text, next);
});
$("restore").addEventListener("click", () => {
  for (const {button} of words) button.setAttribute("aria-pressed", "false");
  reread();
  ($("try").hidden ? $("write") : $("try")).focus();
});

$("sort").disabled = true;
open(null);
try {
  const response = await fetch("headlines.json");
  if (!response.ok) throw new Error(response.status);
  const {first, ...rest} = await response.json();
  headlines = rest.headlines;
  fillColumns();
  if (!typing && !text) show(first.text, first);
} catch { // your own headlines still work
  if (!typing && !text) $("write").click();
}
