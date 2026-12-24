const $ = id => document.getElementById(id);

// Real headlines from Wikinews, with the topic its editors chose. The model gets some of them wrong.
const EXAMPLES = [
  {text: "Kenya's Brigid Kosgei sets new world record at Chicago Marathon", filed: "Sports", id: 2880972},
  {text: "San Diego joins US-wide No Kings protests", filed: "World", id: 3016797},
  {text: "Technology giant Microsoft completes acquisition of GitHub", filed: "Business", id: 2854643},
  {text: "Zebra stripes may 'dazzle' pathogen-packing horse flies, say scientists", filed: "Sci/Tech", id: 2862731},
  {text: "Ross Edgley swims around Great Britain for first time in history", filed: "Sports", id: 2855230},
  {text: "German unemployment tops three million for first time since 2015", filed: "Business", id: 3021350},
  {text: "Competitive local elections held in England", filed: "World", id: 3013869},
  {text: "BBC apologises after 'Manchester United are rubbish' appears on news ticker", filed: "Sports", id: 2948597},
];
// Below this, leaving the word out barely moves the answer, and int8 rounding alone can move a weight by 0.1 to 0.2.
const MATTERS = 0.5;
const NORMAL = 520; // the headline's font weight

const worker = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
const topics = [...document.querySelectorAll("#field div")].map(band => band.dataset.topic);
let ready = false, example = 0;
let textId = 0, strikeId = 0; // the newest requests; answers to older ones are dropped
let text = "", source = null, words = [], answer = null; // words: {start, end, button}
let explained = ""; // what the weights of the words say

const percent = p => `${Math.round(p * 100)}%`;
const DOUBT = "The model doubts this is English news, so the page is faded and the topic may mean nothing. ";
const struck = () => words.filter(w => w.button.getAttribute("aria-pressed") === "true");

function element(tag, content, properties = {}) {
  return Object.assign(document.createElement(tag), {textContent: content}, properties);
}

function divide(scores, doubted) {
  for (const topic of topics) {
    const share = scores?.[topic] ?? 1 / topics.length, box = $("scores").querySelector(`[data-topic="${topic}"] dd`);
    $("field").querySelector(`[data-topic="${topic}"]`).style.flexGrow = share;
    box.textContent = scores ? percent(share) : "";
    box.style.fontWeight = Math.round(300 + 600 * share);
  }
  document.body.classList.toggle("doubted", doubted);
}

function size(target, length) {
  target.classList.toggle("medium", length > 90 && length <= 280);
  target.classList.toggle("long", length > 280);
}

function setHeadline() {
  words = [];
  const parts = [];
  let at = 0;
  for (const match of text.matchAll(/\S+/g)) {
    const start = match.index, end = start + match[0].length;
    const button = element("button", match[0], {type: "button", disabled: !ready});
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => strike(button));
    parts.push(text.slice(at, start), button);
    words.push({start, end, button});
    at = end;
  }
  $("headline").replaceChildren(...parts, text.slice(at));
  size($("headline"), text.length);
}

function show(newText, from = null) {
  text = newText.trim();
  source = from;
  answer = null;
  explained = "";
  textId++;
  strikeId++;
  setHeadline();
  edit(false);
  $("restore").hidden = true;
  $("reading").textContent = "";
  if (ready) {
    $("verdict").textContent = "Reading…";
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
  if (!gone.length) {
    if (answer) showAnswer();
    return;
  }
  let rest = "", at = 0;
  for (const {start, end} of gone) {
    rest += text.slice(at, start);
    at = end;
  }
  worker.postMessage({id: textId, strike: strikeId, text: rest + text.slice(at)});
}

function sentence(before, {label, confidence, warning}, extra = []) {
  $("verdict").replaceChildren(`${before}${label}, ${percent(confidence)} sure.`, ...extra);
  return Boolean(warning);
}

function showAnswer() {
  const extra = [];
  if (source) {
    const link = element("a", `filed it under ${source.filed}`, {href: `https://en.wikinews.org/?curid=${source.id}`});
    const note = element("span", " Wikinews ");
    note.append(link, ".");
    extra.push(note);
  }
  divide(answer.scores, sentence("The model says ", answer, extra));
  if (explained) $("reading").textContent = explained;
}

function showStruck(prediction) {
  const gone = struck();
  const before = gone.length === 1 ? `Without “${gone[0].button.textContent}”: ` : `Without those ${gone.length} words: `;
  divide(prediction.scores, sentence(before, prediction));
  $("reading").textContent = (prediction.warning ? DOUBT : "") + `Click ${gone.length === 1 ? "the word" : "a struck word"} again to put it back.`;
}

function showWeights(weighed) {
  const weights = new Map(weighed.map(w => [w.start, w.weight]));
  const most = Math.max(1, ...weighed.map(w => Math.abs(w.weight)));
  let any = false;
  for (const {start, button} of words) {
    const weight = weights.get(start);
    if (weight === undefined) { // past the 128 tokens the model reads
      button.disabled = true;
      button.title = "The model stops reading before this word";
      continue;
    }
    if (Math.abs(weight) < MATTERS) continue;
    any = true;
    const share = Math.abs(weight) / most;
    button.style.setProperty("--weight", Math.round(weight > 0 ? 620 + 280 * share : NORMAL - 120 - 220 * share));
    button.style.setProperty("--width", `${Math.round(weight > 0 ? 104 + 21 * share : 92 - 22 * share)}%`);
    button.title = weight > 0 ? `Pushed towards ${answer.label}` : `Pushed away from ${answer.label}`;
  }
  explained = (answer.warning ? DOUBT : "") + (any
    ? `The heavy words pushed it towards ${answer.label}, and the thin ones pushed away. Click a word to strike it out.`
    : "No single word decides this one. Strike out a few and see how long the answer holds.");
  if (!struck().length) $("reading").textContent = explained;
}

function edit(on) {
  $("form").hidden = !on;
  $("headline").hidden = $("result").hidden = on;
}

function fail(message) {
  $("verdict").textContent = message;
}

worker.onmessage = ({data}) => {
  if (data.type === "progress") {
    $("verdict").textContent = `Loading the model, ${percent(data.share)}.`;
    $("reading").textContent = "Until it has read something, every topic gets a quarter of the page.";
  } else if (data.type === "failed") {
    $("reading").textContent = "";
    fail(`The model could not be loaded: ${data.message}. Check your connection and reload the page.`);
  } else if (data.type === "ready") {
    ready = true;
    $("verdict").setAttribute("role", "status"); // only now: the loading progress would be read out many times
    $("sort").disabled = false;
    if ($("form").hidden) show(text, source);
  } else if (data.id !== textId) {
    return; // about a headline that was replaced
  } else if (data.type === "error") {
    fail(`The model could not read this text: ${data.message}`);
  } else if (data.strike) {
    if (data.strike === strikeId) showStruck(data.prediction);
  } else if (data.type === "prediction") {
    answer = data.prediction;
    showAnswer();
    $("reading").textContent = "Weighing each word…";
  } else if (data.type === "weighing") {
    if (!struck().length) $("reading").textContent = `Weighing each word, ${percent(data.share)}.`;
  } else if (data.type === "words") {
    showWeights(data.words);
  }
};
worker.onerror = () => fail("This browser can't run the model. Try a recent Chrome, Edge, Firefox or Safari.");

$("form").addEventListener("submit", event => {
  event.preventDefault();
  if (ready && $("text").value.trim()) show($("text").value);
});
$("text").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  } else if (event.key === "Escape") {
    $("cancel").click();
  }
});
$("text").addEventListener("input", () => size($("text"), $("text").value.length));
$("write").addEventListener("click", () => {
  $("text").value = source ? "" : text; // start fresh after an example, or go on with your own text
  size($("text"), $("text").value.length);
  edit(true);
  $("text").focus();
});
$("cancel").addEventListener("click", () => {
  edit(false);
  if (ready && !answer) show(text, source); // the model finished loading while the box was open
  $("write").focus();
});
$("another").addEventListener("click", () => {
  example = (example + 1) % EXAMPLES.length;
  show(EXAMPLES[example].text, EXAMPLES[example]);
});
$("restore").addEventListener("click", () => {
  for (const {button} of words) button.setAttribute("aria-pressed", "false");
  reread();
  $("write").focus();
});

$("sort").disabled = true;
$("verdict").textContent = "Loading the model.";
divide(null, false);
show(EXAMPLES[0].text, EXAMPLES[0]);
