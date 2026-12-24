const $ = id => document.getElementById(id);
const EXAMPLES = [
  "Technology giant Microsoft completes acquisition of GitHub",
  "The striker scored twice as United beat City 3-1 in the derby.",
  "The central bank raised interest rates for the third time this year.",
  "I love my cat, she sleeps all day.",
];

// Below this, leaving the word out barely moves the answer, and int8 rounding alone can move a weight by 0.1 to 0.2.
const MATTERS = 0.5;

const worker = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
let loaded = false, current = 0, text = "";

function element(tag, className, content) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (content !== undefined) e.textContent = content;
  return e;
}

function classify() {
  text = $("text").value;
  if (!loaded || !text.trim()) return;
  $("error").textContent = "";
  $("status").textContent = "Reading…";
  worker.postMessage({id: ++current, text});
}

function showPrediction({label, confidence, scores, warning}) {
  $("answer").textContent = `${label}, ${Math.round(confidence * 100)}% confident`;
  $("warning").hidden = !warning;
  $("warning").textContent = warning ?? "";
  $("scores").replaceChildren(...Object.entries(scores).map(([name, p]) => {
    const row = element("div", "score"), bar = element("div", "bar"), fill = element("div");
    fill.style.width = `${p * 100}%`;
    bar.append(fill);
    row.append(element("span", "", name), bar, element("span", "", `${Math.round(p * 100)}%`));
    return row;
  }));
  $("words").textContent = text;
  $("key").hidden = $("no-key").hidden = true;
  $("result").hidden = false;
  $("status").textContent = "Weighing the words…";
}

function showWords(words) {
  const most = Math.max(1, ...words.map(w => Math.abs(w.weight))), parts = [];
  let at = 0;
  for (const {word, start, end, weight} of words) {
    const span = element("span", "", word), strength = Math.abs(weight) / most;
    span.title = `weight ${weight.toFixed(2)}`;
    if (Math.abs(weight) >= MATTERS) {
      span.className = weight > 0 ? "for" : "against";
      span.style.setProperty("--strength", (strength * 0.6).toFixed(2));
    }
    parts.push(text.slice(at, start), span);
    at = end;
  }
  $("words").replaceChildren(...parts, text.slice(at));
  const some = words.some(w => Math.abs(w.weight) >= MATTERS);
  $("key").hidden = !some;
  $("no-key").hidden = some;
  $("status").textContent = "";
}

function fail(message) {
  $("status").textContent = "";
  $("error").textContent = message;
}

worker.onmessage = ({data}) => {
  if (data.type === "progress") $("status").textContent = `Loading the model… ${Math.round(data.share * 100)}%`;
  else if (data.type === "failed") fail(`The model could not be loaded: ${data.message}`);
  else if (data.type === "ready") {
    loaded = true;
    $("go").disabled = false;
    classify();
  } else if (data.id === current) { // skip answers to a text that was replaced
    if (data.type === "prediction") showPrediction(data.prediction);
    else if (data.type === "weighing") $("status").textContent = `Weighing the words… ${Math.round(data.share * 100)}%`;
    else if (data.type === "words") showWords(data.words);
    else fail(data.message);
  }
};
worker.onerror = () => fail("This browser could not start the model. A recent Chrome, Edge, Firefox or Safari is needed.");

$("form").addEventListener("submit", event => {
  event.preventDefault();
  classify();
});
$("examples").append(...EXAMPLES.map(example => {
  const button = element("button", "", example);
  button.type = "button";
  button.addEventListener("click", () => {
    $("text").value = example;
    classify();
  });
  return button;
}));
$("text").value = EXAMPLES[0];
