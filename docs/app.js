"use strict";
const $ = id => document.getElementById(id);
const NAMES = { clean: "Clean", blur: "Blur", dark: "Darkness", fog: "Fog" }, LEVELS = { mild: "Mild", moderate: "Moderate", severe: "Severe" };
const state = { page: 0, sample: 0, condition: "clean", level: "severe", seed: 42 };
const loaded = {};
let data;

async function get(url, kind) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " " + r.status);
  return r[kind]();
}
function load(seed) {                                   // each training run is downloaded once, when it is needed
  loaded[seed] ??= Promise.all([get(`svm_${seed}.bin`, "arrayBuffer"), get(`cnn_${seed}.bin`, "arrayBuffer")])
    .then(([s, c]) => ({ svm: new Float32Array(s), cnn: unpackCnn(c) }))
    .catch(e => { delete loaded[seed]; throw e; });
  return loaded[seed];
}
function draw(canvas, rgb) {
  const c = canvas.getContext("2d"), im = c.createImageData(32, 32);
  for (let i = 0; i < 1024; i++) { im.data.set(rgb.subarray(3 * i, 3 * i + 3), 4 * i); im.data[4 * i + 3] = 255; }
  c.putImageData(im, 0, 0);
}
function buttons(box, items, key) {
  for (const [value, label] of items) {
    const b = document.createElement("button"); b.type = "button"; b.dataset.value = value;
    if (typeof label === "string") b.textContent = label; else { b.append(label.canvas); b.ariaLabel = label.text; }
    b.onclick = () => { state[key] = typeof state[key] === "number" ? Number(value) : value; update(); };
    box.append(b);
  }
}
const press = (box, value) => { for (const b of box.children) b.setAttribute("aria-pressed", b.dataset.value === String(value)); };

function card(name, color, guess, truth, detail) {
  const ok = guess === truth;
  return `<div class="card" style="--c:${color}"><span class="name">${name}</span><div class="mark ${ok ? "ok" : "no"}">${ok ? "✓ Correct" : "✗ Wrong"}</div>
    <div class="guess">${data.classes[guess]}</div><small>${detail}</small></div>`;
}
let turn = 0;
async function update() {
  const mine = ++turn, s = data.samples[state.sample], clean = state.condition === "clean", level = clean ? "none" : state.level;
  press($("signs"), state.sample); press($("conditions"), state.condition); press($("levels"), state.level); press($("seeds"), state.seed);
  $("levels").hidden = clean; $("levels").style.display = clean ? "none" : "";
  const p = clean ? null : data.degradations[state.condition].find(x => x[0] === level)[1];
  const img = degrade(s.pixels, state.condition, p, data), label = clean ? "clean images" : `${LEVELS[level].toLowerCase()} ${NAMES[state.condition].toLowerCase()}`;
  draw($("view"), img); $("view").ariaLabel = `${data.classes[s.class_id]}, ${label}`; $("truth").textContent = data.classes[s.class_id];
  $("fullTitle").textContent = `On all test images: ${label}`;
  $("bars").innerHTML = [["HOG + SVM", "svm", "--blue"], ["CNN", "cnn", "--orange"]].map(([n, k, c]) => {
    const [m] = data.measured[`${state.condition}|${level}`][k];
    return `<div class="bar" style="--c:var(${c})"><span>${n}</span><div><i style="width:${m}%"></i></div><b>${m.toFixed(1)}%</b></div>`; }).join("");
  try {
    const m = await load(state.seed); if (mine !== turn) return;
    const a = argmax(svmScores(img, m.svm)), q = cnnProbabilities(img, m.cnn), b = argmax(q), sure = 100 * q[b];
    $("cards").innerHTML = card("HOG + SVM", "var(--blue)", a, s.class_id, "This model gives no probability.")
      + card("CNN", "var(--orange)", b, s.class_id, `Its confidence: ${sure > 99.9 ? "over 99.9" : sure.toFixed(1)}%`);
  } catch (e) {
    if (mine === turn) $("cards").innerHTML = "<p>The models could not be loaded. Check your internet connection, then choose a sign again.</p>";
  }
}
function signs() {
  $("signs").replaceChildren();
  buttons($("signs"), data.samples.slice(12 * state.page, 12 * state.page + 12).map((s, i) => {
    const c = document.createElement("canvas"); c.width = c.height = 32; draw(c, s.pixels);
    return [12 * state.page + i, { canvas: c, text: data.classes[s.class_id] }]; }), "sample");
}
async function start() {
  data = await get("data.json", "json");
  data.samples.forEach(s => { s.pixels = Uint8Array.from(atob(s.rgb), c => c.charCodeAt(0)); });
  $("more").onclick = () => { state.page = (state.page + 1) % (data.samples.length / 12); state.sample = 12 * state.page; signs(); update(); };
  signs();
  buttons($("conditions"), Object.entries(NAMES), "condition"); buttons($("levels"), Object.entries(LEVELS), "level");
  buttons($("seeds"), data.seeds.map((s, i) => [s, `Run ${i + 1}`]), "seed");
  update();
}
start().catch(() => { $("cards").innerHTML = "<p>The page could not be loaded. Check your internet connection and refresh.</p>"; });
