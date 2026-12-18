/* app.js
   Connects the page to the Python server (demo/server.py).
   - The scene (scene.js) asks for the next sign image and tells us when a sign is "captured".
   - We then send the selected image + settings to /api/predict. The server runs the REAL saved
     models and returns their answers; this file only DISPLAYS them (it never invents a prediction). */

const state = { condition: "clean", severity: "moderate", model: "compare", seed: 42, source: "sample" };
let info = null, sampleCounter = 0, uploadData = null, currentMeta = null, requestNumber = 0;
const $ = id => document.getElementById(id);
const TITLES = { clean: "Normal visibility", blur: "Gaussian blur", dark: "Low brightness", fog: "Simulated fog" };

// ---------------------------------------------------------------- server calls
async function api(path, payload) {
  const options = payload === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || response.statusText);
  return data;
}

function toast(message) {
  const t = $("toast"); t.textContent = message; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 5000);
}

function loadImage(src) {
  return new Promise((resolve, reject) => { const img = new Image(); img.onload = () => resolve(img); img.onerror = reject; img.src = src; });
}

// ---------------------------------------------------------------- next sign for the road
async function nextSign() {
  try {
    if (state.source === "test") {
      const picked = await api("/api/test_image", {});
      return { img: await loadImage(picked.crop), meta: { source: "test", test_index: picked.test_index } };
    }
    if (state.source === "upload" && uploadData) {
      return { img: await loadImage(uploadData), meta: { source: "upload", image: uploadData } };
    }
  } catch (error) { toast(error.message); }
  const sample = info.samples[sampleCounter++ % info.samples.length];     // illustrative examples
  return { img: await loadImage(`/samples/${sample.file}`), meta: { source: "sample", sample_id: sample.id } };
}

// ---------------------------------------------------------------- real inference
async function classify() {
  if (!currentMeta) return;
  const number = ++requestNumber;
  $("status").textContent = "Running the saved models on the cropped sign…";
  const models = state.model === "compare" ? ["svm", "cnn"] : [state.model];
  try {
    const result = await api("/api/predict", { ...currentMeta, condition: state.condition, severity: state.severity, models, seed: state.seed });
    if (number !== requestNumber) return;                                // a newer request is on its way
    showResult(result);
  } catch (error) { toast(error.message); $("status").textContent = "Prediction failed: " + error.message; }
  Scene.release(Scene.isRunning() ? 4200 : 0);                           // drive on after a short pause
}

function conditionText(r) {
  if (r.condition === "clean") return "no degradation";
  const p = { blur: `σ = ${r.parameter} px`, dark: `brightness × ${r.parameter}`, fog: `t = ${r.parameter}, A = 230` }[r.condition];
  return `${r.condition} ${r.severity} (${p})`;
}

function showResult(r) {
  $("imgOriginal").src = r.original;
  $("capOriginal").textContent = r.label;
  $("imgDegraded").src = r.degraded;
  $("capDegraded").textContent = `32×32 px · ${conditionText(r)} · same function as the experiments`;
  $("gtLabel").textContent = r.ground_truth ? `Ground truth: ${r.ground_truth.class_name} (class ${r.ground_truth.class_id})`
                                            : "Ground truth: unknown (uploaded image)";
  const recall = r.measured_class_recall;
  const cards = [];
  for (const key of ["svm", "cnn"]) {
    const p = r.predictions[key];
    if (!p) continue;
    const verdict = p.correct === null ? `<span class="verdict unknown">No ground truth</span>`
      : p.correct ? `<span class="verdict ok">✓ Correct</span>` : `<span class="verdict bad">✗ Incorrect</span>`;
    let body;
    if (key === "cnn") {
      body = `<div class="metric"><span class="label">Softmax confidence:</span> <b>${(100 * p.confidence).toFixed(1)}%</b>
          <div class="bar"><div style="width:${100 * p.confidence}%;background:var(--cnn)"></div></div></div>
        <ol class="top3">${p.top3.map(t => `<li>${t.class_name}: ${(100 * t.probability).toFixed(1)}%</li>`).join("")}</ol>`;
    } else {
      body = `<div class="metric"><span class="label">Decision score (not a probability):</span> <b>${p.decision_score.toFixed(2)}</b><br>
          <span class="label">Margin to 2nd class:</span> <b>${p.margin_to_second.toFixed(2)}</b></div>
        <ol class="top3">${p.top3.map(t => `<li>${t.class_name}: ${t.score.toFixed(2)}</li>`).join("")}</ol>`;
    }
    const measured = recall && recall[key] !== undefined
      ? `<div class="research-line">Measured (saved results): this model recognised ${(100 * recall[key]).toFixed(0)}% of all test images of this class under this condition (seed ${r.seed}).</div>` : "";
    cards.push(`<div class="card ${key}">
      <div class="card-head"><b>${key === "svm" ? "HOG + SVM" : "CNN"}</b><span>seed ${r.seed} · ${p.time_ms.toFixed(0)} ms</span></div>
      <div class="pred">${p.class_name}</div>${verdict}${body}${measured}</div>`);
  }
  $("cards").innerHTML = cards.join("");
  const ps = Object.values(r.predictions);
  const agree = ps.length === 2 ? (ps[0].class_id === ps[1].class_id ? " Both models agree." : " The models disagree.") : "";
  $("status").textContent = `Live prediction for one image · ${TITLES[r.condition]}${r.condition === "clean" ? "" : " · " + r.severity}.${agree}`;
}

// ---------------------------------------------------------------- visuals of the scene
function applySceneVisibility() {
  const canvas = $("scene"), veil = $("fogVeil");
  const level = info.degradations[state.condition]?.find(l => l.severity === state.severity);
  const scale = canvas.clientWidth / 960;
  canvas.style.filter = "none"; veil.style.background = "transparent";
  if (state.condition === "blur") canvas.style.filter = `blur(${(level.parameter * 1.6 * scale).toFixed(2)}px)`;
  if (state.condition === "dark") canvas.style.filter = `brightness(${level.parameter})`;          // I × factor
  if (state.condition === "fog") veil.style.background = `rgba(230,230,230,${1 - level.parameter})`; // I·t + A(1−t)
  Scene.setCondition(state.condition);
  $("hudCondition").textContent = state.condition === "clean" ? "Normal visibility" : `${TITLES[state.condition]} · ${state.severity}`;
}

function settingsChanged() {
  $("segSeverity").classList.toggle("disabled", state.condition === "clean");
  applySceneVisibility();
  Charts.render(state);
  classify();                                       // re-run the models on the current sign
}

// ---------------------------------------------------------------- controls
function segmented(id, key, after) {
  $(id).addEventListener("click", event => {
    const button = event.target.closest("button"); if (!button) return;
    if (key === "source" && button.dataset.value === "upload") { $("fileUpload").click(); return; }
    [...$(id).children].forEach(b => b.classList.toggle("on", b === button));
    state[key] = isNaN(button.dataset.value) ? button.dataset.value : Number(button.dataset.value);
    after();
  });
}

function selectSource(value) {
  [...$("segSource").children].forEach(b => b.classList.toggle("on", b.dataset.value === value));
  state.source = value;
  $("sourceNote").textContent = {
    sample: "Examples from the official GTSRB test set, chosen by a fixed rule without running the models. Illustrative only, not evidence of performance.",
    test: `A random image from the official test set (${info.test_set_size.toLocaleString()} images) each time: you see typical successes and failures.`,
    upload: "Your own cropped sign image. The same 32×32 preprocessing is used. No ground truth, so no correct/incorrect.",
  }[value];
  Scene.replaceSign();
}

function startPause() {
  if (Scene.isRunning()) { Scene.pause(); $("btnStart").textContent = "▶ Start"; }
  else { Scene.start(); $("btnStart").textContent = "❚❚ Pause"; }
}

function reset() {
  Scene.reset(); sampleCounter = 0; currentMeta = null; requestNumber++;
  $("btnStart").textContent = "▶ Start";
  $("cards").innerHTML = `<div class="card empty">No prediction yet.</div>`;
  ["imgOriginal", "imgDegraded"].forEach(id => $(id).removeAttribute("src"));
  $("capOriginal").textContent = "–"; $("gtLabel").textContent = "Ground truth: –";
  $("status").textContent = "Press Start, or Next sign to classify immediately.";
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {});
}

async function main() {
  info = await api("/api/info");
  state.seed = info.default_seed;
  $("selSeed").innerHTML = info.seeds.map(s => `<option value="${s}" ${s === info.default_seed ? "selected" : ""}>${s}${s === info.default_seed ? " (default)" : ""}</option>`).join("");
  const firstCondition = Object.values(info.degradations)[0];
  [...$("segSeverity").children].forEach((button, i) => (button.querySelector("small").textContent = "level " + (i + 1)));
  if (!info.test_set_available) $("segSource").children[1].disabled = true;
  Charts.load(await api("/api/results"));

  segmented("segCondition", "condition", () => { updateSeverityLabels(); settingsChanged(); });
  segmented("segSeverity", "severity", settingsChanged);
  segmented("segModel", "model", classify);
  segmented("segSource", "source", () => selectSource(state.source));
  $("selSeed").addEventListener("change", e => { state.seed = Number(e.target.value); classify(); });
  $("fileUpload").addEventListener("change", e => {
    const file = e.target.files[0]; if (!file) return;
    const reader = new FileReader();
    reader.onload = () => { uploadData = reader.result; selectSource("upload"); };
    reader.readAsDataURL(file); e.target.value = "";
  });
  $("btnStart").addEventListener("click", startPause);
  $("btnNext").addEventListener("click", () => Scene.next());
  $("btnReset").addEventListener("click", reset);
  $("btnFullscreen").addEventListener("click", toggleFullscreen);
  window.addEventListener("resize", applySceneVisibility);
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); startPause(); }
    if (e.key === "n" || e.key === "N") Scene.next();
    if (e.key === "r" || e.key === "R") reset();
    if (e.key === "f" || e.key === "F") toggleFullscreen();
  });

  function updateSeverityLabels() {
    const levels = info.degradations[state.condition] || firstCondition;
    const unit = { blur: v => `σ = ${v} px`, dark: v => `× ${v}`, fog: v => `t = ${v}` }[state.condition];
    [...$("segSeverity").children].forEach((button, i) => (button.querySelector("small").textContent = unit ? unit(levels[i].parameter) : "–"));
  }
  updateSeverityLabels();

  Scene.init($("scene"), $("overlay"), {
    onNeedSign: nextSign,
    onCapture: meta => { currentMeta = meta; classify(); },
  });
  settingsChanged();
}

main().catch(error => toast("Could not reach the demo server: " + error.message));
