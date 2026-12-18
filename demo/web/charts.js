/* charts.js
   Research dashboard: draws the SAVED experiment results (results/tables/test_results_summary.csv,
   sent by the server). No result value is typed in here; every score comes from the results file. */

const Charts = (() => {
  const COLOURS = { "HOG+SVM": "#c2410c", "CNN": "#1d4ed8" };
  const LEVELS = ["none", "mild", "moderate", "severe"];
  const TITLES = { blur: "Gaussian blur", dark: "Low brightness", fog: "Simulated fog" };
  let summary = [];

  const pct = v => (100 * v).toFixed(1);
  function row(model, condition, severity) {
    const c = severity === "none" ? "clean" : condition;
    return summary.find(r => r.model === model && r.condition === c && r.severity === severity);
  }

  function chartSvg(condition, selected) {
    const w = 300, h = 180, left = 34, right = 26, top = 10, bottom = 34;
    const yMin = 40, yMax = 100;
    const x = i => left + i * ((w - left - right) / 3);
    const y = v => top + (yMax - v) / (yMax - yMin) * (h - top - bottom);
    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${TITLES[condition]} chart">`;
    if (selected.condition === condition) {                           // highlight the current setting
      const i = LEVELS.indexOf(selected.severity);
      svg += `<rect x="${x(i) - 18}" y="${top}" width="36" height="${h - top - bottom}" fill="#fef3c7"/>`;
    }
    for (let v = yMin; v <= yMax; v += 20) {
      svg += `<line x1="${left}" x2="${w - right}" y1="${y(v)}" y2="${y(v)}" stroke="#e5e9ef"/>`;
      svg += `<text x="${left - 5}" y="${y(v) + 4}" font-size="12" text-anchor="end" fill="#5b6878">${v}</text>`;
    }
    ["Clean", "Mild", "Moderate", "Severe"].forEach((label, i) =>
      svg += `<text x="${x(i)}" y="${h - bottom + 15}" font-size="12" text-anchor="middle" fill="#5b6878">${label}</text>`);
    svg += `<text x="${left}" y="${h - 4}" font-size="11" fill="#5b6878">Macro-F1 (%)</text>`;
    for (const model of ["HOG+SVM", "CNN"]) {
      const points = LEVELS.map((s, i) => { const r = row(model, condition, s); return { i, m: 100 * r.macro_f1_mean, sd: 100 * (r.macro_f1_std || 0) }; });
      svg += `<polyline fill="none" stroke="${COLOURS[model]}" stroke-width="2.4" points="${points.map(p => `${x(p.i)},${y(p.m)}`).join(" ")}"/>`;
      points.forEach(p => {
        svg += `<line x1="${x(p.i)}" x2="${x(p.i)}" y1="${y(Math.min(yMax, p.m + p.sd))}" y2="${y(Math.max(yMin, p.m - p.sd))}" stroke="${COLOURS[model]}" stroke-width="1.2"/>`;
        svg += `<circle cx="${x(p.i)}" cy="${y(p.m)}" r="3.6" fill="${COLOURS[model]}"><title>${model}: ${p.m.toFixed(1)} ± ${p.sd.toFixed(1)}</title></circle>`;
      });
    }
    return svg + "</svg>";
  }

  function render(selected) {
    const box = document.getElementById("charts");
    box.innerHTML = ["blur", "dark", "fog"].map(c =>
      `<div class="chart ${selected.condition === c ? "active" : ""}"><div class="chart-title">${TITLES[c]}</div>${chartSvg(c, selected)}</div>`
    ).join("") + `<div class="legend" style="grid-column:1/-1"><span><i style="background:${COLOURS["HOG+SVM"]}"></i>HOG + SVM</span>
      <span><i style="background:${COLOURS.CNN}"></i>CNN</span><span>vertical lines = ± 1 std over 3 seeds</span></div>`;

    // current condition, measured values
    const severity = selected.condition === "clean" ? "none" : selected.severity;
    const name = selected.condition === "clean" ? "Normal visibility (clean)" : `${TITLES[selected.condition]} · ${severity}`;
    const svm = row("HOG+SVM", selected.condition, severity), cnn = row("CNN", selected.condition, severity);
    document.getElementById("insightNow").innerHTML = `<b>Measured for: ${name}</b>
      <table><tr><td style="color:${COLOURS["HOG+SVM"]}">HOG + SVM</td><td>${pct(svm.macro_f1_mean)} ± ${pct(svm.macro_f1_std || 0)}</td></tr>
      <tr><td style="color:${COLOURS.CNN}">CNN</td><td>${pct(cnn.macro_f1_mean)} ± ${pct(cnn.macro_f1_std || 0)}</td></tr></table>
      <div class="small">Test Macro-F1 (%) on all 12,630 test images: an average, unlike the single live prediction above.</div>`;

    // key message, computed from the file
    const cleanSvm = row("HOG+SVM", "clean", "none"), cleanCnn = row("CNN", "clean", "none");
    const fogSvm = row("HOG+SVM", "fog", "severe"), fogCnn = row("CNN", "fog", "severe");
    const cleanWinner = cleanCnn.macro_f1_mean > cleanSvm.macro_f1_mean ? "CNN" : "HOG + SVM";
    const fogWinner = fogCnn.macro_f1_mean > fogSvm.macro_f1_mean ? "CNN" : "HOG + SVM";
    document.getElementById("insightKey").innerHTML = `<b>Clean accuracy ≠ robustness.</b><br>
      Clean images: ${cleanWinner} is better (CNN ${pct(cleanCnn.macro_f1_mean)} vs SVM ${pct(cleanSvm.macro_f1_mean)}).<br>
      Severe fog: ${fogWinner} is better (SVM ${pct(fogSvm.macro_f1_mean)} vs CNN ${pct(fogCnn.macro_f1_mean)}).<br>
      <span class="small">Simulated degradations on one dataset; no real-world safety claim.</span>`;
  }

  return {
    load(results) {
      summary = results.summary;
      document.getElementById("dashSource").textContent =
        `Official GTSRB test set (12,630 images). Test Macro-F1, mean ± std over 3 seeds. Source: ${results.source}`;
    },
    render,
  };
})();
