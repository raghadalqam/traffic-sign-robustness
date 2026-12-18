/* scene.js
   Simulated driving scene drawn on a <canvas> (pseudo-3D perspective road).
   It is ONLY visual context: the classifier never sees this picture. When a sign comes close,
   the scene "captures" it and app.js sends the CROPPED sign image to the real models.
   The car's motion is scripted (it always slows down at a sign) and never depends on a prediction. */

const Scene = (() => {
  const W = 960, H = 540, HORIZON = H * 0.45, CAM_H = 1.55, FOCAL = 560;
  const ROAD_HALF = 4.2, LANE = 1.9;           // metres; the car drives in the right lane
  const CRUISE = 22, DECEL = 14, ACCEL = 6;    // m/s, m/s^2 (about 80 km/h)
  const CAPTURE_Z = 21, SIGN_X = 6.3, SIGN_GAP = 150;
  const Z_STEPS = [];
  for (let z = 1.0; z < 420; z *= 1.035) Z_STEPS.push(z);

  let ctx, octx, hooks = {};
  let pos = 0, speed = 0, targetSpeed = 0, running = false;
  let sign = null, requesting = false, holdUntil = 0, condition = "clean";
  let lastTime = performance.now(), clock = 0, signRect = null;
  const drawTimes = [];                         // milliseconds per frame (performance check)

  // ---------- helpers ----------
  const rand = k => { const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); };
  const roadX = s => 7 * Math.sin(s / 140) + 3 * Math.sin(s / 53 + 1);           // gentle curves
  const roadSlope = s => 0.05 * Math.cos(s / 140) + (3 / 53) * Math.cos(s / 53 + 1);
  const offset = z => roadX(pos + z) - roadX(pos) - z * roadSlope(pos);          // curve seen from the car
  function project(x, h, z) {                     // world (x lateral, h height, z ahead) -> screen
    const scale = FOCAL / z;
    return { x: W / 2 + (x + offset(z) - LANE) * scale, y: HORIZON + (CAM_H - h) * scale, scale };
  }
  function quad(c, x1a, x2a, ya, x1b, x2b, yb) {
    ya -= 0.6;                                     // small overlap: no thin gaps between strips
    c.beginPath(); c.moveTo(x1a, ya); c.lineTo(x2a, ya); c.lineTo(x2b, yb); c.lineTo(x1b, yb); c.closePath(); c.fill();
  }

  // ---------- static background shapes ----------
  const hills = [[], []];
  for (let layer = 0; layer < 2; layer++)
    for (let i = 0; i <= 48; i++) hills[layer].push(rand(i * 7 + layer * 101) * (layer ? 38 : 70) + (layer ? 18 : 30));

  function drawSky(c) {
    const g = c.createLinearGradient(0, 0, 0, HORIZON);
    g.addColorStop(0, "#5f97cf"); g.addColorStop(1, "#cfe2f1");
    c.fillStyle = g; c.fillRect(0, 0, W, HORIZON + 2);
    c.fillStyle = "rgba(255,248,220,0.9)";
    c.beginPath(); c.arc(W * 0.78, HORIZON * 0.35, 26, 0, Math.PI * 2); c.fill();
    c.fillStyle = "rgba(255,255,255,0.75)";                          // slow clouds
    for (let i = 0; i < 5; i++) {
      const x = ((i * 260 + clock * 6) % (W + 300)) - 150, y = 40 + rand(i) * 70;
      c.beginPath(); c.ellipse(x, y, 60, 14, 0, 0, Math.PI * 2); c.ellipse(x + 35, y - 8, 40, 13, 0, 0, Math.PI * 2); c.fill();
    }
    const shift = roadSlope(pos) * 900;                              // hills turn with the road
    [["#7d9bb5", 0.4], ["#5f8566", 0.8]].forEach(([colour, parallax], layer) => {
      c.fillStyle = colour; c.beginPath(); c.moveTo(0, HORIZON + 1);
      const step = (W * 2) / 48, start = -((shift * parallax) % (W * 2) + W * 2) % (W * 2);
      for (let rep = 0; rep < 2; rep++)
        hills[layer].forEach((h, i) => c.lineTo(start + rep * W * 2 + i * step, HORIZON - h));
      c.lineTo(W, HORIZON + 1); c.closePath(); c.fill();
    });
  }

  function drawGround(c) {
    c.fillStyle = "#6b9b4b"; c.fillRect(0, HORIZON, W, H - HORIZON);
    for (let i = Z_STEPS.length - 1; i > 0; i--) {
      const zf = Z_STEPS[i], zn = Z_STEPS[i - 1];
      const f = project(0, 0, zf), n = project(0, 0, zn);
      if (n.y < HORIZON) continue;
      const band = Math.floor((pos + zf) / 6) % 2 === 0;
      c.fillStyle = band ? "#6b9b4b" : "#649245";                     // grass bands give a sense of speed
      c.fillRect(0, f.y, W, n.y - f.y + 1);
      const edge = ROAD_HALF + 0.45;
      c.fillStyle = band ? "#c8c8c8" : "#a33a32";                     // kerb
      quad(c, f.x - edge * f.scale, f.x + edge * f.scale, f.y, n.x - edge * n.scale, n.x + edge * n.scale, n.y + 1);
      c.fillStyle = band ? "#5c5f65" : "#585b61";                     // asphalt
      quad(c, f.x - ROAD_HALF * f.scale, f.x + ROAD_HALF * f.scale, f.y, n.x - ROAD_HALF * n.scale, n.x + ROAD_HALF * n.scale, n.y + 1);
      c.fillStyle = "#ecebe4";                                        // edge lines + dashed centre line
      const lw = 0.14;
      for (const side of [-1, 1]) {
        const x = side * (ROAD_HALF - 0.3);
        quad(c, f.x + (x - lw) * f.scale, f.x + (x + lw) * f.scale, f.y, n.x + (x - lw) * n.scale, n.x + (x + lw) * n.scale, n.y + 1);
      }
      if (Math.floor((pos + zf) / 4) % 3 === 0)
        quad(c, f.x - lw * f.scale, f.x + lw * f.scale, f.y, n.x - lw * n.scale, n.x + lw * n.scale, n.y + 1);
    }
  }

  function roadsideObjects() {
    const list = [];
    const first = Math.floor(pos / 16);
    for (let k = first; k < first + 16; k++) {
      for (const side of [-1, 1]) {
        const s = k * 16 + rand(k * 3 + side) * 10, z = s - pos;
        if (z < 1.2 || z > 240) continue;
        const x = side < 0 ? -(ROAD_HALF + 3 + rand(k + 5) * 7) : ROAD_HALF + 6.5 + rand(k + 9) * 8;
        list.push({ type: rand(k * 7 + side) > 0.45 ? "tree" : "pine", x, z, h: 5 + rand(k * 11 + side) * 4 });
      }
    }
    if (sign && sign.s - pos > 1.2) list.push({ type: "sign", x: SIGN_X, z: sign.s - pos });
    return list.sort((a, b) => b.z - a.z);
  }

  function drawObject(c, o) {
    const base = project(o.x, 0, o.z), s = base.scale;
    if (base.x < -200 || base.x > W + 200) return;
    if (o.type === "tree") {
      c.fillStyle = "#6b4f34"; c.fillRect(base.x - 0.18 * s, base.y - o.h * 0.45 * s, 0.36 * s, o.h * 0.45 * s);
      c.fillStyle = "#3f7a3a"; c.beginPath(); c.arc(base.x, base.y - o.h * 0.62 * s, o.h * 0.3 * s, 0, Math.PI * 2); c.fill();
      c.fillStyle = "#4c8c44"; c.beginPath(); c.arc(base.x - o.h * 0.1 * s, base.y - o.h * 0.7 * s, o.h * 0.18 * s, 0, Math.PI * 2); c.fill();
    } else if (o.type === "pine") {
      c.fillStyle = "#5b432c"; c.fillRect(base.x - 0.12 * s, base.y - 0.8 * s, 0.24 * s, 0.8 * s);
      c.fillStyle = "#2f6136"; c.beginPath();
      c.moveTo(base.x, base.y - o.h * s); c.lineTo(base.x - o.h * 0.22 * s, base.y - 0.6 * s); c.lineTo(base.x + o.h * 0.22 * s, base.y - 0.6 * s);
      c.closePath(); c.fill();
    } else if (o.type === "sign") {
      const size = 1.05, centre = 2.55;
      c.fillStyle = "#8d949c"; c.fillRect(base.x - 0.05 * s, base.y - centre * s, 0.1 * s, centre * s);   // post
      const img = sign.img, ratio = img && img.naturalWidth ? img.naturalHeight / img.naturalWidth : 1;
      const w = size * s, h = size * ratio * s, x = base.x - w / 2, y = base.y - centre * s - h / 2;
      c.fillStyle = "#2b2f36"; c.fillRect(x - 0.04 * s, y - 0.04 * s, w + 0.08 * s, h + 0.08 * s);       // backing plate
      if (img && img.complete) c.drawImage(img, x, y, w, h);
      signRect = { x, y, w, h };
    }
  }

  function drawCar(c) {
    const bob = Math.sin(clock * 14) * 0.8 * (speed / CRUISE);
    const cx = W / 2, by = H - 16 + bob, bw = 236, bh = 92;
    c.fillStyle = "rgba(0,0,0,0.35)"; c.beginPath(); c.ellipse(cx, H - 10, bw * 0.6, 14, 0, 0, Math.PI * 2); c.fill();
    c.fillStyle = "#16181c"; c.fillRect(cx - bw / 2 + 8, by - 26, 38, 26); c.fillRect(cx + bw / 2 - 46, by - 26, 38, 26);   // tyres
    const body = c.createLinearGradient(0, by - bh, 0, by);
    body.addColorStop(0, "#3a4e6e"); body.addColorStop(1, "#23324a");
    c.fillStyle = body; c.beginPath(); c.roundRect(cx - bw / 2, by - bh, bw, bh - 14, 14); c.fill();
    c.fillStyle = "#2c3d59"; c.beginPath();                                                              // roof
    c.moveTo(cx - bw * 0.36, by - bh + 2); c.lineTo(cx - bw * 0.27, by - bh - 42); c.lineTo(cx + bw * 0.27, by - bh - 42);
    c.lineTo(cx + bw * 0.36, by - bh + 2); c.closePath(); c.fill();
    const glass = c.createLinearGradient(0, by - bh - 38, 0, by - bh);
    glass.addColorStop(0, "#8fb0cf"); glass.addColorStop(1, "#24364f");
    c.fillStyle = glass; c.beginPath();
    c.moveTo(cx - bw * 0.31, by - bh - 2); c.lineTo(cx - bw * 0.24, by - bh - 36); c.lineTo(cx + bw * 0.24, by - bh - 36);
    c.lineTo(cx + bw * 0.31, by - bh - 2); c.closePath(); c.fill();
    const braking = speed > 0.5 && targetSpeed < speed;
    c.fillStyle = braking ? "#ff2b2b" : "#9b1c1c";                                                       // tail lights
    c.fillRect(cx - bw / 2 + 12, by - bh + 16, 46, 14); c.fillRect(cx + bw / 2 - 58, by - bh + 16, 46, 14);
    if (braking) { c.fillStyle = "rgba(255,40,40,0.25)"; c.beginPath(); c.ellipse(cx - bw / 2 + 35, by - bh + 23, 46, 20, 0, 0, Math.PI * 2);
      c.ellipse(cx + bw / 2 - 35, by - bh + 23, 46, 20, 0, 0, Math.PI * 2); c.fill(); }
    c.fillStyle = "#f2f2f2"; c.fillRect(cx - 36, by - bh + 40, 72, 18);                                  // plate
    c.fillStyle = "#1c2430"; c.font = "bold 12px Segoe UI, Arial"; c.textAlign = "center"; c.fillText("TSR · 05", cx, by - bh + 53);
  }

  function drawOverlay() {
    octx.clearRect(0, 0, W, H);
    if (condition === "dark") {                                     // headlights (drawn unaffected by darkness)
      const g = octx.createLinearGradient(0, H, 0, HORIZON + 30);
      g.addColorStop(0, "rgba(255,244,210,0.22)"); g.addColorStop(1, "rgba(255,244,210,0)");
      octx.fillStyle = g; const far = project(0, 0, 45);
      quad(octx, W / 2 - 150, W / 2 + 150, H - 90, far.x - 3.2 * far.scale, far.x + 0.6 * far.scale, far.y);
    }
    if (sign && sign.captured && signRect && sign.s - pos > 1.5) {   // the crop that goes to the classifier
      const pad = 6, r = signRect;
      octx.strokeStyle = "#facc15"; octx.lineWidth = 2.5; octx.setLineDash([7, 5]);
      octx.strokeRect(r.x - pad, r.y - pad, r.w + 2 * pad, r.h + 2 * pad); octx.setLineDash([]);
      octx.font = "600 13px Segoe UI, Arial"; octx.textAlign = "right";
      const label = "cropped sign → classifier", tw = octx.measureText(label).width;
      octx.fillStyle = "rgba(15,23,42,0.8)"; octx.fillRect(r.x + r.w + pad - tw - 12, r.y - pad - 24, tw + 12, 20);
      octx.fillStyle = "#facc15"; octx.fillText(label, r.x + r.w + pad - 6, r.y - pad - 9);
    }
    octx.textAlign = "right"; octx.font = "600 13px Segoe UI, Arial"; octx.fillStyle = "rgba(255,255,255,0.92)";
    octx.fillText(`${Math.round(speed * 3.6)} km/h (scripted)`, W - 12, H - 12);
  }

  // ---------- animation ----------
  function update(dt) {
    if (running && performance.now() > holdUntil && !(sign && sign.captured && !sign.released)) targetSpeed = CRUISE;
    if (!running) targetSpeed = 0;
    if (speed < targetSpeed) speed = Math.min(targetSpeed, speed + ACCEL * dt);
    else speed = Math.max(targetSpeed, speed - (running ? DECEL : DECEL * 1.5) * dt);
    pos += speed * dt;
    if (sign && !sign.captured && sign.s - pos <= CAPTURE_Z) {      // sign close enough: capture it
      sign.captured = true; targetSpeed = 0; hooks.onCapture && hooks.onCapture(sign.meta);
    }
    if (sign && sign.s - pos < 0.8) sign = null;                   // passed: ask for the next sign
    if (!sign && !requesting) requestSign(pos + (running ? SIGN_GAP : 90));
  }

  function requestSign(s) {
    requesting = true;
    hooks.onNeedSign().then(({ img, meta }) => { sign = { s, img, meta, captured: false, released: false }; })
      .catch(() => {}).finally(() => { requesting = false; });
  }

  function frame(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000); lastTime = now; clock += dt;
    const drawStart = performance.now();
    update(dt);
    signRect = null;
    drawSky(ctx); drawGround(ctx);
    roadsideObjects().forEach(o => drawObject(ctx, o));
    drawCar(ctx); drawOverlay();
    drawTimes.push(performance.now() - drawStart); if (drawTimes.length > 120) drawTimes.shift();
    requestAnimationFrame(frame);
  }

  // ---------- public controls ----------
  return {
    init(sceneCanvas, overlayCanvas, callbacks) {
      ctx = sceneCanvas.getContext("2d"); octx = overlayCanvas.getContext("2d"); hooks = callbacks;
      requestAnimationFrame(frame);
    },
    start() { running = true; },
    pause() { running = false; },
    isRunning() { return running; },
    release(delayMs) {                                             // prediction shown: drive on after a pause
      if (sign) sign.released = true; holdUntil = performance.now() + delayMs;
    },
    next() {                                                       // bring the next sign to the capture point
      if (sign && !sign.captured) { pos = sign.s - CAPTURE_Z + 0.01; return; }
      this.replaceSign();
    },
    replaceSign() {                                                // drop the current sign, load a new one close by
      sign = null; requesting = true;
      hooks.onNeedSign().then(({ img, meta }) => { sign = { s: pos + CAPTURE_Z - 0.01, img, meta, captured: false, released: false }; })
        .catch(() => {}).finally(() => { requesting = false; });
    },
    reset() { running = false; pos = 0; speed = 0; targetSpeed = 0; sign = null; holdUntil = 0; },
    setCondition(name) { condition = name; },
    drawTimeMs() { return drawTimes.reduce((a, b) => a + b, 0) / Math.max(1, drawTimes.length); },
  };
})();
