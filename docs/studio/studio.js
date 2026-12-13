// lostwave studio: interface. Rendering happens in worker.js (Pyodide); this file only builds controls,
// keeps the state in the URL hash, plays the result and draws the waveform.
"use strict";
const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
const BARS = [2, 4, 8, 16, 32];
let meta = null;              // presets.json
let mode = "sfx";             // sfx | song
let current = null;           // preset or style name
let values = {};              // parameter values for the current preset
let ready = false, busy = false, pending = null, reqId = 0, lastUrl = null, peaks = null;
let userStarted = false;      // the user has clicked something: playing after a render is allowed

// ------------------------------------------------------------------ state <-> URL
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  const st = {};
  for (const [k, v] of h) st[k] = v;
  return st;
}
function writeHash() {
  const h = new URLSearchParams();
  h.set(mode, current);
  h.set("seed", $("seed").value);
  for (const [k, v] of Object.entries(values)) h.set(k, String(v));
  history.replaceState(null, "", "#" + h.toString());
}
function parseVal(spec, s) {
  if (s === undefined) return spec.default;
  if (spec.kind === "bool") return s === "true";
  if (spec.kind === "range") {
    const v = Number(s);
    return Number.isFinite(v) ? Math.min(spec.max, Math.max(spec.min, v)) : spec.default;
  }
  const c = spec.choices.find((x) => String(x) === s);
  return c === undefined ? spec.default : c;
}

// ------------------------------------------------------------------ controls
function specsFor() {
  if (mode === "sfx") return meta.sfx[current].params;
  const st = meta.styles[current];
  return [
    { name: "bars", label: "length", kind: "select", default: 8, choices: BARS,
      labels: BARS.map((b) => `${b} bars · ${Math.round((b * (st.beats_per_bar || 4) * 60) / st.bpm)} s`) },
    { name: "vocal", kind: "select", default: current === "ballad" ? "female" : "none",
      choices: ["none", ...meta.voices] },
  ].map((s) => (s.name === "bars" && st.bars < 8 ? { ...s, default: 4 } : s));
}
function fmt(spec, v) {
  if (spec.kind !== "range") return String(v);
  if (spec.int) return String(Math.round(v));
  const d = spec.step >= 1 ? 0 : spec.step >= 0.1 ? 1 : 2;
  return Number(v).toFixed(d);
}
function buildList() {
  const list = $("list");
  list.innerHTML = "";
  const names = mode === "sfx" ? Object.keys(meta.sfx) : Object.keys(meta.styles);
  for (const n of names) {
    const b = document.createElement("button");
    b.textContent = n.replaceAll("_", " ");
    b.setAttribute("aria-current", String(n === current));
    b.onclick = () => select(mode, n, {});
    list.appendChild(b);
  }
  $("tab-sfx").setAttribute("aria-selected", String(mode === "sfx"));
  $("tab-song").setAttribute("aria-selected", String(mode === "song"));
}
function buildParams() {
  const box = $("params");
  box.innerHTML = "";
  for (const spec of specsFor()) {
    const d = document.createElement("div");
    d.className = "p" + (spec.kind === "bool" ? " bool" : "");
    const id = "p-" + spec.name;
    const label = spec.label || spec.name.replaceAll("_", " ");
    if (spec.kind === "bool") {
      d.innerHTML = `<label for="${id}"><input type="checkbox" id="${id}"> ${label}</label>`;
      const el = d.querySelector("input");
      el.checked = values[spec.name];
      el.onchange = () => { values[spec.name] = el.checked; changed(); };
    } else if (spec.kind === "range") {
      d.innerHTML = `<label for="${id}"><span>${label}</span><output></output></label>
        <input type="range" id="${id}" min="${spec.min}" max="${spec.max}" step="${spec.step}">`;
      const el = d.querySelector("input"), out = d.querySelector("output");
      el.value = values[spec.name];
      out.textContent = fmt(spec, values[spec.name]);
      el.oninput = () => { out.textContent = fmt(spec, Number(el.value)); };
      el.onchange = () => { values[spec.name] = spec.int ? Math.round(Number(el.value)) : Number(el.value); changed(); };
    } else {
      d.innerHTML = `<label for="${id}"><span>${label}</span></label><select id="${id}"></select>`;
      const el = d.querySelector("select");
      spec.choices.forEach((c, i) => {
        const o = document.createElement("option");
        o.value = String(c); o.textContent = spec.labels ? spec.labels[i] : String(c);
        el.appendChild(o);
      });
      el.value = String(values[spec.name]);
      el.onchange = () => { values[spec.name] = spec.choices.find((x) => String(x) === el.value); changed(); };
    }
    box.appendChild(d);
  }
}
function select(m, name, st) {
  mode = m;
  current = name;
  values = {};
  for (const spec of specsFor()) values[spec.name] = parseVal(spec, st[spec.name]);
  if (st.seed !== undefined && /^\d+$/.test(st.seed)) $("seed").value = st.seed;
  const d = m === "sfx" ? meta.sfx[name] : meta.styles[name];
  $("title").textContent = name.replaceAll("_", " ");
  $("desc").textContent = d.description + (m === "song"
    ? ` (${d.bpm} bpm, key ${d.key}; renders a seamless loop.)` : "");
  buildList();
  buildParams();
  changed();
}
function changed() {
  writeHash();
  if ($("auto").checked) render();
}
function mutate() {
  $("seed").value = 1 + Math.floor(Math.random() * 99999);
  for (const spec of specsFor()) {
    if (spec.kind !== "range" || spec.name === "dur" || spec.name === "lang") continue;
    const span = spec.max - spec.min;
    const g = (Math.random() + Math.random() + Math.random() - 1.5) * 0.24 * span;  // ~N(0, 0.12 span)
    let v = Math.min(spec.max, Math.max(spec.min, Number(values[spec.name]) + g));
    v = spec.int ? Math.round(v) : Math.round(v / spec.step) * spec.step;
    values[spec.name] = Number(v.toFixed(4));
  }
  buildParams();
  changed();
}
function stepSeed(d) {
  $("seed").value = Math.max(0, (parseInt($("seed").value, 10) || 0) + d);
  changed();
}

// ------------------------------------------------------------------ rendering
function render() {
  if (!current) return;
  const req = { id: ++reqId, kind: mode, seed: parseInt($("seed").value, 10) || 0,
    bits: Number($("bits").value), lufs: $("lufs").checked ? (mode === "song" ? -18 : -16) : null };
  if (mode === "sfx") { req.preset = current; req.params = values; }
  else { req.style = current; req.bars = values.bars; req.vocal = values.vocal === "none" ? null : values.vocal; }
  if (!ready || busy) { pending = req; if (ready) setStatus("Rendering… (queued)", true); return; }
  send(req);
}
function send(req) {
  busy = true;
  setStatus(req.kind === "song" ? "Composing and rendering the music… (a few seconds per 8 bars)"
    : "Rendering…", true);
  worker.postMessage(req);
}
function setStatus(text, spin, err) {
  const s = $("status");
  s.className = "status" + (err ? " err" : "");
  s.innerHTML = (spin ? '<span class="spin"></span>' : "") + text;
}
worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "status") setStatus(m.text, true);
  else if (m.type === "fatal") setStatus("Could not start Python in this browser: " + m.error, false, true);
  else if (m.type === "ready") {
    ready = true;
    $("render").disabled = false;
    setStatus(`Ready: lostwave ${m.version} loaded in ${m.seconds.toFixed(1)} s.`);
    pending = null;  // a request made while loading is replaced by a fresh one with the current settings
    render();
  } else if (m.type === "result" || m.type === "error") {
    busy = false;
    const stale = m.id !== reqId;  // a newer request was made meanwhile
    if (pending) { const p = pending; pending = null; send(p); }
    if (stale) return;
    if (m.type === "error") setStatus("Error: " + m.error, false, true);
    else show(m.info, m.wav);
  }
};

worker.onerror = (e) => {
  e.preventDefault();
  setStatus("Could not start the Python worker: " + (e.message || "unknown error") +
    ". Check that the page is served over http(s), not opened as a file.", false, true);
};

function show(info, wav) {
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
  const a = $("audio");
  const wasPlaying = !a.paused;
  a.src = lastUrl;
  peaks = info.peaks;
  draw();
  const name = `lostwave_${current}_s${$("seed").value}.wav`;
  const dl = $("dl");
  dl.href = lastUrl; dl.download = name; dl.style.pointerEvents = ""; dl.style.opacity = ""; dl.removeAttribute("aria-disabled");
  $("play").disabled = false;
  const extra = info.bpm ? ` · ${info.bars} bars at ${info.bpm} bpm, key ${info.key} · stems: ${info.stems.join(", ")}` : "";
  $("info").textContent = `${info.seconds.toFixed(2)} s · ${info.channels === 1 ? "mono" : "stereo"} · ` +
    `${info.lufs} LUFS · peak ${info.true_peak} dBTP · rendered in ${(info.ms / 1000).toFixed(2)} s${extra}`;
  setStatus("");
  if (wasPlaying || userStarted) a.play().catch(() => {});
}

// ------------------------------------------------------------------ playback and waveform
function draw() {
  const c = $("wave"), g = c.getContext("2d");
  const W = c.width, H = c.height, a = $("audio");
  g.clearRect(0, 0, W, H);
  if (!peaks) return;
  const pos = a.duration ? a.currentTime / a.duration : 0;
  const n = peaks.length, bw = W / n;
  for (let i = 0; i < n; i++) {
    const h = Math.max(1, peaks[i] * (H / 2 - 6));
    g.fillStyle = i / n < pos ? "#d9a441" : "#6f6c66";
    g.fillRect(i * bw, H / 2 - h, Math.max(1, bw - 0.5), 2 * h);
  }
}
function tick() { draw(); if (!$("audio").paused) requestAnimationFrame(tick); }
function togglePlay() {
  const a = $("audio");
  if (!a.src) return;
  userStarted = true;
  if (a.paused) a.play().then(() => requestAnimationFrame(tick)).catch(() => {});
  else a.pause();
}
function playIcon(playing) {
  const b = $("play");
  b.classList.toggle("playing", playing);
  b.title = playing ? "Pause (Space)" : "Play (Space)";
  b.setAttribute("aria-label", playing ? "Pause" : "Play");
}
$("audio").onplay = () => { playIcon(true); requestAnimationFrame(tick); };
$("audio").onpause = () => { playIcon(false); draw(); };
$("audio").onended = () => { $("audio").currentTime = 0; playIcon(false); draw(); };
$("wave").onclick = (e) => {
  const a = $("audio");
  if (!a.duration) return;
  const r = e.currentTarget.getBoundingClientRect();
  a.currentTime = ((e.clientX - r.left) / r.width) * a.duration;
  userStarted = true;
  a.play().catch(() => {});
};

// ------------------------------------------------------------------ wiring
$("play").onclick = togglePlay;
$("render").onclick = () => { userStarted = true; render(); };
$("mutate").onclick = () => { userStarted = true; mutate(); };
$("seed-up").onclick = () => stepSeed(1);
$("seed-dn").onclick = () => stepSeed(-1);
$("seed").onchange = () => changed();
$("lufs").onchange = $("bits").onchange = () => render();
$("tab-sfx").onclick = () => select("sfx", Object.keys(meta.sfx).includes("footstep") ? "footstep" : Object.keys(meta.sfx)[0], {});
$("tab-song").onclick = () => select("song", Object.keys(meta.styles)[0], {});
$("share").onclick = async () => {
  writeHash();
  try { await navigator.clipboard.writeText(location.href); setStatus("Link copied."); }
  catch { setStatus("Copy this address from the address bar: " + location.href); }
};
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea") && e.target.type !== "range" && e.target.type !== "checkbox") return;
  if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "m" || e.key === "M") { userStarted = true; mutate(); }
  else if (e.key === "ArrowRight" && e.target.type !== "range") stepSeed(1);
  else if (e.key === "ArrowLeft" && e.target.type !== "range") stepSeed(-1);
});

fetch("presets.json").then((r) => r.json()).then((data) => {
  meta = data;
  const st = readHash();
  if (st.song && meta.styles[st.song]) select("song", st.song, st);
  else select("sfx", st.sfx && meta.sfx[st.sfx] ? st.sfx : "footstep", st);
}).catch((e) => setStatus("Could not load presets.json: " + e, false, true));
