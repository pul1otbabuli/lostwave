// lostwave studio: Python (Pyodide) in a Web Worker, so rendering never freezes the page.
// The sound is computed by the same lostwave code as `pip install lostwave`, bundled next to this file.
// A module worker: importScripts() of the CDN script failed in Chrome, a static import works everywhere.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const PY_HELPERS = `
import inspect, json, sys
import numpy as np
sys.path.insert(0, "/home/pyodide")
import lostwave as lw
from lostwave import loudness

def _cast(fn, params):
    sig = inspect.signature(fn).parameters
    out = {}
    for k, v in params.items():
        if k not in sig:
            continue
        d = sig[k].default
        if isinstance(d, bool):
            v = bool(v)
        elif isinstance(d, int):
            v = int(round(float(v)))
        elif isinstance(d, float):
            v = float(v)
        out[k] = v
    return out

def _finish(x, bits, extra):
    lw.write_wav("/tmp/out.wav", x, bits=int(bits))
    m = np.asarray(x) if np.ndim(x) == 1 else np.asarray(x).mean(axis=1)
    W = 1000
    k = max(len(m) // W, 1)
    a = np.abs(m[: k * min(W, len(m) // k)])
    peaks = a.reshape(-1, k).max(axis=1)
    peaks = peaks / (peaks.max() + 1e-12)
    info = {"seconds": len(x) / lw.SR, "channels": 1 if np.ndim(x) == 1 else int(np.shape(x)[1]),
            "peaks": np.round(peaks, 3).tolist(), "lufs": round(float(loudness.lufs(x)), 1),
            "true_peak": round(float(loudness.true_peak_db(x)), 1)}
    info.update(extra)
    return json.dumps(info)

def render_sfx(js):
    a = json.loads(js)
    fn = lw.REGISTRY[a["preset"]]
    x = lw.make(a["preset"], seed=int(a["seed"]), lufs=a.get("lufs"), **_cast(fn, a.get("params", {})))
    return _finish(x, a.get("bits", 24), {})

def render_song(js):
    a = json.loads(js)
    song = lw.compose(a["style"], seed=int(a["seed"]), bars=int(a["bars"]) if a.get("bars") else None,
                      vocal=a.get("vocal") or None)
    mix, stems = song.render(loop=True, lufs=a.get("lufs"))
    return _finish(mix, a.get("bits", 24), {"bpm": song.bpm, "bars": song.bars, "key": song.key,
                                            "stems": list(stems)})
`;

let py = null;
const status = (text) => postMessage({ type: "status", text });

async function boot() {
  const t0 = performance.now();
  status("Loading Python (Pyodide)…");
  py = await loadPyodide({ indexURL: PYODIDE });
  status("Loading numpy and scipy (about 17 MB the first time, cached afterwards)…");
  await py.loadPackage(["numpy", "scipy"]);
  status("Loading lostwave…");
  const buf = await (await fetch("lostwave.zip", { cache: "no-cache" })).arrayBuffer();
  py.unpackArchive(buf, "zip", { extractDir: "/home/pyodide" });
  status("Importing lostwave…");
  py.runPython(PY_HELPERS);
  const version = py.runPython("lw.__version__");
  postMessage({ type: "ready", version, seconds: (performance.now() - t0) / 1000 });
}

const ready = boot().catch((e) => postMessage({ type: "fatal", error: String(e && e.message || e) }));

self.onmessage = async (ev) => {
  const req = ev.data;
  await ready;
  if (!py) return;
  const t0 = performance.now();
  try {
    const fn = req.kind === "song" ? "render_song" : "render_sfx";
    const info = JSON.parse(py.globals.get(fn)(JSON.stringify(req)));
    const wav = py.FS.readFile("/tmp/out.wav");
    info.ms = performance.now() - t0;
    postMessage({ type: "result", id: req.id, info, wav }, [wav.buffer]);
  } catch (e) {
    const msg = String(e && e.message || e).trim().split("\n").filter(Boolean).pop();
    postMessage({ type: "error", id: req.id, error: msg });
  }
};
