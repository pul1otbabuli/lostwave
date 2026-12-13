"""Собрать демо-страницу для GitHub Pages: рендер SFX и музыки в MP3, спектрограммы, docs/index.html.

Запуск из корня проекта (нужны extras demo: matplotlib, soundfile):
    python tools/build_demo.py              # полная сборка в docs/
    python tools/build_demo.py --quick --out out/demo_quick   # быстрая проверка (подмножество)

Страница статическая: один HTML, встроенные CSS/JS, без внешних шрифтов и библиотек.
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.signal import stft  # noqa: E402

import lostwave as lw  # noqa: E402
from lostwave.core import SR, to_mono  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/pul1otbabuli/lostwave"
SITE = "https://pul1otbabuli.github.io/lostwave/"
SEEDS = (1, 2, 3)
MAX_SONG_SECONDS = 36.0

# Витрина: по итогам прослушивания человеком (README, раздел Listening notes), а не по метрикам.
SHOWCASE_SFX = ("footstep", "drone", "rope", "speech", "impact", "stinger", "rain", "notify", "jingle")
SHOWCASE_SONGS = ("music_box_lullaby", "ballad")
SFX_PARAMS = {"drone": {"dur": 10.0}, "ambience": {"dur": 12.0}, "impact": {"metal": 0.4},
              # природные петли в демо - по 8 с (хватает, чтобы услышать; страница укладывается в бюджет)
              "rain": {"dur": 8.0}, "wind": {"dur": 8.0}, "fire": {"dur": 8.0}, "water": {"dur": 8.0}}

EN_SFX = {
    "ambience": "Room tone loop: ventilation air, low rumble, rare drips and distant muffled thuds.",
    "bell": "Distant bell or gong from modal synthesis; dull makes it muffled.",
    "breath": "Breathing in and out: air noise through vocal-tract formants; panic speeds it up, close puts it right at your ear.",
    "rope": "Rope straining over a wooden block (wood) or a steel cable grinding over a metal block (metal). Stick-slip friction model.",
    "drip": "A single water drop with a rising pitch blip and a wet cellar tail.",
    "drone": "Dark humming drone loop: detuned saws, sub, slow dissonance, breathing filter.",
    "fluorescent": "Fluorescent tube hum at 50/60 Hz with random flicker and clicks.",
    "footstep": "One footstep (concrete, wood, metal, gravel): heel and toe exciting a modal floor; wood is dull and the board creaks after some steps (creak), gravel is hundreds of tiny stone clicks. Render 6-10 seeds for a random container.",
    "heartbeat": "Lub-dub heartbeat with an uneven rhythm; muffled moves it under water or inside the chest.",
    "impact": "Heavy hit, door slam or fall: a short contact pulse exciting dozens of structural modes, then rattle; size and metal control it.",
    "scrape": "A metal object dragged over metal or stone: stick-slip friction exciting both bodies (dragging, chains, crates).",
    "static": "Radio/TV interference: band-limited hiss, crackle and a drifting whine.",
    "stinger": "Jump scare: reverse-reverb swell, a beat of silence, a heavy hit, then bowed-metal screeches and a groan.",
    "vhs": "Worn VHS tape: a dark chord on stretched tape, head-switching ticks, hiss and dropouts.",
    "crt_whine": "Old CRT TV: 15.6 kHz line whine (not everyone can hear it) over transformer hum.",
    "vinyl_crackle": "A record with no music: dense fine crackle, dust pops, surface hiss, a scratch every revolution.",
    "numbers_station": "Shortwave numbers station: a call-sign melody, then a wordless synthetic voice in AM static.",
    "geiger": "Geiger counter: Poisson clicks through a tiny speaker; intensity from background to danger.",
    "relay": "Electromechanical relay or switchboard: a small bright steel click with contact bounce and a dull case knock.",
    "typewriter": "Mechanical typewriter: key, type bar on the platen and escapement tick for every letter; bell and carriage return.",
    "distant_siren": "Air-raid siren far away: slow mechanical wail, city echo, wind carrying the sound.",
    "radio_tuning": "Turning a radio dial: static, heterodyne whistles, fragments of stations.",
    "whisper": "Wordless whispering from formant-filtered noise, several voices panned around you.",
    "speech": "Speech in a made-up language: it sounds like a language you almost understand, but there are no words. Voices: male, female, child, old, creature.",
    "murmur": "Muttering under the breath; with voices > 1 a murmuring crowd or a prayer behind a wall.",
    "humming": "Someone humming a lullaby with closed lips, or softly on made-up syllables.",
    "ui_click": "Interface click for games and apps: tap, tick, toggle on/off, key; plastic, wood, glass, metal, soft, pop. Brightness and size shape it.",
    "notify": "Notification and feedback chime: message, success, error, warning, reminder; glass, marimba, soft synth or 8-bit.",
    "whoosh": "Whoosh for transitions, swings and fly-bys: band-passed air that follows the loudness, panned across.",
    "jump": "Jump: 8-bit sweep up, cartoon spring boing, or a soft realistic push-off with cloth rustle.",
    "coin": "Pick up a coin or item: an 8-bit chip triangle jumping a fifth, a bare square jump, a quick arpeggio, or a glassy chime with sparkles.",
    "powerup": "Power-up, heal or spell: rising 8-bit arpeggio, gathering magic (whispering chord resonances, opening pad, bells), or cute sparkles.",
    "hit": "Combat hit: punch (swish, body thud, skin slap), sword clash (dense metal ring, scrape and a long tail), blunt wooden hit, or 8-bit noise hit.",
    "explosion": "Heavy explosion: pressure wave, overdriven bass, seconds of rolling rumble, debris, optional shockwave; or a firecracker pop.",
    "laser": "Laser or blaster: 8-bit pew, springy sci-fi blaster with metallic echo, or an electric zap.",
    "gunshot": "Gunshot: blast wave, gas pop, pressure punch and mic overload; pistol, rifle (bullet crack), shotgun; outdoor echo built from reflections of the shot, or a room.",
    "jingle": "Short event jingle: win, level up, lose, game over, start, secret, doom; 8-bit, bright or dark.",
    "rain": "Rain loop: street, leaves, roof, window or lake surface; from light drops to a downpour, optional thunderstorm.",
    "wind": "Wind loop: gusts, low rumble, whistling in gaps and howling in a storm; from a breeze to a hurricane.",
    "fire": "Fire loop: crackling and snapping logs, sizzling sap, soft flames; candle, campfire, or a roaring bonfire.",
    "water": "Water loop: babbling brook, surf waves, cave drips with echo, rising air bubbles, or boiling (cauldron, flask).",
}
EN_STYLES = {
    "dark_ambient": "Slow voice-led pads, sub, choir swells, sparse felt piano high up, distant metal",
    "music_box_lullaby": "Music-box lullaby in 3/4: question/answer phrases with a cadence home; single tines drift out of tune as it plays",
    "industrial_pulse": "Euclidean kick, metal and hats, pulsing root bass, overdriven stabs, a riser before the loop point",
    "tension_chase": "Sixteenth-note ostinato, euclidean toms, backbeat, eighth-note bass, string motif, cluster hits",
    "piano_lament": "Felt piano melody over broken chords; strings and a cello root enter in the second half",
    "ballad": "A whole song with a singer in a made-up language: intro, verse, chorus, verse, chorus, outro; the chorus repeats its words",
}

BG = "#111213"
# однотонная шкала для тёмного фона: тишина = фон, громко = светло-голубой
CMAP = LinearSegmentedColormap.from_list("lw_dark", [BG, "#0f4a96", "#257de0", "#84b9f3", "#e8f2fd"])


# ------------------------------------------------------------------ рендер
def write_mp3(path: Path, x: np.ndarray) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1, 1).astype(np.float32), SR, format="MP3",
             bitrate_mode="VARIABLE", compression_level=0.55)
    return path.stat().st_size


def spectrogram_png(path: Path, x: np.ndarray, w: float = 6.4, h: float = 1.6) -> None:
    f, t, z = stft(to_mono(x), SR, nperseg=1024, noverlap=768, boundary=None, padded=False)
    db = 20 * np.log10(np.abs(z) + 1e-9)
    db -= db.max()
    keep = (f >= 30) & (f <= 16000)
    fig = plt.figure(figsize=(w, h), dpi=100, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.pcolormesh(t, f[keep], db[keep], cmap=CMAP, vmin=-80, vmax=0, shading="auto", rasterized=True)
    ax.set_yscale("log")
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)


def song_bars(style: str) -> int:
    d = lw.music.STYLE_DEFAULTS[style]
    bar_s = d["beats_per_bar"] * 60.0 / d["bpm"]
    return max(1, min(d["bars"], int(MAX_SONG_SECONDS // bar_s)))


def render_all(out: Path, presets, styles, seeds, bars_override=None, log=print, wav_dir: Path | None = None) -> dict:
    """Отрендерить MP3 и спектрограммы в out/demo; если задан wav_dir, туда же пишутся WAV (16 бит)
    для загрузки в GitHub Release (ссылки «Download WAV» на странице ведут на ассеты релиза)."""
    data = {"sfx": [], "songs": []}
    audio, img = out / "demo" / "audio", out / "demo" / "img"
    for name in presets:
        params = SFX_PARAMS.get(name, {})
        files = []
        for s in seeds:
            x = lw.make(name, seed=s, **params)
            rel = f"demo/audio/sfx/{name}_{s}.mp3"
            write_mp3(out / rel, x)
            wav = f"lostwave-{name}-seed{s}.wav"
            if wav_dir is not None:
                lw.write_wav(wav_dir / wav, x, bits=16)
            files.append({"seed": s, "src": rel, "sec": round(len(x) / SR, 2), "wav": wav})
            if s == seeds[0]:
                spectrogram_png(img / f"sfx_{name}.png", x)
        doc = EN_SFX.get(name) or (lw.REGISTRY[name].__doc__ or "").strip().splitlines()[0]
        data["sfx"].append({"name": name, "doc": doc, "files": files, "img": f"demo/img/sfx_{name}.png",
                            "params": params, "loop": name in lw.LOOP_PRESETS})
        log(f"sfx   {name}")
    for style in styles:
        bars = bars_override or song_bars(style)
        song = lw.compose(style, seed=1, bars=bars)
        mix, stems = song.render()
        write_mp3(audio / "music" / style / "mix.mp3", mix)
        if wav_dir is not None:
            lw.write_wav(wav_dir / f"lostwave-{style}-mix.wav", mix, bits=16)
        st = []
        for k, v in stems.items():
            write_mp3(audio / "music" / style / f"{k}.mp3", v)
            st.append({"name": k, "src": f"demo/audio/music/{style}/{k}.mp3"})
        spectrogram_png(img / f"music_{style}.png", mix, w=9.6, h=1.8)
        doc = EN_STYLES.get(style) or " ".join((lw.STYLES[style].__doc__ or "").split()).split(". ")[0].rstrip(".")
        data["songs"].append({"style": style, "doc": doc, "bpm": song.bpm, "bpb": song.beats_per_bar, "bars": bars,
                              "key": song.key, "scale": song.scale.mode, "loop_seconds": song.loop_samples / SR,
                              "mix": f"demo/audio/music/{style}/mix.mp3", "stems": st,
                              "wav": f"lostwave-{style}-mix.wav",
                              "img": f"demo/img/music_{style}.png"})
        log(f"music {style} ({bars} bars, {len(st)} stems)")
    return data


# ------------------------------------------------------------------ страница
CSS = r"""
:root{--bg:#111213;--panel:#1a1b1d;--panel2:#202225;--line:#2c2f33;--ink:#e9e6df;--muted:#9a9790;
--amber:#d9a441;--amber-dim:#8a6a2c;--blue:#84b9f3}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);
font-family:system-ui,-apple-system,"Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,"Noto Sans",sans-serif;
font-size:16px;line-height:1.5;-webkit-font-smoothing:antialiased}
button,input,select,textarea,code,kbd,pre{font-family:inherit}
.card{scroll-margin-top:16px}.card:target{outline:2px solid var(--amber);outline-offset:2px}
.video{display:block;width:100%;max-width:960px;margin:34px 0 0;border:1px solid var(--line);border-radius:8px;
background:#000;aspect-ratio:16/9}
body::before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.07;z-index:0;
background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>")}
main,header,footer{position:relative;z-index:1;max-width:1120px;margin:0 auto;padding:0 20px}
a{color:var(--amber)}a:hover{color:#f0c169}
header{padding-top:56px;padding-bottom:28px;border-bottom:1px solid var(--line)}
.logo{font-size:clamp(40px,8vw,76px);font-weight:800;letter-spacing:-.04em;margin:0;line-height:1}
.logo span{color:var(--amber)}
.tag{font-size:clamp(17px,2.4vw,21px);color:var(--muted);max-width:760px;margin:14px 0 22px}
.install{display:inline-flex;gap:10px;align-items:center;background:var(--panel);border:1px solid var(--line);
border-radius:6px;padding:10px 14px;font-weight:600;letter-spacing:.01em}
.install b{color:var(--amber);font-weight:700}
.links a.try{color:var(--amber);font-weight:600}
.links{margin-top:16px;display:flex;gap:18px;flex-wrap:wrap;font-weight:600}
.facts{display:flex;flex-wrap:wrap;gap:8px;margin-top:20px}
.facts span{font-size:13px;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:3px 10px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.16em;color:var(--amber);margin:44px 0 6px}
.lead{color:var(--muted);margin:0 0 18px;max-width:780px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden;min-width:0}
p,h1,h3,.meta{overflow-wrap:anywhere}
.card img{display:block;width:100%;height:96px;object-fit:cover;background:var(--bg);border-bottom:1px solid var(--line)}
.song img{height:120px}
.body{padding:12px 14px 14px}
.title{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.title h3{margin:0;font-size:17px;letter-spacing:-.01em}
.meta{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.doc{font-size:14px;color:var(--muted);margin:4px 0 10px}
.seeds{display:flex;gap:6px;flex-wrap:wrap}
button{font:inherit;cursor:pointer;color:var(--ink);background:var(--panel2);border:1px solid var(--line);
border-radius:5px;padding:6px 11px;font-size:14px;font-weight:600}
button:hover{border-color:var(--amber-dim)}
button.on{background:var(--amber);color:#17130b;border-color:var(--amber)}
button:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.stems{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.stems button{font-size:13px;padding:4px 9px}
.stems button[aria-pressed=false]{opacity:.45;text-decoration:line-through}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--amber);border:1px solid var(--amber-dim);
border-radius:3px;padding:1px 6px}
.note{font-size:13px;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{display:inline-block;padding:6px 12px;border:1px solid var(--amber-dim);border-radius:999px;font-weight:600;
text-decoration:none;background:var(--panel)}
.tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:10px;font-size:13px;color:var(--muted)}
.tools a{margin:0 2px}.tools button{font-size:12px;padding:3px 8px}
footer{border-top:1px solid var(--line);margin-top:56px;padding-top:22px;padding-bottom:48px;color:var(--muted);font-size:14px}
@media (max-width:560px){header{padding-top:34px}.grid{grid-template-columns:minmax(0,1fr)}
main,header,footer{padding:0 14px}.install{font-size:15px}}
"""

JS = r"""
const ctx = () => (window._ac ||= new (window.AudioContext || window.webkitAudioContext)());
const cache = new Map();
async function buf(url){ if(!cache.has(url)){ cache.set(url, fetch(url).then(r=>r.arrayBuffer()).then(b=>ctx().decodeAudioData(b))); } return cache.get(url); }
let current = null;
function stopAll(){ if(current){ current.stop(); current = null; } }

class OneShot{ constructor(btn){ this.btn=btn; }
  async play(){ stopAll(); current=this; this.btn.classList.add('on');
    const b = await buf(this.btn.dataset.src); if(current!==this) return;
    const s = ctx().createBufferSource(); s.buffer=b; s.loop = this.btn.dataset.loop==='1';
    s.connect(ctx().destination); s.onended=()=>{ if(current===this){ current=null; } this.btn.classList.remove('on'); };
    s.start(); this.src=s; }
  stop(){ this.btn.classList.remove('on'); try{ this.src && this.src.stop(); }catch(e){} } }

class Stems{ constructor(card){ this.card=card; this.btn=card.querySelector('.play');
    this.toggles=[...card.querySelectorAll('.stems button')]; this.loopSec=parseFloat(card.dataset.loop);
    this.toggles.forEach((t,i)=>t.addEventListener('click',()=>this.toggle(i))); }
  async play(){ stopAll(); current=this; this.btn.classList.add('on'); this.btn.textContent='Loading…';
    const bufs = await Promise.all(this.toggles.map(t=>buf(t.dataset.src))); if(current!==this) return;
    const t0 = ctx().currentTime + 0.15; this.nodes=[];
    bufs.forEach((b,i)=>{ const s=ctx().createBufferSource(); s.buffer=b; s.loop=true; s.loopStart=0;
      s.loopEnd=Math.min(this.loopSec, b.duration); const g=ctx().createGain();
      g.gain.value = this.toggles[i].getAttribute('aria-pressed')==='true' ? 1 : 0;
      s.connect(g).connect(ctx().destination); s.start(t0); this.nodes.push({s,g}); });
    this.btn.textContent='■ Stop'; }
  toggle(i){ const t=this.toggles[i]; const on=t.getAttribute('aria-pressed')!=='true'; t.setAttribute('aria-pressed', on);
    if(this.nodes){ this.nodes[i].g.gain.setTargetAtTime(on?1:0, ctx().currentTime, 0.03); } }
  stop(){ this.btn.classList.remove('on'); this.btn.textContent='▶ Play loop';
    (this.nodes||[]).forEach(n=>{ try{ n.s.stop(); }catch(e){} }); this.nodes=null; } }

document.querySelectorAll('[data-src].shot').forEach(b=>{ const p=new OneShot(b);
  b.addEventListener('click',()=>{ if(current===p){ stopAll(); } else { p.play(); } }); });
document.querySelectorAll('.song').forEach(c=>{ const p=new Stems(c);
  c.querySelector('.play').addEventListener('click',()=>{ if(current===p){ stopAll(); } else { p.play(); } }); });
document.addEventListener('keydown',e=>{ if(e.key==='Escape') stopAll(); });
document.querySelectorAll('.shot').forEach(b=>b.addEventListener('click',()=>{ b.closest('.card').dataset.seed=b.dataset.seed; }));
document.querySelectorAll('.copy').forEach(b=>b.addEventListener('click',async()=>{
  const c=b.closest('.card'); const cmd=c.dataset.cmd.replace('SEED', c.dataset.seed||'1');
  try{ await navigator.clipboard.writeText(cmd); b.textContent='Copied'; }
  catch(e){ window.prompt('Copy the command:', cmd); }
  setTimeout(()=>{ b.textContent='Copy command'; }, 1500); }));
"""


def _release_url(asset: str) -> str:
    return f"{REPO}/releases/download/v{lw.__version__}/{asset}"


def _sfx_cmd(s: dict) -> str:
    sets = "".join(f" --set {k}={v}" for k, v in s["params"].items())
    return f'lostwave render {s["name"]} --seed SEED{sets} -o {s["name"]}.wav'


def _sfx_card(s: dict, badge: bool = False) -> str:
    e = html.escape
    params = ", ".join(f"{k}={v}" for k, v in s["params"].items())
    btns = "".join(f'<button class="shot" data-src="{e(f["src"])}" data-seed="{f["seed"]}" data-loop="{int(s["loop"])}" '
                   f'aria-label="Play {e(s["name"])} seed {f["seed"]}">▶ seed {f["seed"]}</button>' for f in s["files"])
    wavs = " ".join(f'<a href="{e(_release_url(f["wav"]))}" download>{f["seed"]}</a>' for f in s["files"])
    meta = f'{s["files"][0]["sec"]:.1f} s' + (" · loop" if s["loop"] else "")
    return (f'<article class="card" id="{e(s["name"])}" data-cmd="{e(_sfx_cmd(s))}" data-seed="{s["files"][0]["seed"]}">'
            f'<img src="{e(s["img"])}" alt="Spectrogram of {e(s["name"])}" loading="lazy" decoding="async">'
            f'<div class="body"><div class="title"><h3>{e(s["name"])}</h3><span class="meta">{meta}</span></div>'
            f'<p class="doc">{e(s["doc"])}' + (f' <span class="meta">({e(params)})</span>' if params else "")
            + f'</p><div class="row">{"<span class=badge>showcase</span>" if badge else ""}'
            f'<div class="seeds">{btns}</div></div>'
            f'<div class="tools"><span>WAV seed {wavs}</span><button class="copy" type="button">Copy command</button>'
            f'</div></div></article>')


def _song_card(s: dict, badge: bool = False) -> str:
    e = html.escape
    toggles = "".join(f'<button aria-pressed="true" data-src="{e(t["src"])}">{e(t["name"])}</button>' for t in s["stems"])
    meta = f'{s["bpm"]:g} bpm · {s["bpb"]}/4 · {s["key"]} {s["scale"].replace("_", " ")} · {s["bars"]} bars'
    cmd = f'lostwave song {s["style"]} --seed 1 --bars {s["bars"]} --stems -o {s["style"]}'
    return (f'<article class="card song" id="{e(s["style"])}" data-cmd="{e(cmd)}" data-loop="{s["loop_seconds"]:.6f}">'
            f'<img src="{e(s["img"])}" alt="Spectrogram of {e(s["style"])}" loading="lazy" decoding="async"><div class="body">'
            f'<div class="title"><h3>{e(s["style"])}</h3></div><div class="meta">{e(meta)}</div>'
            f'<p class="doc">{e(s["doc"])}.</p><div class="row">{"<span class=badge>showcase</span>" if badge else ""}'
            f'<button class="play">▶ Play loop</button><span class="note">toggle stems while it plays</span></div>'
            f'<div class="stems" aria-label="Stems">{toggles}</div>'
            f'<div class="tools"><a href="{e(_release_url(s["wav"]))}" download>WAV mix</a>'
            f'<button class="copy" type="button">Copy command</button></div></div></article>')


VIDEO = "demo/lostwave-30s.mp4"


def build_page(data: dict, out: Path, total_mb: float) -> Path:
    poster = VIDEO.replace(".mp4", "-poster.jpg")
    poster_attr = f' poster="{poster}"' if (out / poster).exists() else ""
    video = (f'<video class="video" controls preload="none" playsinline{poster_attr} src="{VIDEO}"></video>'
             if (out / VIDEO).exists() else "")
    sfx = {s["name"]: s for s in data["sfx"]}
    songs = {s["style"]: s for s in data["songs"]}
    shown = [n for n in (*SHOWCASE_SFX, *SHOWCASE_SONGS) if n in sfx or n in songs]
    show = "".join(f'<a class="chip" href="#{html.escape(n)}">{html.escape(n)}</a>' for n in shown)
    song_cards = "".join(_song_card(s, s["style"] in SHOWCASE_SONGS) for s in data["songs"])
    sfx_cards = "".join(_sfx_card(s, s["name"] in SHOWCASE_SFX) for s in data["sfx"])
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>lostwave: procedural horror audio in pure Python</title>
<meta name="description" content="Listen: SFX and generative music rendered by lostwave, a pure-Python procedural audio library. No samples, no neural networks. Generated sounds are CC0.">
<meta property="og:title" content="lostwave: procedural horror audio in pure Python">
<meta property="og:description" content="SFX presets and generative music with stems and seamless loops. No samples, no neural nets.">
<meta property="og:type" content="website">
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}social-preview.png">
<meta property="og:image:width" content="1280"><meta property="og:image:height" content="640">
<meta property="og:image:alt" content="lostwave logo over a spectrogram of generated horror sounds">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="lostwave: procedural horror audio in pure Python">
<meta name="twitter:description" content="SFX presets and generative music with stems and seamless loops. No samples, no neural nets. CC0 output.">
<meta name="twitter:image" content="{SITE}social-preview.png">
<link rel="canonical" href="{SITE}">
<style>{CSS}</style></head><body>
<header>
<h1 class="logo">lost<span>wave</span></h1>
<p class="tag">Procedural horror &amp; atmospheric game audio in pure Python. SFX and generative music with stems and seamless loops, reproducible from a seed. No samples, no neural networks.</p>
<div class="install">$ <b>pip install lostwave</b></div>
<div class="links"><a class="try" href="studio/">Studio: make sounds in your browser</a><a href="{REPO}">GitHub</a><a href="{REPO}#readme">Docs</a><a href="{REPO}/blob/main/docs/ue5.md">UE5</a><a href="{REPO}/blob/main/docs/godot.md">Godot</a><a href="{REPO}/blob/main/docs/unity.md">Unity</a></div>
<div class="facts"><span>numpy + scipy only</span><span>48 kHz WAV</span><span>stems sum to the mix</span><span>sample-accurate loops</span><span>generated audio is CC0</span></div>
</header>
<main>
{video}
<h2>Showcase</h2>
<p class="lead">Start here: these passed a human listening pass (see the <a href="{REPO}#listening-notes">listening notes</a>). Each link jumps to its card below, marked <span class="badge">showcase</span>. Every sound on this page was rendered by the library from a seed; nothing is recorded.</p>
<div class="chips">{show}</div>
<h2>Music styles</h2>
<p class="lead">Each style is a seamless loop. Press play, then switch stems on and off: they are separate files that sum exactly to the mix, ready for vertical layering in a game engine.</p>
<div class="grid">{song_cards}</div>
<h2>SFX presets</h2>
<p class="lead">Three seeds per preset: same character, different take. Spectrograms show seed 1.</p>
<div class="grid">{sfx_cards}</div>
<p class="note" style="margin-top:22px">Demo audio is MP3 to keep the page light ({total_mb:.1f} MB). Browsers may add a few milliseconds of codec padding at the loop point; the WAV files from the library loop sample-accurately. Press Esc to stop.</p>
</main>
<footer>lostwave is MIT-licensed. Audio generated with it, including everything on this page, is CC0 1.0. Built with Python, numpy and scipy, written with LLM assistance and checked by an automated test suite. <a href="{REPO}">Source on GitHub</a>.</footer>
<script>{JS}</script>
</body></html>
"""
    p = out / "index.html"
    p.write_text(page, encoding="utf-8")
    return p


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Сборка демо-страницы lostwave")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    ap.add_argument("--quick", action="store_true", help="подмножество для быстрой проверки")
    ap.add_argument("--wav", help="папка для WAV-ассетов релиза (ссылки Download WAV на странице)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    wav_dir = Path(a.wav) if a.wav else None
    if wav_dir is not None:
        wav_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("audio", "img"):            # видео demo/lostwave-30s.mp4 (tools/make_video.py) не трогаем
        if (out / "demo" / sub).exists():
            shutil.rmtree(out / "demo" / sub)
    if a.quick:
        data = render_all(out, ["footstep", "rope"], ["industrial_pulse"], (1,), bars_override=1, wav_dir=wav_dir)
    else:
        data = render_all(out, sorted(lw.REGISTRY), list(lw.STYLES), SEEDS, wav_dir=wav_dir)
    (out / "demo").mkdir(parents=True, exist_ok=True)
    (out / "demo" / "demo.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    social = ROOT / "docs" / "social-preview.png"
    if social.exists() and out.resolve() != (ROOT / "docs").resolve():
        shutil.copy(social, out / "social-preview.png")
    total = sum(f.stat().st_size for f in (out / "demo").rglob("*") if f.is_file())
    page = build_page(data, out, total / 1e6)
    total += page.stat().st_size
    print(f"-> {page}  ({total / 1e6:.1f} MB)")
    print(f"-> {build_studio_page(out)}")


def build_studio_page(out: Path) -> Path:
    """Студия в браузере (out/studio/): страница из docs/studio/ + свежие lostwave.zip и presets.json, чтобы
    сайт всегда запускал тот же код, что и библиотека в этой сборке."""
    import importlib.util
    src, dst = ROOT / "docs" / "studio", out / "studio"
    dst.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        for f in ("index.html", "studio.js", "worker.js"):
            shutil.copy(src / f, dst / f)
    spec = importlib.util.spec_from_file_location("build_studio", ROOT / "tools" / "build_studio.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build(dst)
    return dst / "index.html"


if __name__ == "__main__":
    main()
