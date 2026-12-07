"""Stretch (plan/code/PLAN.md §11, H4): a general open vision-language model reads the rhythm strip.

The model runs locally through Ollama (default: Qwen3.6 35B-A3B, Apache-2.0, nvfp4), so no waveform leaves the
laptop and the run costs $0. Every response is cached in results/vision_llm/responses/{event}.json together with the
model digest and a hash of the prompt; a re-run only queries events whose cache is missing or stale.

The strip shows exactly the model's 10-s pre-alarm window (X10raw, raw physical units, gaps left blank), 4 channels
stacked on an ECG-paper grid (small box 0.04 s, large box 0.2 s), channel names and units only: no label, no model
output, no event id.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator, MultipleLocator

from . import config as C

MODEL = os.environ.get("VISION_MODEL", "qwen3.6:35b-mlx")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not HOST.startswith("http"):
    HOST = "http://" + HOST
STRIPS = C.VISION / "strips"
RESP = C.VISION / "responses"

SYSTEM = ("You are an experienced ICU cardiac-monitoring nurse. The bedside monitor just raised a ventricular "
          "tachycardia alarm. Using only this 10-second strip, decide whether this is a TRUE VT or a FALSE alarm "
          "(artifact/noise/misdetection).")
USER = ('Reply with JSON only: {"verdict": "true_vt" | "false_alarm", "confidence": 0..1, '
        '"evidence": "<one or two sentences a nurse could check>"}')
SCHEMA = {"type": "object",
          "properties": {"verdict": {"type": "string", "enum": ["true_vt", "false_alarm"]},
                         "confidence": {"type": "number"},
                         "evidence": {"type": "string"}},
          "required": ["verdict", "confidence", "evidence"]}
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192}
RENDER_VERSION = 1   # bump whenever render_strip changes; strips_sha256.json records the bytes sent
PROMPT_SHA = hashlib.sha256(json.dumps([SYSTEM, USER, SCHEMA, OPTIONS], sort_keys=True).encode()).hexdigest()[:16]

_PRETTY = {"II": "ECG II", "I": "ECG I", "III": "ECG III", "V": "ECG V", "AVR": "ECG aVR", "AVL": "ECG aVL",
           "AVF": "ECG aVF", "MCL": "ECG MCL", "ABP": "ABP", "ART": "ABP", "PLETH": "PPG (pleth)", "PPG": "PPG (pleth)"}
_ROW_FALLBACK = ("ECG", "ECG", "ABP", "PPG (pleth)")


def render_strip(x10raw: np.ndarray, mask: np.ndarray, names, units, path) -> None:
    """1600x900 px PNG of the 10-s pre-alarm window (see module docstring)."""
    t = np.arange(x10raw.shape[1]) / C.FS
    fig, axs = plt.subplots(4, 1, figsize=(16, 9), dpi=100, sharex=True)
    for k, ax in enumerate(axs):
        ax.set_facecolor("#fffafa")
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.xaxis.set_minor_locator(MultipleLocator(0.04))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} s" if abs(v - round(v)) < 1e-6 else ""))
        nm = str(names[k]).upper()
        label = _PRETTY.get(nm, f"ECG {names[k]}" if k < 2 else _ROW_FALLBACK[k]) if mask[k] else _ROW_FALLBACK[k]
        y = x10raw[k].astype(float)
        if mask[k] and np.isfinite(y).any():
            lo, hi = np.nanpercentile(y, [0.5, 99.5])
            pad = 0.1 * (hi - lo if hi > lo else 1.0)
            ax.plot(t, y, color="k", lw=0.8)
            ax.set_ylim(lo - pad, hi + pad)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))
            u = str(units[k]).strip()
            ax.set_ylabel(f"{label}\n({u})" if u and u.lower() not in ("nu", "") else label, fontsize=12)
        else:
            ax.set_yticks([])
            ax.set_ylabel(label, fontsize=12)
            ax.text(5, 0.5, "not recorded", transform=ax.get_xaxis_transform(), ha="center", va="center",
                    color="0.45", fontsize=14)
        ax.set_xlim(0, 10)
        ax.grid(which="major", axis="both", color="#e8a0a0", lw=0.6)
        ax.grid(which="minor", axis="both", color="#f6d5d5", lw=0.3)
        ax.tick_params(which="both", length=0, labelsize=10)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(path)
    plt.close(fig)


def _post(path: str, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(HOST + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def model_digest(model: str = MODEL) -> str:
    with urllib.request.urlopen(HOST + "/api/tags", timeout=30) as r:
        tags = json.load(r)["models"]
    for m in tags:
        if m["name"] == model or m.get("model") == model:
            return m["digest"]
    raise SystemExit(f"Ollama model {model!r} not found; available: {[m['name'] for m in tags]}")


def _parse(text: str) -> dict | None:
    try:
        d = json.loads(text)
        v, c, e = d["verdict"], float(d["confidence"]), str(d["evidence"]).strip()
    except (ValueError, KeyError, TypeError):
        return None
    if v not in ("true_vt", "false_alarm") or not (0.0 <= c <= 1.0) or not e:
        return None
    return {"verdict": v, "confidence": c, "evidence": e}


def ask(png_path, model: str = MODEL, max_attempts: int = 3) -> dict:
    """Query the model once (temperature 0); retry with a different seed only if the reply is not valid JSON."""
    img = base64.b64encode(open(png_path, "rb").read()).decode()
    raw, t0 = [], time.time()
    for a in range(max_attempts):
        opts = dict(OPTIONS) if a == 0 else {**OPTIONS, "temperature": 0.7, "seed": a}
        r = _post("/api/chat", {"model": model, "stream": False, "format": SCHEMA, "think": False,
                                "keep_alive": "30m", "options": opts,
                                "messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": USER, "images": [img]}]})
        txt = r["message"]["content"]
        raw.append(txt)
        out = _parse(txt)
        if out:
            return {**out, "valid": True, "attempts": a + 1, "raw": raw, "wall_s": time.time() - t0,
                    "prompt_tokens": r.get("prompt_eval_count"), "prompt_s": r.get("prompt_eval_duration", 0) / 1e9,
                    "output_tokens": r.get("eval_count"), "output_s": r.get("eval_duration", 0) / 1e9}
    return {"verdict": None, "confidence": None, "evidence": None, "valid": False, "attempts": max_attempts,
            "raw": raw, "wall_s": time.time() - t0}


def cached(event: str, digest: str) -> dict | None:
    f = RESP / f"{event}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d if d.get("prompt_sha") == PROMPT_SHA and d.get("model_digest") == digest else None


def run(limit: int | None = None, log=print) -> None:
    """Render + query every VTaC test alarm (fixed random order, so a partial run is a random subset)."""
    STRIPS.mkdir(parents=True, exist_ok=True)
    RESP.mkdir(parents=True, exist_ok=True)
    d = np.load(C.PROC / "vtac.npz")
    idx = np.flatnonzero(d["split"] == "test")
    idx = idx[np.random.default_rng(0).permutation(len(idx))][:limit]
    digest = model_digest()
    (C.VISION / "meta.json").write_text(json.dumps(
        {"model": MODEL, "model_digest": digest, "runtime": "Ollama (local)", "prompt_sha": PROMPT_SHA,
         "system": SYSTEM, "user": USER, "schema": SCHEMA, "options": OPTIONS, "think": False,
         "image": "1600x900 px, 10-s pre-alarm window (X10raw), 4 rows, ECG-paper grid", "n_test": int(len(idx))},
        indent=2))
    todo = [i for i in idx if cached(str(d["event"][i]), digest) is None]
    log(f"vision_llm: {MODEL} ({digest[:12]}), prompt {PROMPT_SHA}: {len(idx) - len(todo)} cached, {len(todo)} to query")
    t_start, n_done = time.time(), 0
    for i in todo:
        ev = str(d["event"][i])
        png = STRIPS / f"{ev}.png"
        if not png.exists():
            render_strip(d["X10raw"][i], d["mask"][i], d["names"][i], d["units"][i], png)
        try:
            res = ask(png)
        except Exception as e:  # noqa: BLE001  (server hiccup: log and move on; the next run retries it)
            log(f"  {ev}: ERROR {type(e).__name__}: {e}")
            continue
        (RESP / f"{ev}.json").write_text(json.dumps(
            {"event": ev, "model": MODEL, "model_digest": digest, "prompt_sha": PROMPT_SHA,
             "render_version": RENDER_VERSION, "png_sha256": hashlib.sha256(png.read_bytes()).hexdigest(), **res},
            indent=2))
        n_done += 1
        if n_done % 10 == 0 or n_done == len(todo):
            el = time.time() - t_start
            log(f"  {n_done}/{len(todo)} done, {el / n_done:.1f} s/strip, ETA {el / n_done * (len(todo) - n_done) / 60:.0f} min")


def load_responses(events) -> dict:
    out = {}
    for ev in events:
        f = RESP / f"{ev}.json"
        if f.exists():
            out[ev] = json.loads(f.read_text())
    return out
