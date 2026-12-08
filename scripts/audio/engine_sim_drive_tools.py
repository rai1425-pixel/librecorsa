#!/usr/bin/env python3
"""
Tools around an Engine Simulator driving recording of the LC-GT3 (the sim driving its engine through its gearbox along
`scripts/audio/engine-sim/lc-gt3-drive.csv`: t,rpm,throttle,gear,kmh every 10 ms).

  shifts   cut the gear changes out of the recording into the bank's `gear_up` / `gear_down` one-shots, replacing the
           synthesized ones. Each change in the trace's gear column is found in the recording (the ignition cut's dip
           within ±0.25 s of it, after `--offset`), the steady engine note of the 0.3 s before it is taken out by
           spectral subtraction (so the one-shot carries the cut and the re-fire's bark, not a pitch that would clash
           with the engine loops playing under it), and a short dog-ring clack from the synthesized shapes goes under it.

  layers   render the bank's gear whine and final drive along the trace (as the game's player pitches and levels
           them, the cockpit view, the pedal as the load) and mix them under the recording: a drive preview with the
           transaxle.

Usage:
  python3 -P scripts/audio/engine_sim_drive_tools.py shifts <drive.wav> <drive.csv> --bank <audio dir> [--offset 0]
  python3 -P scripts/audio/engine_sim_drive_tools.py layers <drive.wav> <drive.csv> --bank <audio dir> --out <mix.wav>
      [--offset 0] [--view int|ext]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F1 = _load("synth_f1_2025_bank")
IMP = _load("import_engine_sim_bank")
RATE = F1.RATE


def read_trace(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("t", "rpm", "throttle", "gear", "kmh")}


def decode(ffmpeg: str, path: Path) -> np.ndarray:
    raw = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def short_rms(x: np.ndarray, win_s: float = 0.012) -> np.ndarray:
    win = max(1, int(win_s * RATE))
    return np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same"))


def remove_steady_note(seg: np.ndarray, ref: np.ndarray, over: float = 1.4) -> np.ndarray:
    """Spectral subtraction: the reference's mean magnitude spectrum taken off each frame of `seg`, its phase kept"""
    nper = 1024
    _, _, ref_z = signal.stft(ref, RATE, nperseg=nper)
    noise = np.mean(np.abs(ref_z), axis=1, keepdims=True)
    _, _, z = signal.stft(seg, RATE, nperseg=nper)
    mag = np.maximum(np.abs(z) - over * noise, 0.06 * np.abs(z))
    _, y = signal.istft(mag * np.exp(1j * np.angle(z)), RATE, nperseg=nper)
    return y[: len(seg)]


def cmd_shifts(args: argparse.Namespace) -> None:
    rec = decode(args.ffmpeg, args.wav)
    tr = read_trace(args.csv)
    env = short_rms(rec)
    gear = tr["gear"]
    changes = [(tr["t"][i], int(gear[i - 1]), int(gear[i])) for i in range(1, len(gear)) if gear[i] != gear[i - 1] and gear[i - 1] >= 1 and gear[i] >= 1]
    clack_shapes = {role: wav for role, _, wav in F1.synth_oneshots({"engine_int_on_13000.ogg": np.zeros(RATE)}) if role in ("gear_up", "gear_down")}
    made: dict[str, list[np.ndarray]] = {"gear_up": [], "gear_down": []}
    for t0, g_from, g_to in changes:
        role = "gear_up" if g_to > g_from else "gear_down"
        c = int((t0 + args.offset) * RATE)
        lo, hi = max(0, c - int(0.25 * RATE)), min(len(rec), c + int(0.25 * RATE))
        if hi - lo < int(0.1 * RATE):
            continue
        cut = lo + int(np.argmin(env[lo:hi]))
        a, b = cut - int(0.04 * RATE), cut + int(0.32 * RATE)
        ref_a = a - int(0.3 * RATE)
        if ref_a < 0 or b > len(rec):
            continue
        shot = remove_steady_note(rec[a:b], rec[ref_a:a])
        t = np.arange(len(shot)) / RATE
        shot *= np.minimum(1.0, t / 0.004) * np.exp(-np.maximum(0.0, t - 0.06) * 9.0)
        clack = clack_shapes[role].astype(np.float64)
        clack = np.pad(clack, (0, max(0, len(shot) - len(clack))))[: len(shot)]
        shot = shot / (np.max(np.abs(shot)) + 1e-9) + 0.35 * clack
        made[role].append(F1.prepare_oneshot(shot, 0.76, 0.002, 0.04))
    if not made["gear_up"]:
        raise SystemExit("no upshift found in the recording: check --offset against the trace")

    manifest_path = args.bank / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    keep = [e for e in manifest["oneshots"] if e["role"] not in ("gear_up", "gear_down") or not made[e["role"]]]
    for e in manifest["oneshots"]:
        if e not in keep and (args.bank / e["file"]).exists():
            (args.bank / e["file"]).unlink()
    for role, shots in made.items():
        # The cleanest three: the most energy in the bark against the least left of the steady note
        shots = sorted(shots, key=lambda s: -float(np.max(np.abs(s[: int(0.1 * RATE)]))))[:3]
        for i, s in enumerate(shots, start=1):
            fn = f"oneshot_{role}_{i}.ogg"
            F1.encode_ogg(args.ffmpeg, s, args.bank / fn)
            keep.append({"file": fn, "role": role, "channels": 1, "seconds": round(len(s) / RATE, 3), "peak": round(float(np.max(np.abs(s))), 3)})
            print(f"  {fn}")
    manifest["oneshots"] = keep
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(made['gear_up'])} up-shifts and {len(made['gear_down'])} down-shifts found; the bank's shift one-shots replaced")


def play_along(loop: np.ndarray, rate: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """A loop played at a per-sample rate and gain (a phase accumulator with linear interpolation)"""
    pos = np.cumsum(rate) % len(loop)
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    return (loop[i0] * (1 - frac) + loop[(i0 + 1) % len(loop)] * frac) * gain


def cmd_layers(args: argparse.Namespace) -> None:
    rec = decode(args.ffmpeg, args.wav)
    tr = read_trace(args.csv)
    m = json.loads((args.bank / "manifest.json").read_text())
    n = len(rec)
    ts = np.arange(n) / RATE - args.offset
    rpm = np.interp(ts, tr["t"], tr["rpm"])
    thr = np.interp(ts, tr["t"], tr["throttle"])
    kmh = np.interp(ts, tr["t"], tr["kmh"])
    gear = np.interp(ts, tr["t"], tr["gear"], left=0, right=0).round().astype(int)
    view = 1.0 if args.view == "int" else 0.0
    out = np.zeros(n)

    gw = m.get("gearWhine")
    if gw:
        loop = decode(args.ffmpeg, args.bank / gw["file"])
        teeth = np.array([0] + gw["teeth"])
        valid = (gear >= 1) & (gear < len(teeth))
        mesh = rpm / 60.0 * teeth[np.clip(gear, 0, len(teeth) - 1)]
        rate = np.clip(mesh / gw["baseHz"], 0.25, 4.0)
        floor = gw.get("floor", 0.2)
        g = (gw["gain"].get("ext", 1) * (1 - view) + gw["gain"].get("int", 1) * view) * (floor + (1 - floor) * thr)
        g *= valid * np.minimum(1.0, kmh / 15.0)
        out += play_along(loop, rate, signal.savgol_filter(g, 481, 2))

    dl = m.get("driveline", {})
    trans = {e["layer"]: e for e in m.get("transmission", [])}
    if "on" in trans:
        floor = dl.get("floor", 0.15)
        level = (dl.get("gain", {}).get("ext", 1) * (1 - view) + dl.get("gain", {}).get("int", 1) * view) * (floor + (1 - floor) * thr)
        level *= np.minimum(1.0, kmh / 15.0)
        for layer, share in (("on", np.sin(thr * math.pi / 2)), ("off", np.cos(thr * math.pi / 2))):
            if layer in trans:
                loop = decode(args.ffmpeg, args.bank / trans[layer]["file"])
                out += play_along(loop, np.maximum(kmh, 1.0) / trans[layer]["drivetrainSpeed"], level * share)

    peak_rec = np.max(np.abs(rec)) + 1e-9
    mix = rec / peak_rec * 0.8 + out * args.layer_gain
    mix *= 0.89 / (np.max(np.abs(mix)) + 1e-9)
    write_wav(args.out, mix)
    mp3 = args.out.with_suffix(".mp3")
    subprocess.run([args.ffmpeg, "-loglevel", "error", "-y", "-i", str(args.out), "-b:a", "192k", str(mp3)], check=True)
    print(f"{n / RATE:.1f} s -> {args.out} and {mp3}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("shifts", "layers"):
        p = sub.add_parser(name)
        p.add_argument("wav", type=Path)
        p.add_argument("csv", type=Path)
        p.add_argument("--bank", type=Path, required=True)
        p.add_argument("--offset", type=float, default=0.0, help="Where the trace's t = 0 falls in the recording (s)")
        p.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
        if name == "layers":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--view", choices=("int", "ext"), default="int")
            p.add_argument("--layer-gain", type=float, default=1.6, help="The transaxle against the recording")
    args = ap.parse_args()
    (cmd_shifts if args.cmd == "shifts" else cmd_layers)(args)


if __name__ == "__main__":
    main()
