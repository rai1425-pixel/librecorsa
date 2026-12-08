#!/usr/bin/env python3
"""
Turns an Engine Simulator loop bank into a LibreCorsa sound bank (`manifest.json` + mono Ogg Vorbis loops and
one-shots, the format `lc26-audio.ts` plays).

The loops come from engine-sim-unity-audio (https://github.com/Vangardo/engine-sim-unity-audio), which holds Engine
Simulator on its dynamometer at each rpm and throttle and writes a seamless whole-cycle loop:

  <bank>/rpm_####/load_###.wav     48 kHz mono, one per rpm row and load column

The full-load column becomes the `on` layer and the closed-throttle column the `off` (overrun) layer. Engine Simulator
records the exhaust outside the car, which is the `ext` view as it is; the `int` view is the same loop through the
cabin's transfer function (bulkhead and tunnel modes, the bonnet air box, the cabin's high-frequency loss), applied
circularly so each loop still closes on itself. Every loop is levelled on the repository's loudness curve. The
gear whine and final drive come from `synth_lc_gt3_bank.py`'s transaxle model, the shift, backfire and pop one-shots from
its shapes (`engine_sim_drive_tools.py shifts` swaps in shifts cut from an Engine Simulator drive), and the limiter
is a 25 Hz stutter of the top interior loop.

Usage:
  uv run --python 3.14 --no-project --with numpy --with scipy \
    python3 -P scripts/audio/import_engine_sim_bank.py <GeneratedBanks/lc-gt3> [--out public/cars/lc-gt3/audio]
    [--ffmpeg ffmpeg] [--limiter-rpm 8000] [--preview <dir>]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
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
LC = _load("synth_lc_gt3_bank")
RATE = F1.RATE
rms = F1.rms

ON_RMS = (0.150, 0.215)
OFF_RMS = (0.110, 0.165)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0
    else:
        raise SystemExit(f"{path}: {sw * 8}-bit WAV is not supported")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != RATE:
        # Resample the whole loop as one period so it still closes
        x = signal.resample(x, int(round(len(x) * RATE / sr)))
    return x


def loop_points(bank: Path) -> dict[int, dict[float, Path]]:
    """rpm → load (0..1) → loop file, from the folder names (and the bank JSON's measured rpm where it gives one)"""
    measured: dict[str, float] = {}
    meta = bank / "EngineAudioBank.json"
    if meta.exists():
        def walk(node):
            if isinstance(node, dict):
                path = next((node[k] for k in ("path", "file", "asset", "wav") if isinstance(node.get(k), str)), None)
                rpm = next((node[k] for k in ("measuredRpm", "rpm", "targetRpm") if isinstance(node.get(k), (int, float))), None)
                if path and rpm and path.endswith(".wav"):
                    measured[path.replace("\\", "/")] = float(rpm)
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(json.loads(meta.read_text()))
    points: dict[int, dict[float, Path]] = {}
    for wav in sorted(bank.glob("rpm_*/load_*.wav")):
        m_rpm = re.match(r"rpm_(\d+)", wav.parent.name)
        m_load = re.match(r"load_(\d+)", wav.stem)
        if not (m_rpm and m_load):
            continue
        rel = f"{wav.parent.name}/{wav.name}"
        rpm = int(round(measured.get(rel, float(m_rpm.group(1)))))
        load = int(m_load.group(1)) / (100.0 if len(m_load.group(1)) <= 3 else 1000.0)
        points.setdefault(rpm, {})[load] = wav
    return points


def cabin(x: np.ndarray, rpm_norm: float, on: bool) -> np.ndarray:
    formants = [
        (110.0 + 35.0 * rpm_norm, 1.8, 2.2),
        (235.0 + 70.0 * rpm_norm, 2.3, 1.7),
        (520.0 + 200.0 * rpm_norm, 2.4, 1.2 if on else 0.8),
        (1150.0 + 320.0 * rpm_norm, 2.4, 0.55 if on else 0.4),
    ]
    lp = (2100.0 + 2200.0 * rpm_norm) if on else (1500.0 + 1100.0 * rpm_norm)

    def tf(f: np.ndarray) -> np.ndarray:
        hp = (f / 30.0) ** 2 / (1.0 + (f / 30.0) ** 2)
        return F1.resonant_formants(f, formants, base=0.35) * hp / (1.0 + (f / lp) ** 2.2)

    return F1.circular_filter(x, tf)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bank", type=Path)
    ap.add_argument("--out", type=Path, default=LC.DEFAULT_OUT_DIR)
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    ap.add_argument("--limiter-rpm", type=int, default=8000)
    ap.add_argument("--preview", type=Path, help="Also write rev-sweep MP3s (ext, int) here")
    args = ap.parse_args()

    points = loop_points(args.bank)
    rows = sorted(r for r, loads in points.items() if loads)
    if len(rows) < 3:
        raise SystemExit(f"{args.bank}: found {len(rows)} rpm rows (rpm_####/load_###.wav); need at least 3")
    lo_rpm, hi_rpm = rows[0], rows[-1]
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "Engine Simulator (AngeTheGreat, MIT) via engine-sim-unity-audio (MIT): scripts/audio/engine-sim/lc_gt3_v8.mr, scripts/audio/import_engine_sim_bank.py",
        "sampleRate": RATE,
        "loopSeconds": 2.2,
        "engine": {"ext": [], "int": []},
        "turbo": [],
        "transmission": [],
        "oneshots": [],
        "throttleCurve": {
            "ext": [[0.0, 0.0], [0.1, 0.22], [0.25, 0.52], [0.5, 0.8], [0.75, 0.94], [1.0, 1.0]],
            "int": [[0.0, 0.0], [0.1, 0.25], [0.25, 0.55], [0.5, 0.82], [0.75, 0.95], [1.0, 1.0]],
        },
                "loadFilter": {"coastHz": 2200, "loadHz": 14000, "tauS": 0.025},
        "viewTone": {
            "int": {"peakHz": 200, "peakDb": 3.0, "peakQ": 1.3, "shelfHz": 4000, "shelfDb": -2.5},
            "ext": {"peakHz": 760, "peakDb": 1.8, "peakQ": 1.1, "shelfHz": 5000, "shelfDb": 1.5},
        },
        "shift": {"style": "sequential", "cutS": 0.07},
        "lift": {"popMinRpm": 5000, "crackleMinRpm": 6200, "downshiftPopChance": 0.4},
        "limiterRetriggerS": 0.8,
    }

    written = {"manifest.json"}
    loops: dict[str, np.ndarray] = {}
    for rpm in rows:
        loads = points[rpm]
        on_src = loads[max(loads)]
        off_src = loads[min(loads)]
        rpm_norm = (rpm - lo_rpm) / max(1, hi_rpm - lo_rpm)
        for layer, src in (("on", on_src), ("off", off_src)):
            x = read_wav(src)
            lo, hi = ON_RMS if layer == "on" else OFF_RMS
            target = lo + (hi - lo) * rpm_norm
            for view in ("ext", "int"):
                y = x if view == "ext" else cabin(x, rpm_norm, layer == "on")
                y = F1.level_loop(y, target, peak_ceiling=0.92)
                fn = f"engine_{view}_{layer}_{rpm}.ogg"
                loops[fn] = y
                F1.encode_ogg(args.ffmpeg, y, out / fn)
                written.add(fn)
                manifest["engine"][view].append({"file": fn, "layer": layer, "rpm": rpm, "channels": 1, "rms": round(rms(y), 4)})
                print(f"  {fn:<28} {len(y) / RATE:5.3f}s from {src.relative_to(args.bank)}")
    for view in ("ext", "int"):
        manifest["engine"][view].sort(key=lambda e: (e["layer"], e["rpm"]))

    LC.add_driveline(out, args.ffmpeg, manifest, written)

    top_rpm = min(rows, key=lambda r: abs(r - args.limiter_rpm))
    top = loops[f"engine_int_on_{top_rpm}.ogg"]
    shots = [s for s in F1.synth_oneshots({"engine_int_on_13000.ogg": top}) if s[0] not in ("blowoff", "limiter")]
    n = int(0.78 * RATE)
    t = np.arange(n) / RATE
    gate = 0.12 + 0.88 * np.power(0.5 + 0.5 * np.cos(2.0 * math.pi * 25.0 * t), 2.0)
    shots.append(("limiter", "oneshot_limiter.ogg", F1.prepare_oneshot(np.resize(top.astype(np.float64), n) * gate, 0.78, 0.006, 0.035)))
    for role, fn, wav in shots:
        F1.encode_ogg(args.ffmpeg, wav, out / fn)
        written.add(fn)
        manifest["oneshots"].append({"file": fn, "role": role, "channels": 1, "seconds": round(len(wav) / RATE, 3), "peak": round(float(np.max(np.abs(wav))), 3)})

    for p in out.glob("*.ogg"):
        if p.name not in written:
            p.unlink()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {len(written) - 1} Ogg files from {len(rows)} rpm rows ({lo_rpm}-{hi_rpm} rpm) -> {out}")

    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        sweep = [r for r in rows if r <= args.limiter_rpm]
        for view in ("ext", "int"):
            inputs: list[str] = []
            for r in sweep:
                # Each point held ≈ 2 s (the loops can be under 1 s) before a short crossfade to the next
                inputs += ["-stream_loop", "2", "-i", str(out / f"engine_{view}_on_{r}.ogg")]
            chain, prev = [], "[0]"
            for i in range(1, len(sweep)):
                tag = f"[a{i}]" if i < len(sweep) - 1 else ""
                chain.append(f"{prev}[{i}]acrossfade=d=0.25{tag}")
                prev = tag
            subprocess.run(
                [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", ";".join(chain), "-b:a", "160k",
                 str(args.preview / f"lc-gt3-engine-preview-{view}.mp3")],
                check=True,
            )
        print(f"Previews -> {args.preview}")


if __name__ == "__main__":
    main()
