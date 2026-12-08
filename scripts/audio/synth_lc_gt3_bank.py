#!/usr/bin/env python3
"""
Procedural sound bank for the LC-GT3 (`public/cars/lc-gt3/audio/`): a 5.4 L naturally aspirated flat-plane V8 in a
front-engined GT3 car with side exhausts.

Clean-room synthesis (no recordings, no third-party assets), in LibreCorsa's multi-grid Web Audio format
(`manifest.json` + mono Ogg Vorbis loops and one-shots), built on the pulse-train engine and the helpers of
`synth_f1_2025_bank.py`:

- Engine (`ext` and `int`, `on` and `off`, 8 anchors from 2000 to 9000 rpm, past the 8000 rpm limiter):
  - A flat-plane crank fires the banks strictly in turn, every 90° of crank: each bank's four-into-one collector sees
    an even pulse every 180°, so the note is the high, hard 8th cycle order (4th crank order) with its 4th-order bank
    component, and little of the cross-plane V8's uneven per-bank burble.
  - Two side exits ahead of the rear wheels (`ext`), a bonnet air box and the transaxle tunnel in the cabin (`int`).
  - Overrun (`off`): a lean, crackling cut with the hollow 1st/2nd cycle orders brought up.
- No turbo and no hybrid machine.
- Straight-cut gear whine pitched by the engine's speed and the loaded pair's teeth (`gearWhine`), and the spiral-bevel
  final drive on the driveshafts (`transmission`, `driveline`).
- Shift, overrun backfire and pop one-shots, and a 25 Hz limiter stutter from the top interior loop.

Usage:
  uv run --python 3.14 --no-project --with numpy --with scipy \
    python3 -P scripts/audio/synth_lc_gt3_bank.py [--ffmpeg /usr/bin/ffmpeg]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("synth_f1_2025_bank", HERE / "synth_f1_2025_bank.py")
assert _spec and _spec.loader
F1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F1)

RATE = F1.RATE
rms = F1.rms
circular_filter = F1.circular_filter
resonant_formants = F1.resonant_formants
level_loop = F1.level_loop
encode_ogg = F1.encode_ogg
prepare_oneshot = F1.prepare_oneshot
_add_evo_pulse = F1._add_evo_pulse

REPO_ROOT = HERE.parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "public" / "cars" / "lc-gt3" / "audio"
LOOP_S = 2.2

ON_RMS = (0.150, 0.215)
OFF_RMS = (0.110, 0.165)

# Each anchor holds a whole number of 720° cycles (5 760 000 / rpm samples a cycle at 48 kHz) in ≈ 2.2 s, so the
# loops close with no seam
ENGINE_ANCHORS: list[tuple[int, int]] = [
    (2000, 37),
    (3000, 55),
    (4000, 73),
    (5000, 92),
    (6000, 110),
    (7000, 133),
    (8000, 147),
    (9000, 172),
]
RPM_LO, RPM_HI = 2000.0, 9000.0


def synth_v8_engine_loop(rpm: int, n_cycles: int, view: str, layer: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cyc_samples = (RATE * 120.0) / rpm
    n = int(round(n_cycles * cyc_samples))
    rpm_norm = float(np.clip((rpm - RPM_LO) / (RPM_HI - RPM_LO), 0.0, 1.0))
    is_on = layer == "on"
    is_int = view == "int"

    bank_l = np.zeros(n)
    bank_r = np.zeros(n)
    env_mod = np.zeros(n)

    fire_interval = cyc_samples / 8.0
    pulse_width = fire_interval * ((0.24 - 0.05 * rpm_norm) if is_on else (0.30 - 0.04 * rpm_norm))
    asymmetry = 0.24 if is_on else 0.34
    runner_ring_hz = (420.0 + 300.0 * rpm_norm) if is_on else (360.0 + 200.0 * rpm_norm)
    ring_amp = 0.30 if is_on else 0.18

    cyl_gain = np.array([1.05, 0.95, 1.02, 0.97, 1.07, 0.94, 1.01, 0.99])
    cyl_phase_deg = np.array([0.0, 1.8, -1.2, 2.2, -0.9, 1.5, -1.7, 0.8])
    overrun_cut_prob = (0.34 - 0.10 * rpm_norm) if not is_on else 0.0
    cyc_energy = np.clip(1.0 + 0.20 * rng.standard_normal(n_cycles), 0.6, 1.55)

    for cyc in range(n_cycles):
        base_c = cyc * cyc_samples
        ce = cyc_energy[cyc]
        for cyl in range(8):
            jitter_deg = rng.normal(0.0, 1.0 if is_on else 2.2)
            pos = base_c + ((cyl * 90.0 + cyl_phase_deg[cyl] + jitter_deg) / 720.0) * cyc_samples
            if is_on:
                surge = rng.uniform(1.12, 1.38) if rng.random() < 0.10 else 1.0
                amp = ce * cyl_gain[cyl] * surge * (1.0 + rng.normal(0.0, 0.12))
            elif rng.random() < overrun_cut_prob:
                amp = ce * cyl_gain[cyl] * rng.uniform(0.10, 0.32)
            else:
                pop = rng.uniform(1.4, 2.0) if rng.random() < 0.12 else 1.0
                amp = ce * cyl_gain[cyl] * pop * rng.uniform(0.65, 1.2)
            # Flat-plane: strictly alternating banks
            _add_evo_pulse(bank_l if cyl % 2 == 0 else bank_r, pos, amp, pulse_width, asymmetry, runner_ring_hz, ring_amp)
            env_mod[int(round(pos)) % n] += abs(amp)

    # Two separate side exits: the right bank's pipe a little longer (≈ 0.3 ms at the gas's ≈ 520 m/s), so the banks'
    # 4th-order component survives the merge at the listener
    delay = max(2, int(round(0.0003 * RATE)))
    bank_r_d = np.roll(bank_r, delay) * 0.92
    raw = bank_l + bank_r_d + 0.22 * np.roll(bank_l + bank_r_d, int(round(0.0006 * RATE)))

    env_smooth = circular_filter(env_mod, lambda f: np.exp(-0.5 * (f / max(80.0, rpm / 10.0)) ** 2))
    env_smooth /= np.mean(env_smooth) + 1e-9
    env_gate = 0.35 + 0.65 * np.clip(env_smooth, 0.0, 2.8)

    # Harmonic skeleton in cycle orders (1 = half the crank speed)
    f_cyc = rpm / 120.0
    t = np.arange(n) / RATE
    bed = np.zeros(n)
    for k in range(1, min(160, int(7000.0 / f_cyc)) + 1):
        freq = k * f_cyc
        if freq < 35.0 or freq > 7000.0:
            continue
        if k % 8 == 0:
            h = k // 8
            w = 1.0 / (h ** (0.85 if is_on else 1.1))
        elif k % 4 == 0:
            w = (0.50 if is_on else 0.62) / ((k // 4) ** 0.95)
        elif k % 2 == 0:
            w = (0.22 if is_on else 0.42) / ((k // 2) ** 1.0)
        else:
            w = (0.09 if is_on else 0.26) / (k ** 0.85)
        if w < 0.012:
            continue
        bed += w * np.sin(2.0 * math.pi * freq * t + rng.uniform(0.0, 2.0 * math.pi))

    raw /= rms(raw) + 1e-12
    bed /= rms(bed) + 1e-12
    core = 0.78 * raw + 0.22 * bed

    if is_int:
        # Cabin: tunnel and bulkhead modes, the bonnet air box's induction roar through the firewall
        formants = [
            (110.0 + 35.0 * rpm_norm, 1.8, 2.4),
            (235.0 + 70.0 * rpm_norm, 2.3, 1.9),
            (520.0 + 200.0 * rpm_norm, 2.4, 1.3 if is_on else 0.8),
            (1150.0 + 320.0 * rpm_norm, 2.4, 0.6 if is_on else 0.4),
        ]
        lp_main = (1900.0 + 2000.0 * rpm_norm) if is_on else (1400.0 + 1000.0 * rpm_norm)
    else:
        # Outside: the side exits' bark, the 8th-order rasp rising with the revs
        formants = [
            (125.0 + 45.0 * rpm_norm, 1.8, 1.6),
            (330.0 + 110.0 * rpm_norm, 2.6, 1.7),
            (820.0 + 320.0 * rpm_norm, 2.4, 1.3 if is_on else 0.85),
            (1850.0 + 650.0 * rpm_norm, 2.3, 0.85 if is_on else 0.5),
        ]
        lp_main = (2900.0 + 3200.0 * rpm_norm) if is_on else (2000.0 + 1500.0 * rpm_norm)

    def main_tf(freqs: np.ndarray) -> np.ndarray:
        hp = (freqs / 36.0) ** 2 / (1.0 + (freqs / 36.0) ** 2)
        lp = 1.0 / (1.0 + (freqs / lp_main) ** 2.4)
        return resonant_formants(freqs, formants) * hp * lp

    exhaust = circular_filter(core, main_tf)
    exhaust /= rms(exhaust) + 1e-12

    rush_c = (640.0 + 1000.0 * rpm_norm) if not is_int else (460.0 + 600.0 * rpm_norm)

    def rush_tf(freqs: np.ndarray) -> np.ndarray:
        env = np.exp(-0.5 * ((freqs - rush_c) / (rush_c * 0.85)) ** 2)
        body = (0.6 if is_int else 0.35) * np.exp(-0.5 * ((freqs - 170.0) / 110.0) ** 2)
        hiss = 0.22 * np.exp(-0.5 * ((freqs - (3000.0 if not is_int else 2000.0)) / 1200.0) ** 2)
        hp = (freqs / 70.0) ** 2 / (1.0 + (freqs / 70.0) ** 2)
        return (env + body + hiss) * hp

    rush = circular_filter(rng.standard_normal(n), rush_tf)
    rush = rush / (rms(rush) + 1e-12) * env_gate

    induction = np.zeros(n)
    if is_int and is_on:
        induction = circular_filter(
            bed + 0.5 * rush,
            lambda f: resonant_formants(f, [(420.0 + 160.0 * rpm_norm, 3.0, 1.3), (860.0 + 260.0 * rpm_norm, 2.6, 0.8)], base=0.05)
            * ((f / 200.0) ** 2 / (1.0 + (f / 200.0) ** 2))
            / (1.0 + (f / 2200.0) ** 2.6),
        )
        induction /= rms(induction) + 1e-12

    rush_share = (0.42 + 0.10 * rpm_norm) if is_on else (0.55 + 0.14 * (1.0 - rpm_norm))
    if is_int:
        rush_share *= 0.85
    mix = exhaust + rush_share * rush + (0.30 * induction if (is_int and is_on) else 0.0)
    mix /= rms(mix) + 1e-12
    drive = (0.52 + 0.14 * rpm_norm) if is_on else 0.40
    mix = np.tanh((mix + 0.03 * mix * mix) * drive)
    mix = circular_filter(mix, lambda f: (f / 30.0) ** 2 / (1.0 + (f / 30.0) ** 2))

    lo, hi = ON_RMS if is_on else OFF_RMS
    return level_loop(mix, lo + (hi - lo) * rpm_norm, peak_ceiling=0.92)


# The six-speed transaxle's straight-cut pairs: teeth of each gear's input-shaft gear on a 52-tooth centre distance
# (the input gear's teeth ≈ 52 / (1 + ratio) for the ratios in LcGt3Config.ts), and the spiral-bevel final drive,
# a 10-tooth pinion on a 37-tooth ring (3.7)
GEAR_TEETH = [15, 18, 21, 23, 25, 27]
RING_TEETH = 37
WHINE_BASE_HZ = 1000.0
# Road speed per rad/s of driveshaft on the 0.3525 m rear tyre
KMH_PER_RADS = 3.6 * 0.3525


def synth_gear_whine_loop(seed: int) -> np.ndarray:
    """
    The loaded straight-cut pair's mesh at `WHINE_BASE_HZ`, which the player pitches by engine speed × the pair's input
    teeth (`gearWhine` in the manifest): the mesh and its 2nd and 3rd harmonics, sidebands at the input shaft's turn
    (runout, ±1/20 of the mesh), a little tooth-to-tooth roughness, and a narrow band of rattle round the mesh. Two
    seconds hold whole cycles of every component
    """
    rng = np.random.default_rng(seed)
    n = int(2.0 * RATE)
    t = np.arange(n) / RATE
    shaft = WHINE_BASE_HZ / 20.0
    y = np.zeros(n)
    for mult, gain in [(1.0, 1.0), (2.0, 0.42), (3.0, 0.16)]:
        f0 = WHINE_BASE_HZ * mult
        y += gain * np.sin(2.0 * math.pi * f0 * t + rng.uniform(0, 2 * math.pi))
        for k, sb in [(1, 0.16), (2, 0.06)]:
            for sign in (-1, 1):
                y += gain * sb * np.sin(2.0 * math.pi * (f0 + sign * k * shaft) * t + rng.uniform(0, 2 * math.pi))
    y /= rms(y) + 1e-12
    rough = circular_filter(
        rng.standard_normal(n),
        lambda f: np.exp(-0.5 * ((f - WHINE_BASE_HZ) / 60.0) ** 2) + 0.5 * np.exp(-0.5 * ((f - 2 * WHINE_BASE_HZ) / 110.0) ** 2),
    )
    rough /= rms(rough) + 1e-12
    rattle = circular_filter(
        rng.standard_normal(n),
        lambda f: np.exp(-0.5 * ((f - 2600.0) / 900.0) ** 2) * ((f / 600.0) ** 2 / (1.0 + (f / 600.0) ** 2)),
    )
    rattle /= rms(rattle) + 1e-12
    return level_loop(0.82 * y + 0.3 * rough + 0.12 * rattle, 0.07, peak_ceiling=0.6)


def synth_final_drive_loop(layer: str, seed: int) -> np.ndarray:
    """
    The spiral-bevel final drive at 160 km/h (the `transmission` loop, pitched by the driveshafts): the ring's mesh,
    smoother than the straight-cut pairs (fewer harmonics, more broadband), the coast flank a little brighter
    """
    rng = np.random.default_rng(seed)
    shaft_hz = (160.0 / KMH_PER_RADS) / (2.0 * math.pi)
    mesh = shaft_hz * RING_TEETH
    dur = 2.0
    n = int(dur * RATE)
    t = np.arange(n) / RATE
    on = layer == "on"
    y = np.zeros(n)
    for mult, gain in ([(1.0, 1.0), (2.0, 0.22)] if on else [(1.0, 0.9), (2.0, 0.34), (3.0, 0.1)]):
        f0 = round(mesh * mult * dur) / dur
        y += gain * np.sin(2.0 * math.pi * f0 * t + rng.uniform(0, 2 * math.pi))
        sb = round(shaft_hz * dur) / dur
        for sign in (-1, 1):
            y += gain * 0.1 * np.sin(2.0 * math.pi * (f0 + sign * sb) * t + rng.uniform(0, 2 * math.pi))
    y /= rms(y) + 1e-12
    band = circular_filter(rng.standard_normal(n), lambda f: np.exp(-0.5 * ((f - mesh) / (0.12 * mesh)) ** 2))
    band /= rms(band) + 1e-12
    return level_loop(0.75 * y + 0.4 * band, 0.035 if on else 0.028, peak_ceiling=0.5)


def add_driveline(out_dir: Path, ffmpeg: str, manifest: dict[str, Any], written: set[str]) -> None:
    """The gear whine and the final drive's loops, into a bank's folder and manifest"""
    manifest["transmission"] = []
    for i, layer in enumerate(("on", "off")):
        fn = f"trans_{layer}_160.ogg"
        wav = synth_final_drive_loop(layer, 54200 + i)
        encode_ogg(ffmpeg, wav, out_dir / fn)
        written.add(fn)
        manifest["transmission"].append({"file": fn, "layer": layer, "drivetrainSpeed": 160, "channels": 1, "rms": round(rms(wav), 4)})
    whine = synth_gear_whine_loop(54210)
    encode_ogg(ffmpeg, whine, out_dir / "gear_whine.ogg")
    written.add("gear_whine.ogg")
    manifest["gearWhine"] = {
        "file": "gear_whine.ogg",
        "channels": 1,
        "rms": round(rms(whine), 4),
        "baseHz": WHINE_BASE_HZ,
        "teeth": GEAR_TEETH,
        "floor": 0.2,
        "gain": {"int": 0.55, "ext": 0.12},
    }
    manifest["driveline"] = {
        "kmhPerRadS": round(KMH_PER_RADS, 4),
        "torqueRefNm": 3600,
        "coastTorqueRefNm": 1100,
        "floor": 0.15,
        "gain": {"int": 0.45, "ext": 0.12},
    }


def build_bank(out_dir: Path, ffmpeg: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "source": "LibreCorsa procedural 5.4 L flat-plane V8 synthesis (scripts/audio/synth_lc_gt3_bank.py)",
        "sampleRate": RATE,
        "loopSeconds": LOOP_S,
        "engine": {"ext": [], "int": []},
        "turbo": [],
        "transmission": [],
        "oneshots": [],
        "throttleCurve": {
            "ext": [[0.0, 0.0], [0.1, 0.22], [0.25, 0.52], [0.5, 0.8], [0.75, 0.94], [1.0, 1.0]],
            "int": [[0.0, 0.0], [0.1, 0.25], [0.25, 0.55], [0.5, 0.82], [0.75, 0.95], [1.0, 1.0]],
        },
        "driveline": {
            # 3.6 × 0.3525 m rear tyre radius ≈ 1.269 km/h per rad/s
            "kmhPerRadS": 1.269,
            "torqueRefNm": 3600,
            "coastTorqueRefNm": 1100,
            "floor": 0.12,
            "gain": {"int": 0.7, "ext": 0.22},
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

    written: set[str] = {"manifest.json"}
    loops: dict[str, np.ndarray] = {}
    seed = 54000
    print("1. Engine loops")
    for view in ("ext", "int"):
        for layer in ("on", "off"):
            for rpm, cycles in ENGINE_ANCHORS:
                seed += 1
                fn = f"engine_{view}_{layer}_{rpm}.ogg"
                wav = synth_v8_engine_loop(rpm, cycles, view, layer, seed)
                loops[fn] = wav
                encode_ogg(ffmpeg, wav, out_dir / fn)
                written.add(fn)
                r = round(rms(wav), 4)
                manifest["engine"][view].append({"file": fn, "layer": layer, "rpm": rpm, "channels": 1, "rms": r})
                print(f"  {fn:<28} {len(wav) / RATE:5.3f}s rms={r:.4f} peak={np.max(np.abs(wav)):.3f}")

    print("2. Gear whine and final drive")
    add_driveline(out_dir, ffmpeg, manifest, written)

    print("3. One-shots")
    # The F1 bank's shift, backfire and pop shapes; its turbo blow-off left out and its limiter rebuilt from this
    # engine's top interior loop at the 25 Hz cut
    shots = [s for s in F1.synth_oneshots({"engine_int_on_13000.ogg": loops["engine_int_on_8000.ogg"]}) if s[0] not in ("blowoff", "limiter")]
    top = loops["engine_int_on_8000.ogg"].astype(np.float64)
    n = int(0.78 * RATE)
    tt = np.arange(n) / RATE
    gate = 0.12 + 0.88 * np.power(0.5 + 0.5 * np.cos(2.0 * math.pi * 25.0 * tt), 2.0)
    shots.append(("limiter", "oneshot_limiter.ogg", prepare_oneshot(np.resize(top, n) * gate, 0.78, 0.006, 0.035)))
    for role, fn, wav in shots:
        encode_ogg(ffmpeg, wav, out_dir / fn)
        written.add(fn)
        manifest["oneshots"].append(
            {"file": fn, "role": role, "channels": 1, "seconds": round(len(wav) / RATE, 3), "peak": round(float(np.max(np.abs(wav))), 3)}
        )
        print(f"  {fn:<28} role={role}")

    for p in out_dir.glob("*.ogg"):
        if p.name not in written:
            p.unlink()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"Built the LC-GT3 bank: {len(written) - 1} Ogg files, {total / 1048576:.2f} MB -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize the LC-GT3's flat-plane V8 sound bank.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", F1.FFMPEG_DEFAULT))
    args = ap.parse_args()
    build_bank(args.out, args.ffmpeg)


if __name__ == "__main__":
    main()
