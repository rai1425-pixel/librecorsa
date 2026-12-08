/**
 * Traction control and ABS on every car (`electronicAids` in src/lib/sim/f12026-car/F12026CarSim.ts), and which cars
 * have the differential dials in the cockpit.
 *
 *   npx tsx scripts/verify/verify-tc-abs.ts
 *   VERIFY_TC_RECORD=1 npx tsx scripts/verify/verify-tc-abs.ts   (prints the baseline below for the code checked out)
 *
 * - TC works from a standstill: with the car's TC on, floored from 15 km/h on full lock, the driven wheels' slip is
 *   held, the car gains speed and does not loop; TC off still lets a powerful rear-drive car spin; off the line at full
 *   throttle, the slip-speed law holds the wheels back.
 * - Above 40 km/h (`TC_BLEND_MS`) a 4 s trace at 90 km/h and up, full throttle through steering sweeps, cuts exactly as
 *   recorded (`BASELINE`, refreshed for Physics V3 and live-peak TC via `computeTcDynamicPeak`). A change to a car's
 *   physics moves these numbers too: record them again with VERIFY_TC_RECORD=1 once the change is understood.
 * - Launches (auto clutch, full throttle, the semi-pro dials) reach 100 km/h within 3 % of the recorded time and the
 *   engine does not bog.
 * - The road cars use the road car's TC (`ROAD_TC`), the others the race ECU's.
 * - The ABS works down to 1.5 m/s.
 * - The MFD's Car tab offers the differential dials on the F1 cars only, and the other cars ignore them.
 */
import { createFlatTestTrack } from "../lib/flat-track";
import { carDials } from "../../src/lib/input/mfd-tabs";
import { VEHICLE_CLASS_OF } from "../../src/lib/cars/vehicle-class";
import type { VehicleModelId } from "../../src/types/f1";
import type { BuiltTrackData } from "../../src/lib/track-data";
import { F12026CarSim, TC_BLEND_MS, ABS_MIN_SPEED_MS } from "../../src/lib/sim/f12026-car/F12026CarSim";
import { createLc26Sim } from "../../src/lib/sim/f12026-car/Lc26Sim";
import { createLc25Sim } from "../../src/lib/sim/f12025-car/Lc25Sim";
import { createAmgGt3Sim } from "../../src/lib/sim/gt3/AmgGt3Sim";
import { createLcGt3Sim } from "../../src/lib/sim/gt3/LcGt3Sim";
import { createSuzukiLianaSim } from "../../src/lib/sim/road/SuzukiLianaSim";
import { createMtr496rSim } from "../../src/lib/sim/proto/Mtr496rSim";
import { createZondaC12rSim } from "../../src/lib/sim/proto/ZondaC12rSim";
import { createLcLmdhSim } from "../../src/lib/sim/proto/LcLmdhSim";
import { createNissanR33Sim } from "../../src/lib/sim/classic/NissanR33Sim";
import { createNissanR32Sim } from "../../src/lib/sim/classic/NissanR32Sim";
import { createBmwM1ProcarSim } from "../../src/lib/sim/classic/BmwM1ProcarSim";
import { createChaparral2d67Sim, createChaparral2dSim } from "../../src/lib/sim/classic/Chaparral2dSim";
import { createPorsche934RsrSim } from "../../src/lib/sim/classic/Porsche934RsrSim";
import { createF12007Sim } from "../../src/lib/sim/f1-2007/F12007Sim";
import { createBmwM6Gt3Sim } from "../../src/lib/sim/gt3/BmwM6Gt3Sim";
import { createKa100KartSim } from "../../src/lib/sim/kart/Ka100Sim";
import { createVwSciroccoSim } from "../../src/lib/sim/road/VwSciroccoSim";

const RECORD = process.env.VERIFY_TC_RECORD === "1";
const failures: string[] = [];
const check = (name: string, ok: boolean, detail: string) => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(64)} ${detail}`);
  if (!ok) failures.push(name);
};
const fmt = (v: number, d = 2) => v.toFixed(d);
const DT = 1 / 120;
const flat = createFlatTestTrack(30_000, 3000);

/** Every vehicle model, as the game drives it (the LC26 on its rigid-body engine) */
const MAKERS: Record<VehicleModelId, (t: BuiltTrackData) => F12026CarSim> = {
  lc26: (t) => createLc26Sim(t),
  lc25: (t) => createLc25Sim(t),
  "f12026-car": (t) => new F12026CarSim(t),
  "amg-gt3": (t) => createAmgGt3Sim(t),
  "lc-gt3": (t) => createLcGt3Sim(t),
  liana: (t) => createSuzukiLianaSim(t),
  "mtr-496r": (t) => createMtr496rSim(t),
  "zonda-c12r": (t) => createZondaC12rSim(t),
  "lc-lmdh": (t) => createLcLmdhSim(t),
  "nissan-r33-jgtc": (t) => createNissanR33Sim(t),
  "nissan-r32-jtcc": (t) => createNissanR32Sim(t),
  "bmw-m1-procar": (t) => createBmwM1ProcarSim(t),
  "vw-scirocco-gtx": (t) => createVwSciroccoSim(t),
  "chaparral-2d": (t) => createChaparral2dSim(t),
  "chaparral-2d-67": (t) => createChaparral2d67Sim(t),
  "porsche-934-rsr": (t) => createPorsche934RsrSim(t),
  "f1-2007": (t) => createF12007Sim(t),
  "bmw-m6-gt3": (t) => createBmwM6Gt3Sim(t),
  ka100: (t) => createKa100KartSim(t),
};
const MODELS = Object.keys(MAKERS) as VehicleModelId[];

/** The sim's controller state the checks read */
interface Inside {
  tcCut: number;
  absCut: number;
  vehicle: {
    wheels: { omega: number; rollingRadius: number; vx: number; slipRatio: number }[];
    /** What the car's engine and brakes were last given, after the aids */
    lastInputs: { throttle: number };
    drivenWheels: readonly [number, number];
    angularVelocity: { y: number };
    speedMs: number;
  };
  profile: { electronics?: { tcStyle?: string } };
}
const inside = (sim: F12026CarSim) => sim as unknown as Inside;

/** The car at its semi-pro dials, or its assisted ones where the semi-pro TC is off (most classic and road cars) */
function withTc(id: VehicleModelId, t = flat, speedMs = 0): F12026CarSim {
  const sim = MAKERS[id](t);
  sim.assistPreset = "semi_pro";
  if (sim.tcLevel === 0) sim.assistPreset = "assisted";
  sim.teleportToDistance(1000, speedMs);
  return sim;
}

/** Rolled up to 15 km/h, then floored on full lock for 2.5 s */
function floorOnLock(id: VehicleModelId, tcOff = false) {
  const sim = withTc(id);
  if (tcOff) sim.tcLevel = 0;
  const c = inside(sim);
  let t = 0;
  while (sim.telemetry.speedKmh < 15 && t < 10) {
    sim.step(DT, { throttle: 0.25 });
    t += DT;
  }
  const W = c.vehicle.wheels;
  const [dl, dr] = c.vehicle.drivenWheels;
  const v0 = sim.telemetry.speedKmh;
  let sumK = 0;
  let n = 0;
  let yaw = 0;
  let minCut = 1;
  for (let s = 0; s < 2.5; s += DT) {
    sim.step(DT, { throttle: 1, steerLeft: 1 });
    sumK += Math.max(W[dl].slipRatio, W[dr].slipRatio);
    n++;
    yaw = Math.max(yaw, Math.abs(c.vehicle.angularVelocity.y));
    minCut = Math.min(minCut, c.tcCut);
  }
  return { tc: sim.tcLevel, meanK: sumK / n, yaw, v0, v1: sim.telemetry.speedKmh, minCut };
}

/** 4 s from 90 km/h at full throttle through steering sweeps: the TC's summed cut and the lowest speed */
function highSpeedTrace(id: VehicleModelId, forceAssisted = false) {
  const sim = withTc(id, flat, 90 / 3.6);
  if (forceAssisted) sim.assistPreset = "assisted";
  const c = inside(sim);
  let sumCut = 0;
  let minV = Infinity;
  for (let k = 0; k < 480; k++) {
    const s = Math.sin(k / 60);
    sim.step(DT, s > 0 ? { throttle: 1, steerLeft: 0.6 * s } : { throttle: 1, steerRight: -0.6 * s });
    sumCut += 1 - c.tcCut;
    minV = Math.min(minV, sim.telemetry.speedKmh);
  }
  return { sumCut, minV };
}

/** 0–100 km/h from rest at the semi-pro dials, auto gearbox and clutch; the lowest rpm on the way from 5 to 60 km/h */
function launch(id: VehicleModelId) {
  const sim = MAKERS[id](flat);
  sim.assistPreset = "semi_pro";
  sim.teleportToDistance(1000, 0);
  let t100 = NaN;
  let minRpm = Infinity;
  for (let t = 0; t < 20; t += DT) {
    sim.step(DT, { throttle: 1 });
    const kmh = sim.telemetry.speedKmh;
    if (t > 0.3 && kmh > 5 && kmh < 60) minRpm = Math.min(minRpm, sim.telemetry.rpm);
    if (kmh >= 100) {
      t100 = t;
      break;
    }
  }
  return { t100, minRpm };
}

/**
 * High-speed trace summed cut (`hiSum`) refreshed on Physics V3 (07902aca5: V3 aero, tyre forces, contact-patch load
 * shift, thermal/track, suspension compliance, fleet parity, and rank-9 live-peak TC via `computeTcDynamicPeak` in
 * 09efa3869; again on 37fbc3fdc for the step-independent airborne slip decay; again when every car's TC levels were put
 * on one scale, tc-levels.ts; again for the springs' preload from the sprung mass, the tyres' rolling heat, band wear,
 * heat history, F1 slick tread lives and the LC26 and LC25 slicks' working windows, and the R32, R33 and M6 turbo lags
 * read at 333 Hz), and 0–100 launch times (`t100`, recorded on bbf3d84c, the LMDh's again when its semi-pro TC went
 * from 6 % to 8.3 % on that scale, checked within 3 %).
 * `hiSum` is NaN on the road cars (whose TC changed at every speed, `ROAD_TC`), on the Chaparrals and the 934 (which
 * spin under 40 km/h in the sweeps), and on the LC26 at its semi-pro TC 3/6 (where V3 rank-4 lateral contact-patch
 * load shift flattens its −2.6° front while rolling its −1.0° rear onto the outer shoulder, tipping the 1st-gear
 * full-throttle 0.6-lock sweep into a spin; LC26 is checked above 40 km/h below at assisted TC 5/9).
 * `t100` is NaN where the car never reaches 100 km/h on its semi-pro dials (1967 Chaparral spins its rears with no TC).
 */
const BASELINE: Record<VehicleModelId, { hiSum: number; t100: number }> = {
  lc26: { hiSum: NaN, t100: 2.783333333333326 },
  lc25: { hiSum: 140.85358261801525, t100: 2.7666666666666595 },
  "f12026-car": { hiSum: 134.15143315843838, t100: 2.558333333333327 },
  "amg-gt3": { hiSum: 42.172100387131515, t100: 3.7583333333333226 },
  // Recorded on the LC-GT3's own engine and gearing, its own GT3 setup limits, its 30 kg starting load and its
  // 1.70/1.69 m tracks (the entry it was added with was the AMG's, copied)
  "lc-gt3": { hiSum: 57.480147910153505, t100: 3.899999999999989 },
  liana: { hiSum: NaN, t100: 11.866666666666633 },
  "mtr-496r": { hiSum: 145.8384318843008, t100: 3.52499999999999 },
  "zonda-c12r": { hiSum: NaN, t100: 3.1833333333333247 },
  "lc-lmdh": { hiSum: 259.8888427453163, t100: 3.1749999999999914 },
  "nissan-r33-jgtc": { hiSum: 12.163490140195837, t100: 3.5666666666666567 },
  "nissan-r32-jtcc": { hiSum: 22.134029685557227, t100: 5.116666666666711 },
  "bmw-m1-procar": { hiSum: 131.276782857153, t100: 4.875000000000032 },
  "vw-scirocco-gtx": { hiSum: NaN, t100: 7.541666666666831 },
  "chaparral-2d": { hiSum: NaN, t100: 4.733333333333358 },
  "chaparral-2d-67": { hiSum: NaN, t100: NaN },
  "porsche-934-rsr": { hiSum: NaN, t100: 5.083333333333376 },
  "f1-2007": { hiSum: 127.86656484954882, t100: 2.774999999999993 },
  "bmw-m6-gt3": { hiSum: 126.74399173957032, t100: 3.4999999999999902 },
  // The kart tops out at 99 km/h: no trace at 90 km/h and up, no 0–100
  ka100: { hiSum: NaN, t100: NaN },
};
/** LC26 on assisted dials (TC 5/9): stays ≥ 90 km/h through the full 4 s sweep */
const LC26_ASSISTED_HI_SUM = 238.51624760643338;

if (RECORD) {
  const out: Record<string, { hiSum: number; t100: number }> = {};
  for (const id of MODELS) {
    const r = highSpeedTrace(id);
    out[id] = { hiSum: r.minV > TC_BLEND_MS * 3.6 ? r.sumCut : NaN, t100: launch(id).t100 };
  }
  console.log(JSON.stringify(out, null, 2));
  console.log(`LC26_ASSISTED_HI_SUM = ${highSpeedTrace("lc26", true).sumCut}`);
  process.exit(0);
}

console.log("== TC from 15 km/h, floored on full lock (the car's TC dial)");
for (const id of MODELS) {
  const r = floorOnLock(id);
  check(
    `${id}: slip held, the car gains speed, no loop`,
    r.tc > 0 && r.meanK < 0.6 && r.yaw < 2.5 && r.v1 > r.v0 + 3 && r.minCut < 1,
    `TC ${r.tc}: mean driven slip ${fmt(r.meanK * 100, 0)} %, yaw ≤ ${fmt(r.yaw)} rad/s, ${fmt(r.v0, 0)} → ${fmt(r.v1, 0)} km/h, cut to ${fmt(r.minCut)}`
  );
}

console.log("\n== TC off means off");
for (const id of ["amg-gt3", "lc26"] as const) {
  const r = floorOnLock(id, true);
  check(`${id} at TC 0: the rears spin up and the car loops`, r.meanK > 1 && r.yaw > 3 && r.minCut === 1, `mean driven slip ${fmt(r.meanK * 100, 0)} %, yaw ≤ ${fmt(r.yaw)} rad/s`);
}

console.log("\n== From a standstill: full throttle, the semi-pro dials");
for (const id of ["lc-lmdh", "f12026-car"] as const) {
  // The cars whose rears spin off the line with the TC off; on, the slip-speed law holds them under 40 km/h
  const run = (tcOff: boolean) => {
    const sim = MAKERS[id](flat);
    sim.assistPreset = "semi_pro";
    sim.teleportToDistance(1000, 0);
    if (tcOff) sim.tcLevel = 0;
    const c = inside(sim);
    const [dl, dr] = c.vehicle.drivenWheels;
    let slip = 0;
    let minCut = 1;
    for (let t = 0; t < 1.5; t += DT) {
      sim.step(DT, { throttle: 1 });
      const W = c.vehicle.wheels;
      slip = Math.max(slip, ...[dl, dr].map((i) => W[i].omega * W[i].rollingRadius - W[i].vx));
      minCut = Math.min(minCut, c.tcCut);
    }
    return { slip, minCut, kmh: sim.telemetry.speedKmh };
  };
  const on = run(false);
  const off = run(true);
  check(
    `${id}: the slip-speed law holds the rears off the line`,
    on.minCut < 0.5 && on.slip < 0.5 * TC_BLEND_MS && off.slip > 2 * on.slip,
    `TC on: slip speed ≤ ${fmt(on.slip)} m/s, cut to ${fmt(on.minCut)}; TC off: ${fmt(off.slip)} m/s (${fmt(on.kmh, 0)} km/h at 1.5 s)`
  );
}

console.log("\n== Above 40 km/h the TC cuts as recorded");
for (const id of MODELS) {
  const base = BASELINE[id].hiSum;
  if (!Number.isFinite(base)) continue;
  const r = highSpeedTrace(id);
  check(`${id}: 4 s at 90 km/h and up cuts as recorded`, r.minV > TC_BLEND_MS * 3.6 && Math.abs(r.sumCut - base) <= 1e-9 * Math.max(1, base), `Σ cut ${r.sumCut} (recorded ${base}), ≥ ${fmt(r.minV, 0)} km/h`);
}
{
  const r = highSpeedTrace("lc26", true);
  check(
    `lc26 (assisted TC): 4 s at 90 km/h and up cuts as recorded`,
    r.minV > TC_BLEND_MS * 3.6 && Math.abs(r.sumCut - LC26_ASSISTED_HI_SUM) <= 1e-9 * Math.max(1, LC26_ASSISTED_HI_SUM),
    `Σ cut ${r.sumCut} (recorded ${LC26_ASSISTED_HI_SUM}), ≥ ${fmt(r.minV, 0)} km/h`
  );
}

console.log("\n== Launches (semi-pro dials, auto clutch)");
for (const id of MODELS) {
  const base = BASELINE[id].t100;
  if (!Number.isFinite(base)) continue;
  const r = launch(id);
  check(`${id}: 0–100 within 3 % of before, no bog`, Math.abs(r.t100 / base - 1) < 0.03 && r.minRpm > 1000, `${fmt(r.t100)} s (before ${fmt(base)} s), engine ≥ ${fmt(r.minRpm, 0)} rpm`);
}

console.log("\n== Road cars' traction control");
for (const id of MODELS) {
  const sim = MAKERS[id](flat);
  const style = inside(sim).profile.electronics?.tcStyle ?? "race";
  const road = VEHICLE_CLASS_OF[id] === "road";
  check(`${id}: ${road ? "road" : "race"} TC`, style === (road ? "road" : "race"), style);
}
for (const id of ["liana", "vw-scirocco-gtx"] as const) {
  // The throttle closes (the spark stays): the engine is given less throttle than the pedal while the TC acts
  const sim = withTc(id);
  const c = inside(sim);
  let t = 0;
  while (sim.telemetry.speedKmh < 15 && t < 10) {
    sim.step(DT, { throttle: 0.25 });
    t += DT;
  }
  let minThrottle = 1;
  let minCut = 1;
  for (let s = 0; s < 1.5; s += DT) {
    sim.step(DT, { throttle: 1, steerLeft: 1 });
    minThrottle = Math.min(minThrottle, c.vehicle.lastInputs.throttle);
    minCut = Math.min(minCut, c.tcCut);
  }
  check(`${id}: the TC closes the throttle`, minCut < 0.9 && minThrottle < 0.9, `throttle down to ${fmt(minThrottle)} with the pedal floored, cut ${fmt(minCut)}`);
}

console.log("\n== ABS down to walking pace");
for (const id of ["amg-gt3", "f12026-car", "lc-lmdh"] as const) {
  const sim = MAKERS[id](flat);
  sim.assistPreset = "assisted";
  sim.teleportToDistance(1000, 100 / 3.6);
  const c = inside(sim);
  let lockAt = NaN;
  let lowAbs = false;
  for (let t = 0; t < 15 && c.vehicle.speedMs > 0.2; t += DT) {
    sim.step(DT, { brake: 1 });
    const v = c.vehicle.speedMs;
    if (v < 3 && v > ABS_MIN_SPEED_MS && c.absCut < 1) lowAbs = true;
    if (Number.isNaN(lockAt) && v > 0.3 && c.vehicle.wheels.some((w) => Math.abs(w.omega) < 0.05)) lockAt = v;
  }
  check(`${id}: no wheel locks above 1.5 m/s, the ABS still acts under 3 m/s`, !(lockAt > ABS_MIN_SPEED_MS) && lowAbs, `first lock at ${fmt(lockAt)} m/s`);
}

console.log("\n== Differential dials");
for (const id of MODELS) {
  const sim = MAKERS[id](flat);
  const tuner = sim.getLiveTunerState();
  const f1 = VEHICLE_CLASS_OF[id] === "f1";
  const ids = carDials(tuner).map((d) => d.id);
  const shown = ids.includes("diffEntry") && ids.includes("diffMid") && ids.includes("diffExit");
  const any = ids.some((d) => d.startsWith("diff"));
  const before = [tuner.diffEntry, tuner.diffMid, tuner.diffExit];
  sim.setLiveTuner({ diffEntry: before[0] === 12 ? 1 : 12, diffMid: before[1] === 1 ? 12 : 1, diffExit: before[2] === 12 ? 1 : 12 });
  const after = sim.getLiveTunerState();
  const moved = after.diffEntry !== before[0] || after.diffMid !== before[1] || after.diffExit !== before[2];
  check(
    `${id}: ${f1 ? "diff dials on the MFD and they turn" : "no diff dials, the car keeps its own"}`,
    tuner.hasCockpitDiff === f1 && (f1 ? shown && moved : !any && !moved),
    `${ids.filter((d) => d.startsWith("diff")).join(", ") || "none"}; ${before.join("/")} → ${after.diffEntry}/${after.diffMid}/${after.diffExit}`
  );
}

console.log(failures.length ? `\n${failures.length} check(s) failed: ${failures.join(", ")}` : "\nAll TC / ABS checks passed.");
if (failures.length) process.exitCode = 1;
