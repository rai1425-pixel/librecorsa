/**
 * What each traction-control level does on every car with TC: the same four drives on a flat pad at TC 0, 1, 3, 6, 10
 * and 12, dry on the car's dry tyre and in heavy rain (2 mm of water) on its wettest tyre.
 *
 *   npx tsx scripts/cars/tc-levels-report.ts                       (every car)
 *   npx tsx scripts/cars/tc-levels-report.ts amg-gt3 bmw-m6-gt3    (some cars)
 *   TC_REPORT_JSON=out.json npx tsx scripts/cars/tc-levels-report.ts   (also writes the numbers as JSON)
 *   TC_REPORT_LEVELS=0,1,2,3,4 npx tsx scripts/cars/tc-levels-report.ts   (other levels)
 *   TC_REPORT_LAP=1 npx tsx scripts/cars/tc-levels-report.ts        (also a lap of RISE Motordrome at each level)
 *
 * - launch   from rest, full throttle for 2.5 s (auto clutch and gearbox)
 * - hairpin  steady through a slow corner at 60 % of the car's grip there, then full throttle for 2 s, steering held
 * - fast     the same through a fast corner
 * - steady   the fast corner held at 60 % of the grip on part throttle for 2 s: a TC that cuts here cuts everywhere
 * In the rain the corners are taken at 75 % of the dry speed.
 *
 * Per drive: `cut` the mean ignition cut (0–1), `on` the share of the time the TC light is on (cut over 2 %), `slip`
 * the driven axle's mean wheelspin as the TC measures it (slip ratio; under 40 km/h the slip speed over 40 km/h), `Δv`
 * the speed gained (km/h) and `β` the most body slip (deg; a spin past 20°). The steer for each corner is found
 * with the TC off. TC2 (the cut's depth) and, on a car with one, the slip-angle dial stay at the car's Pro settings.
 *
 * With TC_REPORT_LAP=1, the autopilot also drives an out-lap and a flying lap of RISE Motordrome on the TC level under
 * test (its own aids set aside): how much of the flying lap the TC light is on, how many times it comes on, the mean
 * cut and the lap time. A TC that is "on everywhere" shows here.
 */
import { existsSync, writeFileSync } from "node:fs";
import type * as THREE from "three";
import { createFlatTestTrack } from "../lib/flat-track";
import { VEHICLE_CLASS_OF } from "../../src/lib/cars/vehicle-class";
import type { TireCompound, VehicleModelId } from "../../src/types/f1";
import type { BuiltTrackData } from "../../src/lib/track-data";
import { type AidDials, F12026CarSim, TC_BLEND_MS } from "../../src/lib/sim/f12026-car/F12026CarSim";
import { wetnessFromWater } from "../../src/lib/sim/wet-tyres";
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

const DT = 1 / 120;
const flat = createFlatTestTrack(30_000, 3000);

/** Every car with traction control, on a track (and its collider, for a lap) */
export const TC_CARS: Record<VehicleModelId, (t: BuiltTrackData, root?: THREE.Object3D) => F12026CarSim> = {
  "amg-gt3": (t, r) => createAmgGt3Sim(t, r),
  "lc-gt3": (t, r) => createLcGt3Sim(t, r),
  "bmw-m6-gt3": (t, r) => createBmwM6Gt3Sim(t, r),
  "lc-lmdh": (t, r) => createLcLmdhSim(t, r),
  "mtr-496r": (t, r) => createMtr496rSim(t, r),
  "zonda-c12r": (t, r) => createZondaC12rSim(t, r),
  "f1-2007": (t, r) => createF12007Sim(t, r),
  "bmw-m1-procar": (t, r) => createBmwM1ProcarSim(t, r),
  "chaparral-2d": (t, r) => createChaparral2dSim(t, r),
  "chaparral-2d-67": (t, r) => createChaparral2d67Sim(t, r),
  "nissan-r32-jtcc": (t, r) => createNissanR32Sim(t, r),
  "nissan-r33-jgtc": (t, r) => createNissanR33Sim(t, r),
  "porsche-934-rsr": (t, r) => createPorsche934RsrSim(t, r),
  liana: (t, r) => createSuzukiLianaSim(t, r),
  "vw-scirocco-gtx": (t, r) => createVwSciroccoSim(t, r),
  ka100: (t, r) => createKa100KartSim(t, r),
  lc26: (t, r) => createLc26Sim(t, r),
  lc25: (t, r) => createLc25Sim(t, r),
  "f12026-car": (t, r) => new F12026CarSim(t, r),
};

/** The slow and the fast corner's speed (km/h) per class */
const CORNERS: Record<string, [number, number]> = { f1: [75, 170], gt3: [65, 150], proto: [70, 165], classic: [60, 140], road: [45, 110] };
/** In heavy rain the corners are taken at 75 % of the dry speed */
const WET_SPEED_SHARE = 0.75;
export const cornersOf = (id: VehicleModelId, wet = false): [number, number] => {
  const [slow, fast] = id === "ka100" ? [35, 70] : CORNERS[VEHICLE_CLASS_OF[id]];
  return wet ? [Math.round(slow * WET_SPEED_SHARE), Math.round(fast * WET_SPEED_SHARE)] : [slow, fast];
};
/** Share of the car's lateral grip the corners are held at before the throttle */
const GRIP_SHARE = 0.6;

/** The sim's controller state the report reads */
interface Inside {
  tcCut: number;
  lastAyMs2: number;
  vehicle: {
    wheels: { omega: number; rollingRadius: number; vx: number; slipRatio: number; nominalPeakDriveSlip: number }[];
    drivenWheels: readonly [number, number];
    vxMs?: number;
    speedMs: number;
  };
  profile: { electronics?: { tcLevels: readonly number[] }; assistDials: { pro: AidDials } };
  autopilotDials: () => AidDials;
}
const inside = (sim: F12026CarSim) => sim as unknown as Inside;

const HEAVY_RAIN_MM = 2;
const rain = { waterMm: HEAVY_RAIN_MM, wetness: wetnessFromWater(HEAVY_RAIN_MM), ambientC: 15, rain: 0.85 };

function wettest(sim: F12026CarSim): TireCompound | null {
  const have = sim.tyreCompounds;
  return (["wet", "intermediate"] as const).find((c) => have.includes(c)) ?? null;
}

/** The dials under test: the TC level, ABS off, the rest at the car's Pro settings */
function dialsAt(sim: F12026CarSim, level: number): AidDials {
  const pro = inside(sim).profile.assistDials.pro;
  return { tcLevel: level, tc2Level: pro.tc2Level, absLevel: 0, ...(pro.tcSlipAngleLevel !== undefined ? { tcSlipAngleLevel: pro.tcSlipAngleLevel } : {}) };
}

/** The car on the pad at `vMs`, the given TC level, ABS off */
function start(id: VehicleModelId, wet: boolean, vMs: number, level: number): F12026CarSim {
  const sim = TC_CARS[id](flat);
  sim.assistPreset = "pro";
  sim.setLiveTuner(dialsAt(sim, level));
  if (wet) {
    const c = wettest(sim);
    if (c) sim.tireCompound = c;
  }
  sim.teleportToDistance(1500, vMs, 0);
  if (wet) sim.setWeatherSample(rain);
  return sim;
}

const step = (sim: F12026CarSim, wet: boolean, inp: { throttle: number; analogSteer?: number }) => {
  if (wet) sim.setWeatherSample(rain);
  sim.step(DT, { throttle: inp.throttle, brake: 0, analogSteer: inp.analogSteer ?? 0, steerRim: true });
};

const bodySlip = (sim: F12026CarSim) => Math.abs(Math.atan2(sim.vyMs, Math.max(1, Math.abs(sim.vxMs))));

/** Throttle that holds a speed (PI on the speed error) */
function speedHold(vTarget: number) {
  let integ = 0.3;
  return (sim: F12026CarSim) => {
    const e = vTarget - sim.vxMs;
    integ = Math.min(1, Math.max(0, integ + 0.4 * e * DT));
    return Math.min(1, Math.max(0, integ + 0.6 * e));
  };
}

/** The steer (normalised, + right) that holds `GRIP_SHARE` of the car's lateral grip at `vMs` (slow ramp, TC off) */
export function steerForGrip(id: VehicleModelId, wet: boolean, vMs: number): number {
  const sim = start(id, wet, vMs, 0);
  const hold = speedHold(vMs);
  const T = 10;
  const pts: [number, number][] = [];
  let ayF = 0;
  for (let t = 0; t < T; t += DT) {
    const s = Math.min(1, t / T);
    step(sim, wet, { throttle: hold(sim), analogSteer: s });
    ayF += (Math.abs(inside(sim).lastAyMs2) - ayF) * Math.min(1, DT / 0.25);
    pts.push([s, ayF]);
    // Past 6° of body slip the car is going, not cornering: the grip is what it held before
    if (bodySlip(sim) > 0.1) break;
  }
  const peak = Math.max(...pts.map((p) => p[1]));
  return pts.find((p) => p[1] >= GRIP_SHARE * peak)?.[0] ?? 0.1;
}

export interface Drive {
  cut: number;
  on: number;
  slip: number;
  dv: number;
  beta: number;
  /** Spun (past 20° of body slip) before the throttle went down */
  spunBefore?: boolean;
}

/** Runs `seconds` of `inp`, logging the TC */
function measure(sim: F12026CarSim, wet: boolean, seconds: number, inp: (sim: F12026CarSim) => { throttle: number; analogSteer?: number }): Drive {
  const c = inside(sim);
  const W = c.vehicle.wheels;
  const [dl, dr] = c.vehicle.drivenWheels;
  const v0 = sim.telemetry.speedKmh;
  let cut = 0;
  let on = 0;
  let slip = 0;
  let beta = 0;
  let n = 0;
  for (let t = 0; t < seconds; t += DT) {
    step(sim, wet, inp(sim));
    const low = c.vehicle.speedMs < TC_BLEND_MS;
    const k = (i: number) => (low ? Math.max(0, W[i].omega * W[i].rollingRadius - W[i].vx) / TC_BLEND_MS : Math.max(0, W[i].slipRatio));
    cut += 1 - c.tcCut;
    on += c.tcCut < 0.98 ? 1 : 0;
    slip += Math.max(k(dl), k(dr));
    beta = Math.max(beta, bodySlip(sim));
    n++;
  }
  return { cut: cut / n, on: on / n, slip: slip / n, dv: sim.telemetry.speedKmh - v0, beta: (beta * 180) / Math.PI };
}

export function launch(id: VehicleModelId, wet: boolean, level: number): Drive {
  const sim = start(id, wet, 0, level);
  return measure(sim, wet, 2.5, () => ({ throttle: 1 }));
}

export function cornerExit(id: VehicleModelId, wet: boolean, level: number, vMs: number, steer: number, after: number): Drive {
  const sim = start(id, wet, vMs, level);
  const hold = speedHold(vMs);
  // In over 1 s, then 2 s steady on the speed hold
  let spunBefore = false;
  for (let t = 0; t < 3; t += DT) {
    step(sim, wet, { throttle: hold(sim), analogSteer: steer * Math.min(1, t) });
    spunBefore ||= bodySlip(sim) > 0.35;
  }
  return { ...measure(sim, wet, 2, (s) => ({ throttle: after < 0 ? hold(s) : after, analogSteer: steer })), spunBefore };
}

export interface Lap {
  level: number;
  /** Share of the flying lap the TC light is on */
  on: number;
  /** Times the light comes on in the lap */
  events: number;
  cut: number;
  lapS: number;
}

/** An out-lap and a flying lap on the autopilot at a TC level, logging the TC over the flying lap */
function lapAt(id: VehicleModelId, level: number, track: BuiltTrackData, root: THREE.Object3D): Lap {
  const sim = TC_CARS[id](track, root);
  sim.assistPreset = "pro";
  const dials = dialsAt(sim, level);
  sim.setLiveTuner(dials);
  inside(sim).autopilotDials = () => dials;
  sim.resetToStartGrid(true);
  sim.aiAutopilot = true;
  sim.aiPaceScale = 1;
  const c = inside(sim);
  const lap0 = sim.telemetry.lapCount;
  let t = 0;
  let n = 0;
  let on = 0;
  let cut = 0;
  let events = 0;
  let wasOn = false;
  let lapS = NaN;
  while (t < 600 && sim.telemetry.lapCount < lap0 + 2) {
    const before = sim.telemetry.lapCount;
    sim.step(1 / 60, {});
    t += 1 / 60;
    if (sim.telemetry.lapCount !== before && sim.telemetry.lapCount === lap0 + 2) lapS = (sim.telemetry.lastLapTimeMs ?? NaN) / 1000;
    if (sim.telemetry.lapCount !== lap0 + 1) continue;
    const isOn = c.tcCut < 0.98;
    n++;
    on += isOn ? 1 : 0;
    cut += 1 - c.tcCut;
    if (isOn && !wasOn) events++;
    wasOn = isOn;
  }
  return { level, on: on / Math.max(1, n), events, cut: cut / Math.max(1, n), lapS };
}

export interface CarReport {
  id: VehicleModelId;
  tcLevels: readonly number[];
  peakSlip: number;
  /** The steer (normalised) held through the slow and the fast corner, dry and wet */
  steer: { dry: [number, number]; wet: [number, number] };
  rows: { wet: boolean; level: number; target: number; launch: Drive; hairpin: Drive; fast: Drive; steady: Drive }[];
  laps?: Lap[];
}

export function reportCar(id: VehicleModelId, levels: readonly number[], lapTrack?: { track: BuiltTrackData; root: THREE.Object3D }): CarReport {
  const probe = TC_CARS[id](flat);
  const c = inside(probe);
  const table = c.profile.electronics?.tcLevels ?? [];
  const [dl] = c.vehicle.drivenWheels;
  const peakSlip = c.vehicle.wheels[dl].nominalPeakDriveSlip;
  const rows: CarReport["rows"] = [];
  const steer: CarReport["steer"] = { dry: [0, 0], wet: [0, 0] };
  for (const wet of [false, true]) {
    const [slowKmh, fastKmh] = cornersOf(id, wet);
    const slowSteer = steerForGrip(id, wet, slowKmh / 3.6);
    const fastSteer = steerForGrip(id, wet, fastKmh / 3.6);
    steer[wet ? "wet" : "dry"] = [slowSteer, fastSteer];
    for (const level of levels) {
      rows.push({
        wet,
        level,
        target: level > 0 ? table[Math.min(table.length - 1, Math.max(0, 12 - level))] : 0,
        launch: launch(id, wet, level),
        hairpin: cornerExit(id, wet, level, slowKmh / 3.6, slowSteer, 1),
        fast: cornerExit(id, wet, level, fastKmh / 3.6, fastSteer, 1),
        steady: cornerExit(id, wet, level, fastKmh / 3.6, fastSteer, -1),
      });
    }
  }
  const laps = lapTrack ? levels.map((level) => lapAt(id, level, lapTrack.track, lapTrack.root)) : undefined;
  return { id, tcLevels: table, peakSlip, steer, rows, ...(laps ? { laps } : {}) };
}

const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : "—");
const cell = (d: Drive) =>
  d.spunBefore ? "spun before the throttle".padEnd(26) : `${f(d.cut)} ${f(d.on * 100, 0).padStart(3)}% ${f(d.slip * 100, 1).padStart(5)} ${f(d.dv, 0).padStart(4)} ${f(d.beta, 0).padStart(3)}°`;

export function printReport(r: CarReport) {
  const [slowKmh, fastKmh] = cornersOf(r.id);
  const [wetSlow, wetFast] = cornersOf(r.id, true);
  console.log(`\n== ${r.id}: tyre peak slip ${f(r.peakSlip * 100, 1)} %; hairpin ${slowKmh} km/h (wet ${wetSlow}), fast ${fastKmh} km/h (wet ${wetFast})`);
  console.log(`   steer held: dry ${f(r.steer.dry[0], 3)} / ${f(r.steer.dry[1], 3)}, wet ${f(r.steer.wet[0], 3)} / ${f(r.steer.wet[1], 3)}`);
  console.log(`   each cell: cut, light on, slip %, Δv km/h, peak body slip`);
  console.log(`   ${"".padEnd(4)} TC  target (×peak) | ${"launch".padEnd(26)} | ${"hairpin exit".padEnd(26)} | ${"fast exit".padEnd(26)} | steady corner`);
  for (const row of r.rows) {
    const tgt = row.level > 0 ? `${f(row.target * 100, 1).padStart(4)} % (${f(row.target / r.peakSlip, 2)})` : "off".padEnd(15);
    console.log(`   ${(row.wet ? "wet" : "dry").padEnd(4)} ${String(row.level).padStart(2)}  ${tgt} | ${cell(row.launch)} | ${cell(row.hairpin)} | ${cell(row.fast)} | ${cell(row.steady)}`);
  }
  for (const lap of r.laps ?? []) {
    console.log(`   lap  ${String(lap.level).padStart(2)}  TC light on ${f(lap.on * 100, 1).padStart(4)} % of the flying lap, ${String(lap.events).padStart(3)} times, mean cut ${f(lap.cut, 3)}, ${f(lap.lapS, 2)} s`);
  }
}

/** RISE Motordrome and its collider, or nothing (with a note) where this copy doesn't have it */
async function riseMotordrome(): Promise<{ track: BuiltTrackData; root: THREE.Object3D } | undefined> {
  const { DEFAULT_TRACK_FILE, getActiveTrackData } = await import("../../src/lib/track-data");
  const glb = "public/tracks/rwanda_official/rwanda_official.glb";
  if (!existsSync(DEFAULT_TRACK_FILE) || !existsSync(glb)) {
    console.log(`SKIP laps: RISE Motordrome is not in this copy (${DEFAULT_TRACK_FILE}, ${glb}); npm run fetch-dev-content fetches it`);
    return undefined;
  }
  const { loadGlbGeometry } = await import("../lib/glb-geometry");
  return { track: getActiveTrackData(), root: loadGlbGeometry(glb) };
}

async function main() {
  const ids = (process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(TC_CARS)) as VehicleModelId[];
  const levels = (process.env.TC_REPORT_LEVELS ?? "0,1,3,6,10,12").split(",").map(Number);
  const lapTrack = process.env.TC_REPORT_LAP === "1" ? await riseMotordrome() : undefined;
  const out: CarReport[] = [];
  for (const id of ids) {
    if (!TC_CARS[id]) throw new Error(`no such car: ${id}`);
    const r = reportCar(id, levels, lapTrack);
    printReport(r);
    out.push(r);
  }
  if (process.env.TC_REPORT_JSON) writeFileSync(process.env.TC_REPORT_JSON, JSON.stringify(out, null, 1));
}

if (process.argv[1]?.endsWith("tc-levels-report.ts")) void main();
