/**
 * The one ABS scale (src/lib/sim/abs-levels.ts) on every car with ABS.
 *
 *   npx tsx scripts/verify/verify-abs-levels.ts
 *
 * - The scale: twelve shares of the tyre's peak brake slip, each level asking for less; ABS 3 is the AMG's map 3 at the
 *   front, the map its reference telemetry ran.
 * - Each car's old levels convert to the level nearest their share of the front tyre's peak (`OLD_ABS_LEVEL_ON_SCALE`),
 *   from the old table the autopilot keeps (`CarElectronicsProfile.absLevels`, the AMG's maps), the peak read off the
 *   tyre the car starts on.
 * - The autopilot reads that old table at the presets' old levels (`autopilotAbs`), dry and in the wet, so the AI brakes
 *   as it did. The AI race digests (verify-ai-hazard-memo and the race suites) check the result.
 * - Presets: Pro keeps a car's own ABS (the AMG and the M6 on 3, the R33 on 2, the Liana on 10) and none on the others;
 *   TC + ABS takes ABS 3 and Full ABS 6, or the car's own where that works earlier (the Liana's, 12).
 * - Saved levels: setup codes, a lap's setup, garage presets and the steering-wheel presets from before the scale
 *   convert (or, for the presets that are not per car, drop their ABS level); saved on the scale they stay.
 * - On the pad, straight stops from the class's top braking speed: the braking slip falls at every level from 1 to 12,
 *   ABS 3 stops within 1.5 % of the shortest of the twelve in the dry, and ABS 8–10 within 1.5 % of the shortest in
 *   heavy rain on the car's wettest tyre.
 */
import { createFlatTestTrack } from "../lib/flat-track";
import { VEHICLE_MODEL_IDS, type VehicleModelId } from "../../src/types/f1";
import { type AidDials, type CarSimProfile, ENDURANCE_ABS_MAPS } from "../../src/lib/sim/f12026-car/F12026CarSim";
import { ABS_LEVEL_PEAK_SHARE, ABS_SCALE, absLevelOnScale, OLD_ABS_LEVEL_ON_SCALE } from "../../src/lib/sim/abs-levels";
import { buildSharedSetup, decodeSetupShareCode, encodeSetupShareCode, parseSharedSetup, resolveSetupForCar } from "../../src/lib/sim/setup-share";
import { DEFAULT_CHASSIS_SETUP, type GaragePreset, loadGaragePresets, saveGaragePresets } from "../../src/lib/sim/car-setup";
import { captureLiveTunerPreset, DEFAULT_LIVE_TUNER_PRESETS, sanitizeLiveTunerPresets } from "../../src/lib/sim/live-tuner-presets";
import { TC_CARS } from "../cars/tc-levels-report";
import { stopsOf, straightStop } from "../cars/abs-levels-report";

const failures: string[] = [];
const check = (name: string, ok: boolean, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(72)} ${detail}`);
  if (!ok) failures.push(name);
};
const flat = createFlatTestTrack(30_000, 3000);

interface Inside {
  profile: CarSimProfile;
  vehicle: { wheels: { nominalPeakBrakeSlip: number }[]; wetness: number };
  aiAssistedAids: boolean;
  aiSkill: number;
  autopilotDials: () => AidDials;
}

/** The level whose share is nearest `share`, a tie to the more intrusive */
function nearestLevel(share: number): number {
  let best = 12;
  for (let level = 12; level >= 1; level--) {
    if (Math.abs(ABS_LEVEL_PEAK_SHARE[level - 1] - share) < Math.abs(ABS_LEVEL_PEAK_SHARE[best - 1] - share) - 1e-12) best = level;
  }
  return best;
}

console.log("== The scale");
check("Twelve shares, each level asking for less slip", ABS_LEVEL_PEAK_SHARE.length === 12 && ABS_LEVEL_PEAK_SHARE.every((s, i) => i === 0 || s < ABS_LEVEL_PEAK_SHARE[i - 1]));
check("ABS 1 lets the wheel past its peak; ABS 3 is the AMG's map 3 at the front", ABS_LEVEL_PEAK_SHARE[0] > 1.4 && ABS_LEVEL_PEAK_SHARE[2] === ENDURANCE_ABS_MAPS[2][0]);

console.log("\n== Each car's conversion, autopilot and presets");
/** A car's own ABS, which Pro keeps (the real car has it fitted; the LC-GT3 is built with the GT3 platform's) */
const OWN_ABS: Partial<Record<VehicleModelId, number>> = { "amg-gt3": 3, "bmw-m6-gt3": 3, "lc-gt3": 3, "nissan-r33-jgtc": 2, liana: 10 };
/** Where a car's own ABS works earlier than the presets', or 0 where the car has none on any preset (the KA100) */
const OWN_ABS_EARLIER: Partial<Record<VehicleModelId, number>> = { liana: 12, ka100: 0 };
for (const id of VEHICLE_MODEL_IDS) {
  const sim = TC_CARS[id](flat);
  const c = sim as unknown as Inside;
  const elec = c.profile.electronics;
  if (!elec) {
    check(`${id}: has electronics`, false);
    continue;
  }
  const peak = c.vehicle.wheels[0].nominalPeakBrakeSlip;
  const maps = c.profile.enduranceAbsMaps === true;
  const oldShare = (level: number) => (maps ? ENDURANCE_ABS_MAPS[level - 1][0] : elec.absLevels[12 - level] / peak);
  const conversion = [0, ...Array.from({ length: 12 }, (_, i) => nearestLevel(oldShare(i + 1)))];
  check(`${id}: old levels convert to the nearest share of the ${(peak * 100).toFixed(2)} % peak`, JSON.stringify(OLD_ABS_LEVEL_ON_SCALE[id]) === JSON.stringify(conversion), `want [${conversion.join(", ")}]`);

  const ap = c.profile.autopilotAbs;
  check(`${id}: keeps its old levels for the autopilot`, ap !== undefined && elec.absLevels.length === 12);
  if (!ap) continue;
  c.aiSkill = 60;
  const semi = c.autopilotDials();
  c.aiAssistedAids = true;
  const assisted = c.autopilotDials();
  c.aiAssistedAids = false;
  c.vehicle.wetness = 0.9;
  const wet = c.autopilotDials();
  check(
    `${id}: the autopilot reads its old table at ${ap.semi_pro} / ${ap.assisted}`,
    semi.absLevels === elec.absLevels && semi.absLevel === ap.semi_pro && assisted.absLevels === elec.absLevels && assisted.absLevel === ap.assisted &&
      wet.absLevels === elec.absLevels && wet.absLevel === ap.assisted,
  );

  const { pro, semi_pro, assisted: full } = c.profile.assistDials;
  const own = OWN_ABS[id] ?? 0;
  const earlier = OWN_ABS_EARLIER[id];
  check(
    `${id}: presets ${pro.absLevel} / ${semi_pro.absLevel} / ${full.absLevel}`,
    pro.absLevel === own && semi_pro.absLevel === (earlier ?? 3) && full.absLevel === (earlier ?? 6),
  );
}

console.log("\n== Saved levels");
check("A level on the scale stays", absLevelOnScale("amg-gt3", 9, ABS_SCALE) === 9);
check("The AMG's old map 3 is ABS 3, its old wet map 10 ABS 2", absLevelOnScale("amg-gt3", 3, undefined) === 3 && absLevelOnScale("amg-gt3", 10, undefined) === 2);
check("The M6's old ABS 7 (12 %) is ABS 1, the R33's old 4 (14 %) ABS 2", absLevelOnScale("bmw-m6-gt3", 7, undefined) === 1 && absLevelOnScale("nissan-r33-jgtc", 4, undefined) === 2);
check("The Liana's old ABS 4 (13 %) is ABS 10", absLevelOnScale("liana", 4, undefined) === 10);
check("Off stays off", VEHICLE_MODEL_IDS.every((id) => absLevelOnScale(id, 0, undefined) === 0));

const oldCode = parseSharedSetup({ v: 1, vehicle: "bmw-m6-gt3", tuner: { absLevel: 7, tc2Level: 6 } });
check("An old setup code's ABS converts, and is stamped", oldCode?.tuner?.absLevel === 1 && oldCode.absScale === ABS_SCALE);
check("Parsed again it stays", parseSharedSetup(oldCode)?.tuner?.absLevel === 1);
const built = buildSharedSetup({ vehicle: "bmw-m6-gt3", chassis: DEFAULT_CHASSIS_SETUP, tuner: { absLevel: 7 } });
check("A setup built now keeps its level through a share code", built.tuner?.absLevel === 7 && decodeSetupShareCode(encodeSetupShareCode(built))?.tuner?.absLevel === 7);
check("A setup without an ABS level is not stamped", parseSharedSetup({ v: 1, vehicle: "amg-gt3", tuner: { tcLevel: 3 } })?.absScale === undefined);
const tyre = { coldPressurePsi: { fl: 26, fr: 26, rl: 26, rr: 26 }, camberDeg: { front: -3, rear: -2 } };
const resolveAbs = (shared: Parameters<typeof resolveSetupForCar>[0]) =>
  resolveSetupForCar(shared, "bmw-m6-gt3", tyre, (t) => t, "hard", "balanced", { absLevel: 3 }).tuner.absLevel;
check("A board's setup that skipped the parse still converts when applied", resolveAbs({ v: 1, vehicle: "bmw-m6-gt3", tuner: { absLevel: 12 } }) === 6);
check("A stamped one applies as it is", resolveAbs({ v: 1, vehicle: "bmw-m6-gt3", tuner: { absLevel: 12 }, absScale: ABS_SCALE }) === 12);

const store = new Map<string, string>();
(globalThis as unknown as { window: unknown }).window = {
  localStorage: { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v), removeItem: (k: string) => void store.delete(k) },
};
const preset = (absLevel: number): Omit<GaragePreset, "tcScale" | "absScale"> => ({
  id: "a",
  name: "Old",
  savedAt: 0,
  vehicle: "liana",
  chassis: DEFAULT_CHASSIS_SETUP,
  tyre,
  compound: "soft",
  aero: "balanced",
  tuner: { absLevel, tcLevel: 12 },
});
store.set("lc.garage.presets.liana", JSON.stringify([{ ...preset(4), tcScale: 2 }]));
const loaded = loadGaragePresets("liana");
check("An old garage preset's ABS converts on load, its stamped TC stays", loaded[0]?.tuner.absLevel === 10 && loaded[0].tuner.tcLevel === 12);
saveGaragePresets("liana", loaded);
check("Saved, it is stamped and loads unchanged", JSON.parse(store.get("lc.garage.presets.liana") ?? "[]")[0]?.absScale === ABS_SCALE && loadGaragePresets("liana")[0]?.tuner.absLevel === 10);

const slots = sanitizeLiveTunerPresets([
  { name: "Old", shortLabel: "OLD", patch: { absLevel: 9, engineMap: 2 }, tcScale: 2 },
  { name: "New", shortLabel: "NEW", patch: { absLevel: 4, engineMap: 3 }, tcScale: 2, absScale: ABS_SCALE },
]);
check("A steering-wheel preset from before loses only its ABS level", slots[0].patch.absLevel === undefined && slots[0].patch.engineMap === 2 && slots[0].absScale === ABS_SCALE);
check("One saved on the scale keeps it", slots[1].patch.absLevel === 4);
const tunerState = { tcLevel: 3, tc2Level: 6, absLevel: 3, absAllowed: true, brakeBiasPct: 56, brakeMigrationPct: 2, engineMap: 2 } as Parameters<typeof captureLiveTunerPreset>[0];
check("A captured preset is stamped", captureLiveTunerPreset(tunerState, DEFAULT_LIVE_TUNER_PRESETS[0]).absScale === ABS_SCALE);

console.log("\n== On the pad: straight stops at ABS 1–12, dry and in heavy rain");
const LEVELS = Array.from({ length: 12 }, (_, i) => i + 1);
for (const id of ["amg-gt3", "bmw-m6-gt3", "lc-lmdh", "f1-2007", "lc26"] as const) {
  const [highKmh] = stopsOf(id);
  for (const wet of [false, true]) {
    const stops = LEVELS.map((level) => straightStop(id, flat, wet, level, highKmh));
    const best = Math.min(...stops.map((s) => s.dist));
    const falling = stops.every((s, i) => i === 0 || s.front < stops[i - 1].front);
    check(`${id} ${wet ? "wet" : "dry"}: the braking slip falls at every level`, falling, stops.map((s) => s.front.toFixed(2)).join(" "));
    const over = (level: number) => stops[level - 1].dist / best - 1;
    const pct = (x: number) => `${(x * 100).toFixed(1)} %`;
    if (!wet) check(`${id} dry: ABS 3 stops within 1.5 % of the shortest`, over(3) <= 0.015, `${stops[2].dist.toFixed(1)} m, shortest ${best.toFixed(1)} m (+${pct(over(3))})`);
    else
      check(
        `${id} wet: ABS 8–10 stop within 1.5 % of the shortest`,
        [8, 9, 10].every((l) => over(l) <= 0.015),
        `${[8, 9, 10].map((l) => stops[l - 1].dist.toFixed(1)).join(" / ")} m, shortest ${best.toFixed(1)} m`,
      );
  }
}

if (failures.length) {
  console.log(`\n${failures.length} check(s) failed:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log("\nAll ABS level checks passed.");
