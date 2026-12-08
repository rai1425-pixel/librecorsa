/**
 * The one traction-control scale (src/lib/sim/tc-levels.ts) on every car with TC.
 *
 *   npx tsx scripts/verify/verify-tc-levels.ts
 *
 * - Each car's levels are its tyre's peak drive slip × `TC_LEVEL_PEAK_SHARE`, the peak read off the tyre the car starts
 *   on: a tyre change that moves the peak fails here until the car's figure follows it. TC 1 is the car's own where its
 *   real car races on TC (its data's loosest position, at least 1.4 ×), and 2 × on the others.
 * - Each car's old levels convert to the level nearest their slip target (`OLD_TC_LEVEL_ON_SCALE`), from the old table
 *   the autopilot keeps (`autopilotTcLevels`).
 * - The autopilot reads that old table at the presets' old levels (`autopilotTc`), dry and in the wet, so the AI
 *   drives as it did. The AI race digests (verify-ai-hazard-memo and the race suites) check the result.
 * - Presets: a car that races on its TC starts Pro on 2–4, TC + ABS on a dry race level (or off), Full on more.
 * - Saved levels: setup codes, a lap's setup, garage presets and the steering-wheel presets from before the scale
 *   convert (or, for the presets that are not per car, drop their TC level); saved on the scale they stay.
 * - On the pad, the AMG and the M6 floored out of a hairpin with the steering held: the wheelspin falls from TC 1 to 3
 *   to 10, TC 3 drives the car out and TC 10 works most of the way. TC 1 lets the M6 hold a fast corner without a cut.
 * - In heavy rain on the wet tyre: the wheelspin out of a floored hairpin falls at every level from 3 to 12 (a floor in
 *   the wet target once held TC 3–7 at one slip), and TC 8–10 hold each GT3 floored out of a fast corner.
 */
import { createFlatTestTrack } from "../lib/flat-track";
import { VEHICLE_MODEL_IDS, type VehicleModelId } from "../../src/types/f1";
import type { AidDials, CarSimProfile } from "../../src/lib/sim/f12026-car/F12026CarSim";
import { OLD_TC_LEVEL_ON_SCALE, TC1_MIN_PEAK_SHARE, TC_LEVEL_PEAK_SHARE, TC_SCALE, tcLevelOnScale, tcLevelsForPeak } from "../../src/lib/sim/tc-levels";
import { buildSharedSetup, decodeSetupShareCode, encodeSetupShareCode, parseSharedSetup, resolveSetupForCar } from "../../src/lib/sim/setup-share";
import { loadGaragePresets, saveGaragePresets, type GaragePreset, DEFAULT_CHASSIS_SETUP } from "../../src/lib/sim/car-setup";
import { captureLiveTunerPreset, DEFAULT_LIVE_TUNER_PRESETS, sanitizeLiveTunerPresets } from "../../src/lib/sim/live-tuner-presets";
import { cornerExit, cornersOf, steerForGrip, TC_CARS } from "../cars/tc-levels-report";

const failures: string[] = [];
const check = (name: string, ok: boolean, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(72)} ${detail}`);
  if (!ok) failures.push(name);
};
const flat = createFlatTestTrack(30_000, 3000);

interface Inside {
  profile: CarSimProfile;
  vehicle: { wheels: { nominalPeakDriveSlip: number }[]; drivenWheels: readonly [number, number]; wetness: number };
  aiAssistedAids: boolean;
  autopilotDials: () => AidDials;
}

/** The level whose target is nearest `target` on `table` (most intrusive first), a tie to the more intrusive */
function nearestLevel(table: readonly number[], target: number): number {
  let best = 12;
  for (let level = 12; level >= 1; level--) {
    if (Math.abs(table[12 - level] - target) < Math.abs(table[12 - best] - target) - 1e-12) best = level;
  }
  return best;
}

console.log("== The scale");
check("Twelve shares, each level asking for less wheelspin", TC_LEVEL_PEAK_SHARE.length === 12 && TC_LEVEL_PEAK_SHARE.every((s, i) => i === 0 || s < TC_LEVEL_PEAK_SHARE[i - 1]));
check("TC 1 lets twice the peak through; TC 3 is under the peak", TC_LEVEL_PEAK_SHARE[0] === 2 && TC_LEVEL_PEAK_SHARE[2] < 1);

console.log("\n== Each car's tables, conversion and autopilot");
const RACES_ON_TC = new Set<VehicleModelId>(["amg-gt3", "bmw-m6-gt3", "lc-gt3", "lc-lmdh", "mtr-496r", "f1-2007"]);
/**
 * Each TC 1 as a share of the peak, from the real car's loosest switch position in its data; 2 × where it had no TC.
 * The LC-GT3 is the project's own car and runs the GT3 platform's electronics, so it has the AMG's switch
 */
const TC1_SHARE: Partial<Record<VehicleModelId, number>> = { "amg-gt3": 0.19 / 0.1136, "lc-gt3": 0.19 / 0.1136, "bmw-m6-gt3": 0.2 / 0.0994, "f1-2007": 0.17 / 0.1001, "lc-lmdh": TC1_MIN_PEAK_SHARE, "mtr-496r": TC1_MIN_PEAK_SHARE };
for (const id of VEHICLE_MODEL_IDS) {
  const sim = TC_CARS[id](flat);
  const c = sim as unknown as Inside;
  const elec = c.profile.electronics;
  if (!elec) {
    check(`${id}: has electronics`, false);
    continue;
  }
  const [dl] = c.vehicle.drivenWheels;
  const peak = c.vehicle.wheels[dl].nominalPeakDriveSlip;
  const want = tcLevelsForPeak(peak, elec.tc1PeakShare);
  const worst = Math.max(...want.map((w, i) => Math.abs(w - elec.tcLevels[i])));
  check(`${id}: levels are ${(peak * 100).toFixed(2)} % peak × the shares`, elec.tcLevels.length === 12 && worst <= 0.0011, `worst ${worst.toFixed(4)}`);
  const tc1 = elec.tc1PeakShare ?? TC_LEVEL_PEAK_SHARE[0];
  check(
    `${id}: TC 1 is ${tc1.toFixed(2)} × the peak, ${!RACES_ON_TC.has(id) ? "2 ×: the real car had no TC" : tc1 === TC1_MIN_PEAK_SHARE ? "held over TC 2" : "its switch's loosest"}`,
    Math.abs(tc1 - (TC1_SHARE[id] ?? TC_LEVEL_PEAK_SHARE[0])) < 1e-9 && tc1 >= TC1_MIN_PEAK_SHARE && elec.tcLevels[11] > elec.tcLevels[10],
  );

  const old = elec.autopilotTcLevels;
  const ap = c.profile.autopilotTc;
  check(`${id}: keeps its old table and levels for the autopilot`, old?.length === 12 && ap !== undefined);
  if (!old || !ap) continue;
  const conversion = [0, ...Array.from({ length: 12 }, (_, i) => nearestLevel(elec.tcLevels, old[12 - (i + 1)]))];
  const table = OLD_TC_LEVEL_ON_SCALE[id];
  check(`${id}: old levels convert to the nearest target`, JSON.stringify(table) === JSON.stringify(conversion), `want [${conversion.join(", ")}]`);

  // The autopilot: dry, on its semi-pro and assisted presets, and in the wet on the way to its assisted one
  const semi = c.autopilotDials();
  c.aiAssistedAids = true;
  const assisted = c.autopilotDials();
  c.aiAssistedAids = false;
  c.vehicle.wetness = 0.9;
  const wet = c.autopilotDials();
  check(
    `${id}: the autopilot reads its old table at ${ap.semi_pro} / ${ap.assisted}`,
    semi.tcLevels === old && semi.tcLevel === ap.semi_pro && assisted.tcLevels === old && assisted.tcLevel === ap.assisted && wet.tcLevels === old && wet.tcLevel === ap.assisted,
  );

  const { pro, semi_pro, assisted: full } = c.profile.assistDials;
  const dryRace = (l: number) => l >= 2 && l <= 4;
  check(
    `${id}: presets ${pro.tcLevel} / ${semi_pro.tcLevel} / ${full.tcLevel}`,
    (RACES_ON_TC.has(id) ? dryRace(pro.tcLevel) : pro.tcLevel === 0) &&
      (semi_pro.tcLevel === 0 || dryRace(semi_pro.tcLevel)) &&
      semi_pro.tcLevel >= pro.tcLevel &&
      full.tcLevel > Math.max(2, semi_pro.tcLevel - 1),
  );
}

console.log("\n== Saved levels");
check("A level on the scale stays", tcLevelOnScale("amg-gt3", 10, TC_SCALE) === 10);
check("The AMG's old TC 10 (10 %) is TC 3", tcLevelOnScale("amg-gt3", 10, undefined) === 3);
check("The M6's old TC 6 (10 %) is TC 3, its old TC 1 (20 %) TC 1", tcLevelOnScale("bmw-m6-gt3", 6, undefined) === 3 && tcLevelOnScale("bmw-m6-gt3", 1, undefined) === 1);
check("Off stays off", VEHICLE_MODEL_IDS.every((id) => tcLevelOnScale(id, 0, undefined) === 0));

const oldCode = parseSharedSetup({ v: 1, vehicle: "amg-gt3", tuner: { tcLevel: 10, tc2Level: 6 } });
check("An old setup code's TC converts, and is stamped", oldCode?.tuner?.tcLevel === 3 && oldCode.tcScale === TC_SCALE);
check("Parsed again it stays", parseSharedSetup(oldCode)?.tuner?.tcLevel === 3);
const built = buildSharedSetup({ vehicle: "amg-gt3", chassis: DEFAULT_CHASSIS_SETUP, tuner: { tcLevel: 10 } });
check("A setup built now keeps its level through a share code", built.tuner?.tcLevel === 10 && decodeSetupShareCode(encodeSetupShareCode(built))?.tuner?.tcLevel === 10);
check("The old 496R's TC 6 (a lap's setup from before) is TC 3", parseSharedSetup({ v: 1, vehicle: "mtr-496r", tuner: { tcLevel: 6 } })?.tuner?.tcLevel === 3);
check("A setup without a TC level is not stamped", parseSharedSetup({ v: 1, vehicle: "amg-gt3", tuner: { absLevel: 3 } })?.tcScale === undefined);
const tyre = { coldPressurePsi: { fl: 26, fr: 26, rl: 26, rr: 26 }, camberDeg: { front: -3, rear: -2 } };
const resolveTc = (shared: Parameters<typeof resolveSetupForCar>[0]) =>
  resolveSetupForCar(shared, "amg-gt3", tyre, (t) => t, "soft", "balanced", { tcLevel: 3 }).tuner.tcLevel;
check("A board's setup that skipped the parse still converts when applied", resolveTc({ v: 1, vehicle: "amg-gt3", tuner: { tcLevel: 10 } }) === 3);
check("A stamped one applies as it is", resolveTc({ v: 1, vehicle: "amg-gt3", tuner: { tcLevel: 10 }, tcScale: TC_SCALE }) === 10);
check("Another car's old level converts on that car's scale", resolveTc({ v: 1, vehicle: "bmw-m6-gt3", tuner: { tcLevel: 12 } }) === 8);

// Garage presets in a stand-in for the browser's storage
const store = new Map<string, string>();
(globalThis as unknown as { window: unknown }).window = {
  localStorage: { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v), removeItem: (k: string) => void store.delete(k) },
};
const preset = (tcLevel: number): Omit<GaragePreset, "tcScale"> => ({
  id: "a",
  name: "Old",
  savedAt: 0,
  vehicle: "amg-gt3",
  chassis: DEFAULT_CHASSIS_SETUP,
  tyre,
  compound: "soft",
  aero: "balanced",
  tuner: { tcLevel, absLevel: 3 },
});
store.set("lc.garage.presets.amg-gt3", JSON.stringify([preset(10)]));
const loaded = loadGaragePresets("amg-gt3");
check("An old garage preset's TC converts on load", loaded[0]?.tuner.tcLevel === 3 && loaded[0].tuner.absLevel === 3);
saveGaragePresets("amg-gt3", loaded);
check("Saved, it is stamped and loads unchanged", JSON.parse(store.get("lc.garage.presets.amg-gt3") ?? "[]")[0]?.tcScale === TC_SCALE && loadGaragePresets("amg-gt3")[0]?.tuner.tcLevel === 3);
store.set("lc.garage.presets.lc26", JSON.stringify([{ ...preset(5), vehicle: "lc26" }]));
check("The LC26's old TC 5 (10 %) is TC 3", loadGaragePresets("lc26")[0]?.tuner.tcLevel === 3);

const slots = sanitizeLiveTunerPresets([
  { name: "Old", shortLabel: "OLD", patch: { tcLevel: 10, engineMap: 2 } },
  { name: "New", shortLabel: "NEW", patch: { tcLevel: 4, engineMap: 3 }, tcScale: TC_SCALE },
]);
check("A steering-wheel preset from before loses only its TC level", slots[0].patch.tcLevel === undefined && slots[0].patch.engineMap === 2 && slots[0].tcScale === TC_SCALE);
check("One saved on the scale keeps it", slots[1].patch.tcLevel === 4);
const tunerState = { tcLevel: 3, tc2Level: 6, absLevel: 3, brakeBiasPct: 56, brakeMigrationPct: 2, engineMap: 2 } as Parameters<typeof captureLiveTunerPreset>[0];
check("A captured preset is stamped", captureLiveTunerPreset(tunerState, DEFAULT_LIVE_TUNER_PRESETS[0]).tcScale === TC_SCALE);

console.log("\n== On the pad (dry)");
for (const id of ["amg-gt3", "bmw-m6-gt3"] as const) {
  const [slow, fast] = cornersOf(id);
  const slowSteer = steerForGrip(id, false, slow / 3.6);
  const [c1, c3, c10] = [1, 3, 10].map((level) => cornerExit(id, false, level, slow / 3.6, slowSteer, 1));
  const pct = (x: number) => `${(x * 100).toFixed(1)} %`;
  check(`${id}: floored out of a ${slow} km/h hairpin, wheelspin falls from TC 1 to 3 to 10`, c1.slip > c3.slip && c3.slip > c10.slip, `${pct(c1.slip)} / ${pct(c3.slip)} / ${pct(c10.slip)}`);
  check(`${id}: TC 3 drives it out (under 5° of body slip)`, c3.beta < 5 && c3.dv > 15, `${c3.beta.toFixed(1)}°, +${c3.dv.toFixed(0)} km/h`);
  check(`${id}: TC 10 works most of the way out`, c10.on > 0.5, `light on ${(c10.on * 100).toFixed(0)} %`);
  if (id === "bmw-m6-gt3") {
    const steady = cornerExit(id, false, 1, fast / 3.6, steerForGrip(id, false, fast / 3.6), -1);
    check(`${id}: TC 1 holding a ${fast} km/h corner on part throttle stays off`, steady.on < 0.02, `light on ${(steady.on * 100).toFixed(1)} %`);
  }
}

console.log("\n== On the pad (heavy rain, 2 mm, on the wet tyre)");
for (const id of ["amg-gt3", "bmw-m6-gt3"] as const) {
  const [slow, fast] = cornersOf(id, true);
  const slowSteer = steerForGrip(id, true, slow / 3.6);
  const fastSteer = steerForGrip(id, true, fast / 3.6);
  const levels = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
  const hairpin = levels.map((level) => cornerExit(id, true, level, slow / 3.6, slowSteer, 1));
  const pct = (x: number) => (x * 100).toFixed(1);
  check(
    `${id}: floored out of a ${slow} km/h wet hairpin, wheelspin falls at every step from TC 3 to 12`,
    hairpin.every((d, i) => i === 0 || d.slip < hairpin[i - 1].slip - 1e-4),
    hairpin.map((d) => pct(d.slip)).join(" / "),
  );
  for (const level of [8, 9, 10]) {
    const d = cornerExit(id, true, level, fast / 3.6, fastSteer, 1);
    check(`${id}: TC ${level} holds it floored out of a ${fast} km/h wet corner (under 15° of body slip)`, d.beta < 15 && !d.spunBefore, `${d.beta.toFixed(1)}°, ${d.dv >= 0 ? "+" : ""}${d.dv.toFixed(0)} km/h`);
  }
}

console.log(failures.length ? `\n${failures.length} TC-level check(s) failed: ${failures.join("; ")}` : "\nAll TC-level checks passed.");
process.exit(failures.length ? 1 : 0);
