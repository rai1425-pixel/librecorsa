/**
 * A driving run of the LC-GT3 on the flat pad for the sound bank's drive preview: idle, a launch and full throttle
 * through the gears to ≈ 260 km/h, a lift and hard braking with the auto box's downshifts, then a second pull from
 * 3rd. Writes `t,rpm,throttle,gear,kmh` every 10 ms (scripts/audio/render_drive_preview.py plays a bank along it).
 *
 *   npx tsx scripts/physics/lc-gt3-drive-trace.ts [out.csv]
 */
import { writeFileSync } from 'node:fs';
import { createLcGt3Sim } from '../../src/lib/sim/gt3/LcGt3Sim';
import { createFlatTestTrack } from '../lib/flat-track';

const DT = 1 / 500;
const car = createLcGt3Sim(createFlatTestTrack());
car.assistPreset = 'semi_pro';
car.autoGearbox = true;
car.teleportToDistance(500, 0, 0);

const rows: string[] = ['t,rpm,throttle,gear,kmh'];
let t = 0;
let phase: 'idle' | 'blip' | 'pull' | 'brake' | 'pull2' | 'coast' = 'idle';
let phaseT = 0;
let next = 0;
while (t < 40) {
  const kmh = car.vxMs * 3.6;
  let input: { throttle?: number; brake?: number; analogSteer: number } = { analogSteer: 0 };
  if (phase === 'idle') {
    input = { throttle: 0, brake: 1, analogSteer: 0 };
    if (phaseT > 1.5) (phase = 'blip'), (phaseT = 0);
  } else if (phase === 'blip') {
    // Two revs on the brake, then go
    const on = (phaseT > 0.1 && phaseT < 0.45) || (phaseT > 0.9 && phaseT < 1.25);
    input = { throttle: on ? 0.8 : 0, brake: 1, analogSteer: 0 };
    if (phaseT > 1.8) (phase = 'pull'), (phaseT = 0);
  } else if (phase === 'pull') {
    input = { throttle: 1, analogSteer: 0 };
    if (kmh > 262) (phase = 'brake'), (phaseT = 0);
  } else if (phase === 'brake') {
    input = { brake: phaseT < 0.15 ? phaseT / 0.15 : 1, throttle: 0, analogSteer: 0 };
    if (kmh < 95) (phase = 'pull2'), (phaseT = 0);
  } else if (phase === 'pull2') {
    input = { throttle: 1, analogSteer: 0 };
    if (kmh > 215) (phase = 'coast'), (phaseT = 0);
  } else {
    input = { throttle: 0, analogSteer: 0 };
    if (phaseT > 3) break;
  }
  car.step(DT, input);
  t += DT;
  phaseT += DT;
  if (t >= next) {
    const tel = car.telemetry;
    rows.push([t.toFixed(3), tel.rpm.toFixed(0), (input.throttle ?? 0).toFixed(3), tel.gear, kmh.toFixed(1)].join(','));
    next += 0.01;
  }
}
const out = process.argv[2] ?? 'lc-gt3-drive.csv';
writeFileSync(out, rows.join('\n') + '\n');
console.log(`${rows.length - 1} samples, ${t.toFixed(1)} s -> ${out}`);
