/**
 * LC-GT3 against the AMG GT3 in a straight line on the flat pad: 0–100, 0–200, the standing kilometre and the top speed,
 * with the auto gearbox and the GT3 aids, so the balance of performance can be checked without a circuit.
 *
 *   npx tsx scripts/physics/lc-gt3-straight.ts
 */
import { createAmgGt3Sim } from '../../src/lib/sim/gt3/AmgGt3Sim';
import { createLcGt3Sim } from '../../src/lib/sim/gt3/LcGt3Sim';
import { createBmwM6Gt3Sim } from '../../src/lib/sim/gt3/BmwM6Gt3Sim';
import type { SimulatorCar } from '../../src/lib/sim/simulator-car';
import { createFlatTestTrack } from '../lib/flat-track';

const DT = 1 / 500;
const pad = createFlatTestTrack();

function run(label: string, make: () => SimulatorCar) {
  const car = make();
  car.assistPreset = 'semi_pro';
  car.autoGearbox = true;
  car.teleportToDistance(500, 0.5, 0);
  const s0 = car.sMeters;
  let t = 0;
  let t100 = NaN;
  let t200 = NaN;
  let tKm = NaN;
  let vKm = 0;
  let vMax = 0;
  let rpmMax = 0;
  for (; t < 90; t += DT) {
    car.step(DT, { throttle: 1, analogSteer: 0 });
    const kmh = car.vxMs * 3.6;
    vMax = Math.max(vMax, kmh);
    rpmMax = Math.max(rpmMax, (car as unknown as { rpm?: number }).rpm ?? 0);
    if (Number.isNaN(t100) && kmh >= 100) t100 = t;
    if (Number.isNaN(t200) && kmh >= 200) t200 = t;
    if (Number.isNaN(tKm) && car.sMeters - s0 >= 1000) {
      tKm = t;
      vKm = kmh;
    }
  }
  console.log(
    `${label.padEnd(10)} 0-100 ${t100.toFixed(2)} s  0-200 ${t200.toFixed(2)} s  1 km ${tKm.toFixed(2)} s @ ${vKm.toFixed(0)} km/h  top ${vMax.toFixed(1)} km/h`
  );
}

run('AMG GT3', () => createAmgGt3Sim(pad));
run('M6 GT3', () => createBmwM6Gt3Sim(pad));
run('LC-GT3', () => createLcGt3Sim(pad));
