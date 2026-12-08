/**
 * End-to-end verification for imported Assetto Corsa car extension effects:
 *   1. Python extension config parser + GLB exporter (`scripts/cars/ac_ext_config.py` & `port_ac_car.py`)
 *   2. Runtime controller (`src/lib/render/car-ext-fx.ts`, lights, materials, animations, particles, displays)
 *   3. `CarHeadlights.applyExtFx` & `resolveMirrorOverride`
 *   4. Extended physics conversion (`scripts/cars/ac-physics-patch.ts`: COSMIC suspension, aero maps,
 *      extended tyres, extended controllers, script metadata detection)
 *
 *   npx tsx scripts/verify/verify-car-ext-fx.ts
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as THREE from "three";
import type { CarTelemetry } from "../../src/types/f1";
import type { CarExtFx } from "../../src/lib/render/car-ext-fx-types";
import {
  CarExtFxController,
  collectExtFxPreservedMaterials,
  collectExtFxPreservedNodes,
  extraSlotsInUse,
  parseCarExtFx,
} from "../../src/lib/render/car-ext-fx";
import {
  PANEL_OPEN_MAX_KMH,
  PANEL_SHUT_KMH,
  panelsOpen,
  pressExtraSwitch,
  setPanels,
  shutPanelsWhenMoving,
} from "../../src/lib/input/extra-switches";
import { extNodeNameKeys, sanitizeExtNodeName } from "../../src/lib/render/car-ext-signals";
import { mergeStaticMeshesByMaterial } from "../../src/lib/render/merge-static-meshes";
import { CarHeadlights } from "../../src/lib/render/car-headlights";
import { blackbodyBrakeColor } from "../../src/lib/render/car-ext-materials";
import { MAX_EXT_POINT_LIGHTS } from "../../src/lib/render/car-ext-lights";
import { resolveMirrorOverride } from "../../src/lib/render/car-ext-displays";
import { modSimProfile } from "../../src/lib/mods/mod-physics";
import { VEHICLE_MODELS } from "../../src/lib/cars/vehicle-models";
import { acPhysicsPatch, detectAcPhysicsScripts } from "../cars/ac-physics-patch";
import { ModData } from "../lib/mod-data";

let failed = 0;
function check(name: string, ok: boolean, detail = ""): void {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(74)} ${detail}`);
  if (!ok) failed++;
}

function makeTelemetry(overrides: Partial<CarTelemetry> = {}): CarTelemetry {
  return {
    speedKmh: 140,
    speedMs: 140 / 3.6,
    rpm: 6800,
    gear: 3,
    throttle: 0.7,
    brake: 0,
    clutch: 1,
    steering: 0,
    longitudinalG: 0.2,
    lateralG: 0.1,
    verticalG: 1.05,
    altitudeM: 200,
    trackElevationM: 0,
    airDensityKgM3: 1.225,
    activeAeroMode: "Z_MODE",
    autoXMode: false,
    downforceN: 1200,
    downforceKgf: 122,
    frontDownforceN: 540,
    rearDownforceN: 660,
    groundEffectFactor: 0.3,
    dragN: 450,
    icePowerKw: 350,
    mgukPowerKw: 0,
    totalPowerKw: 350,
    ersBatteryPercent: 80,
    manualOverrideActive: false,
    boostRemainingS: 0,
    turboBoostBar: 1.1,
    fuelKg: 35,
    tireSlipRatio: [0.02, 0.02, 0.03, 0.03],
    wheelSlipRatios: [0.01, 0.01, 0.02, 0.02],
    wheelSlipAnglesDeg: [1, 1, 1.5, 1.5],
    wheelLoadsN: [3500, 3500, 4000, 4000],
    wheelRideHeightsMm: [65, 65, 70, 70],
    suspensionTravelMm: [10, 10, 12, 12],
    suspensionVelocityMs: [0, 0, 0, 0],
    tireTempsC: [84, 86, 82, 83],
    tireWearPct: [18, 20, 22, 24],
    tireDirtyLevel: [0.4, 0.3, 0.5, 0.2],
    tireGrainLevel: [0.1, 0.1, 0.15, 0.12],
    tireBlisterLevel: [0.05, 0.05, 0.08, 0.06],
    tireGripFactor: [1, 1, 1, 1],
    brakeTempsC: [720, 690, 540, 520],
    wheelSurfaces: ["asphalt", "asphalt", "asphalt", "asphalt"],
    onKerbLeft: false,
    onKerbRight: false,
    offTrack: false,
    surface: "asphalt",
    trackDistanceM: 1200,
    trackProgress: 0.25,
    lateralOffsetM: 0,
    gapToRacingLineM: 0,
    headingErrorRad: 0,
    targetCornerSpeedKmh: 120,
    brakingUrgency: 0,
    currentSector: 1,
    currentTurnNumber: 4,
    currentTurnName: "Hairpin",
    bankingDeg: 0,
    slopePercent: 0,
    lapCount: 2,
    currentLapTimeMs: 42150,
    lastLapTimeMs: 91200,
    bestLapTimeMs: 90450,
    sectorTimesMs: [28100, 0, 0],
    bestSectorTimesMs: [27900, 31200, 31350],
    topSpeedThisLapKmh: 245,
    allTimeTopSpeedKmh: 252,
    aiAutopilot: false,
    driveshaftRadS: 125,
    ...overrides,
  };
}

function makeRichExtFx(): CarExtFx {
  return {
    version: 1,
    emissives: [
      {
        id: "hl_em",
        source: "headlights",
        nodes: ["HEADLIGHT_MESH"],
        materials: ["MAT_HL"],
        color: [6, 5.8, 5.4],
        role: "front",
        lagUpS: 0.05,
        lagDownS: 0.05,
      },
      {
        id: "brk_em",
        source: "brake",
        nodes: ["BRAKE_MESH"],
        materials: ["MAT_BRK"],
        color: [10, 0.4, 0.2],
        role: "brake",
      },
      {
        id: "rev_em",
        source: "reverse",
        nodes: ["REVERSE_MESH"],
        materials: ["MAT_REV"],
        color: [5, 5, 5],
        role: "reverse",
      },
      {
        id: "turn_l",
        source: "turn_left",
        nodes: ["TURN_L_MESH"],
        materials: ["MAT_TL"],
        color: [8, 4, 0],
        blinkHz: 2,
        role: "turn_left",
      },
      {
        id: "extra_a_em",
        source: "extra_a",
        nodes: ["EXTRA_LIGHT_MESH"],
        materials: ["MAT_EXTRA"],
        color: [0.5, 4, 8],
        role: "other",
      },
    ],
    lights: [
      {
        id: "hl_beam",
        kind: "headlight",
        source: "headlights",
        position: [0.68, 0.56, 2.05],
        direction: [0, -0.05, 1],
        mirrorX: true,
        color: [1, 0.96, 0.9],
        intensity: 4,
        rangeM: 120,
        spotDeg: 45,
        flareSizeM: 0.28,
      },
      {
        id: "brk_flare",
        kind: "brake",
        source: "brake",
        position: [0.64, 0.68, -2.02],
        mirrorX: true,
        color: [1, 0.08, 0.05],
        intensity: 3,
        rangeM: 6,
        flareSizeM: 0.2,
      },
      {
        id: "corner_l",
        kind: "cornering_left",
        source: "headlights",
        position: [0.7, 0.45, 2.0],
        color: [1, 0.95, 0.85],
        intensity: 2,
        rangeM: 18,
      },
    ],
    ledPanels: [
      {
        id: "pos_panel",
        nodes: ["LED_PANEL"],
        materials: ["MAT_LED_PANEL"],
        color: [1, 0.3, 0.05],
        mode: "position",
        intensity: 3,
      },
    ],
    refractingHeadlights: [
      {
        id: "refract_hl",
        surfaceNodes: ["HL_GLASS"],
        surfaceMaterials: ["MAT_HL_GLASS"],
        insideNodes: ["HL_BULB"],
        insideMaterials: ["MAT_HL_BULB"],
        color: [1, 0.97, 0.92],
        intensity: 5,
      },
    ],
    adaptiveEmissive: { intensity: 1, headlightsDimming: 0.25 },
    selfLighting: { enabled: true, color: [1, 0.85, 0.7], intensity: 0.7, position: [0, 0.85, 0.1], rangeM: 2.0 },
    materialFx: [
      {
        material: "MAT_PAINT",
        kind: "carpaint_chameleon",
        flakes: 0.6,
        flakeScale: 2,
        shiftColor: [0.2, 0.6, 1.0],
        iridescence: 0.8,
        clearcoat: 1.0,
        clearcoatRoughness: 0.05,
      },
      {
        material: "MAT_EXHAUST",
        kind: "exhaust_heating",
        heating: {
          position: [0, 0.32, -2.05],
          innerRadiusM: 0.04,
          thicknessInv: 12,
          tint: 0.6,
          mirrorX: true,
          tempMinC: 350,
          tempMaxC: 850,
        },
      },
    ],
    brakeDiscs: {
      front: { nodes: ["DISC_LF", "DISC_RF"], materials: ["MAT_DISC"], glowMinTempC: 350, glowMaxTempC: 850, glowMult: 5.5 },
      rear: { nodes: ["DISC_LR", "DISC_RR"], materials: ["MAT_DISC"], glowMinTempC: 350, glowMaxTempC: 850, glowMult: 4.5 },
    },
    tyresFx: {
      compoundMeshes: { soft: ["TYRE_SLICK"], wet: ["TYRE_WET"] },
      allCompoundMeshes: ["TYRE_SLICK", "TYRE_WET"],
      dirtGain: 0.6,
      wearGain: 0.5,
      wetSheen: 0.7,
    },
    animations: [
      { id: "wiper", kind: "wiper", clipName: "ext_wiper", source: "always", durationS: 0.5, wiperBend: 0.2 },
      { id: "wing", kind: "wing", clipName: "ext_wing_0", source: "drs", durationS: 0.25 },
      {
        id: "popup",
        kind: "headlight_popup",
        source: "headlights",
        durationS: 0.4,
        procedural: { node: "POPUP_POD", axis: [1, 0, 0], angleDeg: 45 },
      },
    ],
    windscreen: {
      glassNodes: ["WINDSCREEN"],
      glassMaterials: ["MAT_GLASS"],
      wiperNodes: ["WIPER_ARM"],
      bladeCount: 1,
      has3dWiperClip: true,
    },
    physicsMeshFx: [
      { id: "shake_exh", kind: "shaking_exhaust", nodes: ["EXHAUST_TIP"], amplitudeM: 0.005, frequencyHz: 26, axis: [0, 1, 0] },
      { id: "deform_hood", kind: "deforming_hood", nodes: ["HOOD_MESH"], amplitudeM: 0.04, frequencyHz: 12, axis: [0, 1, 0] },
    ],
    exhaustFlames: [
      { position: [0.25, 0.3, -2.1], direction: [0, 0, -1], sizeM: 0.35, color: [1, 0.5, 0.15], minRpm: 4500, lightIntensity: 2 },
    ],
    particles: [
      { kind: "exhaust_smoke", position: [0.25, 0.3, -2.1], direction: [0, 0.1, -1], intensity: 0.7 },
      { kind: "brake_sparks", position: [0.7, 0.32, 1.3], direction: [0, 0.2, -1], corner: 0, intensity: 0.8 },
    ],
    odometers: [
      { kind: "main", attach: "BODY", node: "ODO_MAIN", digits: 6, units: "km", initialKm: 120 },
      { kind: "trip", attach: "BODY", node: "ODO_TRIP", digits: 5, units: "km" },
    ],
    instruments: {
      useDriveshaftSpeedo: true,
      useImpulseTacho: true,
      needles: [
        { kind: "rpm", node: "NEEDLE_RPM", axis: [0, 0, -1], minValue: 0, maxValue: 9000, minAngleDeg: -120, maxAngleDeg: 120 },
        { kind: "speed", node: "NEEDLE_SPD", axis: [0, 0, -1], minValue: 0, maxValue: 300, minAngleDeg: -120, maxAngleDeg: 120 },
      ],
      indicators: [{ id: "abs_warn", source: "abs", node: "IND_ABS", material: "MAT_IND_ABS", color: [1, 0.6, 0], intensity: 3 }],
    },
    displays: [
      { id: "nav", kind: "navigator", nodes: ["NAV_SCREEN"], materials: ["MAT_NAV"], resolution: [256, 128], theme: "dark" },
    ],
    mirrors: [{ index: 0, node: "MIRROR_0", fovDeg: 42, isMonitor: true }],
    extraSwitches: [
      { slot: "a", name: "Cabin Neon", defaultOn: false },
      { slot: "b", name: "Fog Lights", defaultOn: true },
    ],
    audio: { exteriorGain: 1.1, backfireGain: 1.4, turboFlutterGain: 0.9 },
  };
}

function buildTestScene(): {
  rigRoot: THREE.Group;
  bodyGroup: THREE.Group;
  clips: THREE.AnimationClip[];
  meshes: Record<string, THREE.Mesh>;
  originalMats: Map<THREE.Mesh, THREE.Material>;
} {
  const rigRoot = new THREE.Group();
  rigRoot.name = "PORTED_CAR_RIG";
  const bodyGroup = new THREE.Group();
  bodyGroup.name = "PORTED_BODY";
  const body = new THREE.Group();
  body.name = "BODY";
  bodyGroup.add(body);
  rigRoot.add(bodyGroup);

  const box = new THREE.BoxGeometry(0.2, 0.2, 0.2);
  const meshes: Record<string, THREE.Mesh> = {};
  const originalMats = new Map<THREE.Mesh, THREE.Material>();

  const addMesh = (parent: THREE.Object3D, name: string, matName: string, pos: [number, number, number] = [0, 0.5, 0]) => {
    const mat = new THREE.MeshStandardMaterial({ name: matName, color: 0x808080, roughness: 0.5, metalness: 0.1 });
    const m = new THREE.Mesh(box, mat);
    m.name = name;
    m.position.set(pos[0], pos[1], pos[2]);
    parent.add(m);
    meshes[name] = m;
    originalMats.set(m, mat);
    return m;
  };

  addMesh(body, "HEADLIGHT_MESH", "MAT_HL", [0.65, 0.55, 2.0]);
  addMesh(body, "BRAKE_MESH", "MAT_BRK", [0.62, 0.66, -2.0]);
  addMesh(body, "REVERSE_MESH", "MAT_REV", [0.4, 0.6, -2.0]);
  addMesh(body, "TURN_L_MESH", "MAT_TL", [0.72, 0.55, 1.98]);
  addMesh(body, "EXTRA_LIGHT_MESH", "MAT_EXTRA", [0, 0.8, 0.2]);
  addMesh(body, "LED_PANEL", "MAT_LED_PANEL", [0.4, 0.9, 0.6]);
  addMesh(body, "HL_GLASS", "MAT_HL_GLASS", [0.65, 0.55, 2.04]);
  addMesh(body, "HL_BULB", "MAT_HL_BULB", [0.65, 0.55, 1.98]);
  addMesh(body, "BODY_PAINT", "MAT_PAINT", [0, 0.7, 0]);
  addMesh(body, "EXHAUST_TIP", "MAT_EXHAUST", [0.25, 0.3, -2.05]);
  addMesh(body, "WIPER_ARM", "MAT_TRIM", [0, 0.9, 0.9]);
  addMesh(body, "WING_FLAP", "MAT_TRIM", [0, 1.0, -2.0]);
  addMesh(body, "POPUP_POD", "MAT_PAINT", [0.6, 0.6, 1.8]);
  addMesh(body, "HOOD_MESH", "MAT_PAINT", [0, 0.75, 1.2]);
  addMesh(body, "ODO_MAIN", "MAT_ODO_M", [0.3, 0.75, 0.4]);
  addMesh(body, "ODO_TRIP", "MAT_ODO_T", [0.3, 0.72, 0.4]);
  addMesh(body, "NEEDLE_RPM", "MAT_NEEDLE", [0.32, 0.78, 0.42]);
  addMesh(body, "NEEDLE_SPD", "MAT_NEEDLE", [0.24, 0.78, 0.42]);
  addMesh(body, "IND_ABS", "MAT_IND_ABS", [0.28, 0.76, 0.42]);
  addMesh(body, "NAV_SCREEN", "MAT_NAV", [0, 0.72, 0.45]);
  addMesh(body, "TYRE_SLICK", "MAT_TYRE_S", [0.75, 0.32, 1.3]);
  addMesh(body, "TYRE_WET", "MAT_TYRE_W", [0.75, 0.32, 1.3]);

  for (const [corner, x, z] of [
    ["LF", 0.75, 1.3],
    ["RF", -0.75, 1.3],
    ["LR", 0.75, -1.3],
    ["RR", -0.75, -1.3],
  ] as const) {
    const wheel = new THREE.Group();
    wheel.name = `WHEEL_${corner}`;
    wheel.position.set(x, 0.32, z);
    addMesh(wheel, `DISC_${corner}`, "MAT_DISC", [0, 0, 0]);
    addMesh(wheel, `WHEEL_${corner}_TYRE`, `MAT_TYRE_${corner}`, [0, 0, 0]);
    rigRoot.add(wheel);
  }

  const wiperTrack = new THREE.QuaternionKeyframeTrack(
    "WIPER_ARM.quaternion",
    [0, 1],
    [0, 0, 0, 1, 0, 0, Math.sin(0.6), Math.cos(0.6)],
  );
  const wingTrack = new THREE.QuaternionKeyframeTrack(
    "WING_FLAP.quaternion",
    [0, 1],
    [0, 0, 0, 1, Math.sin(0.25), 0, 0, Math.cos(0.25)],
  );
  const clips = [
    new THREE.AnimationClip("ext_wiper", 1, [wiperTrack]),
    new THREE.AnimationClip("ext_wing_0", 1, [wingTrack]),
  ];
  return { rigRoot, bodyGroup, clips, meshes, originalMats };
}

function testRuntimeController(): void {
  console.log("\n== 1. Runtime CarExtFxController (all 5 subsystems)");
  const extFx = makeRichExtFx();
  check("parseCarExtFx accepts valid v1 schema", parseCarExtFx(extFx) !== null);
  check("parseCarExtFx rejects invalid objects", parseCarExtFx({ version: 99 }) === null && parseCarExtFx(null) === null);

  const preservedNodes = collectExtFxPreservedNodes(extFx);
  const preservedMats = collectExtFxPreservedMaterials(extFx);
  check(
    "preserved node/material collectors cover all targets",
    preservedNodes.has("HEADLIGHT_MESH") &&
      preservedNodes.has("DISC_LF") &&
      preservedNodes.has("POPUP_POD") &&
      preservedNodes.has("NEEDLE_RPM") &&
      preservedMats.has("MAT_PAINT") &&
      preservedMats.has("MAT_NAV"),
  );

  const { rigRoot, bodyGroup, clips, meshes, originalMats } = buildTestScene();
  const ctrl = new CarExtFxController(rigRoot, bodyGroup, clips, extFx, {
    opponent: false,
    bodyOffset: new THREE.Vector3(0, -0.05, 0.1),
  });
  check("CarExtFxController.found is true", ctrl.found);
  check("3D wipers reported active on controller", ctrl.has3dWipers);
  check("extra switches initialized with defaults", ctrl.getExtraSwitches().a === false && ctrl.getExtraSwitches().b === true);

  // Switch compound to wet
  ctrl.setCompound("wet");
  check("compound mesh switch activates wet and hides slick", meshes.TYRE_WET.visible && !meshes.TYRE_SLICK.visible);
  ctrl.setCompound("soft");
  check("compound mesh switch restores slick", meshes.TYRE_SLICK.visible && !meshes.TYRE_WET.visible);

  // Drive frames: night, rain, headlights + high beam, braking, reverse, turn left, DRS, damage, lift-off backfire
  ctrl.toggleExtraSwitch("a");
  ctrl.setEnvironment({
    headlightsOn: true,
    highBeamOn: true,
    sunElevationDeg: -10,
    rainIntensity: 0.7,
    wiperPhase: 0.5,
    wiperActive: true,
    turnLeft: true,
    turnRight: false,
    hazard: false,
  });

  // Prime high throttle frame then lift off for exhaust flame trigger
  ctrl.update(makeTelemetry({ throttle: 0.95, rpm: 7600, brake: 0 }), 0.05);
  ctrl.update(
    makeTelemetry({
      throttle: 0.05,
      rpm: 7200,
      brake: 0.85,
      gear: -1,
      steering: -0.45,
      activeAeroMode: "X_MODE",
      brakeTempsC: [780, 760, 620, 600],
      practiceDamage: {
        front: 0.65,
        rear: 0.2,
        left: 0,
        right: 0,
        suspension: [0, 0, 0, 0],
        punctured: [false, false, false, false],
        overall: 0.4,
        terminal: false,
      },
      f12026: { absActive: true } as CarTelemetry["f12026"],
    }),
    0.1,
  );
  // Advance several frames for smooth lag & animation progress
  for (let i = 0; i < 8; i++) {
    ctrl.update(
      makeTelemetry({
        throttle: 0.05,
        rpm: 7000,
        brake: 0.85,
        gear: -1,
        steering: -0.45,
        activeAeroMode: "X_MODE",
        brakeTempsC: [780, 760, 620, 600],
        f12026: { absActive: true } as CarTelemetry["f12026"],
      }),
      0.05,
    );
  }

  const hlMat = meshes.HEADLIGHT_MESH.material as THREE.MeshStandardMaterial;
  const brkMat = meshes.BRAKE_MESH.material as THREE.MeshStandardMaterial;
  const revMat = meshes.REVERSE_MESH.material as THREE.MeshStandardMaterial;
  const extraMat = meshes.EXTRA_LIGHT_MESH.material as THREE.MeshStandardMaterial;
  const discLfMat = meshes.DISC_LF.material as THREE.MeshStandardMaterial;
  const paintMat = meshes.BODY_PAINT.material as THREE.MeshPhysicalMaterial;

  check("headlight emissive lights up when headlights are on", hlMat.emissiveIntensity > 1);
  check("brake emissive lights up under braking", brkMat.emissiveIntensity > 2);
  check("reverse emissive lights up in gear -1", revMat.emissiveIntensity > 1);
  check("extra switch A drives bound emissive channel", extraMat.emissiveIntensity > 1);
  check("front brake disc glows thermally at 780 C", discLfMat.emissiveIntensity > 1 && discLfMat.emissive.r > 0.5);
  check("chameleon paint upgrades to physical material with iridescence", paintMat.isMeshPhysicalMaterial && paintMat.iridescence > 0.5);
  check("popup headlight procedural node rotated when headlights on", meshes.POPUP_POD.quaternion.angleTo(new THREE.Quaternion()) > 0.2);
  check("3D wiper animation scrubbed to non-rest pose", meshes.WIPER_ARM.quaternion.angleTo(new THREE.Quaternion()) > 0.2);
  check("active aero wing clip scrubbed on X_MODE", meshes.WING_FLAP.quaternion.angleTo(new THREE.Quaternion()) > 0.1);
  check("analog RPM needle rotated from rest", meshes.NEEDLE_RPM.quaternion.angleTo(new THREE.Quaternion()) > 0.1);
  check("odometer integrates distance driven", ctrl.getOdometerKm().mainKm > 120 && ctrl.getOdometerKm().tripKm > 0);
  check("mirror override resolves index 0 FOV", resolveMirrorOverride(ctrl.getMirrorOverrides(), 0, "MIRROR_0")?.fovDeg === 42);
  check("audio tweaks exposed", ctrl.getAudioTweaks()?.backfireGain === 1.4);

  // Blackbody curve monotonicity
  const cCool = new THREE.Color();
  const cHot = new THREE.Color();
  const iCool = blackbodyBrakeColor(420, 350, 850, false, cCool);
  const iHot = blackbodyBrakeColor(820, 350, 850, false, cHot);
  check("blackbody brake glow rises monotonically with temp", iHot > iCool && iCool > 0 && cHot.g > cCool.g);

  // CarHeadlights.applyExtFx integration
  const headlights = new CarHeadlights("amg-gt3", { spotCount: 2 });
  headlights.attach(rigRoot);
  headlights.applyExtFx(extFx, ctrl.bodyOffset);
  headlights.setEnabled(true, true);
  check("CarHeadlights.applyExtFx accepts extFx cleanly", headlights.isOn && headlights.isBraking);
  headlights.dispose();

  // Dispose must restore original template materials & node transforms
  ctrl.dispose();
  let allRestored = true;
  for (const [mesh, orig] of originalMats) {
    if (mesh.material !== orig) {
      allRestored = false;
      break;
    }
  }
  check("dispose() restores every original template material", allRestored);
  check("dispose() restores procedural popup headlight quaternion", meshes.POPUP_POD.quaternion.angleTo(new THREE.Quaternion()) < 1e-5);
}

function testPythonExporter(): void {
  console.log("\n== 2. Python ac_ext_config.py + port_ac_car.py GLB export");
  const uv = spawnSync("uv", ["--version"]).status === 0;
  if (!uv) {
    console.log("SKIP  uv not available for Python exporter check");
    return;
  }
  const tmp = mkdtempSync(join(tmpdir(), "ac-ext-fx-"));
  try {
    const pyScript = `
import json, os, struct, sys
sys.path.insert(0, os.path.abspath('scripts/cars'))
import ac_ext_config, port_ac_car

car_dir = sys.argv[1]
os.makedirs(os.path.join(car_dir, 'data'), exist_ok=True)
os.makedirs(os.path.join(car_dir, 'extension'), exist_ok=True)
os.makedirs(os.path.join(car_dir, 'skins', 'red'), exist_ok=True)
os.makedirs(os.path.join(car_dir, 'animations'), exist_ok=True)

# Write a minimal valid KN5 with body, headlight, brake, disc, wiper, wing, screen, and 4 wheels
def w_str(s):
    b = s.encode('latin1')
    return struct.pack('<i', len(b)) + b

def make_box_verts(cx, cy, cz, sx, sy, sz):
    hx, hy, hz = sx*0.5, sy*0.5, sz*0.5
    pts = [
        (cx-hx, cy-hy, cz+hz), (cx+hx, cy-hy, cz+hz), (cx+hx, cy+hy, cz+hz), (cx-hx, cy+hy, cz+hz),
        (cx-hx, cy-hy, cz-hz), (cx+hx, cy-hy, cz-hz), (cx+hx, cy+hy, cz-hz), (cx-hx, cy+hy, cz-hz),
    ]
    tris = [0,1,2, 0,2,3, 5,4,7, 5,7,6, 3,2,6, 3,6,7, 4,5,1, 4,1,0, 1,5,6, 1,6,2, 4,0,3, 4,3,7]
    vbuf = bytearray()
    for x, y, z in pts:
        vbuf += struct.pack('<11f', x, y, z, 0, 1, 0, 0.5, 0.5, 1, 0, 0)
    ibuf = struct.pack(f'<{len(tris)}H', *tris)
    return len(pts), bytes(vbuf), len(tris), ibuf

def make_node_transform(name, children, tx=0, ty=0, tz=0):
    m = [1,0,0,0, 0,1,0,0, 0,0,1,0, tx,ty,tz,1]
    out = struct.pack('<i', 1) + w_str(name) + struct.pack('<i', len(children)) + struct.pack('<B', 1) + struct.pack('<16f', *m)
    for c in children:
        out += c
    return out

def make_node_mesh(name, mat_id, cx, cy, cz, sx, sy, sz):
    nv, vb, ni, ib = make_box_verts(cx, cy, cz, sx, sy, sz)
    out = struct.pack('<i', 2) + w_str(name) + struct.pack('<i', 0) + struct.pack('<B', 1)
    out += struct.pack('<3B', 1, 1, 1)
    out += struct.pack('<i', nv) + vb + struct.pack('<i', ni) + ib
    out += struct.pack('<i', mat_id) + struct.pack('<i', 0) + struct.pack('<f', 0) + struct.pack('<f', 0)
    out += struct.pack('<4f', cx, cy, cz, max(sx, sy, sz)) + struct.pack('<B', 1)
    return out

# Minimal 2x2 PNG texture
from PIL import Image
import io
buf = io.BytesIO()
Image.new('RGBA', (4, 4), (200, 30, 30, 255)).save(buf, format='PNG')
png = buf.getvalue()

mats = [
    ('MAT_PAINT', 'ksPerPixelMultiMap', 'paint.png'),
    ('MAT_HL', 'ksPerPixel', 'paint.png'),
    ('MAT_BRK', 'ksPerPixel', 'paint.png'),
    ('MAT_DISC', 'ksPerPixel', 'paint.png'),
    ('MAT_TYRE', 'ksTyres', 'paint.png'),
    ('MAT_GLASS', 'ksWindscreen', 'paint.png'),
    ('MAT_NAV', 'ksPerPixel', 'paint.png'),
]

kn5 = bytearray(b'sc6969') + struct.pack('<i', 5)
kn5 += struct.pack('<i', 1) + struct.pack('<i', 1) + w_str('paint.png') + struct.pack('<i', len(png)) + png
kn5 += struct.pack('<i', len(mats))
for name, sh, tx in mats:
    kn5 += w_str(name) + w_str(sh) + struct.pack('<BBii', 0, 0, 0, 1)
    kn5 += w_str('ksDiffuse') + struct.pack('<10f', 0.5, 0,0, 0,0,0, 0,0,0,0)
    kn5 += struct.pack('<i', 1) + w_str('txDiffuse') + struct.pack('<i', 0) + w_str(tx)

wheels = []
for c, x, z in (('LF', 0.75, 1.3), ('RF', -0.75, 1.3), ('LR', 0.75, -1.3), ('RR', -0.75, -1.3)):
    wheels.append(make_node_transform(f'WHEEL_{c}', [
        make_node_mesh(f'TYRE_{c}', 4, 0, 0, 0, 0.25, 0.64, 0.64),
        make_node_mesh(f'DISC_{c}', 3, 0, 0, 0, 0.05, 0.34, 0.34),
    ], x, 0.32, z))

root = make_node_transform('CAR', [
    make_node_mesh('BODY_SHELL', 0, 0, 0.65, 0, 1.8, 0.6, 4.2),
    make_node_mesh('HL_MESH', 1, 0.65, 0.55, 2.0, 0.2, 0.1, 0.1),
    make_node_mesh('BRK_MESH', 2, 0.65, 0.65, -2.0, 0.2, 0.1, 0.1),
    make_node_mesh('WINDSCREEN', 5, 0, 1.0, 0.5, 1.3, 0.4, 0.05),
    make_node_mesh('WIPER_ARM', 0, 0, 0.9, 0.8, 0.04, 0.04, 0.5),
    make_node_mesh('REAR_WING', 0, 0, 1.0, -2.0, 1.4, 0.08, 0.25),
    make_node_mesh('NAV_SCREEN', 6, 0, 0.72, 0.45, 0.2, 0.12, 0.02),
    *wheels,
])
kn5 += root
open(os.path.join(car_dir, 'test_car.kn5'), 'wb').write(kn5)

# Minimal v2 ksanim for wiper & wing
def write_ksanim(path, node_name):
    nb = node_name.encode('latin1')
    out = struct.pack('<ii', 2, 1) + struct.pack('<i', len(nb)) + nb + struct.pack('<i', 2)
    out += struct.pack('<10f', 0, 0, 0, 1, 0, 0.9, 0.8, 1, 1, 1)
    out += struct.pack('<10f', 0, 0, 0.38268, 0.92388, 0, 0.9, 0.8, 1, 1, 1)
    open(path, 'wb').write(out)

write_ksanim(os.path.join(car_dir, 'animations', 'car_wiper.ksanim'), 'WIPER_ARM')
write_ksanim(os.path.join(car_dir, 'animations', 'wing.ksanim'), 'REAR_WING')

open(os.path.join(car_dir, 'data', 'car.ini'), 'w').write('[GRAPHICS]\\nDRIVEREYES=0.35,0.85,-0.25\\n')
open(os.path.join(car_dir, 'data', 'lods.ini'), 'w').write('[LOD_0]\\nFILE=test_car.kn5\\n')
open(os.path.join(car_dir, 'data', 'lights.ini'), 'w').write('[LIGHT_0]\\nNAME=HL_MESH\\nCOLOR=20,19,18\\n[BRAKE_0]\\nNAME=BRK_MESH\\nCOLOR=30,0,0\\n')
open(os.path.join(car_dir, 'data', 'flames.ini'), 'w').write('[FLAME_0]\\nPOSITION=0.25,0.3,-2.1\\nDIRECTION=0,0,-1\\nSIZE=0.3\\n')
open(os.path.join(car_dir, 'data', 'aero.ini'), 'w').write('[WING_0]\\nNAME=REAR_WING\\nCHORD=0.3\\nSPAN=1.4\\n[DYNAMIC_CONTROLLER_0]\\nWING=0\\nCOMBINATOR=ADD\\nINPUT=BRAKE\\nLUT=(0=0|1=18)\\n')
open(os.path.join(car_dir, 'data', 'wing_animations.ini'), 'w').write('[ANIMATION_0]\\nWING=0\\nFILE=wing.ksanim\\nMIN=0\\nMAX=18\\nINVERTED=1\\n')
open(os.path.join(car_dir, 'data', 'tyres.ini'), 'w').write('[COMPOUND_DEFAULT]\\nINDEX=0\\n[FRONT]\\nSHORT_NAME=S\\n[REAR]\\nSHORT_NAME=S\\n')
open(os.path.join(car_dir, 'extension', 'ext_config.ini'), 'w').write('''
[INCLUDE: common/materials_carpaint.ini]
CarPaintMaterial = MAT_PAINT
[Material_CarPaint_Chameleon]
FresnelC = 0.08
FresnelMax = 1.0
[EMISSIVE_REVERSE_0]
NAME = BRK_MESH
COLOR = 12, 12, 12
[LIGHT_HEADLIGHTS]
POSITION = 0.65, 0.55, 2.0
DIRECTION = 0, -0.05, 1
MIRROR = 0.65
COLOR = 1, 0.96, 0.9
RANGE = 110
[BRAKEDISC_FX]
GLOW_MULT = 5.0
[ANIMATED_WIPER_0]
MESHES = WIPER_ARM
[SHAKING_EXHAUST]
MESHES = BODY_SHELL
[ODOMETER_MAIN]
NAME = NAV_SCREEN
[SCRIPTABLE_DISPLAY_0]
MESHES = NAV_SCREEN
RESOLUTION = 256, 128
SCRIPT = navigator.lua
[REAL_MIRROR_0]
FOV = 40
[EXTRA_SWITCHES]
EXTRA_A = Fog Lamps
[AUDIO_TWEAKS]
BACKFIRE_GAIN = 1.3
''')
open(os.path.join(car_dir, 'skins', 'red', 'paint.png'), 'wb').write(png)

glb_path = os.path.join(car_dir, 'out.glb')
sys.argv = ['port_ac_car.py', car_dir, glb_path, '--no-driver']
port_ac_car.main()

raw = open(glb_path, 'rb').read()
jlen = struct.unpack_from('<I', raw, 12)[0]
gltf = json.loads(raw[20:20+jlen].decode('utf8'))
car_node = next(n for n in gltf['nodes'] if n.get('name') == 'CAR')
print(json.dumps({
    'extFx': car_node.get('extras', {}).get('extFx'),
    'animNames': [a.get('name') for a in gltf.get('animations', [])],
    'nodeNames': [n.get('name') for n in gltf.get('nodes', [])],
}))
`;
    const res = spawnSync(
      "uv",
      ["run", "--python", "3.14", "--no-project", "--with", "numpy", "--with", "pillow", "python", "-P", "-c", pyScript, tmp],
      { encoding: "utf8" },
    );
    check("port_ac_car.py exports synthetic extension car GLB", res.status === 0, res.status !== 0 ? res.stderr.slice(-400) : "");
    if (res.status === 0) {
      const jsonLine = res.stdout.trim().split("\n").pop() ?? "{}";
      const parsed = JSON.parse(jsonLine) as {
        extFx?: CarExtFx;
        animNames?: string[];
        nodeNames?: string[];
      };
      const extFx = parsed.extFx;
      check("GLB CAR.extras.extFx has version 1", extFx?.version === 1);
      check("GLB extFx includes emissives (lights.ini + EMISSIVE_REVERSE)", (extFx?.emissives?.length ?? 0) >= 3);
      check("GLB extFx includes dynamic lights", (extFx?.lights?.length ?? 0) >= 1);
      check("GLB extFx includes chameleon materialFx", extFx?.materialFx?.some((m) => m.kind === "carpaint_chameleon") === true);
      check("GLB extFx includes brakeDiscs", Boolean(extFx?.brakeDiscs?.front && extFx?.brakeDiscs?.rear));
      check("GLB extFx includes exhaustFlames from data/flames.ini", (extFx?.exhaustFlames?.length ?? 0) >= 1);
      check("GLB extFx includes odometer, scriptable display, mirror, extraSwitches, audio",
        Boolean(extFx?.odometers?.length && extFx?.displays?.length && extFx?.mirrors?.length && extFx?.extraSwitches?.length && extFx?.audio),
      );
      check(
        "GLB animations include exported wiper and wing ksanim clips",
        (parsed.animNames ?? []).includes("ext_wiper") && (parsed.animNames ?? []).includes("ext_wing_0"),
        JSON.stringify(parsed.animNames),
      );
      check(
        "GLB preserves targeted nodes unmerged",
        (parsed.nodeNames ?? []).includes("WIPER_ARM") && (parsed.nodeNames ?? []).includes("REAR_WING") && (parsed.nodeNames ?? []).includes("NAV_SCREEN"),
      );
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

function testExtendedPhysics(): void {
  console.log("\n== 3. Extended physics (COSMIC, aero maps, extended tyres, controllers, scripts)");
  const tmp = mkdtempSync(join(tmpdir(), "ac-ext-phys-"));
  const write = (rel: string, text: string) => {
    const p = join(tmp, rel);
    mkdirSync(join(p, ".."), { recursive: true });
    writeFileSync(p, text);
  };
  try {
    write("ui/ui_car.json", JSON.stringify({ name: "Ext Test GT", class: "race", specs: { bhp: "520 bhp" } }));
    write("data/car.ini", "[HEADER]\nVERSION=extended-2\n[BASIC]\nTOTALMASS=1320\nINERTIA=1.9,1.3,4.2\n[CONTROLS]\nSTEER_LOCK=360\nSTEER_RATIO=14\n[FUEL]\nFUEL=60\nMAX_FUEL=100\nCONSUMPTION=0.002\n");
    write("data/engine.ini", "[HEADER]\nPOWER_CURVE=power.lut\nCOAST_CURVE=FROM_COAST_REF\n[ENGINE_DATA]\nMINIMUM=1200\nLIMITER=8200\nINERTIA=0.14\n[COAST_REF]\nRPM=8000\nTORQUE=95\nNON_LINEARITY=0\n[TURBO_0]\nLAG_DN=0.92\nLAG_UP=0.95\nMAX_BOOST=1.2\nWASTEGATE=1.2\nREFERENCE_RPM=3500\nGAMMA=1.5\n");
    write("data/power.lut", "1000|220\n3000|420\n5500|540\n7500|510\n8200|460\n");
    write("data/drivetrain.ini", "[TRACTION]\nTYPE=RWD\n[GEARS]\nCOUNT=6\nGEAR_R=-3.2\nGEAR_1=2.9\nGEAR_2=2.0\nGEAR_3=1.5\nGEAR_4=1.18\nGEAR_5=0.96\nGEAR_6=0.81\nFINAL=3.55\n[DIFFERENTIAL]\nPOWER=0.45\nCOAST=0.55\nPRELOAD=40\n[CLUTCH]\nMAX_TORQUE=700\n[AUTOCLUTCH]\nMAX_RPM=4200\n");
    write("data/suspensions.ini", "[HEADER]\nVERSION=extended-2\n[BASIC]\nWHEELBASE=2.68\nCG_LOCATION=0.47\n[ARB]\nFRONT=45000\nREAR=32000\n[FRONT]\nTYPE=COSMIC\nTRACK=1.64\nHUB_MASS=42\nBASEY=-0.26\nSTATIC_CAMBER=-2.5\n[COSMIC_FRONT]\nSPRING_RATE=145000\nMOTION_RATIO=0.88\nDAMP_BUMP=6800\nDAMP_REBOUND=11200\nBUMPSTOP_UP=0.055\nBUMPSTOP_DN=0.07\nBUMP_STOP_RATE=320000\n[REAR]\nTYPE=COSMIC\nTRACK=1.66\nHUB_MASS=46\nBASEY=-0.25\nSTATIC_CAMBER=-1.8\n[COSMIC_REAR]\nSPRING_RATE=155000\nMOTION_RATIO=0.86\nDAMP_BUMP=7200\nDAMP_REBOUND=12000\nBUMPSTOP_UP=0.06\nBUMPSTOP_DN=0.075\nBUMP_STOP_RATE=340000\n");
    write("data/brakes.ini", "[_EXTENSION]\nUSE_ADVANCED_SYSTEM=1\n[DATA]\nMAX_TORQUE=3800\nFRONT_SHARE=0.62\n[DATA2]\nMAX_PRESSURE_SUM=1400\n[FRONT]\nPISTON_DIAMETER_0=0.036\nPISTON_DIAMETER_1=0.036\nDISC_EFFECTIVE_RADIUS=0.165\n[REAR]\nPISTON_DIAMETER_0=0.032\nDISC_EFFECTIVE_RADIUS=0.155\n[TEMPS_FRONT]\nPERF_CURVE=0|0.35\n500|0.48\n900|0.36\n[TEMPS_REAR]\nPERF_CURVE=0|0.35\n500|0.46\n900|0.35\n");
    write("data/aero.ini", "[MAP_0]\nCL_MULT=2.2\nCD_MULT=0.95\nBALANCE_OFFSET=0.02\nMAP_CL_RH=aero_cl.lut\nMAP_CD_RH=aero_cd.lut\nMAP_BALANCE_RH=aero_bal.lut\nMAP_SPEED_CL=aero_spd_cl.lut\nMAP_STEER_CL=aero_str_cl.lut\n");
    write("data/aero_cl.lut", "0.05|0.10\n0.05|1.05|0.98\n0.10|0.95|0.88\n");
    write("data/aero_cd.lut", "0.05|0.10\n0.05|1.0|1.0\n0.10|1.0|1.0\n");
    write("data/aero_bal.lut", "0.05|0.10\n0.05|0.46|0.44\n0.10|0.45|0.42\n");
    write("data/aero_spd_cl.lut", "0|1.02\n300|1.02\n");
    write("data/aero_str_cl.lut", "0|1.0\n30|0.95\n");
    write("data/tyres.ini", "[HEADER]\nVERSION=extended-2\n[COMPOUND_DEFAULT]\nINDEX=0\n[FRONT]\nNAME=Dry Slick\nSHORT_NAME=S\nWIDTH=0.305\nRADIUS=0.335\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.3\nDAMP=500\nRATE=285000\nDY_REF=1.45\nDX_REF=1.42\nFZ0=4200\nLS_EXPY=0.82\nLS_EXPX=0.82\nFLEX_GAIN=0.025\nFALLOFF_LEVEL=0.88\nFALLOFF_SPEED=2.5\nSURFACE_ROLLING_K=0.92\n[REAR]\nNAME=Dry Slick\nSHORT_NAME=S\nWIDTH=0.325\nRADIUS=0.345\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.5\nDAMP=500\nRATE=295000\nDY_REF=1.48\nDX_REF=1.44\nFZ0=4600\nLS_EXPY=0.82\nLS_EXPX=0.82\nSURFACE_ROLLING_K=0.92\n[THERMAL_FRONT]\nSURFACE_TRANSFER=0.015\nPATCH_TRANSFER=0.00025\nCORE_TRANSFER=0.00022\nFRICTION_K=0.04\nROLLING_K=0.18\nPERFORMANCE_CURVE=20|0.82\n85|1.0\n125|0.9\n[THERMAL_REAR]\nSURFACE_TRANSFER=0.015\nPATCH_TRANSFER=0.00025\nCORE_TRANSFER=0.00022\nFRICTION_K=0.04\nROLLING_K=0.18\nPERFORMANCE_CURVE=20|0.82\n85|1.0\n125|0.9\n[FRONT_1]\nNAME=Rain Wet\nSHORT_NAME=W\nRAIN_TYRE=1\nWET_GRIP=0.94\nTREAD_DEPTH=6.5\nWATER_CLEARANCE=4.0\nWIDTH=0.305\nRADIUS=0.335\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.3\nDAMP=500\nRATE=265000\nDY_REF=1.28\nDX_REF=1.25\nFZ0=4200\nLS_EXPY=0.85\nLS_EXPX=0.85\n[REAR_1]\nNAME=Rain Wet\nSHORT_NAME=W\nRAIN_TYRE=1\nWET_GRIP=0.94\nTREAD_DEPTH=6.5\nWATER_CLEARANCE=4.0\nWIDTH=0.325\nRADIUS=0.345\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.5\nDAMP=500\nRATE=275000\nDY_REF=1.30\nDX_REF=1.28\nFZ0=4600\nLS_EXPY=0.85\nLS_EXPX=0.85\n");
    write("data/ctrl_turbo0.ini", "[CONTROLLER_0]\nINPUT=RPMS\nCOMBINATOR=ADD\nLUT=(|2000=0.4|6000=1.2|)\nUP_LIMIT=1.2\nDOWN_LIMIT=0\n[CONTROLLER_1]\nINPUT=SCRIPT_0\nCOMBINATOR=MULT\nLUT=(|0=0|1=1|)\n");
    write("data/script.lua", "local BOOST_GAIN = 1.15\nfunction script.update(dt)\nend\n");

    const patch = acPhysicsPatch(tmp, { base: "amg-gt3" });
    const checked = modSimProfile(VEHICLE_MODELS["amg-gt3"].simProfile!, patch.file, "ext-test-gt");
    check("COSMIC + extended car physics patch passes modSimProfile", checked.ok, checked.ok ? "" : checked.errors.join("; "));
    check(
      "COSMIC wheel rates mapped positively",
      patch.mapped.some((m) => m.path === "config.suspensions.front.springs.wheel_rate" && Number(m.value) > 50000),
    );
    check(
      "extended rain compound mapped onto wet slot with wetTraits",
      patch.mapped.some((m) => m.path.includes("wetTraits") || (m.path.startsWith("config.tyreCompounds.wet.") && m.from.includes("FRONT_1"))),
    );
    check(
      "extended SURFACE_ROLLING_K mapped onto surfaceHysteresis",
      patch.mapped.some((m) => m.path.includes("thermalData.surfaceHysteresis")),
    );
    const scripts = detectAcPhysicsScripts(tmp, new ModData(tmp));
    check(
      "detectAcPhysicsScripts finds data/script.lua without executing it",
      scripts.files.includes("data/script.lua") && scripts.constants.BOOST_GAIN === 1.15,
      JSON.stringify(scripts),
    );
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

testRuntimeController();
testExtraSwitchControls();
testPythonExporter();
testExtendedPhysics();
testAuditRegressions();

console.log(`\n${failed === 0 ? "ALL PASSED" : `${failed} FAILED`}`);
process.exit(failed === 0 ? 0 : 1);

function testAuditRegressions(): void {
  console.log("\n== 4. Audit regression suite (rig order, skin slots, GLTFLoader names, parser, physics)");

  // 4a. Blocker 1 & 2: Production rig order + owned materials + livery repaint preserves onBeforeCompile
  {
    const rigRoot = new THREE.Group();
    const bodyGroup = new THREE.Group();
    const box = new THREE.BoxGeometry(0.2, 0.2, 0.2);
    const paintMat = new THREE.MeshStandardMaterial({ name: "MAT_PAINT", color: 0xffffff });
    const bodyMesh = new THREE.Mesh(box, paintMat);
    bodyMesh.name = "BODY_PAINT";
    const tailMesh = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ name: "MAT_TAIL" }));
    // GLTFLoader-sanitized names (High 4)
    tailMesh.name = "tail_light_L";
    const popupMesh = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ name: "MAT_POD" }));
    popupMesh.name = "Mesh001_1";
    const wiperMesh = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ name: "MAT_WIPER" }));
    wiperMesh.name = "WIPER_PROC";
    const altTyreMesh = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ name: "MAT_ALT_TYRE" }));
    altTyreMesh.name = "TYRE_WET_ALT";
    altTyreMesh.userData = { extHidden: true };
    bodyGroup.add(bodyMesh, tailMesh, popupMesh, wiperMesh, altTyreMesh);
    // Production order: attach bodyGroup to rigRoot BEFORE CarExtFxController
    rigRoot.add(bodyGroup);

    const extFx: CarExtFx = {
      version: 1,
      animatedNodes: ["WIPER_PROC", "Mesh.001"],
      emissives: [
        { id: "tail", source: "brake", nodes: ["tail light L"], materials: [], color: [8, 0.2, 0.1], role: "brake" },
      ],
      lights: [
        { id: "hl", kind: "headlight", source: "headlights", position: [0.6, 0.5, 2.0], color: [1, 1, 1], intensity: 3, rangeM: 80, flareSizeM: 0.2 },
        { id: "cab", kind: "interior", source: "extra_a", position: [0, 0.9, 0.1], color: [1, 0.9, 0.8], intensity: 2, rangeM: 3 },
      ],
      selfLighting: { enabled: true, color: [1, 0.9, 0.8], intensity: 0.6, position: [0, 0.85, 0.1], rangeM: 2.0 },
      materialFx: [
        { material: "MAT_PAINT", kind: "carpaint_chameleon", shiftColor: [0.1, 0.7, 1.0], iridescence: 0.85, clearcoat: 1.0 },
      ],
      animations: [
        { id: "p1", kind: "headlight_popup", source: "headlights", durationS: 0.2, procedural: { node: "Mesh.001", axis: [1, 0, 0], angleDeg: 40 } },
        { id: "w1", kind: "wiper", source: "always", durationS: 0.5, procedural: { node: "WIPER_PROC", axis: [0, 0, 1], angleDeg: 70 } },
      ],
    };

    const ctrl = new CarExtFxController(rigRoot, bodyGroup, [], extFx, { opponent: false });
    const owned = ctrl.getOwnedMaterials();
    const upgradedPaint = bodyMesh.material as THREE.MeshPhysicalMaterial;
    check("Blocker 1: body paint upgraded when bodyGroup attached before controller", upgradedPaint.isMeshPhysicalMaterial && upgradedPaint.iridescence > 0.5);
    check("Blocker 2: getOwnedMaterials() reports upgraded paint material", owned.has(upgradedPaint));

    // Simulate applySkin() painting onto preserved owned material in place
    const liveryTex = new THREE.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
    const beforeCompileRef = upgradedPaint.onBeforeCompile;
    upgradedPaint.map = liveryTex;
    upgradedPaint.needsUpdate = true;
    check(
      "Blocker 2: livery map applied in place without losing physical iridescence/shader hook",
      bodyMesh.material === upgradedPaint && upgradedPaint.map === liveryTex && upgradedPaint.onBeforeCompile === beforeCompileRef,
    );

    // Medium 17: extHidden hides alternate tyre on mount
    check("Medium 17: userData.extHidden hides alternate mesh on mount", altTyreMesh.visible === false);

    // High 4: GLTFLoader-sanitized names bind lights and animations
    ctrl.setEnvironment({ headlightsOn: true, highBeamOn: false, sunElevationDeg: -5, rainIntensity: 0.8, wiperPhase: 0.5, wiperActive: true });
    for (let i = 0; i < 6; i++) ctrl.update(makeTelemetry({ brake: 0.9, gear: 1 }), 0.05);
    check(
      "High 4: sanitized 'tail_light_L' matches raw 'tail light L' emissive",
      (tailMesh.material as THREE.MeshStandardMaterial).emissiveIntensity > 2,
    );
    check(
      "High 4: sanitized 'Mesh001_1' matches raw 'Mesh.001' procedural animation",
      popupMesh.quaternion.angleTo(new THREE.Quaternion()) > 0.2,
    );

    // Medium 12: PointLights stay visible=true with intensity=0 when off (no shader recompile hitch)
    let pointLightsFound = 0;
    let allPointLightsVisible = true;
    rigRoot.traverse((o) => {
      if ((o as THREE.PointLight).isPointLight) {
        pointLightsFound++;
        if (!o.visible) allPointLightsVisible = false;
      }
    });
    // (none at all while MAX_EXT_POINT_LIGHTS is 0: the extension's point lights are off until they can be counted at load)
    check(
      "Medium 12: PointLight stays visible=true when off (intensity modulated)",
      MAX_EXT_POINT_LIGHTS === 0 ? pointLightsFound === 0 : pointLightsFound > 0 && allPointLightsVisible,
      `${pointLightsFound} point light(s), MAX_EXT_POINT_LIGHTS ${MAX_EXT_POINT_LIGHTS}`
    );

    // Medium 15: procedural wiper uses triangle wave (phase 0.5 > phase 0.9)
    ctrl.setEnvironment({ headlightsOn: true, highBeamOn: false, sunElevationDeg: 20, rainIntensity: 0.8, wiperPhase: 0.5, wiperActive: true });
    ctrl.update(makeTelemetry(), 0.016);
    const angleMid = wiperMesh.quaternion.angleTo(new THREE.Quaternion());
    ctrl.setEnvironment({ headlightsOn: true, highBeamOn: false, sunElevationDeg: 20, rainIntensity: 0.8, wiperPhase: 0.9, wiperActive: true });
    ctrl.update(makeTelemetry(), 0.016);
    const angleLate = wiperMesh.quaternion.angleTo(new THREE.Quaternion());
    check("Medium 15: procedural wiper uses triangle wave (returns smoothly after 0.5)", angleMid > angleLate && angleLate > 0.01, `mid=${angleMid.toFixed(3)} late=${angleLate.toFixed(3)}`);

    // High 3: animatedNodes preserved unmerged by mergeStaticMeshesByMaterial
    const preserved = collectExtFxPreservedNodes(extFx);
    const skipMerge = (obj: THREE.Object3D) => {
      for (const k of extNodeNameKeys(obj.name)) if (preserved.has(k)) return true;
      return false;
    };
    const mergeRoot = new THREE.Group();
    const sharedMat = new THREE.MeshStandardMaterial({ name: "MAT_SHARED" });
    const staticA = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), sharedMat);
    staticA.name = "STATIC_A";
    const staticB = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), sharedMat);
    staticB.name = "STATIC_B";
    const animM = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), sharedMat);
    animM.name = sanitizeExtNodeName("Mesh.001");
    mergeRoot.add(staticA, staticB, animM);
    mergeStaticMeshesByMaterial(mergeRoot, { skip: skipMerge });
    check("High 3: animatedNodes skipped by mergeStaticMeshesByMaterial", mergeRoot.getObjectByName("Mesh001") !== undefined);

    ctrl.dispose();
    check("Medium 17: dispose() restores extHidden mesh visibility", altTyreMesh.visible === true);
    liveryTex.dispose();
  }

  // 4b. Medium 15: clip wiper bend does not accumulate over 30 frames at 220 km/h
  {
    const root = new THREE.Group();
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.5), new THREE.MeshStandardMaterial());
    arm.name = "WIPER_CLIP_ARM";
    root.add(arm);
    const clip = new THREE.AnimationClip("ext_wiper", 1, [
      new THREE.QuaternionKeyframeTrack("WIPER_CLIP_ARM.quaternion", [0, 1], [0, 0, 0, 1, 0, 0, 0, 1]),
    ]);
    const extFx: CarExtFx = {
      version: 1,
      animations: [{ id: "w", kind: "wiper", clipName: "ext_wiper", source: "always", durationS: 0.5, wiperBend: 1.0 }],
      windscreen: { glassNodes: [], glassMaterials: [], wiperNodes: ["WIPER_CLIP_ARM"], bladeCount: 1, has3dWiperClip: true },
    };
    const ctrl = new CarExtFxController(root, root, [clip], extFx, { opponent: false });
    ctrl.setEnvironment({ headlightsOn: false, highBeamOn: false, sunElevationDeg: 20, rainIntensity: 1, wiperPhase: 0.5, wiperActive: true });
    for (let i = 0; i < 30; i++) ctrl.update(makeTelemetry({ speedKmh: 220 }), 0.016);
    const bendAngleDeg = THREE.MathUtils.radToDeg(arm.quaternion.angleTo(new THREE.Quaternion()));
    check("Medium 15: clip wiper bend stays bounded (<7 deg) across 30 frames", bendAngleDeg > 0.5 && bendAngleDeg < 7.0, `${bendAngleDeg.toFixed(2)} deg`);
    ctrl.dispose();
    const restAngleDeg = THREE.MathUtils.radToDeg(arm.quaternion.angleTo(new THREE.Quaternion()));
    check("Medium 15: dispose() undoes clip wiper bend cleanly", restAngleDeg < 0.01, `${restAngleDeg.toFixed(4)} deg`);
  }

  // 4c. Python parser regressions (High 7, Medium 8-10, 18-19)
  const uv = spawnSync("uv", ["--version"]).status === 0;
  if (uv) {
    const tmp = mkdtempSync(join(tmpdir(), "ac-ext-reg-"));
    try {
      const pyCheck = `
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.abspath('scripts/cars'))
import ac_ext_config

d = sys.argv[1]
os.makedirs(os.path.join(d, 'data'), exist_ok=True)
os.makedirs(os.path.join(d, 'extension'), exist_ok=True)
os.makedirs(os.path.join(d, 'animations'), exist_ok=True)
open(os.path.join(d, 'animations', 'brake_wing.ksanim'), 'wb').write(b'\\x02\\x00\\x00\\x00\\x00\\x00\\x00\\x00')
open(os.path.join(d, 'animations', 'static_wing.ksanim'), 'wb').write(b'\\x02\\x00\\x00\\x00\\x00\\x00\\x00\\x00')
aero_txt = '''
[WING_0]
NAME=REAR_WING
[DYNAMIC_CONTROLLER_0]
WING=0
INPUT=BRAKE
LUT=(0=0|1=100)
'''
wing_txt = '''
[ANIMATION_0]
WING=0
FILE=brake_wing.ksanim
MIN=0
MAX=100
INVERTED=1
[ANIMATION_1]
WING=1
FILE=static_wing.ksanim
MIN=0
MAX=10
'''
open(os.path.join(d, 'extension', 'ext_config.ini'), 'w').write('''
[TEMPLATE: MyMetallic EXTENDS Material_CarPaint_Metallic]
FlakesK = 0.5

[MyMetallic]
Materials = MAT_BODY

[CustomEmissive]
Meshes = REAR_LAMP_OBJ
Color = 120, 10, 5

[MODEL_REPLACEMENT_0]
FILE =
HIDE = BODY_SHELL

[MODEL_REPLACEMENT_1]
FILE = car.kn5
HIDE = BODY_SHELL
INSERT = missing_file.kn5
''')

cfg = ac_ext_config.load_car_ext_config(d)
materials = [{'name': 'MAT_BODY', 'shader': 'ksPerPixelMultiMap', 'props': {}, 'textures': {}}]
nodes = [
    {'name': 'BODY_SHELL', 'parent': -1, 'world': np.eye(4), 'mesh': {'mat': 0, 'visible': True, 'pos': np.array([[0, 0.7, 0]], dtype=np.float32)}},
    {'name': 'REAR_LAMP_OBJ', 'parent': -1, 'world': np.eye(4), 'mesh': {'mat': 0, 'visible': True, 'pos': np.array([[0, 0.7, -2.05]], dtype=np.float32)}},
]
mfx = ac_ext_config.apply_shader_replacements(cfg, d, {}, materials, nodes)
repl = ac_ext_config.apply_base_model_replacements(cfg, d, 'car.kn5', {}, materials, nodes, lambda _p: None, RuntimeError)
ext_fx, _ = ac_ext_config.build_ext_fx(
    cfg,
    {'aero.ini': aero_txt, 'wing_animations.ini': wing_txt},
    nodes,
    materials,
    np.zeros(3),
    car_dir=d,
    material_fx=mfx,
)
print(json.dumps({
    'token_spoiler': ac_ext_config.map_signal_source('SPOILER', default=''),
    'token_cockpit': ac_ext_config.map_signal_source('COCKPIT', default=''),
    'token_handbrake': ac_ext_config.map_signal_source('HANDBRAKE', default=''),
    'token_numbers': ac_ext_config.map_signal_source('NUMBERS', default=''),
    'token_brake': ac_ext_config.map_signal_source('BRAKE', default=''),
    'hdr_60': ac_ext_config._parse_color('60, 30, 0'),
    'hdr_40': ac_ext_config._parse_color('40, 20, 0'),
    'emissives': (ext_fx or {}).get('emissives', []),
    'materialFx': (ext_fx or {}).get('materialFx', []),
    'animations': (ext_fx or {}).get('animations', []),
    'hidden': repl.get('hidden', 0),
}))
`;
      const r = spawnSync(
        "uv",
        ["run", "--python", "3.14", "--no-project", "--with", "numpy", "python", "-P", "-c", pyCheck, tmp],
        { encoding: "utf8" },
      );
      check("Python regression probe runs cleanly", r.status === 0, r.status !== 0 ? r.stderr.slice(-300) : "");
      if (r.status === 0) {
        const out = JSON.parse(r.stdout.trim().split("\n").pop() ?? "{}");
        check(
          "Medium 9: token signal mapping prevents SPOILER/COCKPIT/HANDBRAKE/NUMBERS false matches",
          out.token_spoiler === "" &&
            out.token_cockpit === "" &&
            out.token_handbrake === "other" &&
            out.token_numbers === "" &&
            out.token_brake === "brake",
          JSON.stringify({ s: out.token_spoiler, c: out.token_cockpit, h: out.token_handbrake, n: out.token_numbers, b: out.token_brake }),
        );
        check(
          "Medium 19: HDR 3-component color stays monotonic across 40 -> 60",
          out.hdr_60[0] > out.hdr_40[0] && out.hdr_60[0] >= 50,
          JSON.stringify({ c40: out.hdr_40, c60: out.hdr_60 }),
        );
        check(
          "Medium 8: [TEMPLATE: X EXTENDS Y] preserves built-in metallic kind",
          (out.materialFx ?? []).some((m: { kind?: string }) => m.kind === "carpaint_metallic"),
        );
        check(
          "Medium 8 & 10: [CustomEmissive] parses and infers rear role from Z=-2.05",
          (out.emissives ?? []).some((e: { role?: string; nodes?: string[] }) => e.role === "rear" && e.nodes?.includes("REAR_LAMP_OBJ")),
          JSON.stringify(out.emissives),
        );
        check(
          "High 7: wing_animations.ini maps through aero.ini controller (brake + invert) & skips static wing",
          out.animations?.length === 1 && out.animations[0].source === "brake" && out.animations[0].invert === true,
          JSON.stringify(out.animations),
        );
        check(
          "Medium 18: empty FILE= and missing INSERT= never apply HIDE=",
          out.hidden === 0,
          JSON.stringify(out.hidden),
        );
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  }

  // 4d. Physics regressions (High 5, High 6, Medium 20, Low)
  {
    const tmp = mkdtempSync(join(tmpdir(), "ac-ext-phys-reg-"));
    const write = (rel: string, text: string) => {
      const p = join(tmp, rel);
      mkdirSync(join(p, ".."), { recursive: true });
      writeFileSync(p, text);
    };
    try {
      // Standard non-extended car with SURFACE_ROLLING_K, a name-only "Wet" compound,
      // bare COSMIC rear + driver hip spring, leading SCRIPT_0 ADD before MULT,
      // 0 speed aero multiplier, and extension/script_render.lua
      write("ui/ui_car.json", JSON.stringify({ name: "Parity GT3", class: "race", tags: ["gt3"], specs: { bhp: "500 bhp" } }));
      write("data/car.ini", "[HEADER]\nVERSION=1\n[BASIC]\nTOTALMASS=1300\nINERTIA=1.9,1.3,4.2\n[CONTROLS]\nSTEER_LOCK=360\nSTEER_RATIO=14\n[FUEL]\nFUEL=60\nMAX_FUEL=100\nCONSUMPTION=0.002\n");
      write("data/engine.ini", "[HEADER]\nPOWER_CURVE=power.lut\nCOAST_CURVE=FROM_COAST_REF\n[ENGINE_DATA]\nMINIMUM=1200\nLIMITER=8000\nINERTIA=0.14\n[COAST_REF]\nRPM=8000\nTORQUE=90\nNON_LINEARITY=0\n[TURBO_0]\nLAG_DN=0.92\nLAG_UP=0.95\nMAX_BOOST=1.0\nWASTEGATE=0.9\nREFERENCE_RPM=3500\nGAMMA=1.5\n");
      write("data/power.lut", "1000|200\n4000|480\n7000|500\n8000|460\n");
      write("data/drivetrain.ini", "[TRACTION]\nTYPE=RWD\n[GEARS]\nCOUNT=6\nGEAR_R=-3.2\nGEAR_1=2.9\nGEAR_2=2.0\nGEAR_3=1.5\nGEAR_4=1.18\nGEAR_5=0.96\nGEAR_6=0.81\nFINAL=3.55\n[DIFFERENTIAL]\nPOWER=0.45\nCOAST=0.55\nPRELOAD=40\n[CLUTCH]\nMAX_TORQUE=700\n[AUTOCLUTCH]\nMAX_RPM=4200\n");
      write(
        "data/suspensions.ini",
        "[HEADER]\nVERSION=1\n[BASIC]\nWHEELBASE=2.68\nCG_LOCATION=0.48\n[FRONT]\nTYPE=COSMIC\nTRACK=1.64\nHUB_MASS=40\nBASEY=-0.26\nSTATIC_CAMBER=-2.5\n[SPRING_FRONT]\nRATE=160000\nINSTALL_RATE=0.8\n[SPRING_0]\nNAME=DRIVER_HIP\nBODY_A=DRIVER\nBODY_B=CHASSIS\nLOCATION=REAR\nRATE=9000\n[REAR]\nTYPE=COSMIC\nTRACK=1.66\nHUB_MASS=44\n",
      );
      write("data/brakes.ini", "[DATA]\nMAX_TORQUE=3800\nFRONT_SHARE=0.62\n");
      write("data/aero.ini", "[MAP_0]\nCL_MULT=2.0\nCD_MULT=1.0\nMAP_CL_RH=aero_cl.lut\nMAP_CD_RH=aero_cd.lut\nMAP_BALANCE_RH=aero_bal.lut\nMAP_SPEED_CL=aero_zero.lut\n");
      write("data/aero_cl.lut", "0.05|0.10\n0.05|1.0|1.0\n0.10|1.0|1.0\n");
      write("data/aero_cd.lut", "0.05|0.10\n0.05|1.0|1.0\n0.10|1.0|1.0\n");
      write("data/aero_bal.lut", "0.05|0.10\n0.05|0.45|0.45\n0.10|0.45|0.45\n");
      write("data/aero_zero.lut", "0|1.0\n200|0.0\n300|0.0\n");
      write(
        "data/tyres.ini",
        "[HEADER]\nVERSION=10\n[COMPOUND_DEFAULT]\nINDEX=0\n[FRONT]\nNAME=Slick\nSHORT_NAME=S\nWIDTH=0.305\nRADIUS=0.335\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.3\nDAMP=500\nRATE=285000\nDY_REF=1.45\nDX_REF=1.42\nFZ0=4200\nLS_EXPY=0.82\nLS_EXPX=0.82\nFLEX_GAIN=0.025\nFALLOFF_LEVEL=0.88\nFALLOFF_SPEED=2.5\nSURFACE_ROLLING_K=0.92\n[REAR]\nNAME=Slick\nSHORT_NAME=S\nWIDTH=0.325\nRADIUS=0.345\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.5\nDAMP=500\nRATE=295000\nDY_REF=1.48\nDX_REF=1.44\nFZ0=4600\nLS_EXPY=0.82\nLS_EXPX=0.82\nSURFACE_ROLLING_K=0.92\n[THERMAL_FRONT]\nSURFACE_TRANSFER=0.015\nPERFORMANCE_CURVE=20|0.82\n85|1.0\n[THERMAL_REAR]\nSURFACE_TRANSFER=0.015\nPERFORMANCE_CURVE=20|0.82\n85|1.0\n[FRONT_1]\nNAME=Wet\nSHORT_NAME=W\nWIDTH=0.305\nRADIUS=0.335\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.3\nDAMP=500\nRATE=265000\nDY_REF=1.25\nDX_REF=1.25\nFZ0=4200\nLS_EXPY=0.85\nLS_EXPX=0.85\n[REAR_1]\nNAME=Wet\nSHORT_NAME=W\nWIDTH=0.325\nRADIUS=0.345\nRIM_RADIUS=0.2286\nANGULAR_INERTIA=1.5\nDAMP=500\nRATE=275000\nDY_REF=1.25\nDX_REF=1.25\nFZ0=4600\nLS_EXPY=0.85\nLS_EXPX=0.85\n",
      );
      write("data/ctrl_turbo0.ini", "[CONTROLLER_0]\nINPUT=SCRIPT_0\nCOMBINATOR=ADD\nLUT=(|0=0|1=1|)\n[CONTROLLER_1]\nINPUT=RPMS\nCOMBINATOR=MULT\nLUT=(|2000=0.5|6000=1.0|)\n");
      write("extension/script_render.lua", "local timer_val = 0\nfunction script.update(dt)\n  timer_val = timer_val + dt\nend\n");

      const base = VEHICLE_MODELS["amg-gt3"].simProfile!;
      const patch = acPhysicsPatch(tmp, { base: "amg-gt3" });
      check(
        "High 5: non-extended car does NOT get surfaceHysteresis from SURFACE_ROLLING_K",
        !patch.mapped.some((m) => m.path.includes("thermalData.surfaceHysteresis")),
      );
      check(
        "High 5: non-extended car does NOT swap wet slot on name-only compound",
        !patch.mapped.some((m) => m.path.includes("tyreCompounds.wet.wetTraits")),
      );
      const frontWheelRate = patch.mapped.find((m) => m.path === "config.suspensions.front.springs.wheel_rate")?.value;
      check(
        "High 6: COSMIC INSTALL_RATE=0.8 converts 160000 N/m to 102400 N/m",
        Math.abs(Number(frontWheelRate) - 102400) < 1,
        String(frontWheelRate),
      );
      check(
        "High 6: driver hip spring ignored & bare COSMIC rear keeps base wheel_rate with warning",
        !patch.mapped.some((m) => m.path === "config.suspensions.rear.springs.wheel_rate") &&
          patch.profile.config.suspensions.rear.springs.wheel_rate === base.config.suspensions.rear.springs.wheel_rate &&
          patch.warnings.some((w) => w.includes("COSMIC multi-body linkage")),
      );
      check(
        "Medium 20: leading SCRIPT_0 ADD before MULT falls back to WASTEGATE (not 0*MULT)",
        patch.unmapped.some((u) => u.from === "ctrl_turbo0.ini"),
      );
      const rhMapClA = patch.mapped.find((m) => m.path === "config.aero.rhMap.clA")?.value;
      const totalLift =
        rhMapClA !== undefined
          ? Number(rhMapClA)
          : Number(patch.mapped.find((m) => m.path === "config.aero.front_lift")?.value ?? 0) +
            Number(patch.mapped.find((m) => m.path === "config.aero.rear_lift")?.value ?? 0);
      check("Low: MAP_SPEED_CL returning 0 at 200 km/h does not zero out downforce", totalLift > 1.5, String(totalLift));
      const scripts = detectAcPhysicsScripts(tmp, new ModData(tmp));
      check(
        "Low: extension/script_render.lua is NOT flagged in physicsFiles",
        scripts.files.includes("extension/script_render.lua") && !scripts.physicsFiles.includes("extension/script_render.lua"),
        JSON.stringify(scripts.physicsFiles),
      );
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  }
}

/** A rig of bare nodes named as `extFx`'s procedural animations target, with a controller over it */
function panelRig(extFx: CarExtFx): { ctrl: CarExtFxController; nodes: Record<string, THREE.Object3D> } {
  const rigRoot = new THREE.Group();
  const bodyGroup = new THREE.Group();
  const body = new THREE.Group();
  body.name = "BODY";
  bodyGroup.add(body);
  rigRoot.add(bodyGroup);
  const nodes: Record<string, THREE.Object3D> = {};
  for (const a of extFx.animations ?? []) {
    const name = a.procedural?.node;
    if (!name || nodes[name]) continue;
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.2, 0.2), new THREE.MeshStandardMaterial());
    m.name = name;
    body.add(m);
    nodes[name] = m;
  }
  const ctrl = new CarExtFxController(rigRoot, bodyGroup, [], extFx, { opponent: false, bodyOffset: new THREE.Vector3() });
  return { ctrl, nodes };
}

/** The CAR node's extension effects in a built GLB (null: none) */
function glbExtFx(path: string): CarExtFx | null {
  const buf = readFileSync(path);
  if (buf.readUInt32LE(0) !== 0x46546c67) return null;
  const len = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + len).toString("utf8")) as { nodes?: { name?: string; extras?: { extFx?: unknown } }[] };
  const car = gltf.nodes?.find((n) => n.name === "CAR");
  return car?.extras?.extFx ? parseCarExtFx(car.extras.extFx) : null;
}

function testExtraSwitchControls(): void {
  console.log("\n== 5. Extra switch A / B controls (src/lib/input/extra-switches.ts)");
  // Lamps on the switches, no door: they work at any speed and a moving car leaves them be
  {
    const { rigRoot, bodyGroup, clips } = buildTestScene();
    const ctrl = new CarExtFxController(rigRoot, bodyGroup, clips, makeRichExtFx(), { opponent: false, bodyOffset: new THREE.Vector3() });
    check("lamp car: switches a and b in use, no panel", ctrl.extraSlots.join() === "a,b" && ctrl.panelSlots.length === 0, `${ctrl.extraSlots} / ${ctrl.panelSlots}`);
    const before = ctrl.extraSwitchOn("a");
    check("lamp car: a lamp switch works at 180 km/h", pressExtraSwitch(ctrl, "a", 180) === !before && ctrl.extraSwitchOn("a") === !before);
    check("lamp car: a moving car leaves its lamps be", !shutPanelsWhenMoving(ctrl, 200) && ctrl.extraSwitchOn("a") === !before);
    check("lamp car: a switch it has nothing on does nothing", pressExtraSwitch(ctrl, "c", 0) === null && !ctrl.extraSwitchOn("c"));
  }
  // Doors on A, the bonnet on B (the LC-GT3's layout), fog lamps on C
  {
    const extFx: CarExtFx = {
      version: 1,
      animations: [
        { id: "door_left", kind: "door", source: "open_door", durationS: 0.9, procedural: { node: "DOOR_L", axis: [0, 1, 0], angleDeg: 62 } },
        { id: "door_right", kind: "door", source: "open_door", durationS: 0.9, procedural: { node: "DOOR_R", axis: [0, 1, 0], angleDeg: -62 } },
        { id: "bonnet", kind: "hood", source: "extra_b", durationS: 1.1, procedural: { node: "BONNET", axis: [1, 0, 0], angleDeg: 48 } },
      ],
      extraSwitches: [
        { slot: "a", name: "Doors", defaultOn: false },
        { slot: "b", name: "Bonnet", defaultOn: false },
        { slot: "c", name: "Fog Lamps", defaultOn: false },
      ],
    };
    check("extraSlotsInUse reads the declared switches and the signals", extraSlotsInUse(extFx).join() === "a,b,c", extraSlotsInUse(extFx).join());
    const { ctrl, nodes } = panelRig(extFx);
    check("panel car: doors (a) and bonnet (b) are panels, fog lamps (c) not", ctrl.panelSlots.join() === "a,b" && ctrl.extraSlots.join() === "a,b,c", `${ctrl.panelSlots} / ${ctrl.extraSlots}`);
    check(`panel car: doors stay shut above ${PANEL_OPEN_MAX_KMH} km/h`, pressExtraSwitch(ctrl, "a", PANEL_OPEN_MAX_KMH + 2) === null && !panelsOpen(ctrl));
    check("panel car: doors open at rest", pressExtraSwitch(ctrl, "a", 0.5) === true && ctrl.extraSwitchOn("a"));
    check("panel car: the bonnet opens at rest, reversing creep too", pressExtraSwitch(ctrl, "b", -1) === true && ctrl.extraSwitchOn("b"));
    pressExtraSwitch(ctrl, "c", 0);
    const t = makeTelemetry({ speedKmh: 0, speedMs: 0 });
    for (let i = 0; i < 120; i++) ctrl.update(t, 1 / 60);
    const turned = (n: string) => 2 * Math.acos(Math.min(1, Math.abs(nodes[n].quaternion.w))) * (180 / Math.PI);
    check("panel car: the doors and bonnet swing open over 2 s", turned("DOOR_L") > 55 && turned("DOOR_R") > 55 && turned("BONNET") > 40, `${turned("DOOR_L").toFixed(1)} ${turned("DOOR_R").toFixed(1)} ${turned("BONNET").toFixed(1)}`);
    check(`panel car: open panels stay open up to ${PANEL_SHUT_KMH} km/h`, !shutPanelsWhenMoving(ctrl, PANEL_SHUT_KMH - 1) && panelsOpen(ctrl));
    check("panel car: moving off shuts every panel and leaves the fog lamps on", shutPanelsWhenMoving(ctrl, PANEL_SHUT_KMH + 4) && !panelsOpen(ctrl) && ctrl.extraSwitchOn("c"));
    check("panel car: a panel shuts by its control at any speed", (setPanels(ctrl, true), pressExtraSwitch(ctrl, "a", 120) === false) && !ctrl.extraSwitchOn("a") && ctrl.extraSwitchOn("b"));
    check("panel car: setPanels(false) shuts the rest, reporting it moved", setPanels(ctrl, false) && !setPanels(ctrl, false) && !panelsOpen(ctrl) && ctrl.extraSwitchOn("c"));
    for (let i = 0; i < 120; i++) ctrl.update(t, 1 / 60);
    check("panel car: shut again after 2 s", turned("DOOR_L") < 2 && turned("BONNET") < 2, `${turned("DOOR_L").toFixed(1)} ${turned("BONNET").toFixed(1)}`);
  }
  // The LC-GT3's own model, where it is built locally (git-ignored; the build writes it, hosted copies are sealed)
  const glb = process.env.LC_GT3_GLB ?? join(process.cwd(), "public/cars/lc-gt3/model/lc-gt3.glb");
  if (!existsSync(glb)) {
    console.log(`  SKIP  LC-GT3 GLB not at ${glb} (LC_GT3_GLB=<built glb>)`);
    return;
  }
  const extFx = glbExtFx(glb);
  check("LC-GT3 GLB carries CAR.extras.extFx", extFx !== null);
  if (!extFx) return;
  const { ctrl } = panelRig(extFx);
  check("LC-GT3: doors on A and bonnet on B are its panels", ctrl.panelSlots.join() === "a,b" && ctrl.extraSlots.join() === "a,b", `${ctrl.panelSlots} / ${ctrl.extraSlots}`);
}
