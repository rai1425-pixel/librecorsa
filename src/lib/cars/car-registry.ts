import { text as t } from "@/lib/text";
import type { LiveryFinish, VehicleModelId } from "@/types/f1";
import type { CarClassRule } from "@/lib/net/wire";
import { BMW_M4_GT3_SOUND, F1_2026_SOUND, type CarSoundSource } from "@/lib/sim/CarAudio";
import { LC25_SOUND } from "@/lib/sim/f12025-car/Lc25Sim";
import { AMG_GT3_SOUND } from "@/lib/sim/gt3/AmgGt3Sim";
import { BMW_M6_GT3_SOUND } from "@/lib/sim/gt3/BmwM6Gt3Sim";
import { LC_GT3_SOUND } from "@/lib/sim/gt3/LcGt3Sim";
import { SUZUKI_LIANA_SOUND } from "@/lib/sim/road/SuzukiLianaSim";
import { MTR_496R_SOUND } from "@/lib/sim/proto/Mtr496rSim";
import { ZONDA_C12R_SOUND } from "@/lib/sim/proto/ZondaC12rSim";
import { LC_LMDH_SOUND } from "@/lib/sim/proto/LcLmdhSim";
import { NISSAN_R33_SOUND } from "@/lib/sim/classic/NissanR33Sim";
import { NISSAN_R32_SOUND } from "@/lib/sim/classic/NissanR32Sim";
import { BMW_M1_PROCAR_SOUND } from "@/lib/sim/classic/BmwM1ProcarSim";
import { PORSCHE_934_RSR_SOUND } from "@/lib/sim/classic/Porsche934RsrSim";
import { VW_SCIROCCO_SOUND } from "@/lib/sim/road/VwSciroccoSim";
import { CHAPARRAL_2D_67_SOUND, CHAPARRAL_2D_SOUND } from "@/lib/sim/classic/Chaparral2dSim";
import { F12007_SOUND } from "@/lib/sim/f1-2007/F12007Sim";
import { KA100_KART_SOUND } from "@/lib/sim/kart/Ka100Sim";
import { NISSAN_R32_SKINS, NISSAN_R33_SKINS } from "./classic-skins";
import { BMW_M1_PROCAR_SKINS, PORSCHE_934_RSR_SKINS, VW_SCIROCCO_SKINS } from "./pfalzdriver-skins";
import { CHAPARRAL_2D_67_SKINS, CHAPARRAL_2D_SKINS } from "./chaparral-skins";
import { F1_2007_SKINS, f12007BodyUrl } from "./f1-2007-skins";
import { AMG_GT3_SKINS, BMW_M4_GT3_SKINS, BMW_M6_GT3_SKINS } from "./gt3-skins";
import { LC_LMDH_SKINS } from "./lmdh-skins";
import { LIANA_SKINS } from "./liana-skins";
import { LC_GT3_SKINS } from "./lc-gt3-skins";
import type { PortedSkin } from "@/lib/car-builder-2026";
import { overtakingRulesForSeason, type OvertakingRules } from "@/lib/sim/overtaking-rules";
import { carListed, HOSTED_CONTENT } from "@/lib/hosted-content";
import type { ModOrigin } from "@/lib/track-registry";
import type { CarSimProfile } from "@/lib/sim/f12026-car/F12026CarSim";

/**
 * The cars in the picker, grouped by class and then by year, newest first. A car is a body and a sound on one of the
 * vehicle models (`VehicleModelId`): setups, telemetry, lap records and leaderboards stay keyed by that model, so a
 * new car only needs its GLB (`public/cars/<id>/model/`), its sound bank (`public/cars/<id>/audio/`) and an entry
 * here with its class and year.
 * The first car of each vehicle model keeps the model's id, so saved choices and `?car=` links still resolve.
 */
export type CarId = BuiltInCarId | ModCarId;

/** A car from a mod package (src/lib/mods): `mod:<package>/<id>` */
export type ModCarId = `mod:${string}`;

export type BuiltInCarId =
  | "lc26"
  | "lc25"
  | "amg-gt3"
  | "bmw-m4-gt3"
  | "bmw-m6-gt3"
  | "lc-gt3"
  | "mtr-496r"
  | "zonda-c12r"
  | "lc-lmdh"
  | "liana"
  | "nissan-r33-jgtc"
  | "nissan-r32-jtcc"
  | "bmw-m1-procar"
  | "vw-scirocco-gtx"
  | "chaparral-2d"
  | "chaparral-2d-67"
  | "porsche-934-rsr"
  | "f1-2007"
  | "ka100";

/**
 * The kinds of car, one menu category each; a car's year groups it within its class. Class ids live only in code
 * and the menus' state (saved choices are `CarId`s, an online room's rule is `CarClassRule`), so they can be renamed.
 */
export type CarClassId = "f1" | "gt3" | "proto" | "classic" | "road";

export interface CarClass {
  id: CarClassId;
  title: string;
  sub: string;
  color: string;
}

/**
 * Whether a car's physics belong to the car you see, the car-side counterpart of a circuit's `CircuitQuality`:
 * - "own": its vehicle model was built for this car (the F1 2026 Prototype, the Mercedes-AMG GT3 Evo,
 *   the MTRacing 496R, the LC-LMDH, the Suzuki Liana, the classic Nissans, the BMW M1 Procar, the VW Scirocco, the
 *   Chaparral 2Ds, the BMW M6 GT3)
 * - "shared": a ported body on another car's model of the same class and era (the BMW)
 * - "era": a ported body from an earlier season on the 2026 model
 * - "mod": from a mod package the player installed, a body on one of the game's vehicle models
 * The F1 physics switch doesn't change it: a ported F1 car borrows its physics under either model.
 */
export type CarQuality = "own" | "shared" | "era" | "mod";

export interface CarQualityMeta {
  /** Badge on cards and next to car names */
  badge: string;
  /** Filter and group label in the car browser */
  filterLabel: string;
  color: string;
  variant: "solid" | "soft" | "outline";
  /** Shown in the car detail pane, the browser's footnote and on hover */
  description: string;
}

export const CAR_QUALITY_META: Record<CarQuality, CarQualityMeta> = {
  own: {
    get badge() { return t("game.carQuality.ownBadge"); },
    get filterLabel() { return t("game.carQuality.own"); },
    color: "#00E676",
    variant: "soft",
    get description() { return t("game.carQuality.ownDetail"); },
  },
  shared: {
    get badge() { return t("game.carQuality.sharedBadge"); },
    get filterLabel() { return t("game.carQuality.shared"); },
    color: "#FFB300",
    variant: "soft",
    get description() { return t("game.carQuality.sharedDetail"); },
  },
  era: {
    get badge() { return t("game.carQuality.eraBadge"); },
    get filterLabel() { return t("game.carQuality.era"); },
    color: "#FF6B8A",
    variant: "soft",
    get description() { return t("game.carQuality.eraDetail"); },
  },
  mod: {
    get badge() { return t("game.carQuality.modBadge"); },
    get filterLabel() { return t("game.carQuality.mod"); },
    color: "#B388FF",
    variant: "outline",
    get description() { return t("game.carQuality.modDetail"); },
  },
};

/** A physics note in game.physicsCheck (`physicsCheckNote`) */
type PhysicsCheckKey = "amgGt3" | "lcGt3" | "lc26" | "lc25" | "f12026" | "lmdh" | "liana" | "modRelease" | "modReleaseTeams" | "kart";

/**
 * How far each vehicle model has been checked, shown with a car's grade: its note in game.physicsCheck. Keyed by the
 * model the car drives on now, so a ported F1 car follows the physics switch. A ported car's note credits its modder's
 * original release, never another game (CREDITS.md names each modder).
 */
const PHYSICS_CHECK_KEY: Record<VehicleModelId, PhysicsCheckKey> = {
  "amg-gt3": "amgGt3",
  "lc-gt3": "lcGt3",
  "bmw-m6-gt3": "modRelease",
  lc26: "lc26",
  lc25: "lc25",
  "f12026-car": "f12026",
  liana: "liana",
  "mtr-496r": "modRelease",
  "zonda-c12r": "modRelease",
  "lc-lmdh": "lmdh",
  "nissan-r33-jgtc": "modRelease",
  "nissan-r32-jtcc": "modRelease",
  "bmw-m1-procar": "modRelease",
  "vw-scirocco-gtx": "modRelease",
  "chaparral-2d": "modRelease",
  "chaparral-2d-67": "modRelease",
  "porsche-934-rsr": "modRelease",
  "f1-2007": "modReleaseTeams",
  ka100: "kart",
};

/** The note on how far `model`'s physics have been checked, in the current language */
export const physicsCheckNote = (model: VehicleModelId): string => t(`game.physicsCheck.${PHYSICS_CHECK_KEY[model]}`);

/** Who made a car's 3D body (CREDITS.md has the full notes) */
export interface CarCredit {
  /** How the car card introduces the author (absent: "Model by"), for a car credited to its modder instead */
  label?: string;
  /** More on where the model comes from, shown with its source */
  note?: string;
  title: string;
  author: string;
  /** The work's page (the mod) */
  url: string;
  /** The author's own page, which their name links to (the car card, the Source panel) */
  authorUrl?: string;
  license: string;
  licenseUrl: string;
}

/**
 * One of a ported car's own liveries (its mod's skins): its paint, decals and sunstrip as files beside the model,
 * `public/cars/<car>/skins/<id>/` (scripts/cars/port_ac_car.py --skins-out), which the rig swaps onto the GLB's
 * materials by name (the GLB's `skinMaps` extras)
 */
export interface CarSkin {
  id: string;
  name: string;
  /** Its two or three main colours, for the picker */
  swatch: readonly [string, string] | readonly [string, string, string];
  /**
   * The livery files it has, when it changes only some of what a livery can (the classic Nissans' skins): the rest stay
   * as the model was made. Absent: every file the model's `skinMaps` name
   */
  files?: readonly string[];
  /**
   * The parts it wears when they differ from the first livery's (the Chaparral 2D's Sebring scoop or aero kit): the
   * model's PART_ nodes the GLB's `partVariants` extras list for this name are shown, the others hidden. Absent: "base"
   */
  variant?: string;
  /**
   * The body it comes on, when not the car's `modelUrl`: a season's cars under one entry (F1 2007), where picking a
   * team's driver puts that team's car on the same physics. With `useModelPaint`, that body's own paint
   */
  modelUrl?: string;
  /**
   * The sound it brings, when not the car's `sound`: a season's cars under one entry (F1 2007), each team's car its own
   * engine. The player hears the picked livery's; another car, the livery it races in
   */
  sound?: CarSoundSource;
  /** Procedural livery id (`gt3-livery-painter.ts`), projected directly onto the GLB's exterior paint material */
  procedural?: string;
  /** Painted 2048x2048 5-panel atlas image URL (`ported-procedural-livery.ts`), projected directly onto the GLB's exterior paint material */
  atlas?: string;
  /** Paint finish profile for an atlas livery (absent: "gloss") */
  finish?: LiveryFinish;
  /** Explicitly keeps the GLB's built-in factory paint (even when this skin is not `skins[0]`) */
  useModelPaint?: boolean;
  /** Where its files are, when not beside the car's model (a mod package's livery: `/mods/<package>/…`) */
  baseUrl?: string;
  /** The mod package it comes from; absent for the game's own liveries */
  mod?: ModOrigin;
}

const CC_BY = { license: "CC BY 4.0", licenseUrl: "https://creativecommons.org/licenses/by/4.0/" } as const;
const CC_BY_NC_SA = { license: "CC BY-NC-SA 4.0", licenseUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/" } as const;

/** The F1 2026 Prototype's own body (`public/cars/f12026/model/f12026.glb`), with the AM26's steering wheel */
const QVIST_F1_2026: CarCredit = {
  title: "F1 2026 concept (polygon model)",
  author: "Qvist Designs",
  url: "https://qvistdesigns.framer.website/",
  note: "Steering wheel from DeX's AM26 (CC BY 4.0)",
  ...CC_BY,
};

/** The LC25 Prototype's body (`public/cars/lc25/model/lc25.glb`), with the AM26's steering wheel */
const SHUNQI_F1_2025: CarCredit = {
  title: "F1 2025 McLaren MCL39",
  author: "shunqi",
  url: "https://sketchfab.com/3d-models/f1-2025-mclaren-mcl39-c6194270002b401bb25be7e35ab56e34",
  note: "Steering wheel from DeX's AM26 (CC BY 4.0); repainted in LibreCorsa livery zones",
  ...CC_BY,
};

/** gregsediting's (Greg_ST's) Assetto Corsa cars, model, physics and sound, used with his permission, credited as he asked (CREDITS.md) */
const gregSt = (title: string, url: string): CarCredit => ({
  title,
  author: "gregsediting",
  url,
  authorUrl: "https://www.gtplanet.net/forum/members/greg_st.314907/",
  license: "Used with the author's permission",
  licenseUrl: url,
});

/** Pfalzdriver's Assetto Corsa cars, model, physics and sound, used with his permission (CREDITS.md) */
const pfalzdriver = (title: string, url: string): CarCredit => ({
  title,
  author: "Pfalzdriver",
  url,
  authorUrl: "https://www.gtplanet.net/forum/members/pfalzdriver.315633/",
  license: "Used with the author's permission",
  licenseUrl: url,
});

/**
 * NPanic's Chaparral 2Ds, model, liveries, sound and physics, used with NPanic's permission (CREDITS.md). The mod's page
 * names everyone whose work is in it; the car card shows them with the source
 */
const NPANIC_CHAPARRAL_URL = "https://www.overtake.gg/downloads/1966-1967-chaparral-2d.79525/";
const npanic = (title: string): CarCredit => ({
  title,
  author: "NPanic",
  url: NPANIC_CHAPARRAL_URL,
  authorUrl: "https://www.overtake.gg/members/npanic.761347/",
  note: "3D model by Nugget & NPanic, LoDs by Dodge33, skins by Pasta, physics by Bazza, config by Valentin K, sound by Felix789.",
  license: "Used with the author's permission",
  licenseUrl: NPANIC_CHAPARRAL_URL,
});

/**
 * Cimmerian Iter's F1 2007 cars, the eleven teams' models, liveries, sound and physics, used with the author's
 * permission (CREDITS.md). The mod's own pages are the author's GTPlanet resources
 */
const CIMMERIAN_ITER_URL = "https://www.gtplanet.net/forum/members/kakauiyt.314068/#resources";
const CIMMERIAN_ITER_F1_2007: CarCredit = {
  title: "F1 2007",
  author: "Cimmerian Iter",
  url: CIMMERIAN_ITER_URL,
  authorUrl: "https://www.gtplanet.net/forum/members/kakauiyt.314068/",
  license: "Used with the author's permission",
  licenseUrl: CIMMERIAN_ITER_URL,
};

/** The 496R's 20 skins, the GLB's own MTR Green first [scripts/cars/port_ac_car.py --skins-out skins.json] */
const MTR_496R_SKINS: readonly CarSkin[] = [
  { id: "04_mtrgreen_metallic", name: "#4 MTR Green", swatch: ["#085848", "#081818"] },
  { id: "01_carbon", name: "#1 Carbon", swatch: ["#181818", "#181818"] },
  { id: "02_white", name: "#2 White", swatch: ["#e8e8e8", "#b8b8b8"] },
  { id: "03_blue_metallic", name: "#3 Blue Metallic", swatch: ["#081848", "#081848"] },
  { id: "05_yellow", name: "#5 Yellow", swatch: ["#e8b808", "#a88808"] },
  { id: "06_red", name: "#6 Red", swatch: ["#a80808", "#180818"] },
  { id: "07_mtr_blue", name: "#7 MTR Blue", swatch: ["#080818", "#080818"] },
  { id: "08_green", name: "#8 Green", swatch: ["#38a808", "#184808"] },
  { id: "09_violet", name: "#9 Violet", swatch: ["#280878", "#080818"] },
  { id: "10_dark_purple", name: "#10 Dark Purple", swatch: ["#480818", "#480818"] },
  { id: "h_2_blue", name: "#2 Blue & Black", swatch: ["#0838b8", "#180818"] },
  { id: "h_311_red", name: "#311 Red & Black", swatch: ["#e8e8e8", "#e80808"] },
  { id: "h_35_blue_metallic", name: "#35 Blue Metallic", swatch: ["#180818", "#083868"] },
  { id: "h_36_blue_metallic", name: "#36 Blue Metallic", swatch: ["#180818", "#083868"] },
  { id: "h_3_yellow", name: "#3 Yellow & Black", swatch: ["#e8c808", "#180818"] },
  { id: "h_50_red", name: "#50 Red", swatch: ["#b80808", "#180818"] },
  { id: "h_51_red", name: "#51 Red", swatch: ["#b80808", "#180818"] },
  { id: "h_7_black", name: "#7 Matte Black", swatch: ["#787878", "#180818"] },
  { id: "h_83_yellow", name: "#83 Yellow", swatch: ["#c8a808", "#180818"] },
  { id: "h_8_black", name: "#8 Matte Black", swatch: ["#787878", "#180818"] },
];

/**
 * The C12R's four liveries, from Exzzeria's mod's own skins [scripts/cars/port_ac_car.py --skins-out skins.json]: the
 * GLB's own Parmalat #1 first, which changes nothing
 */
const ZONDA_C12R_SKINS: readonly CarSkin[] = [
  { id: "parmalat_1", name: "#1 Parmalat", swatch: ["#0c1840", "#dfb538"], files: [] },
  { id: "parmalat_2", name: "#2 Parmalat", swatch: ["#0c1840", "#dfb538"], files: ["tex_ext_livery.png"] },
  {
    id: "hsbc_1",
    name: "#1 HSBC",
    swatch: ["#e8e8e8", "#d81010", "#181818"],
    files: ["lips.jpg", "mat_ext_paint_1.jpg", "mat_ext_paint_3.jpg", "mat_int_paint.jpg", "rims.jpg", "tex_ext_livery.png", "tex_ext_misc.png"],
  },
  {
    id: "hsbc_2",
    name: "#2 HSBC",
    swatch: ["#e8e8e8", "#d81010", "#181818"],
    files: ["lips.jpg", "mat_ext_paint_1.jpg", "mat_ext_paint_3.jpg", "mat_int_paint.jpg", "rims.jpg", "tex_ext_livery.png", "tex_ext_misc.png"],
  },
];

export interface CarDefinition {
  id: CarId;
  classId: CarClassId;
  title: string;
  sub: string;
  /** Short name on chips (not the grade: that's `quality`) */
  badge: string;
  /** Whether its physics belong to it */
  quality: CarQuality;
  /** Its 3D body's author */
  credit: CarCredit;
  /** Who made its tyre textures, when they are someone else's work than the body's (the car card links them) */
  tyreCredit?: { author: string; url: string };
  /**
   * Who made its sound, when it is someone else's work than the body's (the Credits panel lists them). `engineSound`:
   * the name of an engine sound whose author asked for the credit on the car card, which then reads "Engine sound:
   * <engineSound> by <author>, <url>"
   */
  soundCredit?: { author: string; url: string; engineSound?: string };
  /** Where its 3D body comes from, when the credit names someone else (its modder); absent: the credit */
  modelSource?: CarCredit;
  /** The vehicle model that drives it */
  physics: VehicleModelId;
  /**
   * The car's year: the season it raced in, or the model year of a road car. The menus group a class's cars by it,
   * newest first. For an F1 car it also sets the overtaking aids (`carOvertakingRules`): 2026 on, Straight Mode in
   * every DRS zone plus Overtake Mode; 2011 to 2025, rear-flap DRS by the 1 s rule; before 2011, no DRS. Other
   * classes never get them, whatever their year.
   */
  year: number;
  /** A ported GLB on the generic rig (`ported-car-model.ts`); absent: the vehicle model's own car */
  modelUrl?: string;
  /**
   * The plan of its body at barrier height when the body is not its vehicle model's own (`ChassisData.bodyPlan`, as
   * `scripts/cars/measure-car-plans.ts` prints it): the barriers meet this car's outline, not the other's
   */
  bodyPlan?: readonly (readonly [number, number])[];
  /** The liveries a player can pick for it (the first is the one its GLB is painted in); absent: its factory paint */
  skins?: readonly CarSkin[];
  sound: CarSoundSource;
  /**
   * A car still being built or not yet driven: left out of every picker and list, and reached only by its
   * link (`?car=<id>`) in a copy that has its files. Absent: listed
   */
  preview?: boolean;
  /** The mod package it comes from; absent for the game's own cars */
  mod?: ModOrigin;
  /** Its picture in the car browser, when not where `carThumbUrl` looks (a mod car's, in its package) */
  thumbUrl?: string;
  /**
   * Its own physics, when not its vehicle model's (a mod car's physics file, mods/mod-physics.ts): the car simulation
   * runs this profile, and everything else (garage, AI, HUD) is `physics`'s
   */
  simProfile?: CarSimProfile;
}

export const CAR_CLASSES: readonly CarClass[] = [
  { id: "f1", get title() { return t("game.carClass.f1"); }, get sub() { return t("game.carClass.f1Detail"); }, color: "#CCFF00" },
  { id: "gt3", title: "GT3", get sub() { return t("game.carClass.gt3Detail"); }, color: "#00E5FF" },
  { id: "proto", get title() { return t("game.carClass.proto"); }, get sub() { return t("game.carClass.protoDetail"); }, color: "#B388FF" },
  { id: "classic", get title() { return t("game.carClass.classic"); }, get sub() { return t("game.carClass.classicDetail"); }, color: "#FFD23F" },
  { id: "road", get title() { return t("game.carClass.road"); }, get sub() { return t("game.carClass.roadDetail"); }, color: "#FF8A3D" },
];

/** GT, prototype and classic racing tyre sidewall packs (gt-tyre-sidewall.ts, CREDITS.md) */
const SAGATRON_GT_TYRES = { author: "sagatron918", url: "https://www.paypal.me/SagarNaikB" };

/** Every car the game knows, whether or not this copy has its files (`hosted-content.ts`) */
const BUILT_IN_CARS: readonly CarDefinition[] = [
  {
    id: "lc26",
    classId: "f1",
    title: "LC26 Prototype",
    sub: "2026 model · active aero",
    badge: "PROTO 26",
    quality: "own",
    credit: QVIST_F1_2026,
    tyreCredit: { author: "Purple Sector", url: "https://www.patreon.com/cw/PurpleSector" },
    // gallagheri's Red Bull Ford F1 26 engine sound plays where the hosted files are listed (F1_2026_SOUND); a plain
    // copy plays the bank in public/cars/f12026/audio/ (CREDITS.md)
    ...(HOSTED_CONTENT
      ? {
          soundCredit: {
            author: "gallagheri",
            url: "https://www.overtake.gg/downloads/red-bull-ford-engine-sound-mod-f1-26.88478/",
            engineSound: "Red Bull Ford [F1 26]",
          },
        }
      : {}),
    physics: "lc26",
    year: 2026,
    sound: F1_2026_SOUND,
  },
  {
    id: "lc25",
    classId: "f1",
    title: "LC25 Prototype",
    sub: "2025 model · MGU-H · rear DRS",
    badge: "PROTO 25",
    quality: "own",
    credit: SHUNQI_F1_2025,
    tyreCredit: { author: "Purple Sector", url: "https://www.patreon.com/cw/PurpleSector" },
    // hahmad's Red Bull RB21 (Honda RBPT) sound plays where the hosted files are listed (LC25_SOUND); a plain copy
    // plays the project's own (CREDITS.md)
    ...(HOSTED_CONTENT
      ? {
          soundCredit: {
            author: "hahmad",
            url: "https://www.overtake.gg/members/hahmad.2388716/",
            engineSound: "RB21 (Honda RBPT)",
          },
        }
      : {}),
    physics: "lc25",
    year: 2025,
    sound: LC25_SOUND,
  },
  {
    // The 2007 grid under one entry: each driver's livery brings their team's car (`CarSkin.modelUrl`), all eleven on
    // the one physics the mod gives every team
    id: "f1-2007",
    classId: "f1",
    title: "F1 2007",
    sub: "2007 season · 2.4 L V8 · all eleven teams",
    badge: "F1 07",
    quality: "own",
    credit: CIMMERIAN_ITER_F1_2007,
    physics: "f1-2007",
    year: 2007,
    // The champions' Ferrari F2007; the other teams' cars come with their drivers' liveries
    modelUrl: f12007BodyUrl("ferrari"),
    skins: F1_2007_SKINS,
    sound: F12007_SOUND,
  },
  {
    id: "amg-gt3",
    classId: "gt3",
    title: "Mercedes-AMG GT3 Evo",
    sub: "GT3 Evo · 6.2L V8 · Multi-stage ABS / TC",
    badge: "GT3 EVO",
    quality: "own",
    credit: {
      title: "Mercedes-AMG GT3",
      author: "Vecarz",
      url: "https://sketchfab.com/3d-models/mercedes-amg-gt3-wwwvecarzcom-6a3f7e3455064721b74b7f0b66427a07",
      ...CC_BY_NC_SA,
      note: "In the Red Bull Racing livery of toddeppe's and VTX's versions of it.",
    },
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "amg-gt3",
    // The model's title gives no year: the Evo's homologation year
    year: 2020,
    modelUrl: "/cars/amg-gt3-evo/model/amg-gt3-evo.glb",
    skins: AMG_GT3_SKINS,
    sound: AMG_GT3_SOUND,
  },


  {
    id: "bmw-m4-gt3",
    classId: "gt3",
    title: "BMW M4 GT3 Evo",
    sub: "G82 GT3 Evo · AMG GT3 physics · ABS / TC",
    badge: "M4 GT3",
    quality: "shared",
    credit: {
      title: "2025 BMW M4 GT3 EVO G82",
      author: "Ddiaz Design",
      url: "https://sketchfab.com/3d-models/2025-bmw-m4-gt3-evo-g82-113f83dd87064697a5ec2511d280b9d5",
      ...CC_BY_NC_SA,
    },
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "amg-gt3",
    year: 2025,
    modelUrl: "/cars/bmw-m4-gt3/model/bmw-m4-gt3.glb",
    skins: BMW_M4_GT3_SKINS,
    // 28 cm longer than the AMG's, its tail 18 cm further back
    bodyPlan: [[0.0, 2.32], [0.61, 2.24], [0.94, 2.01], [1.02, 1.84], [1.02, 0.8], [1.02, -1.83], [0.87, -2.27], [0.61, -2.46], [0.48, -2.52], [0.0, -2.52]],
    sound: BMW_M4_GT3_SOUND,
  },
  {
    id: "bmw-m6-gt3",
    classId: "gt3",
    title: "BMW M6 GT3",
    sub: "2016 · 4.4 L twin-turbo V8 · ABS / TC",
    badge: "M6 GT3",
    quality: "own",
    // vityaz's Assetto Corsa car (GTPlanet, "BMW M6 GT3 2016"), model, liveries, sound and physics, used with the
    // author's permission; the credit links vityaz's Boosty, as asked (CREDITS.md)
    credit: {
      title: "BMW M6 GT3 2016",
      author: "vityaz",
      url: "https://boosty.to/9nepe/donate",
      note: "Made by Bonny and vityaz, as the mod credits them.",
      license: "Used with the author's permission",
      licenseUrl: "https://boosty.to/9nepe/donate",
    },
    physics: "bmw-m6-gt3",
    year: 2016,
    modelUrl: "/cars/bmw-m6-gt3/model/bmw-m6-gt3.glb",
    skins: BMW_M6_GT3_SKINS,
    sound: BMW_M6_GT3_SOUND,
  },
  {
    id: "lc-gt3",
    classId: "gt3",
    title: "LC-GT3",
    sub: "GT3 · 5.4 L V8 · front-engine, rear-wheel drive",
    badge: "LC-GT3",
    quality: "own",
    // LibreCorsa's own design, body and sound made for the game (docs/cars/lc-gt3.md)
    credit: {
      title: "LC-GT3",
      author: "LibreCorsa",
      url: "https://github.com/librecorsa/librecorsa",
      license: "AGPL-3.0",
      licenseUrl: "https://github.com/librecorsa/librecorsa/blob/main/LICENSE",
    },
    physics: "lc-gt3",
    year: 2026,
    modelUrl: "/cars/lc-gt3/model/lc-gt3.glb",
    skins: LC_GT3_SKINS,
    sound: LC_GT3_SOUND,
    // Until its body, sound and liveries are in: reached only by ?car=lc-gt3
    preview: true,
  },
  {
    id: "mtr-496r",
    classId: "proto",
    title: "MTRacing 496R",
    sub: "2025 · 4.0 L V8 · rear-wheel drive",
    badge: "496R",
    quality: "own",
    // munyuturbo's own Assetto Corsa car, model, physics and sound, used with their permission (CREDITS.md)
    credit: {
      title: "MTRacing 496R",
      author: "munyuturbo",
      url: "https://www.overtake.gg/members/munyuturbo.1202939/",
      license: "Used with the author's permission",
      licenseUrl: "https://www.overtake.gg/members/munyuturbo.1202939/",
    },
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "mtr-496r",
    year: 2025,
    modelUrl: "/cars/mtr-496r/model/mtr-496r.glb",
    skins: MTR_496R_SKINS,
    sound: MTR_496R_SOUND,
  },
  {
    id: "zonda-c12r",
    classId: "proto",
    title: "Pagani Zonda C12R",
    // The data names no displacement [spec ui_car.json, engine.ini], so the card doesn't either
    sub: "2000 · V12 · rear-wheel drive",
    badge: "C12R",
    quality: "own",
    // Exzzeria's Assetto Corsa car, model, liveries, sound and physics, used with the author's permission (CREDITS.md)
    credit: {
      title: "Pagani Zonda C12R",
      author: "Exzzeria",
      url: "https://www.overtake.gg/downloads/pagani-zonda-c12r-hyper-car-silhouette-championship.87301/",
      authorUrl: "https://www.overtake.gg/members/e-x-z-z-e-r-i-a.5856289/",
      license: "Used with the author's permission",
      licenseUrl: "https://www.overtake.gg/downloads/pagani-zonda-c12r-hyper-car-silhouette-championship.87301/",
    },
    physics: "zonda-c12r",
    year: 2000,
    modelUrl: "/cars/zonda-c12r/model/zonda-c12r.glb",
    skins: ZONDA_C12R_SKINS,
    sound: ZONDA_C12R_SOUND,
  },
  {
    id: "lc-lmdh",
    classId: "proto",
    title: "LC-LMDH",
    sub: "LMDh prototype · twin-turbo V8 hybrid · rear-wheel drive",
    badge: "LC-LMDH",
    quality: "own",
    credit: {
      title: "LMDh prototype (3D model)",
      author: "kilianhoffmann13",
      url: "https://sketchfab.com/models/d786aa263a804254aa92543dda11dba0",
      note: "Cut to the simulator's budget, its marks removed and repainted",
      ...CC_BY,
    },
    tyreCredit: SAGATRON_GT_TYRES,
    // Its engine sound (on librecorsa.org only) was given to LibreCorsa by its author, credited as they asked (CREDITS.md)
    ...(HOSTED_CONTENT
      ? { soundCredit: { author: "bimbalanch", url: "https://ko-fi.com/bimbalanch", engineSound: "Engine Lab" } }
      : {}),
    physics: "lc-lmdh",
    year: 2026,
    modelUrl: "/cars/lc-lmdh/model/lc-lmdh.glb",
    skins: LC_LMDH_SKINS,
    sound: LC_LMDH_SOUND,
  },
  {
    id: "liana",
    classId: "road",
    title: "Suzuki Liana 1.6",
    sub: "2002 · 1.6 L four · front-wheel drive",
    badge: "LIANA",
    quality: "own",
    // The credit shown is alekabul, for the physics: he gave permission for them and says the model isn't his
    // (CREDITS.md has where the model comes from)
    credit: {
      label: "Physics by",
      title: "Physics reworked for Top Gear Liana 1.6 GLX",
      author: "alekabul",
      url: "https://www.overtake.gg/downloads/physics-reworked-for-top-gear-liana-1-6-glx.28636/",
      authorUrl: "https://www.overtake.gg/members/alekabul.294399/",
      note: "The physics are alekabul's, used with his permission. The 3D model isn't his: it comes from a 2015 conversion that doesn't name its author.",
      license: "Used with the author's permission",
      licenseUrl: "https://www.overtake.gg/downloads/physics-reworked-for-top-gear-liana-1-6-glx.28636/",
    },
    physics: "liana",
    year: 2002,
    modelUrl: "/cars/liana/model/liana.glb",
    skins: LIANA_SKINS,
    sound: SUZUKI_LIANA_SOUND,
  },
  {
    id: "nissan-r33-jgtc",
    classId: "classic",
    title: "Nissan Skyline GT-R R33 JGTC",
    sub: "1998 GT500 · twin-turbo six · rear-wheel drive",
    badge: "R33 GT500",
    quality: "own",
    credit: gregSt("Nissan Skyline BCNR33 JGTC 1998", "https://www.gtplanet.net/forum/downloads/nissan-skyline-bcnr33-jgtc-1998.7199/"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "nissan-r33-jgtc",
    year: 1998,
    modelUrl: "/cars/nissan-r33-jgtc/model/nissan-r33-jgtc.glb",
    skins: NISSAN_R33_SKINS,
    sound: NISSAN_R33_SOUND,
  },
  {
    id: "nissan-r32-jtcc",
    classId: "classic",
    title: "Nissan Skyline GT-R R32 JTCC",
    sub: "1993 Group A · twin-turbo six · four-wheel drive",
    badge: "R32 GR.A",
    quality: "own",
    credit: gregSt("Nissan R32 JTCC (Base 5)", "https://www.gtplanet.net/forum/downloads/nissan-r32-jtcc-base-5.6522/"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "nissan-r32-jtcc",
    year: 1993,
    modelUrl: "/cars/nissan-r32-jtcc/model/nissan-r32-jtcc.glb",
    skins: NISSAN_R32_SKINS,
    sound: NISSAN_R32_SOUND,
  },
  {
    id: "bmw-m1-procar",
    classId: "classic",
    title: "BMW M1 Procar",
    sub: "1979 Procar · 3.5 L straight six · rear-wheel drive",
    badge: "M1 PROCAR",
    quality: "own",
    credit: pfalzdriver("BMW M1 Procar 1979", "https://www.gtplanet.net/forum/downloads/bmw-m1-procar-1979.7616/"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "bmw-m1-procar",
    year: 1979,
    modelUrl: "/cars/bmw-m1-procar/model/bmw-m1-procar.glb",
    skins: BMW_M1_PROCAR_SKINS,
    sound: BMW_M1_PROCAR_SOUND,
  },
  {
    id: "vw-scirocco-gtx",
    classId: "road",
    title: "Volkswagen Scirocco GTX 16V",
    sub: "1985 · 1.8 L 16-valve four · front-wheel drive",
    badge: "SCIROCCO",
    quality: "own",
    credit: pfalzdriver("Volkswagen Scirocco GTX 16V", "https://www.gtplanet.net/forum/downloads/volkswagen-scirocco-gtx-16v.6763/"),
    physics: "vw-scirocco-gtx",
    year: 1985,
    modelUrl: "/cars/vw-scirocco-gtx/model/vw-scirocco-gtx.glb",
    skins: VW_SCIROCCO_SKINS,
    sound: VW_SCIROCCO_SOUND,
  },
  {
    id: "chaparral-2d",
    classId: "classic",
    title: "Chaparral 2D",
    sub: "1966 · 5.4 L V8 · two speeds on a torque converter",
    badge: "2D 1966",
    quality: "own",
    credit: npanic("1966-1967 Chaparral 2D"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "chaparral-2d",
    year: 1966,
    modelUrl: "/cars/chaparral-2d/model/chaparral-2d.glb",
    skins: CHAPARRAL_2D_SKINS,
    sound: CHAPARRAL_2D_SOUND,
  },
  {
    id: "chaparral-2d-67",
    classId: "classic",
    title: "Chaparral 2D 427",
    sub: "1967 · 7.0 L V8 · three speeds on a torque converter",
    badge: "2D 1967",
    quality: "own",
    credit: npanic("1966-1967 Chaparral 2D"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "chaparral-2d-67",
    year: 1967,
    modelUrl: "/cars/chaparral-2d-67/model/chaparral-2d-67.glb",
    skins: CHAPARRAL_2D_67_SKINS,
    sound: CHAPARRAL_2D_67_SOUND,
  },
  {
    id: "porsche-934-rsr",
    classId: "classic",
    title: "Porsche 934 Turbo RSR",
    sub: "1976 Group 4 · 3.0 L turbo flat six · rear-wheel drive",
    badge: "934 RSR",
    quality: "own",
    // The car's GTPlanet page is gone; the mod links its author's channel
    credit: pfalzdriver("Porsche 934 Turbo RSR", "https://www.youtube.com/@Pfalzdriver"),
    tyreCredit: SAGATRON_GT_TYRES,
    physics: "porsche-934-rsr",
    year: 1976,
    modelUrl: "/cars/porsche-934-rsr/model/porsche-934-rsr.glb",
    skins: PORSCHE_934_RSR_SKINS,
    sound: PORSCHE_934_RSR_SOUND,
  },
  // A preview, reached only by its link (`?car=ka100`): no class of its own yet, no online board (lap-types.ts
  // OFF_BOARD_VEHICLES), no liveries (its body's licence allows no changes to it), and the Liana's engine sound as a
  // stand-in
  {
    id: "ka100",
    classId: "road",
    title: "KA100 Kart",
    sub: "Senior sprint kart · 100 cc two-stroke · centrifugal clutch",
    badge: "KA100",
    quality: "own",
    credit: {
      label: "Physics by",
      title: "KA100 kart physics",
      author: "ohyeah2389",
      url: "https://github.com/ohyeah2389/Modular-Kart",
      authorUrl: "https://github.com/ohyeah2389",
      note: "Physics from ohyeah2389's KA100 data (CC BY-NC-SA 4.0), mapped onto this game's vehicle model, with its own figures for the frame's stiffness, the tyres' damping and the brakes. Body: GRIP420's Go Kart (CC BY-NC-ND 4.0), converted to the game's car format. Driver: Cimmerian Iter's, from the F1 2007 mod, sat up for a kart. Sound: a placeholder, from Alpadev's Sodi RT10 kart.",
      ...CC_BY_NC_SA,
    },
    modelSource: {
      title: "Go Kart",
      author: "GRIP420",
      url: "https://sketchfab.com/3d-models/go-kart-db54b705c0e546229fb43c55d7e7ad3f",
      license: "CC BY-NC-ND 4.0",
      licenseUrl: "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    },
    physics: "ka100",
    year: 2026,
    modelUrl: "/cars/ka100/model/ka100.glb",
    sound: KA100_KART_SOUND,
    preview: true,
  },
];

/**
 * Open cars outside the open-wheel class, with no screen or cabin around the driver: the rain falls on them and
 * nothing is wiped (render/rain-fx.ts, render/windscreen-water.ts)
 */
export const OPEN_CAR_IDS: ReadonlySet<string> = new Set(["ka100"]);

/** The game's own car ids, whether or not this copy lists them: what a mod package's liveries and cars may name */
export const BUILT_IN_CAR_IDS: ReadonlySet<string> = new Set(BUILT_IN_CARS.map((c) => c.id));

/** Every car the game knows: its own, then those of the installed mod packages (refilled by `registerModCars`) */
const ALL_CARS: CarDefinition[] = [...BUILT_IN_CARS];

/** The cars this copy can drive: all of them on librecorsa.org, the LC26 and LC25 in `npm run dev`, and mod cars */
const KNOWN_CARS: CarDefinition[] = ALL_CARS.filter((c) => c.mod || carListed(c.id));

/** The cars this copy lists: the ones it can drive, less the previews (`CarDefinition.preview`) */
export const CARS: readonly CarDefinition[] = KNOWN_CARS.filter((c) => !c.preview);

const BY_ID = new Map<string, CarDefinition>(KNOWN_CARS.map((c) => [c.id, c]));

function refill<T>(target: T[], items: readonly T[]): void {
  target.length = 0;
  target.push(...items);
}

/**
 * Makes `modCars` the mod cars every list and lookup offers, after the game's own, and adds `modSkins` (by car id) to
 * the liveries of the game's cars they are for, in place of any registered before. The exported arrays are refilled,
 * so modules that imported them see the change. Call before the menus mount (mods/mod-loader.ts does). A mod car
 * whose id the game already has is skipped: a package never stands in for one of the game's own cars.
 */
export function registerModCars(modCars: readonly CarDefinition[], modSkins: ReadonlyMap<string, readonly CarSkin[]> = new Map()): void {
  const withSkins = BUILT_IN_CARS.map((c) => {
    const extra = modSkins.get(c.id);
    // A car with no liveries of its own wears its factory paint: a mod livery joins after it, never in its place
    return extra?.length && c.skins?.length ? { ...c, skins: [...c.skins, ...extra] } : c;
  });
  const added = modCars.filter((c) => c.mod && !BUILT_IN_CAR_IDS.has(c.id));
  refill(ALL_CARS, [...withSkins, ...added]);
  refill(KNOWN_CARS, ALL_CARS.filter((c) => c.mod || carListed(c.id)));
  refill(CARS as CarDefinition[], KNOWN_CARS.filter((c) => !c.preview));
  BY_ID.clear();
  for (const c of KNOWN_CARS) BY_ID.set(c.id, c);
  REGISTRY_ORDER.clear();
  KNOWN_CARS.forEach((c, i) => REGISTRY_ORDER.set(c.id, i));
}

export const isCarId = (value: unknown): value is CarId => typeof value === "string" && BY_ID.has(value);

/** Cars folded into another: a saved choice or a `?car=` link to one opens the car that took its place */
const FOLDED_CAR_IDS: Readonly<Record<string, CarId>> = {
  "amg-gt3-evo": "amg-gt3",
  // The 2026 Prototype's id before it was renamed
  vf26: "lc26", // keep-old-id
};

/** A car id from a save or a link, followed to the car that took its place; null when it names no car here */
export const resolveCarId = (value: unknown): CarId | null => {
  const id = typeof value === "string" ? (FOLDED_CAR_IDS[value] ?? value) : value;
  return isCarId(id) ? id : null;
};

/** Looks up a car across the full registry even when hosted cars are hidden in a local build */
export const anyCarById = (id: CarId): CarDefinition | undefined => ALL_CARS.find((c) => c.id === id);

export const carById = (id: CarId): CarDefinition => {
  const car = BY_ID.get(id);
  if (car) return car;
  // Typed ids make this a stale save or a removed car; say so rather than quietly driving another one. A copy that lists
  // no car (a clone without the hosted content) has none to offer: the registry's own entry, data only
  const fallback = CARS[0] ?? ALL_CARS.find((c) => c.id === id) ?? ALL_CARS[0];
  console.warn(`Unknown car "${id}", using ${fallback.id}`);
  return fallback;
};

export const carQualityMeta = (car: Pick<CarDefinition, "quality">): CarQualityMeta => CAR_QUALITY_META[car.quality];

export const carClass = (id: CarClassId): CarClass => CAR_CLASSES.find((c) => c.id === id) ?? CAR_CLASSES[0];

/** A car's class and year, as its chip reads: "F1 · 2018", "Road cars · 2002" */
export const carClassYear = (car: Pick<CarDefinition, "classId" | "year">): string =>
  `${carClass(car.classId).title} · ${car.year}`;

/**
 * The overtaking aids a car races with: an F1 car's by its year (`overtakingRulesForSeason`), none for any other
 * class (absent: its vehicle model keeps its flaps shut, as a GT3 or road car always has).
 */
export const carOvertakingRules = (car: Pick<CarDefinition, "classId" | "year">): OvertakingRules | undefined =>
  car.classId === "f1" ? overtakingRulesForSeason(car.year) : undefined;

const CLASS_ORDER = new Map<CarClassId, number>(CAR_CLASSES.map((k, i) => [k.id, i]));
const REGISTRY_ORDER = new Map<CarId, number>(KNOWN_CARS.map((c, i) => [c.id, i]));


/** The menus' order: by class, then newest first, then as listed here */
export const compareCarsByClassAndYear = (a: CarDefinition, b: CarDefinition): number =>
  (CLASS_ORDER.get(a.classId) ?? 0) - (CLASS_ORDER.get(b.classId) ?? 0) ||
  b.year - a.year ||
  (REGISTRY_ORDER.get(a.id) ?? 0) - (REGISTRY_ORDER.get(b.id) ?? 0);

/**
 * Whether the livery picker repaints this car. Ported cars (`modelUrl`) keep the paint their GLB was authored
 * with; the menus show "Factory livery" for them instead of the swatches.
 */
export const carTakesLivery = (id: CarId): boolean => !carById(id).modelUrl;

const carThumbDir = (id: CarId): string => {
  if (id === "lc26") return "/lc26";
  // A mod car's pictures sit beside its model in its package
  const car = carById(id);
  if (car.mod && car.modelUrl) return car.modelUrl.slice(0, car.modelUrl.lastIndexOf("/"));
  // Beside the car's model, so a car that took over another's body shows that body's picture
  const modelDir = carById(id).modelUrl?.match(/^(\/cars\/[^/]+)\/model\//)?.[1];
  return modelDir ?? `/cars/${id}`;
};

/**
 * The car browser's picture of a car (`npm run car-thumbs` renders them): beside a hosted car's files, so it goes up to
 * R2 with them (`npm run upload-hosted`), in the folder of the car's model. A copy without the file shows the card
 * without a picture.
 */
export const carThumbUrl = (id: CarId): string => carById(id).thumbUrl ?? `${carThumbDir(id)}/thumb.webp`;

/** Picture of a car wearing a specific procedural livery (`npm run car-thumbs`), beside its default thumb */
export const carLiveryThumbUrl = (id: CarId, liveryId: string): string => `${carThumbDir(id)}/thumbs/${liveryId}.webp`;

/**
 * Picture of a ported car wearing a specific mod skin (`npm run car-thumbs`), beside its default thumb; a mod
 * package's livery has its picture in its own folder (`thumb.webp`)
 */
export const carSkinThumbUrl = (id: CarId, skinId: string): string => {
  const car = carById(id);
  // A mod car's first livery is the paint its model is made in, with no folder: its picture is the car's own
  if (car.mod && car.skins?.[0]?.id === skinId) return carThumbUrl(id);
  const own = car.skins?.find((s) => s.id === skinId)?.baseUrl;
  return own ? `${own}/thumb.webp` : `${carThumbDir(id)}/thumbs/${skinId}.webp`;
};

/** A car's skin by id, its first (the GLB's own paint) when the id is unknown or absent; null for a car without skins */
export const carSkin = (id: CarId, skinId: string | null | undefined): CarSkin | null => {
  const skins = carById(id).skins;
  if (!skins?.length) return null;
  return skins.find((s) => s.id === skinId) ?? skins[0];
};

/** Where a skin's files are: beside the car's model, so they go up to R2 with it */
export const carSkinBaseUrl = (id: CarId, skinId: string): string => `/cars/${id}/skins/${skinId}`;

/**
 * Resolves a car's selected `CarSkin` into the `PortedSkin` consumed by `createPortedCarRig`:
 * - Procedural skins (including procedural defaults such as BMW's `#33 Verstappen Racing`) return `{ baseUrl: "", procedural }`
 * - Skins marked `useModelPaint` (or traditional mod `skins[0]` without `procedural`) return `null` to keep the GLB's own paint
 * - File-based mod skins return their hosted folder URL, file list and optional part variant
 */
export function portedSkinFor(id: CarId, skin: CarSkin | null | undefined): PortedSkin | null {
  if (!skin) return null;
  if (skin.atlas) return { baseUrl: "", atlas: skin.atlas, finish: skin.finish, variant: skin.variant };
  if (skin.procedural) return { baseUrl: "", procedural: skin.procedural, variant: skin.variant };
  // Another body's own paint: that body, no livery files over it
  if (skin.modelUrl && skin.useModelPaint) return { baseUrl: "", files: [], variant: skin.variant, modelUrl: skin.modelUrl };
  if (skin.useModelPaint) return null;
  const skins = anyCarById(id)?.skins;
  if (!skins?.length || skin.id === skins[0].id) return null;
  return {
    baseUrl: skin.baseUrl ?? carSkinBaseUrl(id, skin.id),
    files: skin.files,
    variant: skin.variant,
    modelUrl: skin.modelUrl,
  };
}

/** Rich CSS gradient swatch background for a car's skin picker (supports 2-colour mod skins and 3-colour GT3 skins) */
export function carSkinSwatchBackground(skin: Pick<CarSkin, "swatch">): string {
  const s = skin.swatch;
  if (s.length === 3) {
    return `linear-gradient(130deg, ${s[0]} 0 52%, ${s[2]} 52% 64%, ${s[1]} 64% 100%)`;
  }
  return `linear-gradient(135deg, ${s[0]} 0 60%, ${s[1]} 60% 100%)`;
}

/** Shown in place of the livery swatches for a car that keeps its own paint */
export const FACTORY_LIVERY_NOTE = "Factory livery: this car keeps its original paint.";

/** The classes that have cars, in picker order */
export const carClassesInUse = (): CarClass[] => CAR_CLASSES.filter((k) => CARS.some((c) => c.classId === k.id));

/** A class's cars in registry order */
export const carsInClass = (id: CarClassId): CarDefinition[] => CARS.filter((c) => c.classId === id);

/** The listed cars an online room's class rule lets in, in list order ("any": every listed car) */
export const carsForClassRule = (rule: CarClassRule): CarDefinition[] => (rule === "any" ? [...CARS] : carsInClass(rule));

/** Their vehicle models, each once (two cars can share one), in list order: what a guest switches to */
export const listedVehiclesForClassRule = (rule: CarClassRule): VehicleModelId[] => [
  ...new Set(carsForClassRule(rule).map((c) => c.physics)),
];

/** A class's cars by year, newest first (registry order within a year), for the year headings in the menus */
export const carsByYear = (id: CarClassId): { year: number; cars: CarDefinition[] }[] => {
  const groups = new Map<number, CarDefinition[]>();
  for (const car of carsInClass(id)) groups.set(car.year, [...(groups.get(car.year) ?? []), car]);
  return [...groups.entries()].sort(([a], [b]) => b - a).map(([year, cars]) => ({ year, cars }));
};

/**
 * The first car of a vehicle model whether or not this copy lists it: an online board holds laps of cars another copy
 * lists (a clone without the hosted files sees the GT3's laps too). Never a mod car. Undefined for a model with no car
 * of its own.
 */
export const anyCarForVehicle = (vehicle: VehicleModelId): CarDefinition | undefined => ALL_CARS.find((c) => c.physics === vehicle && !c.mod);

/**
 * The car that stands for a vehicle model (its first car), e.g. for a leaderboard entry or a class rule. A mod car never
 * does: a race or a board that names the model gets one of the game's own cars
 */
export const carForVehicle = (vehicle: VehicleModelId): CarDefinition =>
  KNOWN_CARS.find((c) => c.physics === vehicle && !c.mod) ?? CARS[0] ?? anyCarForVehicle(vehicle) ?? ALL_CARS[0];
