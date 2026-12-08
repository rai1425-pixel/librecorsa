/**
 * An Assetto Corsa car mod (its folder: content/cars/<id>) as a mod package, in one command and with no setup for the
 * car: its body and liveries ported into the game's rig (scripts/cars/port_ac_car.py, its preset when the repository
 * has one, else an automatic one), its sound bank (scripts/audio/port_ac_bank.py, a config made from the bank's sample
 * names), and its physics as a patch on the base vehicle model its class, drivetrain, mass and power choose
 * (scripts/cars/ac-physics-patch.ts), driven headless before it is packaged. Kunos's own cars convert from the
 * player's copy of the game, always for personal use. A mod whose statements (ui_car.json's licence, the text files
 * beside the car, its skins' readmes; lib/licences.ts) don't let a converted copy be shared is packaged for its importer
 * alone: its credit's licence is "unknown", with the personal-use note, and no licence text goes in. Its statements go
 * in the package either way.
 */
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import { anyCarById, BUILT_IN_CAR_IDS, type BuiltInCarId } from '../../../src/lib/cars/car-registry';
import { VEHICLE_MODELS } from '../../../src/lib/cars/vehicle-models';
import type { ModCarClass, ModSkin } from '../../../src/lib/mods/mod-manifest';
import type { VehicleModelId } from '../../../src/types/f1';
import { carModelPath, findKn5, kn5IsPlain, kunosContent, kunosSound, readLicence, readUiCar } from '../../cars/ac-car-info';
import { acCarFacts, BASE_MODELS, chooseBaseModel, drivablePhysics, notCarriedLines, uiCarFacts, type AcPhysicsPatch } from '../../cars/ac-physics-patch';
import { ModData } from '../../lib/mod-data';
import { packageCar, type CarSkinSource } from '../lib/car-package';
import { importTarget, PACKAGE_USAGE, parseImportArgs, type Importer } from '../lib/importer';
import { carriedName, creditLicence, licenceTextFiles, mergeReadings, PERSONAL_USE_NOTE, statementFiles, type LicenceReading } from '../lib/licences';
import { localIdFrom, packageCredit } from '../lib/manifest-file';
import { report } from '../lib/package-check';
import { runPython } from '../lib/toolchain';

/** What port_ac_car.py --report writes */
interface PortReport {
  car: string;
  preset: { title?: string; paint?: string[]; windscreen?: string[] };
  detected: Record<string, unknown> | null;
  skin: string | null;
  extras: { wheelbaseM: number; tyreRadius: Record<string, number> };
  skins: { id: string; name: string; number: string; swatch: string[]; files?: string[]; folder?: string; variant?: string }[] | null;
  /** Skin folders past the game's 64 liveries a car, not baked */
  skinsLeftOut?: string[];
  /** Textures the model names that couldn't be read (drawn flat grey) */
  unreadableTextures?: string[];
  /** Memory ran out at the full texture sizes: the textures were made at half size */
  reducedTextures?: boolean;
}

/** A car takes 64 liveries in the game (mod-manifest.ts): the paint it is made in and 63 more */
export const MAX_LIVERIES = 64;

const DRIVE: Record<string, string> = { RWD: 'rear-wheel drive', FWD: 'front-wheel drive', AWD: 'four-wheel drive', AWD2: 'four-wheel drive' };

/**
 * The game's car whose engine sound a car borrows when it brings no bank of its own, or one that can't be ported. A
 * package names a game car for that (`{ "car": <id> }`), never a vehicle model: each base model's own car, except where
 * the engine is plainly another kind. An open-wheeler on the F1 model sounds as LC26's turbo V6 when it has a turbo, as
 * F1 2007's V8 when it revs past 12 000 rpm without one, and as the BMW M1 Procar's racing six below that (an older
 * single-seater); a turbocharged GT on the AMG's model as the BMW M4 GT3's twin-turbo six. The game plays the borrowed
 * bank on the car's own limiter
 */
const BASE_SOUND: Record<VehicleModelId, string> = {
  lc26: 'lc26',
  lc25: 'lc25',
  'f12026-car': 'lc26',
  'f1-2007': 'f1-2007',
  'amg-gt3': 'amg-gt3',
  'lc-gt3': 'lc-gt3',
  'bmw-m6-gt3': 'bmw-m6-gt3',
  liana: 'liana',
  'mtr-496r': 'mtr-496r',
  'zonda-c12r': 'zonda-c12r',
  'lc-lmdh': 'lc-lmdh',
  'nissan-r33-jgtc': 'nissan-r33-jgtc',
  'nissan-r32-jtcc': 'nissan-r32-jtcc',
  'bmw-m1-procar': 'bmw-m1-procar',
  'vw-scirocco-gtx': 'vw-scirocco-gtx',
  'chaparral-2d': 'chaparral-2d',
  'chaparral-2d-67': 'chaparral-2d-67',
  'porsche-934-rsr': 'porsche-934-rsr',
  // The bank the kart itself plays until it has its own
  ka100: 'liana',
};

export function soundCarFor(base: VehicleModelId, limiterRpm: number, turbo: boolean): string {
  let id = BASE_SOUND[base] ?? 'lc26';
  if (VEHICLE_MODELS[base]?.classId === 'f1' && base !== 'f1-2007' && limiterRpm > 0 && !turbo) id = limiterRpm >= 12000 ? 'f1-2007' : 'bmw-m1-procar';
  else if (base === 'amg-gt3' && turbo) id = 'bmw-m4-gt3';
  return BUILT_IN_CAR_IDS.has(id) ? id : 'lc26';
}

/** A game car's name, for the log */
export const carTitle = (id: string): string => anyCarById(id as BuiltInCarId)?.title ?? id;

/**
 * The car's FMOD banks (sfx/*.bank), the likeliest to hold its engine first: the one named for the folder, then one its
 * GUIDs.txt has events for, then the rest, largest first, a copy or a backup last. FMOD's string tables and the
 * `common` and `showroom` banks some mods carry hold no engine
 */
export function soundBanks(carDir: string, folder: string): string[] {
  const sfx = join(carDir, 'sfx');
  if (!existsSync(sfx) || !statSync(sfx).isDirectory()) return [];
  const names = readdirSync(sfx);
  const banks = names.filter((f) => /\.bank$/i.test(f) && !/\.strings\.bank$/i.test(f) && !/^(guids|common|showroom)\b/i.test(f) && statSync(join(sfx, f)).isFile());
  const guids = names.find((f) => /^guids\.txt$/i.test(f));
  const evented = new Set(guids ? [...readFileSync(join(sfx, guids), 'latin1').matchAll(/event:\/cars\/([^/\s]+)\//gi)].map((m) => m[1].toLowerCase()) : []);
  const stem = (f: string) => f.replace(/\.bank$/i, '').toLowerCase();
  const rank = (f: string) => (stem(f) === folder.toLowerCase() ? 0 : evented.has(stem(f)) ? 1 : /backup|copy|копия|^_|\bold\b/i.test(f) ? 3 : 2);
  const size = (f: string) => statSync(join(sfx, f)).size;
  return banks.sort((a, b) => rank(a) - rank(b) || size(b) - size(a)).map((f) => join(sfx, f));
}

/**
 * One converter run, its failure said in a sentence: the reason the script wrote (`--failure`), else what the run's
 * error says. The command line itself goes in an indented detail line (the corpus survey reads it)
 */
function runStep(script: string, args: string[], packages: string[], work: string): void {
  const failure = join(work, `${basename(script)}.failure.txt`);
  rmSync(failure, { force: true });
  try {
    runPython(script, [...args, '--failure', failure], { withPackages: packages, requirements: null });
  } catch (err) {
    console.log(`      ${(err as Error).message.slice(0, 400)}`);
    const why = existsSync(failure) ? readFileSync(failure, 'utf8').trim() : '';
    throw new Error(why || (err as Error).message.split(':')[0]);
  }
}

/** A step's start, as the launcher's Mods panel reads it */
const step = (what: string) => console.log(`==> ${what}`);
const progress = (pct: number, what: string) => console.log(`progress: ${pct}% ${what}`);
const warn = (what: string) => console.log(`warning: ${what}`);

/** "a", "a and b", "a, b and c" */
const listed = (items: string[]) => (items.length > 1 ? `${items.slice(0, -1).join(', ')} and ${items.at(-1)}` : (items[0] ?? ''));

/**
 * Where lods.ini's LOD_0 leads when it is no model inside the car folder (`carModelPath`): a neighbouring car's folder
 * ("../vsfr-formularenault35_2014_mdf/vsfr-formularenault35_2014.kn5": a car's variants sharing one model), with the path
 * from the car folder ('/' between its folders) and whether the file is there; else why it isn't the model. Only the car's
 * own folder and those beside it are read: never a path out of the folder holding the cars (an absolute one, a drive,
 * '..' past it, a link out of it). As port_ac_car.py `lod0_elsewhere` reads it
 */
function lod0Elsewhere(carDir: string, name: string): { neighbour: string; path: string; found: boolean } | { why: string } {
  const raw = name.trim();
  const parts = raw.replace(/\\/g, '/').split('/');
  const outside = { why: `lods.ini names ${raw} for its model, outside the folder that holds the cars, where nothing is read` };
  if (!/\.kn5$/i.test(raw)) return { why: `lods.ini names ${raw} for its model, which isn't a model (.kn5)` };
  if (parts[0] === '' || /^[A-Za-z]:/.test(parts[0])) return outside;
  const rel = parts.filter((p) => p && p !== '.');
  const root = realpathSync(carDir);
  const cars = dirname(root);
  const full = resolve(root, ...rel);
  const into = relative(cars, full).split(sep);
  if (into[0] === '..' || into.length < 2 || !into[0] || /^[A-Za-z]:/.test(into[0])) return outside;
  if (into[0] === basename(root)) {
    // In the car's own folder: a link out of it, or not there
    return existsSync(full) ? outside : { why: `lods.ini names ${raw} for its model, and the folder doesn't have it` };
  }
  if (!existsSync(full) || !statSync(full).isFile()) return { neighbour: into[0], path: rel.join('/'), found: false };
  if (!realpathSync(full).startsWith(cars + sep)) return outside;
  return { neighbour: into[0], path: rel.join('/'), found: true };
}

/**
 * The car's main model, as `findKn5` finds it, and in the cases it passes over: a LOD_0 kept in a neighbouring car's
 * folder (`lod0Elsewhere`) is the model; a LOD_0 that isn't there (an incomplete install) or isn't read, the largest
 * model in the folder stands in for, with a warning. A path from the car folder; `note` a line for the log, `warning`
 * one for the import's warnings. Throws in plain words when there's no model to read
 */
export function carModel(carDir: string, lod0: string | undefined, parent?: string): { kn5: string; note?: string; warning?: string } {
  const named = lod0?.trim();
  const found = findKn5(carDir, named);
  if (!named || (found && (found === `${basename(carDir)}.kn5` || found === carModelPath(carDir, named)))) {
    if (!found) throw new Error(`${carDir}: no model (.kn5) in the folder, so the car's body can't be made`);
    return { kn5: found };
  }
  const there = lod0Elsewhere(carDir, named);
  if ('found' in there && there.found) {
    return { kn5: there.path, note: `its model is in the neighbouring car ${there.neighbour}'s folder, as lods.ini names it (${there.path})` };
  }
  // A version of another car (ui_car.json's `parent`, such as a season's livery set) that doesn't carry the model
  // lods.ini names: its parent's, by the same name, read with the same checks as a neighbour's
  if ('why' in there && parent && parent !== basename(carDir).toLowerCase() && !/[\\/]/.test(named)) {
    const theirs = lod0Elsewhere(carDir, `../${parent}/${named}`);
    if ('found' in theirs && theirs.found) {
      return { kn5: theirs.path, note: `its model is its parent car ${theirs.neighbour}'s (${named}): ui_car.json makes it a version of that car` };
    }
  }
  const why = 'why' in there ? there.why : `its model is kept in the neighbouring car ${there.neighbour}'s folder (lods.ini names ${named}), and that isn't installed`;
  if (!found) {
    throw new Error(
      'why' in there
        ? `${why}, nor any other model: the mod looks incomplete, so install it again with its .kn5 files`
        : `${why}: install ${there.neighbour} beside it, then import this car again`,
    );
  }
  return { kn5: found, warning: `${why}, so the body is made from ${found}, the largest model in the folder` };
}

/** A picture to make for the car browser (480 × 270 webp): a skin's preview filling it, or a badge inside it */
interface ThumbJob {
  src: string;
  out: string;
  fit: 'cover' | 'contain';
}

/**
 * The pictures made, in Python (scripts/cars/ac_car_thumbs.py, with Pillow): Node has no image library in the
 * launcher's converter. A picture that can't be read is left out
 */
function makeThumbs(jobs: ThumbJob[], work: string): void {
  if (!jobs.length) return;
  const list = join(work, 'thumbs.json');
  writeFileSync(list, JSON.stringify(jobs));
  runPython('scripts/cars/ac_car_thumbs.py', [list], { withPackages: ['pillow==13.0.0'], requirements: null });
}

/** A skin folder's picture (AC's `preview.jpg`, else its `livery.png`), whatever its case */
export function previewOf(carDir: string, folder: string | undefined, name: RegExp = /^preview\.(jpe?g|png)$/i): string | null {
  if (!folder) return null;
  const dir = join(carDir, 'skins', folder);
  if (!existsSync(dir) || !statSync(dir).isDirectory()) return null;
  const f = readdirSync(dir).find((n) => name.test(n));
  return f ? join(dir, f) : null;
}

/** A file in the car's ui/ folder (badge.png, logo.png …), whatever its case */
export function uiFile(carDir: string, name: RegExp): string | null {
  const dir = join(carDir, 'ui');
  if (!existsSync(dir) || !statSync(dir).isDirectory()) return null;
  const f = readdirSync(dir).find((n) => name.test(n));
  return f ? join(dir, f) : null;
}

/** Ids unique within the car, made from the skins' folder ids */
function skinIds(ids: string[]): string[] {
  const seen = new Set<string>();
  return ids.map((id) => {
    const base = localIdFrom(id);
    let out = base;
    for (let n = 2; seen.has(out); n++) out = `${base.slice(0, 16 - String(n).length - 1)}-${n}`;
    seen.add(out);
    return out;
  });
}

/**
 * A livery's name as the package's manifest takes it (80 UTF-16 units at most), cut between characters and ended with
 * a "…" when it is longer
 */
function liveryName(s: { number: string; name: string; folder?: string; id: string }): string {
  const full = (s.number ? `#${s.number} ` : '') + (s.name || s.folder || s.id);
  if (full.length <= 80) return full;
  let cut = '';
  for (const c of full) {
    if (cut.length + c.length > 79) break;
    cut += c;
  }
  return `${cut.trimEnd()}…`;
}

const swatchOf = (s: string[]): ModSkin['swatch'] => (s.length >= 2 ? [s[0], s[1]] : [s[0] ?? '#808080', s[0] ?? '#808080']);

const importer: Importer = {
  summary: 'an Assetto Corsa car mod (its content/cars/<car> folder): body, liveries, sound and physics',
  usage: `<car folder> [--base <model>] [--no-physics] [--skins all|<skin,skin,…>] [--id <car id>]
  --base <model>           the vehicle model it drives on (default: chosen by its class, drivetrain, mass and power):
                           ${BASE_MODELS.join(', ')}
  --no-physics             drive exactly as the base model, with none of the car's own physics
  --skins all|<list>       the liveries to package: all (the default) or skin folders, comma-separated, the first the
                           paint the model is made in
  --id <id>                the car's id in the package (default: made from its name)
${PACKAGE_USAGE}`,
  async run(argv) {
    const { values, positionals } = parseImportArgs(argv, {
      base: { type: 'string' },
      'no-physics': { type: 'boolean' },
      skins: { type: 'string' },
      id: { type: 'string' },
    });
    const carDir = positionals[0] && resolve(positionals[0]);
    if (!carDir || !existsSync(carDir) || !statSync(carDir).isDirectory()) throw new Error('name the car\'s folder (content/cars/<car> in Assetto Corsa)');
    step('Reading the car');
    const ui = readUiCar(carDir);
    const mod = new ModData(carDir);
    const lodFiles = mod.sections('lods.ini').map((s) => mod.text('lods.ini', s, 'FILE') ?? '').filter(Boolean);
    // Kunos's own cars convert from the player's own copy of Assetto Corsa, for that player alone: the package is always
    // for personal use (never shareable, so never in a catalogue), whatever the folder's files say
    const kunos = kunosContent(carDir, ui, lodFiles);
    if (kunos) console.log(`  Kunos Simulazioni's own car (${kunos}): converted from your copy of Assetto Corsa, for your own use only`);
    // A car whose data its author locked (Content Manager's or an extension's protection, or a data.acd with
    // another key) imports all the same: its own body, liveries and sound, driving as the base model it is matched to
    // (by its ui_car.json) with none of its own physics. Any other folder without car data is not a car
    if (!mod.present && !mod.locked) throw new Error(`${carDir}: ${mod.missing ?? 'no car data (data/ or data.acd with car.ini)'}`);
    const locked = !mod.present;
    if (locked) warn(`${mod.missing}. It drives as the base model it is matched to, with none of its own physics`);
    const model = carModel(carDir, mod.text('lods.ini', 'LOD_0', 'FILE'), ui.parent);
    const kn5 = model.kn5;
    if (!kn5IsPlain(join(carDir, kn5))) throw new Error(`refused: ${kn5} is encrypted, as some paid mods are (by the game's format or by an extension): it can't be read. An unencrypted copy from the mod's author would convert`);
    if (model.note) console.log(`  ${model.note}`);
    if (model.warning) warn(model.warning);
    if (values.base && !BASE_MODELS.includes(values.base as VehicleModelId)) throw new Error(`--base ${values.base}: the bases are ${BASE_MODELS.join(', ')}`);

    // The package: named for the author and the car, its credit with what the author allows
    const folder = basename(carDir);
    const name = ui.name ?? folder;
    const licence = readLicence(carDir, ui);
    const creditFor = (r: LicenceReading) => {
      const terms = kunos ? { license: 'unknown', licenseUrl: undefined, note: PERSONAL_USE_NOTE } : creditLicence(r);
      return packageCredit({ author: ui.author ?? (kunos ? 'Kunos Simulazioni' : undefined), url: ui.url, license: terms.license, licenseUrl: terms.licenseUrl, note: terms.note });
    };
    const credit = creditFor(licence.reading);
    const localId = localIdFrom(values.id ?? name);
    const { info, packageDir } = importTarget(values, { author: credit.author, name, credit, description: ui.description?.slice(0, 1000), folder: carDir });

    // Physics: the patch, checked as the game checks it, then driven
    const facts = locked ? uiCarFacts(ui) : acCarFacts(mod, ui);
    let physics: AcPhysicsPatch | null = null;
    let ownPhysicsFailed = false;
    let base = (values.base as VehicleModelId | undefined) ?? chooseBaseModel(facts).base;
    if (!values['no-physics'] && !locked) {
      step('Testing the physics');
      // The base chosen for it, and when its physics don't drive there, the next bases that suit it (none past one named
      // with --base)
      const fitted = await drivablePhysics(carDir, { base: values.base as VehicleModelId | undefined, ui, lap: true });
      physics = fitted.patch;
      const drive = fitted.drive;
      base = physics.base;
      console.log(`physics: on ${physics.base} (${physics.why}): ${physics.mapped.length} values from the car's data, ${physics.unmapped.length} not carried`);
      // What the patch leaves out, in a few kinds (each line once: a value two sections share is one line, not several)
      if (physics.unmapped.length) {
        console.log(`  not carried: ${physics.unmapped.length} of the car's values`);
        for (const line of new Set(notCarriedLines(physics))) console.log(`    ${line}`);
      }
      console.log(
        `  driven: 0–100 km/h ${drive.t100.toFixed(2)} s, ${drive.topKmh.toFixed(0)} km/h flat out (${drive.straightSlipDeg.toFixed(1)}° of slip), ` +
          (drive.brakeStopped ? `${drive.brakeFromKmh}→0 km/h in ${drive.brakeM.toFixed(0)} m (${drive.brakeG.toFixed(2)} g)` : `no stop from ${drive.brakeFromKmh} km/h`) +
          (drive.lap ? `; a RISE lap on the autopilot ${drive.lap.done ? `${drive.lap.lapS.toFixed(2)} s` : 'not finished'}` : ''),
      );
      if (drive.ok) for (const w of new Set(physics.warnings)) warn(w);
      else {
        const also = fitted.tried.map((t) => t.base).filter((b) => b !== physics?.base);
        // A base named with --base: the reason, and no package
        if (values.base)
          throw new Error(
            `its physics don't drive sanely on ${physics.base}: ${drive.problems.join('; ')}` +
              (also.length ? `. It was tried on ${listed(also)} as well, and drove on none of them` : '') +
              '. Try another --base, or --no-physics to drive as the base does',
          );
        // The last resort, every base it suits tried: the car (its body, liveries, sound and driver) on the base's own
        // physics, as a car whose physics are locked is. The words stay as they are: reports count these cars by them
        warn(
          `its own physics didn't drive sanely on any base tried (on ${physics.base} ${drive.problems.join('; ')}` +
            `${also.length ? `; on ${listed(also)} as well` : ''}), so it drives as ${physics.base} with none of its own physics`,
        );
        ownPhysicsFailed = true;
        physics = null;
      }
      progress(15, 'physics tested');
    } else console.log(`physics: none of its own${locked ? ' (locked by its author)' : ''}: it drives as ${base}${values.base ? '' : ` (${chooseBaseModel(facts).why})`}`);

    const work = mkdtempSync(join(tmpdir(), `ac-car-${localId}-`));
    // The converters' lines in order with these, when the output is piped (the launcher's log), and their files and
    // output in UTF-8 whatever the system's code page (a livery named in Cyrillic or Japanese), as the launcher runs them
    process.env.PYTHONUNBUFFERED = '1';
    process.env.PYTHONUTF8 = '1';
    try {
      // Body and liveries
      step('Converting the body and liveries');
      const glb = join(work, `${localId}.glb`);
      const skinsOut = join(work, 'skins');
      const reportPath = join(work, 'report.json');
      const only = values.skins && values.skins !== 'all' ? values.skins.split(',').map((s) => s.trim()).filter(Boolean) : null;
      try {
        runStep(
          'scripts/cars/port_ac_car.py',
          // The model checked above, named: the porter reads that one and no other
          [carDir, glb, '--kn5', kn5, '--skins-out', skinsOut, '--report', reportPath, '--max-skins', String(MAX_LIVERIES), ...(only ? ['--skin', only[0], '--skins-only', only.join(',')] : [])],
          ['numpy==2.4.3', 'pillow==13.0.0'],
          work,
        );
      } catch (err) {
        throw new Error(`the car's body couldn't be converted: ${(err as Error).message}`);
      }
      const port = JSON.parse(readFileSync(reportPath, 'utf8')) as PortReport;
      if (port.detected) console.log(`body: an automatic preset: ${JSON.stringify(port.detected)}`);
      else console.log(`body: the repository's preset "${port.car}"`);
      if (port.unreadableTextures?.length) warn(`${port.unreadableTextures.length} of the model's textures couldn't be read, so those parts are plain grey (${[...new Set(port.unreadableTextures)].slice(0, 2).join('; ')})`);
      if (port.reducedTextures) warn("the computer ran short of memory at the textures' full size, so they were made at half size: import the car again with less running beside it for the full size");
      progress(65, 'body and liveries converted');

      // Sound: its own bank in sfx/ (the first of its banks that names engine loops), ported by its sample names with
      // the built-in codec (no ffmpeg: the launcher has none to give); else a game car's sound
      step('Converting the engine sound');
      const limiter = mod.num('engine.ini', 'ENGINE_DATA', 'LIMITER');
      const idle = mod.num('engine.ini', 'ENGINE_DATA', 'MINIMUM');
      // A car without a limiter in its data revs to its base model's
      const topRpm = limiter > 0 ? limiter : VEHICLE_MODELS[base].limiterRpm;
      const borrowed = soundCarFor(base, limiter, facts.turbo);
      // A version of another car (ui_car.json's `parent`: a season's or a team's) with no bank of its own sounds as its
      // parent does: the parent's bank, from the parent's folder beside it, as its model may be
      const parentDir = ui.parent && /^[\w.-]+$/.test(ui.parent) && ui.parent.toLowerCase() !== folder.toLowerCase() ? join(dirname(carDir), ui.parent) : null;
      let soundFolder = folder;
      let banks = soundBanks(carDir, folder);
      if (!banks.length && parentDir && existsSync(parentDir) && statSync(parentDir).isDirectory()) {
        banks = soundBanks(parentDir, basename(parentDir));
        if (banks.length) {
          soundFolder = basename(parentDir);
          console.log(`  no sound bank in sfx/: its parent car ${soundFolder}'s, as ui_car.json makes it a version of that car`);
        }
      }
      const audio = join(work, 'audio');
      let sound: { dir: string; limiterRpm: number } | { car: string } = { car: borrowed };
      const kunosBank = kunosSound(soundFolder === folder ? carDir : join(dirname(carDir), soundFolder));
      if (kunosBank) console.log(`  ${kunosBank}: its own bank is converted all the same`);
      if (banks.length) {
        mkdirSync(audio, { recursive: true });
        try {
          runStep(
            'scripts/audio/port_ac_bank.py',
            ['--auto', ...banks, '--out', audio, '--limiter', String(topRpm), '--idle', String(idle > 0 ? idle : 1000), '--boost', String(facts.turbo ? 1 : 0), '--source', `${name} (${soundFolder}/sfx)`, '--ffmpeg', 'none'],
            ['numpy==2.4.3', 'scipy==1.18.1', 'fsb5==1.0', 'soundfile==0.14.0'],
            work,
          );
          sound = { dir: audio, limiterRpm: topRpm };
          console.log(`sound: its own, from ${soundFolder}/sfx`);
        } catch (err) {
          warn(`its own engine sound couldn't be converted (${(err as Error).message}), so it uses the ${carTitle(borrowed)}'s sound from the game`);
        }
      } else warn(`it brings no sound bank of its own (sfx/ has none), so it uses the ${carTitle(borrowed)}'s sound from the game`);
      progress(85, 'engine sound converted');

      // Pictures: the car's from its first livery's preview (else another livery's, its badge or its logo), each
      // livery's from its own preview (else its livery.png). The livery the model is painted in first (an automatic
      // preset's export lists it first; a preset's, by name)
      step('Making the pictures');
      const listing = [...(port.skins ?? [])].sort((a, b) => Number((b.folder ?? b.id) === port.skin) - Number((a.folder ?? a.id) === port.skin));
      if (port.skinsLeftOut?.length) warn(`it has ${listing.length + port.skinsLeftOut.length} liveries and the game takes ${MAX_LIVERIES} a car: ${port.skinsLeftOut.length} are left out`);
      const paintEntry = listing[0];
      const thumbs: ThumbJob[] = [];
      const preview =
        previewOf(carDir, paintEntry ? (paintEntry.folder ?? paintEntry.id) : (port.skin ?? undefined)) ??
        listing.map((s) => previewOf(carDir, s.folder ?? s.id)).find(Boolean) ??
        null;
      const previewThumb = join(work, 'thumb.webp');
      const badgeThumb = join(work, 'thumb-badge.webp');
      if (preview) thumbs.push({ src: preview, out: previewThumb, fit: 'cover' });
      const badgeIn = (dir: string) => uiFile(dir, /^badge\.png$/i) ?? uiFile(dir, /^logo\.png$/i) ?? (existsSync(join(dir, 'logo.png')) ? join(dir, 'logo.png') : null);
      // A version of another car (ui_car.json's `parent`) without a badge of its own wears its parent's: the same make's
      const parentBadge = !preview && parentDir && existsSync(parentDir) && statSync(parentDir).isDirectory() ? badgeIn(parentDir) : null;
      const badge = badgeIn(carDir) ?? parentBadge;
      if (badge && badge === parentBadge) console.log(`  no picture or badge of its own: its parent car ${basename(parentDir!)}'s badge`);
      if (badge) thumbs.push({ src: badge, out: badgeThumb, fit: 'contain' });
      const ids = skinIds(listing.map((s) => s.id));
      const skins: CarSkinSource[] = [];
      for (let i = 1; i < listing.length && skins.length < MAX_LIVERIES - 1; i++) {
        const s = listing[i];
        // A livery that changes nothing the model shows is the model's paint again
        if (s.files && !s.files.length) continue;
        const dir = join(skinsOut, s.id);
        mkdirSync(dir, { recursive: true });
        const own = previewOf(carDir, s.folder ?? s.id) ?? previewOf(carDir, s.folder ?? s.id, /^livery\.png$/i);
        if (own) thumbs.push({ src: own, out: join(dir, 'thumb.webp'), fit: own.toLowerCase().endsWith('livery.png') ? 'contain' : 'cover' });
        skins.push({ id: ids[i], name: liveryName(s), swatch: swatchOf(s.swatch), dir, ...(s.files ? { files: s.files } : {}), ...(s.variant ? { variant: s.variant } : {}) });
      }
      try {
        makeThumbs(thumbs, work);
      } catch (err) {
        warn(`its pictures couldn't be made (${(err as Error).message.split(':')[0]}), so the car browser shows it without them`);
      }
      // The first livery's preview, else the badge
      const thumb = [previewThumb, badgeThumb].find((f) => existsSync(f));
      if (!thumb) warn('it has no preview picture or badge, so the car browser shows it without a picture');
      progress(92, 'pictures made');
      const paint = paintEntry
        ? { id: ids[0], name: liveryName(paintEntry), swatch: swatchOf(paintEntry.swatch) }
        : { id: 'factory', name: 'Factory', swatch: ['#808080', '#202020'] as ModSkin['swatch'] };

      // The skins' own statements (skins/<skin>/readme.txt): one that can't be shared makes the package personal too.
      // The licences' texts go in when it may be shared; the mod's and its skins' statements always
      const skinStatements = listing.flatMap((s) => statementFiles(join(carDir, 'skins', s.folder ?? s.id), { anyText: true }).map((st) => ({ skin: s.folder ?? s.id, st })));
      const held = mergeReadings([licence.reading, ...skinStatements.map((x) => x.st.reading)]);
      info.credit = creditFor(held);
      const extraFiles = [
        ...(kunos ? [] : licenceTextFiles(held)).map((f) => ({ from: f.from, to: `cars/${localId}/${f.name}` })),
        ...licence.statements.filter((s) => s.readable).map((s) => ({ from: s.path, to: `cars/${localId}/${carriedName('assetto-corsa', s.file)}` })),
        ...skinStatements.filter((x) => x.st.readable).map((x) => ({ from: x.st.path, to: `cars/${localId}/${carriedName(`assetto-corsa-skin-${x.skin}`, x.st.file)}` })),
      ];

      step('Packaging');
      // An electric front axle (ers.ini [FRONT_MOTORS], carried as the simulation's) drives the wheels the engine doesn't
      const traction = physics?.profile.config.eAxle && facts.traction === 'RWD' ? 'hybrid all-wheel drive' : (DRIVE[facts.traction] ?? 'rear-wheel drive');
      const bhp = ui.specs.bhp ?? `${Math.round(facts.peakKw * 1.341)} bhp`;
      const out = packageCar({
        packageDir,
        info,
        car: {
          localId,
          title: name.slice(0, 80),
          sub: [ui.year, bhp, traction].filter(Boolean).join(' · ').slice(0, 120),
          badge: (ui.brand ?? name).slice(0, 16),
          classId: VEHICLE_MODELS[base].classId as ModCarClass,
          year: ui.year && ui.year >= 1890 && ui.year <= 2100 ? ui.year : new Date().getFullYear(),
          base,
          ...(physics ? { physicsPatch: physics.file.profile } : {}),
        },
        model: glb,
        thumb,
        paint,
        skins,
        sound,
        extraFiles,
      });
      report(packageDir, out.checked);
      if (out.skipped.length) console.log(`      left out: ${out.skipped.join(', ')}`);
      console.log(`      ${out.contentId} in ${packageDir}: ${skins.length + 1} liveries, ${'dir' in sound ? 'its own sound' : `the ${carTitle(sound.car)}'s sound (${sound.car})`}, ${physics ? `its physics on ${base}` : `${base}'s physics${ownPhysicsFailed ? " (its own didn't drive)" : ''}`}`);
      console.log(`      licence: ${info.credit.license}${held.problems.length ? ` (${held.problems.join('; ')})` : ''}`);
      if (info.credit.note) console.log(`      ${info.credit.note}. Keep the package to yourself unless ${info.credit.author} says otherwise.`);
      if (!out.checked.ok) throw new Error('the package fails the game\'s checks (above)');
      progress(100, 'packaged');
      return packageDir;
    } finally {
      if (values['keep-build']) console.log(`      kept the working copy in ${work}`);
      else rmSync(work, { recursive: true, force: true });
    }
  },
};

export default importer;
