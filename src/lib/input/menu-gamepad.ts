/**
 * Lightweight Gamepad API polling and POV hat-switch decoding for menus (homepage and in-game).
 * Kept apart from device-input.ts (which re-exports these helpers and registers WebHID / raw
 * gamepad-event enrichers when /play loads) so the homepage never downloads WebHID drivers or
 * simulator wheel tables.
 */

export type HatDirection = "up" | "down" | "left" | "right";

/** Minimal Gamepad shape (the real Gamepad satisfies it; tests pass plain objects) */
export interface PadLike {
  id: string;
  index: number;
  mapping: string;
  connected?: boolean;
  axes: readonly number[];
  buttons: readonly { value: number; pressed: boolean }[];
}

export type PadSourceEnricher = (polled: PadLike[]) => PadLike[];

const padSourceEnrichers: PadSourceEnricher[] = [];

/**
 * Registers a transform over the polled Gamepad list before Android layout normalization and
 * duplicate-ID suffixing. Used by device-input.ts on /play to attach gamepad raw input events
 * and WebHID Bluetooth DualSense / DualShock 4 stand-ins.
 */
export function registerPadSourceEnricher(enricher: PadSourceEnricher): () => void {
  padSourceEnrichers.push(enricher);
  return () => {
    const i = padSourceEnrichers.lastIndexOf(enricher);
    if (i >= 0) padSourceEnrichers.splice(i, 1);
  };
}

/** Optional richer wheel-ID predicate registered by device-input.ts (adds known USB device tables) */
let customWheelIdPredicate: ((id: string) => boolean) | null = null;

export function registerWheelIdPredicate(predicate: ((id: string) => boolean) | null): void {
  customWheelIdPredicate = predicate;
}

const LOGITECH_VENDOR_ID = 0x046d;
/** Logitech HID++ wheels (G920 = 0xc262, G923 for Xbox = 0xc26e) from wheel-support.ts */
const LOGITECH_HIDPP_PRODUCT_IDS: readonly number[] = [0xc262, 0xc26e];

export const WHEEL_ID =
  /wheel|pxn|v99|fanatec|moza|simucube|simagic|thrustmaster|logitech g(2|9)|g29|g920|g923|g pro|t300|t150|t248|tmx|csl|podium|clubsport|asetek|cammus|accuforce|vrs/i;
export const NOT_A_WHEEL_BASE = /pedal|srp|sr-p|handbrake|shifter|hgp|sequential/i;

/** USB ids in a Gamepad.id: Chrome appends "(… Vendor: 046d Product: c29a)", Firefox starts with "046d-c29a-" */
export function padUsbIds(id: string): { vendorId: number; productId: number } | null {
  const m =
    /vendor:\s*([0-9a-f]{4})\b.*?product:\s*([0-9a-f]{4})\b/i.exec(id) ??
    /^([0-9a-f]{4})-([0-9a-f]{4})-/i.exec(id);
  return m ? { vendorId: parseInt(m[1] as string, 16), productId: parseInt(m[2] as string, 16) } : null;
}

/** One of the HID++ Logitech wheels in LOGITECH_HIDPP_WHEELS (G920, G923 for Xbox), by its USB ids */
export function isLogitechHidppPad(id: string): boolean {
  const ids = padUsbIds(id);
  return ids !== null && ids.vendorId === LOGITECH_VENDOR_ID && LOGITECH_HIDPP_PRODUCT_IDS.includes(ids.productId);
}

/** A copy of a pad with its id or mapping changed (the browser's Gamepad is read-only); its rumble motors come along */
function copyPad(p: PadLike, change: Partial<Pick<PadLike, "id" | "mapping">>): PadLike {
  return {
    id: p.id,
    index: p.index,
    mapping: p.mapping,
    connected: p.connected,
    timestamp: (p as { timestamp?: number }).timestamp,
    axes: p.axes,
    buttons: p.buttons,
    vibrationActuator: (p as { vibrationActuator?: unknown }).vibrationActuator,
    ...change,
  } as PadLike;
}

/**
 * True where the browser puts every controller's buttons and sticks where a standard pad has them, the ones it reports
 * without the standard mapping too. Chrome on Android (and the browsers built on it) knows a few controllers by name or
 * USB ids; any other (a handheld's built-in controller like the AYN Odin's, a pad in Xbox 360 mode) it reads through
 * Android's button codes and lays out the same way (A B X Y, the bumpers, the triggers as buttons 6 and 7, Back and
 * Start, the stick clicks, the D-pad as 12 to 15, the sticks on axes 0 to 3), but leaves its mapping empty. Read as it
 * came, such a pad was taken for a wheel: no button page, no rebinding, and first-run setup picked the wheel
 */
export function browserLaysOutPads(userAgent?: string): boolean {
  const ua = userAgent ?? (typeof navigator === "undefined" ? undefined : navigator.userAgent);
  return typeof ua === "string" && /Android/.test(ua);
}

/** Buttons the browser gives a pad it lays out: the standard pad's 16, a 17th when it has a Home button */
const LAID_OUT_BUTTONS = 16;

/**
 * A pad as the game reads it: where the browser lays every controller out ({@link browserLaysOutPads}), one without the
 * standard mapping is a standard pad, unless it names itself a wheel, pedals, a shifter or a handbrake (sim gear stays
 * as the browser reports it). Any other pad comes back as it is
 */
export function withBrowserLayout(pad: PadLike, laysOut = browserLaysOutPads()): PadLike {
  if (!laysOut || pad.mapping === "standard" || pad.buttons.length < LAID_OUT_BUTTONS) return pad;
  const isWheel = customWheelIdPredicate ? customWheelIdPredicate(pad.id) : WHEEL_ID.test(pad.id) || isLogitechHidppPad(pad.id);
  if (isWheel || NOT_A_WHEEL_BASE.test(pad.id)) return pad;
  return copyPad(pad, { mapping: "standard" });
}

/**
 * Connected Gamepad API devices. Two identical devices (two of the same pedal set or button box) report the same
 * Gamepad.id, and bindings and calibration are keyed by id: the second and later ones get " #2", " #3" … appended
 * (in slot order), so each can be bound on its own. A lone device keeps its plain id, as saved bindings expect.
 */
export function connectedPads(): PadLike[] {
  if (typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") return [];
  let pads: PadLike[] = navigator.getGamepads().filter((p): p is Gamepad => Boolean(p && p.connected !== false));
  for (const enrich of padSourceEnrichers) pads = enrich(pads);
  const laysOut = browserLaysOutPads();
  const seen = new Map<string, number>();
  return pads.map((pad) => {
    const p = laysOut ? withBrowserLayout(pad, true) : pad;
    const n = (seen.get(p.id) ?? 0) + 1;
    seen.set(p.id, n);
    if (n === 1) return p;
    return copyPad(p, { id: `${p.id} #${n}` });
  });
}

/**
 * 8-way POV hat-switch decoding for Chrome / Edge non-standard HID wheels (Logitech G920, G29, G27, Thrustmaster…).
 * Chromium normalizes a HID Hat Switch (Usage 0x39, logical 0..7, null 8 or 15) onto `2*k/7 - 1` (`-1..+1`) for the
 * 8 compass positions (0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW) and outside `[-1, 1]` (`+1.2857` or `+3.2857`)
 * when centred/released.
 */
const HAT_DIRECTIONS_BY_STEP: readonly (readonly HatDirection[])[] = [
  ["up"],
  ["up", "right"],
  ["right"],
  ["down", "right"],
  ["down"],
  ["down", "left"],
  ["left"],
  ["up", "left"],
];

/** True when a raw Gamepad axis value is outside `[-1.1, 1.1]` — the released/null sentinel of a Chromium POV hat switch */
export function isHatRestValue(v: number | undefined): boolean {
  return typeof v === "number" && Number.isFinite(v) && Math.abs(v) > 1.1;
}

/** Active cardinal directions (0, 1, or 2 for diagonals) for a POV hat-switch axis value */
export function decodeHatDirections(v: number | undefined): readonly HatDirection[] {
  if (typeof v !== "number" || !Number.isFinite(v) || Math.abs(v) > 1.05) return [];
  const pos = (v + 1) * 3.5;
  const step = Math.round(pos);
  // Chromium puts an 8-way hat exactly on the grid: a value between its steps is another kind of hat (4-way, in degrees),
  // which binds by its own positions instead (AxisPressBinding), never as the nearest 8-way direction
  if (step < 0 || step > 7 || Math.abs(pos - step) > 0.1) return [];
  return HAT_DIRECTIONS_BY_STEP[step] ?? [];
}

/** Single cardinal direction for clean button capture (ignores diagonals so one press binds one direction) */
export function decodeHatCardinal(v: number | undefined): HatDirection | null {
  const dirs = decodeHatDirections(v);
  return dirs.length === 1 ? dirs[0] : null;
}

/** Hat-switch axes observed resting outside `[-1.1, 1.1]` per `pad.id`, remembered while a direction is held */
const observedHatAxes = new Map<string, Set<number>>();

/** What was seen on a pad's last two axes: both at rest (0) together, and any value other than −1, 0 or +1 */
const splitHats = new Map<string, { axes: number; rested: boolean; ruledOut: boolean }>();
/** browserSplitsHats() as the tests set it (null: from the user agent) */
let splitHatsForTests: boolean | null = null;

/** Clears remembered hat-switch axes (for unit tests) */
export function resetObservedHatAxesForTests(): void {
  observedHatAxes.clear();
  splitHats.clear();
}

/**
 * Returns the POV hat-switch axis indices on a non-standard pad: any axis currently at a hat rest sentinel (`|v| > 1.1`)
 * or previously observed at one on this device. Standard-mapping controllers expose D-pad as buttons 12..15 instead.
 */
export function hatAxesOf(pad: Pick<PadLike, "id" | "mapping" | "axes">): number[] {
  if (pad.mapping === "standard") return [];
  let known = observedHatAxes.get(pad.id);
  for (let i = 0; i < pad.axes.length; i++) {
    if (isHatRestValue(pad.axes[i])) {
      if (!known) {
        known = new Set<number>();
        observedHatAxes.set(pad.id, known);
      }
      known.add(i);
    }
  }
  return known ? [...known].filter((i) => i < pad.axes.length) : [];
}

/**
 * True where the browser reads a hat switch as two axes: Chrome and Firefox on Linux and ChromeOS, which take a wheel's
 * axes from the kernel (ABS_HAT0X and ABS_HAT0Y, each −1, 0 or +1, resting at 0). They sort after the other axes, so
 * they are the last two
 */
export function browserSplitsHats(userAgent = typeof navigator === "undefined" ? "" : navigator.userAgent): boolean {
  return /Linux|CrOS/.test(userAgent) && !/Android/.test(userAgent);
}

/** Makes splitHatAxisOf act as on Linux (true), Windows / macOS (false) or as the user agent says (null), for tests */
export function setSplitHatsForTests(splits: boolean | null): void {
  splitHatsForTests = splits;
  splitHats.clear();
}

const SPLIT_HAT_EPS = 0.01;
const splitHatStep = (v: number | undefined): -1 | 0 | 1 | null =>
  typeof v !== "number" || !Number.isFinite(v)
    ? null
    : Math.abs(v) < SPLIT_HAT_EPS
      ? 0
      : Math.abs(v - 1) < SPLIT_HAT_EPS
        ? 1
        : Math.abs(v + 1) < SPLIT_HAT_EPS
          ? -1
          : null;

/**
 * The X axis of a hat the browser reads as two axes (browserSplitsHats), or undefined: the last two axes of a
 * non-standard pad, once both were seen at 0 together and as long as neither has read anything but −1, 0 or +1 (a pedal
 * or a stick passes through other values)
 */
export function splitHatAxisOf(
  pad: Pick<PadLike, "id" | "mapping" | "axes">,
  splits = splitHatsForTests ?? browserSplitsHats(),
): number | undefined {
  if (!splits || pad.mapping === "standard" || pad.axes.length < 3) return undefined;
  const x = pad.axes.length - 2;
  let seen = splitHats.get(pad.id);
  if (!seen || seen.axes !== pad.axes.length) {
    seen = { axes: pad.axes.length, rested: false, ruledOut: false };
    splitHats.set(pad.id, seen);
  }
  const sx = splitHatStep(pad.axes[x]);
  const sy = splitHatStep(pad.axes[x + 1]);
  if (sx === null || sy === null) seen.ruledOut = true;
  else if (sx === 0 && sy === 0) seen.rested = true;
  return seen.rested && !seen.ruledOut ? x : undefined;
}

/** Directions held on a two-axis hat with its X at `axis` (Y negative is up, as the kernel reports it) */
export function splitHatDirections(axes: readonly number[], axis: number): HatDirection[] {
  const sx = splitHatStep(axes[axis]);
  const sy = splitHatStep(axes[axis + 1]);
  const out: HatDirection[] = [];
  if (sy === -1) out.push("up");
  if (sy === 1) out.push("down");
  if (sx === -1) out.push("left");
  if (sx === 1) out.push("right");
  return out;
}

/** True when a non-standard pad has a D-pad hat switch the browser shows, on one axis or two */
export function hasHatSwitch(pad: Pick<PadLike, "id" | "mapping" | "axes">): boolean {
  return hatAxesOf(pad).length > 0 || splitHatAxisOf(pad) !== undefined;
}

/** Active POV hat-switch directions across all detected hat axes on a non-standard pad */
export function padHatDirections(pad: Pick<PadLike, "id" | "mapping" | "axes">): Set<HatDirection> {
  const out = new Set<HatDirection>();
  for (const axis of hatAxesOf(pad)) {
    for (const dir of decodeHatDirections(pad.axes[axis])) out.add(dir);
  }
  const split = splitHatAxisOf(pad);
  if (split !== undefined) for (const dir of splitHatDirections(pad.axes, split)) out.add(dir);
  return out;
}
