/**
 * Verifies the homepage import boundary and the extracted lightweight boundary modules:
 * 1. Walking static runtime imports from `src/components/home/HomeHub.tsx` must never reach
 *    `src/lib/settings/player-settings.ts` or `src/lib/input/device-input.ts`.
 * 2. `livery-storage.ts` reads/writes `liveryId` and `customLivery` under `bugesera.settings.v1`
 *    non-destructively without overwriting simulator settings or triggering migrations.
 * 3. `menu-gamepad.ts` polls gamepads, normalizes Android layouts, suffixes duplicate IDs,
 *    decodes POV hats, matches Logitech HID++ USB IDs, and supports `registerPadSourceEnricher`.
 */
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { transformSync } from "esbuild";
import { SETTINGS_STORAGE_KEY } from "../../src/lib/settings/interface-settings";
import {
  DEFAULT_CUSTOM_LIVERY,
  parseCustomLivery,
  readStoredLivery,
  writeStoredLiveryId,
} from "../../src/lib/settings/livery-storage";
import {
  browserLaysOutPads,
  connectedPads,
  decodeHatDirections,
  hasHatSwitch,
  hatAxesOf,
  isLogitechHidppPad,
  padHatDirections,
  padUsbIds,
  registerPadSourceEnricher,
  resetObservedHatAxesForTests,
  setSplitHatsForTests,
  splitHatAxisOf,
  withBrowserLayout,
  type PadLike,
} from "../../src/lib/input/menu-gamepad";

const ROOT = path.resolve(__dirname, "../..");
const FORBIDDEN = new Set([
  "src/lib/settings/player-settings.ts",
  "src/lib/input/device-input.ts",
]);

function resolveLocalImport(fromFile: string, specifier: string): string | null {
  if (!specifier.startsWith(".") && !specifier.startsWith("@/")) return null;
  const base = specifier.startsWith("@/")
    ? path.join(ROOT, "src", specifier.slice(2))
    : path.resolve(path.dirname(fromFile), specifier);
  const candidates = [
    base,
    `${base}.ts`,
    `${base}.tsx`,
    `${base}.js`,
    `${base}.mjs`,
    `${base}.json`,
    path.join(base, "index.ts"),
    path.join(base, "index.tsx"),
  ];
  for (const c of candidates) {
    if (existsSync(c) && statSync(c).isFile()) return c;
  }
  return null;
}

/** Extracts static runtime (non-type-only) module specifiers from a TS/TSX/JS file via esbuild */
function runtimeImportSpecifiers(filePath: string): string[] {
  const source = readFileSync(filePath, "utf8");
  const loader = filePath.endsWith(".tsx")
    ? "tsx"
    : filePath.endsWith(".ts")
      ? "ts"
      : filePath.endsWith(".jsx")
        ? "jsx"
        : "js";
  // esbuild strips all `import type`, `export type`, inline `type` specifiers, and comments
  const { code } = transformSync(source, { loader, format: "esm", jsx: "preserve" });
  const specs: string[] = [];
  for (const m of code.matchAll(/(?:^|\n)\s*(?:import|export)\s+(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/g)) {
    specs.push(m[1]!);
  }
  return specs;
}

function walkClientImports(entryRel: string): { visited: number; violations: string[] } {
  const entryAbs = path.resolve(ROOT, entryRel);
  const visited = new Set<string>();
  const violations: string[] = [];
  const queue: [string, string[]][] = [[entryAbs, [entryRel]]];

  while (queue.length > 0) {
    const [file, chain] = queue.shift()!;
    if (visited.has(file)) continue;
    visited.add(file);
    if (!/\.(ts|tsx|js|mjs)$/.test(file)) continue;
    for (const spec of runtimeImportSpecifiers(file)) {
      const target = resolveLocalImport(file, spec);
      if (!target) continue;
      const rel = path.relative(ROOT, target).split(path.sep).join("/");
      if (FORBIDDEN.has(rel)) {
        violations.push([...chain, rel].join(" -> "));
        continue;
      }
      if (!visited.has(target)) queue.push([target, [...chain, rel]]);
    }
  }
  return { visited: visited.size, violations };
}

function withMockStorage(fn: (store: Map<string, string>) => void): void {
  const prev = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const store = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, String(v)),
      removeItem: (k: string) => void store.delete(k),
      clear: () => store.clear(),
    },
  });
  try {
    fn(store);
  } finally {
    if (prev) Object.defineProperty(globalThis, "localStorage", prev);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
}

function withMockNavigator(
  pads: (PadLike | null)[],
  userAgent: string,
  fn: () => void,
): void {
  const prev = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      userAgent,
      getGamepads: () => pads,
    },
  });
  try {
    fn();
  } finally {
    if (prev) Object.defineProperty(globalThis, "navigator", prev);
    else delete (globalThis as { navigator?: unknown }).navigator;
  }
}

// 1. Static import boundary check from HomeHub.tsx
{
  const { visited, violations } = walkClientImports("src/components/home/HomeHub.tsx");
  assert.ok(visited > 20, `Expected to walk >20 client modules from HomeHub.tsx, walked ${visited}`);
  assert.deepEqual(
    violations,
    [],
    `HomeHub.tsx transitively imports forbidden simulator modules:\n  ${violations.join("\n  ")}`,
  );
  console.log(`PASS: HomeHub.tsx client import graph (${visited} files) excludes player-settings.ts and device-input.ts`);
}

// 2. livery-storage.ts behavior
{
  assert.deepEqual(parseCustomLivery(null), DEFAULT_CUSTOM_LIVERY);
  assert.deepEqual(
    parseCustomLivery({ primary: "#AABBCC", secondary: "bad", accent: "#123456" }),
    { primary: "#aabbcc", secondary: DEFAULT_CUSTOM_LIVERY.secondary, accent: "#123456" },
  );

  withMockStorage((store) => {
    assert.deepEqual(readStoredLivery(), { liveryId: null, customLivery: DEFAULT_CUSTOM_LIVERY });

    // Non-destructive write preserves existing simulator settings and writes no migration keys
    const existing = {
      liveryId: "librecorsa",
      customLivery: { primary: "#112233", secondary: "#445566", accent: "#778899" },
      wheel: { ffbInvert: true, ffbGain: 0.85 },
      audio: { volume: 0.42, spotter: true },
      hud: { headMovement: "natural" },
      profile: { name: "Alex", anonymousUsage: false },
    };
    store.set(SETTINGS_STORAGE_KEY, JSON.stringify(existing));

    assert.deepEqual(readStoredLivery(), {
      liveryId: "librecorsa",
      customLivery: { primary: "#112233", secondary: "#445566", accent: "#778899" },
    });

    writeStoredLiveryId("rosso26");
    const after = JSON.parse(store.get(SETTINGS_STORAGE_KEY) ?? "{}") as Record<string, unknown>;
    assert.equal(after.liveryId, "rosso26");
    assert.deepEqual(after.wheel, existing.wheel, "wheel settings must stay untouched");
    assert.deepEqual(after.audio, existing.audio, "audio settings must stay untouched");
    assert.deepEqual(after.hud, existing.hud, "hud settings must stay untouched");
    assert.deepEqual(after.profile, existing.profile, "profile settings must stay untouched");
    assert.deepEqual(after.customLivery, existing.customLivery, "customLivery must stay untouched");
    assert.equal(store.size, 1, "writeStoredLiveryId must not write simulator migration keys");

    // Malformed JSON falls back cleanly on read and recovers on write
    store.set(SETTINGS_STORAGE_KEY, "{not valid json");
    assert.deepEqual(readStoredLivery(), { liveryId: null, customLivery: DEFAULT_CUSTOM_LIVERY });
    writeStoredLiveryId("papaya26");
    assert.deepEqual(JSON.parse(store.get(SETTINGS_STORAGE_KEY) ?? "{}"), { liveryId: "papaya26" });
  });
  console.log("PASS: livery-storage.ts read/write preserves simulator settings and handles corrupt JSON");
}

// 3. menu-gamepad.ts behavior (zero device-input.ts import)
{
  // Logitech HID++ USB ID matching (Chrome & Firefox formats)
  assert.deepEqual(padUsbIds("Logitech G920 (Vendor: 046d Product: c262)"), { vendorId: 0x046d, productId: 0xc262 });
  assert.deepEqual(padUsbIds("046d-c26e-Logitech G923"), { vendorId: 0x046d, productId: 0xc26e });
  assert.equal(isLogitechHidppPad("Logitech G920 (Vendor: 046d Product: c262)"), true);
  assert.equal(isLogitechHidppPad("046d-c26e-Logitech G923"), true);
  assert.equal(isLogitechHidppPad("Logitech G29 (Vendor: 046d Product: c24f)"), false);
  assert.equal(isLogitechHidppPad("Xbox Wireless Controller (Vendor: 045e Product: 0b13)"), false);

  // Android layout normalization & duplicate ID suffixing & enricher hook
  const makePad = (id: string, index: number, mapping = "standard", buttons = 16): PadLike => ({
    id,
    index,
    mapping,
    connected: true,
    axes: [0, 0, 0, 0],
    buttons: Array.from({ length: buttons }, () => ({ value: 0, pressed: false })),
  });

  const odin = makePad("AYN Odin Controller", 0, "", 16);
  assert.equal(browserLaysOutPads("Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36"), true);
  assert.equal(withBrowserLayout(odin, true).mapping, "standard");
  assert.equal(withBrowserLayout(makePad("Logitech G920 (Vendor: 046d Product: c262)", 0, "", 18), true).mapping, "");

  withMockNavigator(
    [makePad("Button Box", 0, ""), makePad("Button Box", 1, "")],
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    () => {
      const pads = connectedPads();
      assert.deepEqual(pads.map((p) => p.id), ["Button Box", "Button Box #2"]);
    },
  );

  const unregister = registerPadSourceEnricher((polled) => [
    ...polled,
    makePad("Bluetooth DualSense Stand-in", polled.length, "standard"),
  ]);
  try {
    withMockNavigator([makePad("Xbox Controller", 0, "standard")], "Mozilla/5.0 (X11; Linux x86_64)", () => {
      const pads = connectedPads();
      assert.deepEqual(pads.map((p) => p.id), ["Xbox Controller", "Bluetooth DualSense Stand-in"]);
    });
  } finally {
    unregister();
  }

  // POV hat decoding (single-axis & split-axis)
  resetObservedHatAxesForTests();
  setSplitHatsForTests(false);
  assert.deepEqual(decodeHatDirections(-1), ["up"]);
  assert.deepEqual(decodeHatDirections(1 / 7), ["down"]);
  const g920Rest = { id: "G920", mapping: "", axes: [0, 0, 0, 0, 0, 0, 0, 0, 0, 3.285714] };
  assert.deepEqual(hatAxesOf(g920Rest), [9]);
  assert.equal(hasHatSwitch(g920Rest), true);
  assert.deepEqual([...padHatDirections({ ...g920Rest, axes: [0, 0, 0, 0, 0, 0, 0, 0, 0, -1] })], ["up"]);

  setSplitHatsForTests(true);
  const linuxWheel = { id: "Linux Wheel", mapping: "", axes: [0, 0, 0, 0, 0, 0] };
  assert.equal(splitHatAxisOf(linuxWheel), 4);
  assert.deepEqual([...padHatDirections({ ...linuxWheel, axes: [0, 0, 0, 0, 1, -1] })].sort(), ["right", "up"]);
  setSplitHatsForTests(null);
  resetObservedHatAxesForTests();

  console.log("PASS: menu-gamepad.ts polling, enricher hook, Android normalization, and POV hat decoding");
}
