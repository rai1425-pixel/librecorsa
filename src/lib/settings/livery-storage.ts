/**
 * Lightweight F1 livery storage for pages outside the simulator (the homepage).
 * Kept apart from player-settings.ts (which re-exports DEFAULT_CUSTOM_LIVERY and parseCustomLivery)
 * so the homepage reads and updates liveryId / customLivery under SETTINGS_STORAGE_KEY without
 * pulling simulator settings, migrations, or WebHID/physics imports.
 */
import type { CustomLiveryColors } from "@/types/f1";
import { SETTINGS_STORAGE_KEY } from "./interface-settings";

export const DEFAULT_CUSTOM_LIVERY: CustomLiveryColors = {
  primary: "#00c8ff",
  secondary: "#12151e",
  accent: "#ff3355",
};

const LIVERY_HEX_RE = /^#[0-9a-fA-F]{6}$/;

const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v) && typeof v === "object" && !Array.isArray(v);
const isStr = (v: unknown): v is string => typeof v === "string";

export function parseCustomLivery(v: unknown): CustomLiveryColors {
  const d = DEFAULT_CUSTOM_LIVERY;
  if (!isObj(v)) return { ...d };
  const hex = (raw: unknown, fb: string) => (isStr(raw) && LIVERY_HEX_RE.test(raw) ? raw.toLowerCase() : fb);
  return {
    primary: hex(v.primary, d.primary),
    secondary: hex(v.secondary, d.secondary),
    accent: hex(v.accent, d.accent),
  };
}

export interface StoredLivery {
  liveryId: string | null;
  customLivery: CustomLiveryColors;
}

/** Reads the saved F1 liveryId and customLivery from `bugesera.settings.v1` without running simulator migrations */
export function readStoredLivery(): StoredLivery {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return { liveryId: null, customLivery: { ...DEFAULT_CUSTOM_LIVERY } };
    const json: unknown = JSON.parse(raw);
    if (!isObj(json)) return { liveryId: null, customLivery: { ...DEFAULT_CUSTOM_LIVERY } };
    return {
      liveryId: isStr(json.liveryId) ? json.liveryId : null,
      customLivery: parseCustomLivery(json.customLivery),
    };
  } catch {
    return { liveryId: null, customLivery: { ...DEFAULT_CUSTOM_LIVERY } };
  }
}

/**
 * Merges only `liveryId` into the existing JSON object at `bugesera.settings.v1`, leaving all other saved
 * simulator settings (wheel, audio, HUD, profile, etc.) intact and without running simulator migrations.
 */
export function writeStoredLiveryId(liveryId: string): void {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    let existing: Record<string, unknown> = {};
    if (raw) {
      try {
        const parsed: unknown = JSON.parse(raw);
        if (isObj(parsed)) existing = parsed;
      } catch {
        // Corrupt JSON: overwrite with a fresh object holding only liveryId
      }
    }
    if (existing.liveryId === liveryId) return;
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({ ...existing, liveryId }));
  } catch {
    // Storage unavailable
  }
}
