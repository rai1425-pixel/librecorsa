/**
 * Verification & benchmark for routing hot D1 reads to `board_best` and `board_counts`
 * (cloudflare/migrations/0019_board_summary_indexes.sql, profile.ts, stats.ts, awards.ts):
 *   1. EXPLAIN QUERY PLAN regression checks: index-backed access on board_best_driver, board_best_order,
 *      board_counts, and board_counts_event with zero `SCAN laps` across all four hot endpoints.
 *   2. Migration 0019 backfill & trigger parity: `board_counts.laps` matches `COUNT(*)` on `laps` across
 *      uploads, multi-class laps, deletions, driver clears, renames, board moves, and late migration.
 *   3. Exact JSON parity between 0019 summary-backed reads, 0017-pre-0019 partial fallback, and pre-0017
 *      legacy `laps` fallback for /api/drivers/profile, /api/stats/circuit, /api/hall-of-fame, and /api/badges.
 *   4. Archived weekly boards are skipped during `hallOfFameEvents` refreshes instead of re-ranking `board_best`.
 *   5. Seeded benchmark comparing before (pre-0017) and after (0019) query plans and latency across all four endpoints.
 *
 *   npx tsx scripts/verify/verify-board-summary-reads.ts
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { DatabaseSync } from "node:sqlite";
import {
  badgesOf,
  CONTESTED_RECORDS_SUMMARY_SQL,
  contestedRecords,
  hallOfFame,
  hallOfFameEvents,
  MIN_RECORD_DRIVERS,
  PODIUMS_KEPT_MS,
  STIG_LEADER_SUMMARY_SQL,
  WEEKLY_BOARDS_SUMMARY_SQL,
  WEEKLY_PODIUM_BOARD_SQL,
} from "../../cloudflare/api/awards";
import { ALL_CARS, deleteLaps, driverNameKey, renameDriver, sha256Hex, type BoardDeps } from "../../cloudflare/api/board";
import { handleApi } from "../../cloudflare/api/index";
import { driverProfile, driverProfileQuery } from "../../cloudflare/api/profile";
import { forgetSharedRows } from "../../cloudflare/api/shared-answers";
import { circuitTotals, circuitTotalsQueries } from "../../cloudflare/api/stats";
import type { D1Database, Env } from "../../cloudflare/api/types";
import { challengeAt, MIDDLE_GEAR_CHALLENGE } from "../../src/lib/net/weekly-challenge";
import { ASSIST_PRESETS, lapPhysicsVersion, shippingLapPhysicsVersion } from "../../src/lib/sim/lap-types";
import { SIM_REALISM_LEVELS } from "../../src/lib/sim/sim-realism";
import type { VehicleModelId } from "../../src/types/f1";
import { fakeR2 } from "../lib/fake-cloudflare";

let failures = 0;
function check(label: string, ok: boolean, detail = ""): void {
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${label}${detail ? ` (${detail})` : ""}`);
}

const MIGRATIONS_DIR = join(__dirname, "../../cloudflare/migrations");
const ALL_FILES = readdirSync(MIGRATIONS_DIR)
  .filter((f) => f.endsWith(".sql"))
  .sort();
const sqlOf = (files: string[]) => files.map((f) => readFileSync(join(MIGRATIONS_DIR, f), "utf8")).join("\n");

const PRE_0017 = sqlOf(ALL_FILES.filter((f) => f < "0017"));
const WITH_0017_NO_0019 = sqlOf(ALL_FILES.filter((f) => f < "0019"));
const FULL_0019 = sqlOf(ALL_FILES);
const MIGRATION_0019 = readFileSync(join(MIGRATIONS_DIR, "0019_board_summary_indexes.sql"), "utf8");

function d1Over(db: DatabaseSync, onPrepare?: (sql: string) => void): D1Database {
  type Bind = null | number | bigint | string;
  const rows = (sql: string, binds: unknown[]) => db.prepare(sql).all(...(binds as Bind[])) as Record<string, unknown>[];
  const statement = (sql: string, binds: unknown[]) => ({
    bind: (...values: unknown[]) => statement(sql, values),
    first: async <T>() => (rows(sql, binds)[0] as T | undefined) ?? null,
    all: async <T>() => ({ results: rows(sql, binds) as T[], success: true, meta: {} }),
    run: async () => {
      const done = db.prepare(sql).run(...(binds as Bind[]));
      return { results: [], success: true, meta: { changes: Number(done.changes) } };
    },
    exec: () => {
      if (/^\s*(INSERT|UPDATE|DELETE|REPLACE)\b/i.test(sql) && !/\bRETURNING\b/i.test(sql)) {
        const done = db.prepare(sql).run(...(binds as Bind[]));
        return { results: [], success: true, meta: { changes: Number(done.changes) } };
      }
      return { results: rows(sql, binds), success: true, meta: {} };
    },
  });
  return {
    prepare: (sql: string) => {
      onPrepare?.(sql);
      return statement(sql, []);
    },
    batch: async (statements) => {
      db.exec("BEGIN");
      try {
        const out = statements.map((s) => (s as unknown as ReturnType<typeof statement>).exec());
        db.exec("COMMIT");
        return out;
      } catch (err) {
        db.exec("ROLLBACK");
        throw err;
      }
    },
  } as D1Database;
}

const NOW = Date.UTC(2026, 11, 8, 12); // 2026-W50
const CURRENT_WEEK = challengeAt(NOW).id;

let seq = 0;
function insertLap(
  dbs: DatabaseSync[],
  o: {
    name: string;
    track: string;
    vehicle: VehicleModelId;
    physics?: number;
    ms: number;
    event?: string;
    assists?: string;
    realism?: string;
    surface?: string;
    created?: number;
    id?: string;
  },
): string {
  seq++;
  const id = o.id ?? `00000000-0000-4000-8000-${String(seq).padStart(12, "0")}`;
  const binds = [
    id,
    o.track,
    o.vehicle,
    o.physics ?? shippingLapPhysicsVersion(o.vehicle, o.track),
    o.event ?? "",
    o.assists ?? "pro",
    o.realism ?? "full",
    o.surface ?? "dry",
    "soft",
    "wheel",
    driverNameKey(o.name),
    o.name,
    o.name.slice(0, 3).toUpperCase(),
    o.ms,
    o.ms / 3,
    o.ms / 3,
    o.ms / 3,
    NOW + seq,
    o.created ?? NOW + seq,
  ];
  const sql =
    "INSERT INTO laps (id, track_id, vehicle, physics, event, assists, realism, surface, compound, input, name_key, driver_name, driver_code, lap_time_ms, s1_ms, s2_ms, s3_ms, recorded_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)";
  for (const db of dbs) db.prepare(sql).run(...binds);
  return id;
}

function boardCountsLapsMatchesLaps(db: DatabaseSync): string | null {
  const expected = db
    .prepare("SELECT track_id, vehicle, physics, event, COUNT(*) AS laps FROM laps GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4")
    .all();
  const actual = db
    .prepare("SELECT track_id, vehicle, physics, event, laps FROM board_counts WHERE laps != 0 ORDER BY 1, 2, 3, 4")
    .all();
  if (JSON.stringify(expected) !== JSON.stringify(actual)) {
    return `expected ${expected.length} boards, got ${actual.length}`;
  }
  const neg = db.prepare("SELECT COUNT(*) AS n FROM board_counts WHERE laps < 0 OR drivers < 0").get() as { n: number };
  return neg.n > 0 ? `negative counter (${neg.n})` : null;
}

async function main(): Promise<void> {
  // 1. EXPLAIN QUERY PLAN regression checks --------------------------------------------------------------------------
  {
    const db = new DatabaseSync(":memory:");
    db.exec(FULL_0019);
    const plan = (sql: string, binds: unknown[] = []) =>
      (db.prepare(`EXPLAIN QUERY PLAN ${sql}`).all(...(binds as (string | number)[])) as { detail: string }[])
        .map((r) => r.detail)
        .join(" | ");

    const prof = driverProfileQuery("alice");
    const profPlan = plan(prof.sql, prof.binds);
    check(
      "plan: driverProfileQuery uses board_best_driver, board_best_order, board_counts & laps PK (no SCAN laps)",
      /SEARCH board_best USING INDEX board_best_driver/.test(profPlan) &&
        /SEARCH o USING COVERING INDEX board_best_order/.test(profPlan) &&
        /SEARCH c USING INDEX sqlite_autoindex_board_counts_1/.test(profPlan) &&
        /SEARCH l USING INDEX sqlite_autoindex_laps_1/.test(profPlan) &&
        !/SCAN (?:laps|l)\b/.test(profPlan),
      profPlan,
    );

    const single = circuitTotalsQueries("spielberg", "lc26");
    const singleStoredPlan = plan(single.stored.sql, single.stored.binds);
    const singleDriversPlan = plan(single.drivers.sql, single.drivers.binds);
    check(
      "plan: circuitTotals single-car stored & drivers seek board_counts PK (no SCAN laps)",
      /SEARCH board_counts USING INDEX sqlite_autoindex_board_counts_1/.test(singleStoredPlan) &&
        /SEARCH board_counts USING INDEX sqlite_autoindex_board_counts_1/.test(singleDriversPlan) &&
        !/SCAN (?:laps|board_counts)\b/.test(singleStoredPlan) &&
        !/SCAN (?:laps|board_counts)\b/.test(singleDriversPlan),
      `${singleStoredPlan} || ${singleDriversPlan}`,
    );

    const all = circuitTotalsQueries("spielberg", ALL_CARS);
    const allStoredPlan = plan(all.stored.sql, all.stored.binds);
    const allDriversPlan = plan(all.drivers.sql, all.drivers.binds);
    check(
      "plan: circuitTotals vehicle=all seeks board_counts PK and board_best covering index (no SCAN laps)",
      /SEARCH board_counts USING INDEX sqlite_autoindex_board_counts_1 \(track_id=\?\)/.test(allStoredPlan) &&
        /SEARCH board_best USING COVERING INDEX sqlite_autoindex_board_best_1/.test(allDriversPlan) &&
        !/SCAN (?:laps|board_counts|board_best)\b/.test(`${allStoredPlan} ${allDriversPlan}`),
      `${allStoredPlan} || ${allDriversPlan}`,
    );

    const contestedPlan = plan(CONTESTED_RECORDS_SUMMARY_SQL, [MIN_RECORD_DRIVERS]);
    check(
      "plan: contestedRecords uses board_counts_event, board_best_order & laps PK (no SCAN laps)",
      /SEARCH c USING COVERING INDEX board_counts_event/.test(contestedPlan) &&
        /SEARCH b USING COVERING INDEX board_best_order/.test(contestedPlan) &&
        /SEARCH l USING INDEX sqlite_autoindex_laps_1/.test(contestedPlan) &&
        !/SCAN (?:laps|l)\b/.test(contestedPlan),
      contestedPlan,
    );

    const weeklyBoardsPlan = plan(WEEKLY_BOARDS_SUMMARY_SQL);
    const weeklyPodiumPlan = plan(WEEKLY_PODIUM_BOARD_SQL, ["spielberg", "lc26", shippingLapPhysicsVersion("lc26", "spielberg"), CURRENT_WEEK]);
    check(
      "plan: weeklyPodiumRows uses board_counts_event, board_best_order & laps PK (no SCAN laps)",
      /SEARCH board_counts USING COVERING INDEX board_counts_event/.test(weeklyBoardsPlan) &&
        /SEARCH b USING INDEX board_best_order/.test(weeklyPodiumPlan) &&
        /SEARCH l USING INDEX sqlite_autoindex_laps_1/.test(weeklyPodiumPlan) &&
        !/SCAN (?:laps|l)\b/.test(`${weeklyBoardsPlan} ${weeklyPodiumPlan}`),
      `${weeklyBoardsPlan} || ${weeklyPodiumPlan}`,
    );

    const stigPlan = plan(STIG_LEADER_SUMMARY_SQL, [
      MIDDLE_GEAR_CHALLENGE.trackId,
      MIDDLE_GEAR_CHALLENGE.vehicle,
      shippingLapPhysicsVersion(MIDDLE_GEAR_CHALLENGE.vehicle, MIDDLE_GEAR_CHALLENGE.trackId),
      MIDDLE_GEAR_CHALLENGE.id,
    ]);
    check(
      "plan: stigLeader uses board_best_order (no SCAN laps)",
      /SEARCH board_best USING INDEX board_best_order/.test(stigPlan) && !/SCAN (?:laps|board_best)\b/.test(stigPlan),
      stigPlan,
    );
  }

  // 2. Migration 0019 backfill, triggers, and parity across 0019 / 0017-pre-0019 / pre-0017 -------------------------
  {
    const db0019 = new DatabaseSync(":memory:");
    db0019.exec(FULL_0019);
    const dbLate0019 = new DatabaseSync(":memory:");
    dbLate0019.exec(WITH_0017_NO_0019);
    const db0017 = new DatabaseSync(":memory:");
    db0017.exec(WITH_0017_NO_0019);
    const dbPre0017 = new DatabaseSync(":memory:");
    dbPre0017.exec(PRE_0017);

    const allDbs = [db0019, dbLate0019, db0017, dbPre0017];

    // Contested open board (spielberg lc26, 6 drivers, ties, multi-class laps)
    insertLap(allDbs, { name: "Alice", track: "spielberg", vehicle: "lc26", ms: 70_000, assists: "pro", created: NOW + 10, id: "00000000-0000-4000-8000-000000000101" });
    insertLap(allDbs, { name: "Alice", track: "spielberg", vehicle: "lc26", ms: 70_500, assists: "assisted", created: NOW + 11 });
    insertLap(allDbs, { name: "Bob", track: "spielberg", vehicle: "lc26", ms: 70_000, assists: "pro", created: NOW + 10, id: "00000000-0000-4000-8000-000000000100" }); // beats Alice on id tie-break!
    insertLap(allDbs, { name: "Carol", track: "spielberg", vehicle: "lc26", ms: 71_000, created: NOW + 12 });
    insertLap(allDbs, { name: "Dave", track: "spielberg", vehicle: "lc26", ms: 72_000, assists: "pro", created: NOW + 13 });
    insertLap(allDbs, { name: "Dave", track: "spielberg", vehicle: "lc26", ms: 72_500, assists: "semi_pro", created: NOW + 14 });
    insertLap(allDbs, { name: "Eve", track: "spielberg", vehicle: "lc26", ms: 73_000, created: NOW + 15 });
    insertLap(allDbs, { name: "Frank", track: "spielberg", vehicle: "lc26", ms: 74_000, created: NOW + 16 });

    // Second car on spielberg (amg-gt3) + older physics revision
    insertLap(allDbs, { name: "Alice", track: "spielberg", vehicle: "amg-gt3", ms: 85_000, created: NOW + 20 });
    insertLap(allDbs, { name: "Frank", track: "spielberg", vehicle: "amg-gt3", ms: 84_500, created: NOW + 21 });
    insertLap(allDbs, { name: "OldTimer", track: "spielberg", vehicle: "lc26", physics: lapPhysicsVersion("lc26", "spielberg") - 1, ms: 69_000, created: NOW + 22 });

    // Finished weekly challenge (2026-W46) + current weekly challenge
    const w46Phys = shippingLapPhysicsVersion("liana", "dunsfold");
    insertLap(allDbs, { name: "Alice", track: "dunsfold", vehicle: "liana", physics: w46Phys, ms: 80_000, event: "2026-W46", created: NOW + 30 });
    insertLap(allDbs, { name: "Bob", track: "dunsfold", vehicle: "liana", physics: w46Phys, ms: 80_000, event: "2026-W46", created: NOW + 29 }); // beats Alice on created_at!
    insertLap(allDbs, { name: "Carol", track: "dunsfold", vehicle: "liana", physics: w46Phys, ms: 81_000, event: "2026-W46", created: NOW + 31 });
    insertLap(allDbs, { name: "Dave", track: "dunsfold", vehicle: "liana", physics: w46Phys, ms: 82_000, event: "2026-W46", created: NOW + 32 });

    insertLap(allDbs, { name: "Eve", track: "sachsenring", vehicle: "amg-gt3", ms: 86_000, event: CURRENT_WEEK, created: NOW + 40 });
    insertLap(allDbs, { name: "Frank", track: "sachsenring", vehicle: "amg-gt3", ms: 87_000, event: CURRENT_WEEK, created: NOW + 41 });

    // Middle Gear (Stig) board
    const mgPhys = shippingLapPhysicsVersion(MIDDLE_GEAR_CHALLENGE.vehicle, MIDDLE_GEAR_CHALLENGE.trackId);
    insertLap(allDbs, { name: "StigOne", track: MIDDLE_GEAR_CHALLENGE.trackId, vehicle: MIDDLE_GEAR_CHALLENGE.vehicle, physics: mgPhys, ms: 79_000, event: MIDDLE_GEAR_CHALLENGE.id, created: NOW + 50 });
    insertLap(allDbs, { name: "StigTwo", track: MIDDLE_GEAR_CHALLENGE.trackId, vehicle: MIDDLE_GEAR_CHALLENGE.vehicle, physics: mgPhys, ms: 79_500, event: MIDDLE_GEAR_CHALLENGE.id, created: NOW + 51 });

    // Apply 0019 late to dbLate0019 to verify backfill
    dbLate0019.exec(MIGRATION_0019);
    check("migration 0019: fresh triggers match laps counts", boardCountsLapsMatchesLaps(db0019) === null, boardCountsLapsMatchesLaps(db0019) ?? "");
    check("migration 0019: late backfill matches laps counts", boardCountsLapsMatchesLaps(dbLate0019) === null, boardCountsLapsMatchesLaps(dbLate0019) ?? "");

    const assertAllEqual = async (label: string, fn: (db: D1Database) => Promise<unknown>) => {
      const want = JSON.stringify(await fn(d1Over(dbPre0017)));
      const got0019 = JSON.stringify(await fn(d1Over(db0019)));
      const gotLate = JSON.stringify(await fn(d1Over(dbLate0019)));
      const got0017 = JSON.stringify(await fn(d1Over(db0017)));
      const ok = got0019 === want && gotLate === want && got0017 === want;
      check(label, ok, ok ? "" : `0019=${got0019.slice(0, 160)} | pre0017=${want.slice(0, 160)}`);
    };

    const runParitySuite = async (phase: string) => {
      await assertAllEqual(`parity (${phase}): /api/drivers/profile (Alice)`, (db) => driverProfile(db, new URL("https://x/api/drivers/profile?name=Alice")));
      await assertAllEqual(`parity (${phase}): /api/drivers/profile (Bob)`, (db) => driverProfile(db, new URL("https://x/api/drivers/profile?name=Bob")));
      await assertAllEqual(`parity (${phase}): /api/stats/circuit (spielberg lc26)`, (db) => circuitTotals(db, "spielberg", "lc26"));
      await assertAllEqual(`parity (${phase}): /api/stats/circuit (spielberg all)`, (db) => circuitTotals(db, "spielberg", ALL_CARS));
      await assertAllEqual(`parity (${phase}): /api/stats/circuit (spielberg lc26 old physics)`, (db) =>
        circuitTotals(db, "spielberg", "lc26", lapPhysicsVersion("lc26", "spielberg") - 1),
      );
      await assertAllEqual(`parity (${phase}): /api/hall-of-fame`, (db) => hallOfFame(db, NOW));
      await assertAllEqual(`parity (${phase}): /api/badges`, (db) =>
        badgesOf(db, ["alice", "bob", "carol", "frank", "stigone", "stigtwo"], NOW),
      );
    };

    await runParitySuite("initial");

    // Mutate: admin delete Bob's tied P1 lap + rename Alice -> Alicia + move a lap's board
    const bobId = "00000000-0000-4000-8000-000000000100";
    const aliceKey = "a".repeat(43);
    const aliceHash = await sha256Hex(aliceKey);
    for (const db of allDbs) {
      const d1 = d1Over(db);
      await deleteLaps({ db: d1, ghosts: fakeR2() }, [bobId], { refreshAutoAwards: true });
      db.prepare("INSERT OR IGNORE INTO drivers (name_key, key_hash, claimed_at, last_seen) VALUES (?, ?, ?, ?)").run("alice", aliceHash, NOW, NOW);
      const deps: BoardDeps = { db: d1, ghosts: fakeR2(), eventRule: () => null, now: () => NOW };
      await renameDriver(
        deps,
        new Request("https://librecorsa.org/api/drivers/rename", {
          method: "POST",
          body: JSON.stringify({ from: "Alice", to: "Alicia", driverKey: aliceKey }),
          headers: { "CF-Connecting-IP": "10.0.0.1" },
        }),
      );
      // Board-key UPDATE (verifies board_counts_laps_update trigger)
      db.prepare("UPDATE laps SET track_id = 'okayama' WHERE name_key = 'oldtimer'").run();
      await forgetSharedRows(d1);
    }

    check("migration 0019: triggers match laps after delete, rename & board move (fresh)", boardCountsLapsMatchesLaps(db0019) === null, boardCountsLapsMatchesLaps(db0019) ?? "");
    check("migration 0019: triggers match laps after delete, rename & board move (late)", boardCountsLapsMatchesLaps(dbLate0019) === null, boardCountsLapsMatchesLaps(dbLate0019) ?? "");

    await assertAllEqual("parity (post-mutations): /api/drivers/profile (Alicia)", (db) => driverProfile(db, new URL("https://x/api/drivers/profile?name=Alicia")));
    await runParitySuite("post-mutations");

    // Verify archived finished weeks are skipped in hallOfFameEvents once archived
    const preparedSqls: string[] = [];
    const trackedDb = d1Over(db0019, (s) => preparedSqls.push(s));
    // First call at NOW already archived 2026-W46; advance past PODIUMS_KEPT_MS to force recompute
    preparedSqls.length = 0;
    const hofAfterArchive = await hallOfFameEvents(trackedDb, NOW + PODIUMS_KEPT_MS + 1000);
    const podiumQueries = preparedSqls.filter((s) => s === WEEKLY_PODIUM_BOARD_SQL).length;
    check(
      "hallOfFameEvents: skips already-archived finished weeks on refresh (only queries current week)",
      podiumQueries === 1 && hofAfterArchive.some((e) => e.event === "2026-W46") && hofAfterArchive.some((e) => e.event === CURRENT_WEEK),
      `board_best top-3 queries=${podiumQueries}`,
    );
  }

  // 3. Seeded benchmark: before (pre-0017) vs after (0019) across all four endpoints ---------------------------------
  {
    const beforeDb = new DatabaseSync(":memory:");
    beforeDb.exec(PRE_0017);
    const afterDb = new DatabaseSync(":memory:");
    afterDb.exec(FULL_0019);

    const tracks = ["spielberg", "sachsenring", "okayama", "dunsfold", "grobnik", "chang", "oschersleben", "norisring"];
    const cars: VehicleModelId[] = ["lc26", "amg-gt3", "liana"];
    const classes: [string, string, string][] = [
      [ASSIST_PRESETS[0], SIM_REALISM_LEVELS[0], "dry"],
      [ASSIST_PRESETS[1], SIM_REALISM_LEVELS[0], "dry"],
      [ASSIST_PRESETS[0], SIM_REALISM_LEVELS[1], "wet"],
    ];

    beforeDb.exec("BEGIN");
    afterDb.exec("BEGIN");
    let lapCount = 0;
    for (const track of tracks) {
      for (const car of cars) {
        const phys = shippingLapPhysicsVersion(car, track);
        for (let d = 0; d < 25; d++) {
          for (let c = 0; c < classes.length; c++) {
            const [assists, realism, surface] = classes[c];
            insertLap([beforeDb, afterDb], {
              name: `Driver ${d}`,
              track,
              vehicle: car,
              physics: phys,
              ms: 70_000 + d * 120 + c * 400,
              assists,
              realism,
              surface,
              created: NOW + lapCount,
            });
            lapCount++;
          }
        }
      }
    }
    // 5 finished weeks + 1 current week + Middle Gear
    const weeks = ["2026-W45", "2026-W46", "2026-W47", "2026-W48", "2026-W49", CURRENT_WEEK];
    for (const week of weeks) {
      const phys = shippingLapPhysicsVersion("lc26", "spielberg");
      for (let d = 0; d < 15; d++) {
        insertLap([beforeDb, afterDb], { name: `Driver ${d}`, track: "spielberg", vehicle: "lc26", physics: phys, ms: 71_000 + d * 100, event: week });
        lapCount++;
      }
    }
    const mgPhys = shippingLapPhysicsVersion(MIDDLE_GEAR_CHALLENGE.vehicle, MIDDLE_GEAR_CHALLENGE.trackId);
    for (let d = 0; d < 15; d++) {
      insertLap([beforeDb, afterDb], {
        name: `Driver ${d}`,
        track: MIDDLE_GEAR_CHALLENGE.trackId,
        vehicle: MIDDLE_GEAR_CHALLENGE.vehicle,
        physics: mgPhys,
        ms: 78_000 + d * 100,
        event: MIDDLE_GEAR_CHALLENGE.id,
      });
      lapCount++;
    }
    beforeDb.exec("COMMIT");
    afterDb.exec("COMMIT");

    const capturePlans = async (db: DatabaseSync, fn: (env: Env) => Promise<unknown>) => {
      const seen: { sql: string; plan: string }[] = [];
      const env = {
        ONLINE_BOARD: "on",
        BOARD_DB: d1Over(db, (sql) => {
          if (!/^\s*(?:SELECT|WITH)\b/i.test(sql) || /\bshared_answers\b|\bdriver_awards\b/i.test(sql)) return;
          try {
            const p = (db.prepare(`EXPLAIN QUERY PLAN ${sql}`).all() as { detail: string }[]).map((r) => r.detail).join(" | ");
            seen.push({ sql, plan: p });
          } catch {
            // Query with bind params that need dummy values or missing table on pre-0017 probe
          }
        }),
        GHOSTS: fakeR2(),
      } as unknown as Env;
      const res = await fn(env);
      return { res, seen };
    };

    const beforeEnv = { ONLINE_BOARD: "on", BOARD_DB: d1Over(beforeDb), GHOSTS: fakeR2() } as unknown as Env;
    const afterEnv = { ONLINE_BOARD: "on", BOARD_DB: d1Over(afterDb), GHOSTS: fakeR2() } as unknown as Env;

    // Warm up archiving on both DBs so hall-of-fame steady-state is compared fairly
    await hallOfFame(beforeEnv.BOARD_DB!, NOW);
    await hallOfFame(afterEnv.BOARD_DB!, NOW);

    const totalLaps = (afterDb.prepare("SELECT COUNT(*) AS n FROM laps").get() as { n: number }).n;
    const totalBoardBest = (afterDb.prepare("SELECT COUNT(*) AS n FROM board_best").get() as { n: number }).n;
    const totalBoardCounts = (afterDb.prepare("SELECT COUNT(*) AS n FROM board_counts").get() as { n: number }).n;

    const bench = async (name: string, fn: (env: Env) => Promise<unknown>, iters = 25) => {
      await forgetSharedRows(beforeEnv.BOARD_DB!);
      await forgetSharedRows(afterEnv.BOARD_DB!);
      const beforeCap = await capturePlans(beforeDb, fn);
      const afterCap = await capturePlans(afterDb, fn);
      const beforeRes = JSON.stringify(beforeCap.res);
      const afterRes = JSON.stringify(afterCap.res);

      // Warmup before timing
      for (let i = 0; i < 5; i++) {
        await forgetSharedRows(beforeEnv.BOARD_DB!);
        await fn(beforeEnv);
        await forgetSharedRows(afterEnv.BOARD_DB!);
        await fn(afterEnv);
      }

      const t0 = performance.now();
      for (let i = 0; i < iters; i++) {
        await forgetSharedRows(beforeEnv.BOARD_DB!);
        await fn(beforeEnv);
      }
      const beforeMs = (performance.now() - t0) / iters;

      const t1 = performance.now();
      for (let i = 0; i < iters; i++) {
        await forgetSharedRows(afterEnv.BOARD_DB!);
        await fn(afterEnv);
      }
      const afterMs = (performance.now() - t1) / iters;
      const speedup = beforeMs / Math.max(0.001, afterMs);
      const afterScansLaps = afterCap.seen.some(
        (s) => /\b(?:FROM|JOIN)\s+laps\b/i.test(s.sql) && /\bSCAN (?:laps|l)\b/.test(s.plan),
      );
      check(
        `benchmark (${totalLaps} laps, ${totalBoardBest} board_best, ${totalBoardCounts} board_counts): ${name}`,
        beforeRes === afterRes && !afterScansLaps,
        `before=${beforeMs.toFixed(2)}ms, after=${afterMs.toFixed(2)}ms (${speedup.toFixed(1)}x), afterScanLaps=${afterScansLaps}`,
      );
    };

    const get = (env: Env, path: string) => {
      const url = new URL(`https://librecorsa.org${path}`);
      return handleApi(new Request(url), env, url).then((r) => r.json());
    };

    await bench("GET /api/drivers/profile", (env) => get(env, "/api/drivers/profile?name=Driver%205"));
    await bench("GET /api/stats/circuit (single car)", (env) => get(env, "/api/stats/circuit?track=spielberg&vehicle=lc26"));
    await bench("GET /api/stats/circuit (vehicle=all)", (env) => get(env, "/api/stats/circuit?track=spielberg&vehicle=all"));
    await bench("GET /api/hall-of-fame", (env) => hallOfFame(env.BOARD_DB!, NOW + PODIUMS_KEPT_MS + 5000));
    await bench("GET /api/badges", (env) => badgesOf(env.BOARD_DB!, ["driver 0", "driver 1", "driver 2", "driver 5"], NOW + PODIUMS_KEPT_MS + 5000));
  }

  if (failures > 0) {
    console.error(`\n${failures} board summary read check(s) failed.`);
    process.exit(1);
  }
  console.log("\nAll board summary read checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
