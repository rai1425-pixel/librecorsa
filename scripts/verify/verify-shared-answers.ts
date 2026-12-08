/**
 * Shared answers (cloudflare/api/shared-answers.ts, migration 0015) on Node's SQLite with the real migrations:
 *   - an answer is worked out once and kept for its age; a stale one is refreshed by one request while the others keep
 *     answering from it; a refresh that fails is taken again after REFRESH_TAKEN_MS; one that can't be kept still answers
 *   - without the table (before migration 0015) every request works the answer out, as before
 *   - the badges and the Hall of Fame (awards.ts): the record-holders query runs once for any number of badge reads and
 *     names, the badges pick out the names asked for, and a lap taken off by hand or a renamed driver shows at once
 *
 *   npx tsx scripts/verify/verify-shared-answers.ts
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { badgesOf, contestedRecords, hallOfFame, moveDriverAwards, PODIUMS_KEPT_MS, RECORDS_KEPT_MS } from "../../cloudflare/api/awards";
import type { HallOfFameAnswer } from "../../src/lib/net/awards";
import { deleteLaps, driverNameKey } from "../../cloudflare/api/board";
import { forgetSharedRows, REFRESH_TAKEN_MS, sharedRows } from "../../cloudflare/api/shared-answers";
import type { D1Database } from "../../cloudflare/api/types";
import { shippingLapPhysicsVersion } from "../../src/lib/sim/lap-types";
import type { VehicleModelId } from "../../src/types/f1";
import { fakeD1, fakeR2 } from "../lib/fake-cloudflare";

const failures: string[] = [];
const check = (name: string, ok: boolean, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name.padEnd(76)} ${detail}`);
  if (!ok) failures.push(name);
};

const migrationsDir = join(__dirname, "..", "..", "cloudflare", "migrations");
const migrationFiles = readdirSync(migrationsDir).filter((f) => f.endsWith(".sql")).sort();
const schema = (files: string[]) => files.map((f) => readFileSync(join(migrationsDir, f), "utf8")).join("\n");
const FULL = schema(migrationFiles);
const PRE_0015 = schema(migrationFiles.filter((f) => f < "0015"));

const NOW = Date.UTC(2026, 10, 30, 12);
const MAX_AGE = 5 * 60_000;

/** A D1 that counts the statements whose SQL holds `needle`, and can refuse writes to shared_answers */
function counted(db: D1Database, needle: string): { db: D1Database; runs: () => number; refuseKeep: (on: boolean) => void } {
  let runs = 0;
  let refuse = false;
  const wrapped: D1Database = {
    ...db,
    prepare: (sql: string) => {
      if (sql.includes(needle)) runs++;
      if (refuse && sql.startsWith("INSERT INTO shared_answers")) {
        const fails = { bind: () => fails, run: async () => Promise.reject(new Error("D1_ERROR: string or blob too big")) };
        return fails as unknown as ReturnType<D1Database["prepare"]>;
      }
      return db.prepare(sql);
    },
    batch: db.batch.bind(db),
  };
  return { db: wrapped, runs: () => runs, refuseKeep: (on) => (refuse = on) };
}

let seq = 0;
async function addLap(db: D1Database, o: { name: string; track: string; vehicle: VehicleModelId; ms: number; event?: string }): Promise<string> {
  seq++;
  const id = `00000000-0000-4000-8000-${String(seq).padStart(12, "0")}`;
  await db
    .prepare(
      "INSERT INTO laps (id, track_id, vehicle, physics, event, assists, realism, surface, compound, name_key, driver_name, driver_code, lap_time_ms, s1_ms, s2_ms, s3_ms, recorded_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(id, o.track, o.vehicle, shippingLapPhysicsVersion(o.vehicle, o.track), o.event ?? "", "pro", "full", "dry", "soft", driverNameKey(o.name), o.name, o.name.slice(0, 3).toUpperCase(), o.ms, o.ms / 3, o.ms / 3, o.ms / 3, NOW, NOW + seq)
    .run();
  return id;
}

const recordBoards = (badges: Record<string, { type: string; boards?: { trackId: string; vehicle: string }[] }[]>, key: string) =>
  (badges[key]?.find((b) => b.type === "track_record")?.boards ?? []).map((b) => `${b.trackId}/${b.vehicle}`).sort().join(",");

async function main(): Promise<void> {
  // 1. sharedRows on its own ------------------------------------------------------------------------------------------
  {
    const db = fakeD1(FULL);
    let computed = 0;
    const compute = (rows: number[]) => async () => {
      computed++;
      return rows;
    };
    const first = await sharedRows(db, "k", NOW, MAX_AGE, compute([1, 2]));
    const second = await sharedRows(db, "k", NOW + MAX_AGE - 1, MAX_AGE, compute([3]));
    check("A first read works the answer out", computed === 1 && first.join() === "1,2", `computed ${computed}`);
    check("A read within its age answers from the kept rows", computed === 1 && second.join() === "1,2", second.join());

    // Stale: the first request takes the refresh; one arriving while it runs answers from the stale rows
    const stale = NOW + MAX_AGE + 1;
    let during: number[] = [];
    const refreshed = await sharedRows(db, "k", stale, MAX_AGE, async () => {
      computed++;
      during = await sharedRows(db, "k", stale + 5, MAX_AGE, compute([99]));
      return [4, 5];
    });
    check("A stale answer is worked out again by one request", refreshed.join() === "4,5" && computed === 2, `computed ${computed}`);
    check("Another request meanwhile answers from the stale rows, not working it out", during.join() === "1,2", during.join());
    const after = await sharedRows(db, "k", stale + 10, MAX_AGE, compute([99]));
    check("The refreshed rows are kept for the next request", after.join() === "4,5" && computed === 2, after.join());

    // A refresh that fails: the stale rows answer until REFRESH_TAKEN_MS has passed, then another request tries
    const stale2 = stale + MAX_AGE + 1;
    let threw = false;
    try {
      await sharedRows(db, "k", stale2, MAX_AGE, async () => {
        throw new Error("D1_ERROR: overloaded");
      });
    } catch {
      threw = true;
    }
    const held = await sharedRows(db, "k", stale2 + REFRESH_TAKEN_MS - 1, MAX_AGE, compute([7]));
    const retried = await sharedRows(db, "k", stale2 + REFRESH_TAKEN_MS + 1, MAX_AGE, compute([8]));
    check("A failed refresh holds the others to the stale rows for a while", threw && held.join() === "4,5", held.join());
    check("Then another request takes the refresh again", retried.join() === "8", retried.join());

    // Answers under other keys are their own
    const other = await sharedRows(db, "other", NOW, MAX_AGE, compute([42]));
    check("Each key keeps its own answer", other.join() === "42" && (await sharedRows(db, "k", stale2 + REFRESH_TAKEN_MS + 2, MAX_AGE, compute([0]))).join() === "8");

    // forgetSharedRows: the next read works it out again
    await forgetSharedRows(db);
    const afterForget = await sharedRows(db, "other", NOW + 1, MAX_AGE, compute([43]));
    check("A forgotten answer is worked out again", afterForget.join() === "43", afterForget.join());

    // An answer that can't be kept still answers, and the next request works it out again
    const c = counted(fakeD1(FULL), "SELECT 1");
    c.refuseKeep(true);
    let n = 0;
    const unkept = await sharedRows(c.db, "big", NOW, MAX_AGE, async () => [++n]);
    const unkeptAgain = await sharedRows(c.db, "big", NOW + 1, MAX_AGE, async () => [++n]);
    check("An answer the database can't keep still answers", unkept.join() === "1" && unkeptAgain.join() === "2", `${unkept} ${unkeptAgain}`);
  }

  // 2. Before migration 0015 ------------------------------------------------------------------------------------------
  {
    const db = fakeD1(PRE_0015);
    let computed = 0;
    for (let i = 0; i < 3; i++) await sharedRows(db, "k", NOW + i, MAX_AGE, async () => [++computed]);
    let forgot = true;
    try {
      await forgetSharedRows(db);
    } catch {
      forgot = false;
    }
    check("Without the table every request works the answer out, as before", computed === 3, `computed ${computed}`);
    check("Forgetting without the table does nothing and doesn't throw", forgot);
  }

  // 3. Badges and the Hall of Fame -------------------------------------------------------------------------------------
  const seed = async (db: D1Database) => {
    // Alice holds the contested record at Spielberg in the GT3 (6 drivers, so it stays contested with one lap less);
    // Bob at Sachsenring in the LC26 (5 drivers)
    for (const [i, name] of ["Alice", "Dave", "Rival1", "Rival2", "Rival3", "Rival5"].entries()) {
      await addLap(db, { name, track: "spielberg", vehicle: "amg-gt3", ms: 88_000 + i * 500 });
    }
    for (const [i, name] of ["Bob", "Dave", "Rival1", "Rival2", "Rival4"].entries()) {
      await addLap(db, { name, track: "sachsenring", vehicle: "lc26", ms: 62_000 + i * 500 });
    }
  };
  {
    const raw = fakeD1(FULL);
    await seed(raw);
    const c = counted(raw, "WHERE c.event = '' AND c.drivers >= ?");
    const db = c.db;
    const names = [["alice"], ["bob", "dave"], ["alice", "bob", "rival1"], ["nobody"]];
    const reads = [];
    for (let i = 0; i < 20; i++) reads.push(await badgesOf(db, names[i % names.length], NOW + i * 1000));
    const hof = (await hallOfFame(db, NOW + 30_000)).body as HallOfFameAnswer;
    check("Twenty badge reads of different names and the Hall of Fame rank the laps once", c.runs() === 1, `${c.runs()} runs`);
    check("Badges: the record is on its holder's name only", recordBoards(reads[0], "alice") === "spielberg/amg-gt3" && recordBoards(reads[1], "bob") === "sachsenring/lc26" && recordBoards(reads[1], "dave") === "", `${recordBoards(reads[0], "alice")} | ${recordBoards(reads[1], "bob")}`);
    check("Badges: a read of several names gives each its own records", recordBoards(reads[2], "alice") === "spielberg/amg-gt3" && recordBoards(reads[2], "bob") === "sachsenring/lc26" && !reads[2].rival1 && !reads[3].nobody);
    check("Hall of Fame: the record holders come from the same rows", hof.recordHolders.overall.map((h) => h.nameKey).sort().join() === "alice,bob", hof.recordHolders.overall.map((h) => h.nameKey).join());

    // A faster lap by Dave (in place of his slower one, as an upload does) shows once the records are older than
    // RECORDS_KEPT_MS
    await raw.prepare("UPDATE laps SET lap_time_ms = 87000 WHERE name_key = 'dave' AND track_id = 'spielberg'").run();
    const soon = await badgesOf(db, ["alice", "dave"], NOW + RECORDS_KEPT_MS - 1);
    const later = await badgesOf(db, ["alice", "dave"], NOW + RECORDS_KEPT_MS + 1);
    check("A new record shows within RECORDS_KEPT_MS, not per request", recordBoards(soon, "alice") === "spielberg/amg-gt3" && recordBoards(later, "dave") === "spielberg/amg-gt3" && recordBoards(later, "alice") === "", `${recordBoards(later, "dave")}`);
    check("The record-holders query ran once more for it", c.runs() === 2, `${c.runs()} runs`);

    // A lap taken off by hand: the record goes at once
    const daveLap = (await raw.prepare("SELECT id FROM laps WHERE name_key = 'dave' AND track_id = 'spielberg' ORDER BY lap_time_ms LIMIT 1").first<{ id: string }>())!.id;
    await deleteLaps({ db: raw, ghosts: fakeR2() }, [daveLap], { refreshAutoAwards: true });
    const afterDelete = await badgesOf(db, ["alice", "dave"], NOW + RECORDS_KEPT_MS + 2);
    check("A lap taken off by hand leaves the records at once", recordBoards(afterDelete, "alice") === "spielberg/amg-gt3" && recordBoards(afterDelete, "dave") === "", recordBoards(afterDelete, "dave"));

    // A renamed driver: the record follows the name at once
    await raw.prepare("UPDATE laps SET name_key = 'alicia', driver_name = 'Alicia' WHERE name_key = 'alice'").run();
    await moveDriverAwards(raw, "alice", "alicia", "Alicia");
    const afterRename = await badgesOf(db, ["alice", "alicia"], NOW + RECORDS_KEPT_MS + 3);
    check("A renamed driver's record follows the name at once", recordBoards(afterRename, "alicia") === "spielberg/amg-gt3" && recordBoards(afterRename, "alice") === "");

    // A driver who holds no record nor podium changes their name: the kept answers stay as they are
    const runsBefore = c.runs();
    await moveDriverAwards(raw, "rival4", "rival4b", "Rival4b");
    await badgesOf(db, ["alicia"], NOW + RECORDS_KEPT_MS + 4);
    check("Renaming a driver with no record leaves the records kept", c.runs() === runsBefore, `${c.runs() - runsBefore} runs`);
    const kept = await raw.prepare("SELECT key FROM shared_answers WHERE at = 0").all<{ key: string }>();
    check("...and no answer is made stale by it", kept.results.length === 0, kept.results.map((k) => k.key).join());
  }
  {
    // The weekly podiums: kept for PODIUMS_KEPT_MS, then read again
    const raw = fakeD1(FULL);
    const c = counted(raw, "WHERE event > '' AND drivers > 0");
    const week = "2026-W49";
    await addLap(raw, { name: "Alice", track: "spielberg", vehicle: "amg-gt3", ms: 88_000, event: week });
    const at = Date.UTC(2026, 11, 2, 12); // during 2026-W49
    const one = (await hallOfFame(c.db, at)).body as HallOfFameAnswer;
    await addLap(raw, { name: "Bob", track: "spielberg", vehicle: "amg-gt3", ms: 87_000, event: week });
    const two = (await hallOfFame(c.db, at + PODIUMS_KEPT_MS - 1)).body as HallOfFameAnswer;
    const runsWithin = c.runs();
    const three = (await hallOfFame(c.db, at + PODIUMS_KEPT_MS + 1)).body as HallOfFameAnswer;
    const podium = (a: HallOfFameAnswer) => a.events.find((e) => e.event === week)?.podium.map((p) => p.nameKey).join(",") ?? "";
    check("Weekly podiums are read once within PODIUMS_KEPT_MS", podium(one) === "alice" && podium(two) === "alice" && runsWithin === 1, `${podium(two)} ${runsWithin}`);
    check("Then read again with the new lap", podium(three) === "bob,alice" && c.runs() === 2, `${podium(three)} ${c.runs()}`);
  }

  // 4. Records kept from before a deploy that changes them don't survive it (the keys carry a version) ------------------
  {
    const db = fakeD1(FULL);
    await seed(db);
    await db.prepare("INSERT INTO shared_answers (key, body, at) VALUES ('contested-records:0', '[{\"bad\":1}]', ?)").bind(NOW).run();
    const rows = await contestedRecords(db, NOW);
    check("contestedRecords reads its own key", rows.length === 2 && rows.every((r) => typeof r.name_key === "string"), `${rows.length} rows`);
  }

  if (failures.length > 0) {
    console.error(`\n${failures.length} check(s) failed`);
    process.exit(1);
  }
  console.log("\nAll shared answer checks passed");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
