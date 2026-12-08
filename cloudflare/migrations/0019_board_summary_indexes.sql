-- Summary indexes and lap counts for hot read endpoints (profile.ts, stats.ts, awards.ts),
-- extending board_best and board_counts from migration 0017_board_best.sql.
--
-- board_best_driver: seeks a driver's open-board entries directly for /api/drivers/profile.
-- board_counts_event: seeks contested open boards (event = '' AND drivers >= N) and active
-- weekly boards (event > '' AND drivers > 0) for /api/hall-of-fame and /api/badges.
-- board_counts.laps: trigger-maintained lap count per board so /api/stats/circuit reads
-- open-board stored lap totals from board_counts without scanning `laps`.

CREATE INDEX IF NOT EXISTS board_best_driver
  ON board_best (name_key, event, track_id, vehicle, physics);

CREATE INDEX IF NOT EXISTS board_counts_event
  ON board_counts (event, drivers, track_id, vehicle, physics);

ALTER TABLE board_counts ADD COLUMN laps INTEGER NOT NULL DEFAULT 0;

-- Backfill stored lap counts per board from existing laps rows
INSERT INTO board_counts (track_id, vehicle, physics, event, drivers, laps)
SELECT track_id, vehicle, physics, event, 0, COUNT(*)
FROM laps
GROUP BY track_id, vehicle, physics, event
ON CONFLICT (track_id, vehicle, event, physics) DO UPDATE SET laps = excluded.laps;

-- Keep board_counts.laps in sync on lap inserts, deletions, and board moves
CREATE TRIGGER IF NOT EXISTS board_counts_laps_insert AFTER INSERT ON laps
BEGIN
  INSERT INTO board_counts (track_id, vehicle, physics, event, drivers, laps)
  VALUES (NEW.track_id, NEW.vehicle, NEW.physics, NEW.event, 0, 1)
  ON CONFLICT (track_id, vehicle, event, physics) DO UPDATE SET laps = laps + 1;
END;

CREATE TRIGGER IF NOT EXISTS board_counts_laps_delete AFTER DELETE ON laps
BEGIN
  UPDATE board_counts SET laps = MAX(0, laps - 1)
  WHERE track_id = OLD.track_id AND vehicle = OLD.vehicle AND physics = OLD.physics AND event = OLD.event;
END;

CREATE TRIGGER IF NOT EXISTS board_counts_laps_update AFTER UPDATE OF track_id, vehicle, physics, event ON laps
WHEN OLD.track_id != NEW.track_id OR OLD.vehicle != NEW.vehicle OR OLD.physics != NEW.physics OR OLD.event != NEW.event
BEGIN
  UPDATE board_counts SET laps = MAX(0, laps - 1)
  WHERE track_id = OLD.track_id AND vehicle = OLD.vehicle AND physics = OLD.physics AND event = OLD.event;
  INSERT INTO board_counts (track_id, vehicle, physics, event, drivers, laps)
  VALUES (NEW.track_id, NEW.vehicle, NEW.physics, NEW.event, 0, 1)
  ON CONFLICT (track_id, vehicle, event, physics) DO UPDATE SET laps = laps + 1;
END;
