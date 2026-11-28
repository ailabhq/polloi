-- `calls` becomes a ledger. A call's row is written 'pending' at its estimated cost before the
-- request is sent, and settled to what the reply reports. A row that never settles, because
-- the process stopped mid-request, keeps its estimate, so month spend counts every request
-- that may have been billed. `allowance` is what the row books to, fixed when it is written,
-- so a credit set later in the month leaves earlier spend where it was booked.
CREATE TABLE ledger (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    item TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    engine TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    allowance TEXT,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost REAL NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'ok', 'invalid', 'error', 'missing')),
    content TEXT,
    error TEXT,
    cache_read INTEGER,
    cache_write INTEGER,
    batch_id TEXT REFERENCES batches (id),
    CHECK ((status = 'pending') = (ended_at IS NULL))
);

-- Before the ledger, an engine's spend booked to the allowance today's config names for it,
-- so earlier rows keep a NULL allowance, which budget._booked books that way.
INSERT INTO ledger
SELECT
    id, run_id, item, attempt, engine, model, model_version, NULL,
    tokens_in, tokens_out, cost, started_at, ended_at, status, content, error,
    cache_read, cache_write, batch_id
FROM calls;

-- A Batch sent and not yet collected, or a Batch create with no stored reply, gets the pending
-- rows that collecting it settles. Its estimate was never stored, so they hold $0 until then.
INSERT INTO ledger (run_id, item, attempt, engine, model, model_version, allowance, cost,
    started_at, status, batch_id)
SELECT b.run_id, i.item, 0, b.engine, a.model, '', NULL, 0, b.submitted_at, 'pending', b.id
FROM batches b
JOIN batch_items i ON i.batch_id = b.id
JOIN asks a ON a.run_id = b.run_id AND a.item = i.item
WHERE b.collected_at IS NULL;

INSERT INTO ledger (run_id, item, attempt, engine, model, model_version, allowance, cost,
    started_at, status)
SELECT s.run_id, j.value, 0, s.engine, a.model, '', NULL, 0, s.sent_at, 'pending'
FROM batch_sends s, json_each(s.items) j
JOIN asks a ON a.run_id = s.run_id AND a.item = j.value;

DROP TABLE calls;
ALTER TABLE ledger RENAME TO calls;
CREATE INDEX calls_by_run ON calls (run_id, item);
CREATE INDEX calls_by_month ON calls (started_at, allowance);
