-- A Message Batch a run sent. The row is written in the step that submits the batch, so a
-- resume collects it instead of paying for a second one.
CREATE TABLE batches (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    engine TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    collected_at TEXT
);

CREATE TABLE batch_items (
    batch_id TEXT NOT NULL REFERENCES batches (id),
    custom_id TEXT NOT NULL,
    item TEXT NOT NULL,
    PRIMARY KEY (batch_id, custom_id)
);

-- A Batch create whose reply is not stored yet. The row is written before the create call and
-- replaced by a batches row once Anthropic names the Batch, so a lost reply or a dead process
-- leaves the marker that every custom_id of the Batch starts with, and a resume finds the
-- Batch by it instead of paying for a second one. `items` is a JSON list: custom_id
-- `<marker>-<i>` asks for items[i].
CREATE TABLE batch_sends (
    marker TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    engine TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    items TEXT NOT NULL
);

ALTER TABLE calls ADD COLUMN cache_read INTEGER;
ALTER TABLE calls ADD COLUMN cache_write INTEGER;
ALTER TABLE calls ADD COLUMN batch_id TEXT REFERENCES batches (id);

-- Anthropic's count of a Claude ask's prompt tokens, and of those through its cache marker,
-- for the cost estimate. NULL for other engines, and for a prompt with no marker.
ALTER TABLE asks ADD COLUMN prompt_tokens INTEGER;
ALTER TABLE asks ADD COLUMN cached_tokens INTEGER;
