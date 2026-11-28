CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL
        CHECK (state IN ('planned', 'running', 'paused', 'waiting_on_batch', 'done')),
    params TEXT NOT NULL,
    note TEXT,
    over_allowance TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE calls (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    item TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    engine TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost REAL NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'invalid', 'error', 'missing')),
    content TEXT,
    error TEXT
);

CREATE INDEX calls_by_run ON calls (run_id, item);
CREATE INDEX calls_by_month ON calls (started_at, engine);
