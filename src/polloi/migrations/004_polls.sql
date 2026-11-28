-- Every call a Poll plans, written when the run is created; resume asks the rows still planned.
CREATE TABLE asks (
    run_id TEXT NOT NULL REFERENCES runs (id),
    item TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('estimate', 'voice', 'expert')),
    model TEXT NOT NULL,
    persona INTEGER,
    shown TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'ok', 'missing')),
    answer TEXT,
    PRIMARY KEY (run_id, item)
);
