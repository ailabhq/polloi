-- What the user said in each turn of a Follow-up, a run of kind `followup` whose params name its
-- parent run, Persona, and Replicate. A turn's reply is the run's `calls` row for item
-- `turn:<n>`, so no reply is stored twice.
CREATE TABLE followup_turns (
    run_id TEXT NOT NULL REFERENCES runs (id),
    turn INTEGER NOT NULL CHECK (turn >= 1),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, turn)
);
