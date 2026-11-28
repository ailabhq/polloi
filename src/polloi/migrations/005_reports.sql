-- The exact messages a run sent its Report model, so anyone can check what it was told.
CREATE TABLE report_prompts (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    messages TEXT NOT NULL
);
