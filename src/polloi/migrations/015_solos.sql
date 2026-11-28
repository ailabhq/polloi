-- A Solo plays Replicate `of_replicate`'s Personas and Events from round 1 with no forum: each
-- round it shows only the Events pinned in it and asks for the Stance alone. Its rows carry
-- `replicate` = its own number, above every Control's. `polloi simulate` writes every Solo's row
-- when it creates the run, so a Simulation with none was stored before Solos existed or ran
-- with `--solos 0`.
CREATE TABLE solos (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    of_replicate INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate),
    UNIQUE (run_id, of_replicate)
);
