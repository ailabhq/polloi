-- A Control replays Replicate `of_replicate` from `round`, its Event's round, without Event
-- number `event` (0-based, in Seed order). Its forum rows carry `replicate` = its own number,
-- above every Replicate's; their rows before `round` are copies of the Replicate's.
-- `polloi simulate` writes every Control's row when it creates the run, so a Simulation with
-- none was stored before Controls existed.
CREATE TABLE controls (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    of_replicate INTEGER NOT NULL,
    event INTEGER NOT NULL,
    round INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate),
    UNIQUE (run_id, of_replicate, event)
);

-- Each Replicate's and Control's values per round, over all Personas with families weighted
-- equally (family '') and per family. `polloi readout` rewrites them from the Stances.
CREATE TABLE readout (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    family TEXT NOT NULL,
    direction REAL,
    churn REAL,
    spread REAL,
    personas INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate, round, family)
);
