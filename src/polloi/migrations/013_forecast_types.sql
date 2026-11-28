-- A multi-outcome or numeric Forecast's Reference: one share per option, in option order. It
-- names the run, not the forecasts row, so `polloi runs discard` deletes it with the run.
CREATE TABLE forecast_references (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    shares TEXT NOT NULL CHECK (json_valid(shares)),
    source TEXT NOT NULL
);

-- An outcome may now be an option's text. Nothing references `resolutions`, so it is rebuilt
-- with its ids, which keep the correction log in order.
CREATE TABLE resolutions_new (
    id INTEGER PRIMARY KEY,
    question TEXT NOT NULL REFERENCES forecasts (run_id),
    outcome TEXT NOT NULL CHECK (trim(outcome) <> ''),
    note TEXT,
    recorded_on TEXT NOT NULL
);

INSERT INTO resolutions_new (id, question, outcome, note, recorded_on)
SELECT id, question, outcome, note, recorded_on FROM resolutions;

DROP TABLE resolutions;
ALTER TABLE resolutions_new RENAME TO resolutions;
CREATE INDEX resolutions_by_question ON resolutions (question, id);
