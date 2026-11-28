-- One row per Forecast run. `question` names the question's first run, so every re-ask shares
-- one outcome. The Reference lives here, apart from the run params that prompts are built from.
CREATE TABLE forecasts (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    question TEXT NOT NULL REFERENCES forecasts (run_id),
    reference REAL CHECK (reference BETWEEN 0 AND 1),
    reference_source TEXT,
    CHECK ((reference IS NULL) = (reference_source IS NULL))
);

CREATE INDEX forecasts_by_question ON forecasts (question);

-- Every outcome recorded for a question, oldest first; the last row is the outcome, and the
-- earlier rows are the values it replaced with the dates they were recorded.
CREATE TABLE resolutions (
    id INTEGER PRIMARY KEY,
    question TEXT NOT NULL REFERENCES forecasts (run_id),
    outcome TEXT NOT NULL CHECK (outcome IN ('yes', 'no', 'void')),
    note TEXT,
    recorded_on TEXT NOT NULL
);

CREATE INDEX resolutions_by_question ON resolutions (question, id);

INSERT INTO forecasts (run_id, question)
SELECT id, id FROM runs
WHERE kind = 'poll' AND json_extract(params, '$.question.kind') = 'forecast';
