-- A Forecast question's Resolution source: the Manifold market it was linked to when first asked.
-- It names the question's first run, so `polloi runs discard` deletes it with that run.
CREATE TABLE resolution_sources (
    question TEXT PRIMARY KEY REFERENCES runs (id),
    market_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL
);

-- When a Reference was fetched from the Resolution source; null for one given by hand.
ALTER TABLE forecasts ADD COLUMN reference_fetched_at TEXT;
