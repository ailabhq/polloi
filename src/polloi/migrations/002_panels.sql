CREATE TABLE panels (
    name TEXT PRIMARY KEY,
    seed INTEGER NOT NULL,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('audience', 'records', 'experts')),
    source TEXT NOT NULL,
    size INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE personas (
    panel TEXT NOT NULL REFERENCES panels (name),
    persona INTEGER NOT NULL,
    card TEXT NOT NULL,
    PRIMARY KEY (panel, persona)
);

CREATE TRIGGER panels_never_change BEFORE UPDATE ON panels
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;

CREATE TRIGGER personas_never_change BEFORE UPDATE ON personas
BEGIN
    SELECT RAISE(ABORT, 'a Panel never changes in place; draw a new one');
END;
