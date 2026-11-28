-- Each Persona a Simulation casts: its stable handle on the forum and its model, fixed at creation.
CREATE TABLE sim_personas (
    run_id TEXT NOT NULL REFERENCES runs (id),
    persona INTEGER NOT NULL,
    handle TEXT NOT NULL,
    model TEXT NOT NULL,
    PRIMARY KEY (run_id, persona),
    UNIQUE (run_id, handle)
);

-- One Persona's call in one round: its write gate, the feed it read, the exact messages sent, and
-- the checked reply. A round's turns are written together before its first call, so a resumed
-- round sends the same messages and calls only the turns still planned.
CREATE TABLE turns (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    may_write INTEGER NOT NULL CHECK (may_write IN (0, 1)),
    feed TEXT NOT NULL,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'ok', 'missing')),
    reply TEXT,
    PRIMARY KEY (run_id, replicate, round, persona)
);

CREATE TABLE feed_slots (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('hot', 'newest', 'replies_to_you', 'random')),
    post INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate, round, persona, slot)
);

-- Posts and replies; a reply's parent is the post or reply it answers.
CREATE TABLE posts (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    id INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    parent INTEGER,
    text TEXT NOT NULL,
    PRIMARY KEY (run_id, replicate, id)
);

-- Votes count toward a post's hot score only; no prompt ever shows a count.
CREATE TABLE votes (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    item INTEGER NOT NULL,
    up INTEGER NOT NULL CHECK (up IN (0, 1)),
    PRIMARY KEY (run_id, replicate, round, persona, item)
);

CREATE TABLE stances (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    stance REAL NOT NULL CHECK (stance BETWEEN 0 AND 10),
    PRIMARY KEY (run_id, replicate, round, persona)
);

-- A round whose posts, votes, and Stances are applied; written in the same transaction as they are.
CREATE TABLE rounds (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate, round)
);
