-- A feed slot whose rule found no post takes a random one and is stored as `fallback:` and that
-- rule, so the forum checks can count fallbacks. Runs stored before this kept such a
-- slot as `random`, and their params lack `fallbacks_recorded`. SQLite cannot widen a CHECK in
-- place, so the table is rebuilt.
CREATE TABLE feed_slots_017 (
    run_id TEXT NOT NULL REFERENCES runs (id),
    replicate INTEGER NOT NULL,
    round INTEGER NOT NULL,
    persona INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN (
        'hot', 'newest', 'replies_to_you', 'random',
        'fallback:newest', 'fallback:replies_to_you', 'fallback:random'
    )),
    post INTEGER NOT NULL,
    PRIMARY KEY (run_id, replicate, round, persona, slot)
);
INSERT INTO feed_slots_017 (run_id, replicate, round, persona, slot, kind, post)
    SELECT run_id, replicate, round, persona, slot, kind, post FROM feed_slots;
DROP TABLE feed_slots;
ALTER TABLE feed_slots_017 RENAME TO feed_slots;

-- Whether a turn let write was offered a reply as well as a new post: one with fewer than 2 posts
-- by others left unseen is offered only a new post. A turn stored before this reads 1, as from
-- round 2 on every turn let write was offered both.
ALTER TABLE turns ADD COLUMN may_reply INTEGER NOT NULL DEFAULT 1 CHECK (may_reply IN (0, 1));
