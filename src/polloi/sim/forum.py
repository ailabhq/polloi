import math
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

ROUND_SECONDS = 45_000
"""One round counts as Reddit's 12.5-hour decay step, so a post one round newer ranks level
with an older post that has ten times its net votes."""


# Adapted from `calculate_hot_score` in camel-ai/oasis, oasis/social_platform/recsys.py
# (https://github.com/camel-ai/oasis, commit ccd03a7), Copyright 2023 CAMEL-AI.org,
# Apache License 2.0. Changed: age is the round a post was written in, not its timestamp.
def hot_score(up: int, down: int, written: int) -> float:
    s = up - down
    order = math.log(max(abs(s), 1), 10)
    sign = 1 if s > 0 else -1 if s < 0 else 0
    return round(sign * order + written * ROUND_SECONDS / 45000, 7)


@dataclass(frozen=True)
class Reply:
    id: int
    round: int
    persona: int
    parent: int
    """The post or reply this one answers."""
    text: str


@dataclass(frozen=True)
class Post:
    id: int
    round: int
    persona: int
    text: str
    up: int
    down: int
    replies: tuple[Reply, ...]
    """Every reply in the thread, oldest first."""


@dataclass(frozen=True)
class Forum:
    """One Replicate's forum as it stood at the start of `round`: only earlier rounds' items."""

    round: int
    posts: tuple[Post, ...]
    """Oldest first."""

    def replies(self) -> Iterator[Reply]:
        for post in self.posts:
            yield from post.replies

    def authors(self) -> dict[int, int]:
        """The Persona behind each post and reply id."""
        return {
            **{p.id: p.persona for p in self.posts},
            **{r.id: r.persona for r in self.replies()},
        }

    @classmethod
    def load(cls, db: sqlite3.Connection, run_id: str, replicate: int, round: int) -> "Forum":
        key = (run_id, replicate, round)
        rows = db.execute(
            "SELECT id, round, persona, parent, text FROM posts"
            " WHERE run_id = ? AND replicate = ? AND round < ? ORDER BY id",
            key,
        ).fetchall()
        votes = {
            item: (up, down)
            for item, up, down in db.execute(
                "SELECT item, SUM(up), SUM(1 - up) FROM votes"
                " WHERE run_id = ? AND replicate = ? AND round < ? GROUP BY item",
                key,
            )
        }
        thread: dict[int, int] = {}
        replies: dict[int, list[Reply]] = {}
        for row in rows:
            parent = row["parent"]
            thread[row["id"]] = row["id"] if parent is None else thread[parent]
            if parent is not None:
                reply = Reply(row["id"], row["round"], row["persona"], parent, row["text"])
                replies[thread[parent]].append(reply)
            else:
                replies[row["id"]] = []
        posts = tuple(
            Post(
                row["id"],
                row["round"],
                row["persona"],
                row["text"],
                *votes.get(row["id"], (0, 0)),
                tuple(replies[row["id"]]),
            )
            for row in rows
            if row["parent"] is None
        )
        return cls(round, posts)


@dataclass(frozen=True)
class Write:
    text: str
    reply_to: int | None
    """The post or reply this answers; None for a new post."""


@dataclass(frozen=True)
class Vote:
    item: int
    up: bool


@dataclass(frozen=True)
class Act:
    """One Persona's checked reply in one round."""

    stance: float
    write: Write | None
    votes: tuple[Vote, ...]

    def to_json(self) -> dict[str, Any]:
        """The shape the prompt asks for."""
        return {
            "stance": int(self.stance) if self.stance.is_integer() else self.stance,
            "write": None
            if self.write is None
            else {"reply_to": self.write.reply_to, "text": self.write.text},
            "votes": [{"id": v.item, "dir": "up" if v.up else "down"} for v in self.votes],
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "Act":
        write = raw["write"]
        return cls(
            float(raw["stance"]),
            Write(write["text"], write["reply_to"]) if write else None,
            tuple(Vote(v["id"], v["dir"] == "up") for v in raw["votes"]),
        )


def apply_round(
    db: sqlite3.Connection, run_id: str, replicate: int, round: int, acts: Mapping[int, Act]
) -> None:
    """Add the round's posts, replies, votes, and Stances, and mark the round done, at once.

    Ids follow Persona order, so a round applied again after a crash gets the same ids.
    """
    db.execute("BEGIN IMMEDIATE")
    try:
        (next_id,) = db.execute(
            "SELECT COALESCE(MAX(id), 0) + 1 FROM posts WHERE run_id = ? AND replicate = ?",
            (run_id, replicate),
        ).fetchone()
        for persona in sorted(acts):
            act = acts[persona]
            key = (run_id, replicate, round, persona)
            db.execute(
                "INSERT INTO stances (run_id, replicate, round, persona, stance)"
                " VALUES (?, ?, ?, ?, ?)",
                (*key, act.stance),
            )
            if act.write:
                db.execute(
                    "INSERT INTO posts (run_id, replicate, id, round, persona, parent, text)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        replicate,
                        next_id,
                        round,
                        persona,
                        act.write.reply_to,
                        act.write.text,
                    ),
                )
                next_id += 1
            db.executemany(
                "INSERT INTO votes (run_id, replicate, round, persona, item, up)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                ((*key, v.item, v.up) for v in act.votes),
            )
        db.execute(
            "INSERT INTO rounds (run_id, replicate, round) VALUES (?, ?, ?)",
            (run_id, replicate, round),
        )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
