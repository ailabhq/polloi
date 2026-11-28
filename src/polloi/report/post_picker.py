"""Which forum posts the Diffusion Report model reads: code picks them, so the model sees
arguments from around each Event, or from the first and last rounds of a run without Events,
and never the whole forum, a vote, or a Stance."""

import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import chain, zip_longest

from polloi.seed import Event
from polloi.sim.forum import hot_score

HOT = 5
"""The most top items by hot score taken from each window of each Replicate: before and after
each Event, or round 1 and the last round when the run has no Event."""


@dataclass(frozen=True)
class Item:
    """A post or reply on a Replicate's forum, which every Event runs in."""

    replicate: int
    id: int
    round: int
    persona: int
    parent: int | None
    text: str


@dataclass(frozen=True)
class Vote:
    replicate: int
    round: int
    item: int
    up: bool


@dataclass(frozen=True)
class Picked:
    items: tuple[Item, ...]
    """By Replicate, then id."""
    forum: int
    """Every item on the Replicates' forums."""
    reacting: int
    """Items written in an Event's round or the round after."""
    unread: int
    """Of those, the ones the cap left out."""


def load(db: sqlite3.Connection, run_id: str, replicates: int) -> tuple[list[Item], list[Vote]]:
    """Every item and vote on the run's Replicates. Controls are stored under numbers above
    the last Replicate's, so none of theirs is read."""
    items = [
        Item(r["replicate"], r["id"], r["round"], r["persona"], r["parent"], r["text"])
        for r in db.execute(
            "SELECT replicate, id, round, persona, parent, text FROM posts"
            " WHERE run_id = ? AND replicate BETWEEN 1 AND ? ORDER BY replicate, id",
            (run_id, replicates),
        )
    ]
    votes = [
        Vote(r["replicate"], r["round"], r["item"], bool(r["up"]))
        for r in db.execute(
            "SELECT replicate, round, item, up FROM votes"
            " WHERE run_id = ? AND replicate BETWEEN 1 AND ?",
            (run_id, replicates),
        )
    ]
    return items, votes


def _by_heat(items: Iterable[Item], votes: Sequence[Vote], at: int) -> list[Item]:
    """`items` hottest first, by the votes cast before round `at`, ties to the older item."""
    up: dict[int, int] = {}
    down: dict[int, int] = {}
    for v in votes:
        if v.round < at:
            tally = up if v.up else down
            tally[v.item] = tally.get(v.item, 0) + 1

    def heat(i: Item) -> float:
        return hot_score(up.get(i.id, 0), down.get(i.id, 0), i.round)

    return sorted(items, key=lambda i: (-heat(i), i.id))


def _windows(events: Sequence[Event], rounds: int) -> list[tuple[range, int]]:
    """The rounds each top-items window takes from, and the round before which its votes count:
    before each Event and after the round that follows it, or round 1 and the last round of a
    run without Events, both by every vote cast."""
    if not events:
        return [(range(1, 2), rounds + 1), (range(rounds, rounds + 1), rounds + 1)]
    return [
        window
        for e in events
        for window in ((range(1, e.round), e.round), (range(e.round + 2, rounds + 1), rounds + 1))
    ]


def pick_posts(
    items: Sequence[Item],
    votes: Sequence[Vote],
    events: Sequence[Event],
    rounds: int,
    budget: int,
    cost: Callable[[Item], int],
) -> Picked:
    """Every item written in an Event's round k or round k + 1, and each Replicate's top items
    by hot score from before round k and from after round k + 1, or from round 1 and the last
    round when there is no Event, posts and replies alike, as the forum is mostly reply
    threads. Each Replicate's hottest item in each window goes first, then the Event replies,
    then more top items, taking from each Replicate in turn and skipping any item that would
    pass `budget`, in the units `cost` counts."""
    replicates = sorted({i.replicate for i in items})
    own = {r: [i for i in items if i.replicate == r] for r in replicates}
    cast = {r: [v for v in votes if v.replicate == r] for r in replicates}
    near = {(i.replicate, i.id) for i in items if any(0 <= i.round - e.round <= 1 for e in events)}
    hot = {
        r: [
            _by_heat((i for i in own[r] if i.round in span), cast[r], at)[:HOT]
            for span, at in _windows(events, rounds)
        ]
        for r in replicates
    }

    def ranked(rank: int) -> list[Item]:
        return [s[rank] for r in replicates for s in hot[r] if len(s) > rank]

    reacting = [[i for i in own[r] if (r, i.id) in near] for r in replicates]
    order = chain(
        ranked(0),
        (i for turn in zip_longest(*reacting) for i in turn if i is not None),
        *(ranked(rank) for rank in range(1, HOT)),
    )
    taken: dict[tuple[int, int], Item] = {}
    spent = 0
    for item in order:
        key = (item.replicate, item.id)
        if key in taken or spent + cost(item) > budget:
            continue
        taken[key] = item
        spent += cost(item)
    return Picked(
        tuple(taken[k] for k in sorted(taken)),
        len(items),
        len(near),
        len(near - set(taken)),
    )
