import json
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from polloi import panels
from polloi.budget import money
from polloi.engines import Caller, prompt_tokens, tokens
from polloi.sim.forum import Act
from polloi.sim.persona_turn import (
    TOKENS_OUT,
    WINDOW,
    solo_feed,
    solo_instruction,
    system_prompt,
)
from polloi.sim.simulate import Simulation, Track, load_cast, simulate_track, track_line
from polloi.words import plural

if TYPE_CHECKING:
    from polloi.runs import OnProgress, Run

FIRST_TOKENS = 150
"""Estimated input tokens round 1's empty feed and question add to the stable prefix."""
ROUND_TOKENS = 450
"""Estimated input tokens each later round adds, until the memory window and the feeds fill
by round WINDOW + 2. Live runs averaged 420, 663, 1014, 1503, and 1818 tokens in rounds 1 to 5,
then 2,000 to 2,500; 650 a remembered round overestimated a 6-round run by 43%."""
FORUM_TABLES = ("turns", "feed_slots", "posts", "votes", "stances", "rounds")
"""Every table keyed by run, `replicate`, and round: what a Control copies from its Replicate."""
SOLOS = "solos"
"""The plan part of every Solo, beside the Replicates' (None) and each Event's Controls'."""
SOLO_REPLY_TOKENS = tokens(json.dumps(Act(10.0, None, ()).to_json()))
"""A remembered Stance-only reply, at its longest Stance."""


def plan(sim: Simulation, solos: int) -> list[Track]:
    """Every track a new run plays, in play order: each Replicate, then its Controls, one per
    Event in Seed order, then its Solo if it is one of the first `solos`. Control numbers follow
    the last Replicate's, and Solo numbers the last Control's."""
    events = len(sim.events)
    last = sim.replicates * (1 + events)
    out: list[Track] = []
    for r in range(1, sim.replicates + 1):
        out.append(Track(r, r))
        out += [
            Track(sim.replicates + (r - 1) * events + i + 1, r, i, event.round)
            for i, event in enumerate(sim.events)
        ]
        if r <= solos:
            out.append(Track(last + r, last + r, solo_of=r))
    return out


def save_tracks(db: sqlite3.Connection, run_id: str, sim: Simulation, solos: int) -> None:
    """Record every Control and Solo of a new run, inside the transaction that creates it."""
    planned = plan(sim, solos)
    db.executemany(
        "INSERT INTO controls (run_id, replicate, of_replicate, event, round) VALUES (?, ?, ?, ?, ?)",
        (
            (run_id, t.number, t.replicate, t.dropped, t.start)
            for t in planned
            if t.dropped is not None
        ),
    )
    db.executemany(
        "INSERT INTO solos (run_id, replicate, of_replicate) VALUES (?, ?, ?)",
        ((run_id, t.number, t.solo_of) for t in planned if t.solo_of is not None),
    )


def tracks(db: sqlite3.Connection, run_id: str, sim: Simulation) -> list[Track]:
    """The run's tracks in play order: each Replicate, then the Controls `controls` records for
    it, then the Solo `solos` records for it. A run stored before Controls or Solos existed has
    none."""
    controls: dict[int, list[Track]] = {}
    for r in db.execute(
        "SELECT replicate, of_replicate, event, round FROM controls WHERE run_id = ?"
        " ORDER BY of_replicate, event",
        (run_id,),
    ):
        controls.setdefault(r["of_replicate"], []).append(
            Track(r["replicate"], r["of_replicate"], r["event"], r["round"])
        )
    solos = {
        r["of_replicate"]: Track(r["replicate"], r["replicate"], solo_of=r["of_replicate"])
        for r in db.execute("SELECT replicate, of_replicate FROM solos WHERE run_id = ?", (run_id,))
    }
    out: list[Track] = []
    for r in range(1, sim.replicates + 1):
        out += [Track(r, r), *controls.get(r, ())]
        if r in solos:
            out.append(solos[r])
    return out


def fork(db: sqlite3.Connection, run_id: str, control: Track) -> None:
    """Copy the Control's Replicate's rows from before its first round under its number, once,
    in one transaction. The Control then plays on from the same forum, memories, seen posts, and
    round-1 Stances."""
    db.execute("BEGIN IMMEDIATE")
    try:
        if not db.execute(
            "SELECT 1 FROM turns WHERE run_id = ? AND replicate = ? AND round < ?",
            (run_id, control.number, control.start),
        ).fetchone():
            for table in FORUM_TABLES:
                columns = [r["name"] for r in db.execute(f"PRAGMA table_info({table})")]
                picked = ", ".join("?" if c == "replicate" else c for c in columns)
                db.execute(
                    f"INSERT INTO {table} ({', '.join(columns)}) SELECT {picked} FROM {table}"
                    " WHERE run_id = ? AND replicate = ? AND round < ?",
                    (control.number, run_id, control.replicate, control.start),
                )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


async def run_readout(caller: Caller, run: "Run", progress: "OnProgress") -> None:
    """Play every Replicate through the shared scheduler, each followed by its Controls, which
    fork it at their Event's round."""
    sim = Simulation.from_params(run.params)
    cast = load_cast(caller.db, run.id, panels.load(caller.db, sim.panel))
    await caller.resolve(p.model for p in cast)
    order = tracks(caller.db, run.id, sim)
    total = sum(sim.rounds - t.start + 1 for t in order) * len(cast)
    for track in order:
        if track.dropped is not None:
            fork(caller.db, run.id, track)
        await simulate_track(caller, run, sim, cast, track, progress, total)


@dataclass(frozen=True)
class Part:
    """The Replicates, one Event's Controls, the Solos, or the Diffusion Report, with the calls
    and cost they have left."""

    label: str
    calls: int
    cost: dict[str, float]


def _solo_tokens(sim: Simulation, round: int) -> int:
    """Input tokens a Solo's turn adds to the stable prefix: the feeds of the rounds it
    remembers and of this one, a Stance-only reply for each remembered round, and the ask."""
    shown = range(max(1, round - WINDOW), round + 1)
    feeds = sum(tokens(solo_feed(r, sim.pinned(r))) for r in shown)
    replies = (len(shown) - 1) * SOLO_REPLY_TOKENS
    return feeds + replies + tokens(solo_instruction(sim.stance_question))


def parts(db: sqlite3.Connection, run: "Run") -> list[Part]:
    sim = Simulation.from_params(run.params)
    cast = load_cast(db, run.id, panels.load(db, sim.panel))
    planned = {
        (r["replicate"], r["round"], r["persona"]): (r["status"], r["prompt"])
        for r in db.execute(
            "SELECT replicate, round, persona, status, prompt FROM turns WHERE run_id = ?",
            (run.id,),
        )
    }
    prefix = {p.card.persona: tokens(system_prompt(p.card, p.handle, sim.situation)) for p in cast}
    order = tracks(db, run.id, sim)
    controls = Counter(t.dropped for t in order if t.dropped is not None)
    solos = sum(t.solo_of is not None for t in order)
    labels: dict[int | str | None, str] = {
        None: f"{plural(sim.replicates, 'Replicate')} × {plural(sim.rounds, 'round')}"
    }
    for i, e in enumerate(sim.events):
        if i in controls:
            rounds = plural(sim.rounds - e.round + 1, "round")
            labels[i] = f'{plural(controls[i], "Control")} × {rounds} without "{e.label}"'
    if solos:
        labels[SOLOS] = f"{plural(solos, 'Solo')} × {plural(sim.rounds, 'round')}"
    calls = dict.fromkeys(labels, 0)
    costs: dict[int | str | None, dict[str, float]] = {part: {} for part in labels}
    for track in order:
        part = SOLOS if track.solo_of is not None else track.dropped
        for p in cast:
            for round in range(track.start, sim.rounds + 1):
                status, prompt = planned.get((track.number, round, p.card.persona), (None, None))
                if status in ("ok", "missing"):
                    continue
                if prompt is not None:
                    tokens_in = prompt_tokens(json.loads(prompt))
                elif track.solo_of is not None:
                    tokens_in = prefix[p.card.persona] + _solo_tokens(sim, round)
                else:
                    grown = min(round - 1, WINDOW + 1) * ROUND_TOKENS
                    tokens_in = prefix[p.card.persona] + FIRST_TOKENS + grown
                engine = p.model.engine
                cost = p.model.model.cost(tokens_in, TOKENS_OUT)
                costs[part][engine] = costs[part].get(engine, 0.0) + cost
                calls[part] += 1
    return [Part(labels[part], calls[part], costs[part]) for part in labels]


def estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    total: dict[str, float] = {}
    for part in parts(db, run):
        for engine, cost in part.cost.items():
            total[engine] = total.get(engine, 0.0) + cost
    return total


def plan_lines(parts: Sequence[Part]) -> list[str]:
    return [
        f"plan      {p.label} · {p.calls:,} calls left · {money(sum(p.cost.values()))}"
        for p in parts
    ]


def track_lines(db: sqlite3.Connection, run: "Run") -> list[str]:
    sim = Simulation.from_params(run.params)
    (personas,) = db.execute(
        "SELECT COUNT(*) FROM sim_personas WHERE run_id = ?", (run.id,)
    ).fetchone()
    return [track_line(db, run.id, sim, t, personas) for t in tracks(db, run.id, sim)]
