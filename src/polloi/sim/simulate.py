import asyncio
import json
import random
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from string import ascii_lowercase
from typing import TYPE_CHECKING, Any

from polloi.engines import ENGINES, Caller, Missing, ModelRef, families
from polloi.panels.cards import Material, Panel, PersonaCard
from polloi.refusal import Refusal
from polloi.seed import Event
from polloi.sim.feed import FeedSlot, draw_feed, render_feed, visible
from polloi.sim.forum import Act, Forum, apply_round
from polloi.sim.persona_turn import (
    WINDOW,
    Gate,
    Remembered,
    instruction,
    persona_turn,
    solo_feed,
    solo_instruction,
    system_prompt,
    turn_messages,
)

if TYPE_CHECKING:
    from polloi.runs import OnProgress, Run

PERSONAS = (20, 50)
"""The fewest and most Personas a Simulation casts."""
MAX_ROUNDS = 10
MAX_REPLICATES = 50
"""The most Replicates `polloi simulate` starts. The readout bands any count, as P8 stored runs
with more."""
WRITE_CHANCE: Mapping[str, float] = {"lurker": 0.10, "occasional": 0.40, "active": 0.85}
"""Each activity's chance to be let write in a round, from the replicates prototype."""
UNSEEN = 2
"""A Persona let write is offered only a new post when fewer posts by others than this are
left that it was never shown, since its feed's newest and random slots each need one.
Round 1's empty forum always is."""


@dataclass(frozen=True)
class Simulation:
    panel: str
    stance_question: str
    situation: str
    events: tuple[Event, ...]
    rounds: int
    replicates: int
    models: tuple[ModelRef, ...]
    seed: int

    def params(self) -> dict[str, Any]:
        return {
            "panel": self.panel,
            "stance_question": self.stance_question,
            "situation": self.situation,
            "events": [asdict(e) for e in self.events],
            "rounds": self.rounds,
            "replicates": self.replicates,
            "models": [str(m) for m in self.models],
            "seed": self.seed,
        }

    @classmethod
    def from_params(cls, raw: Mapping[str, Any]) -> "Simulation":
        return cls(
            raw["panel"],
            raw["stance_question"],
            raw["situation"],
            tuple(Event(**e) for e in raw["events"]),
            raw["rounds"],
            raw["replicates"],
            tuple(ModelRef.parse(m) for m in raw["models"]),
            raw["seed"],
        )

    def pinned(self, round: int, dropped: int | None = None) -> list[Event]:
        """The Events pinned in `round`, less Event number `dropped`, which a Control replays
        without."""
        return [e for i, e in enumerate(self.events) if e.round == round and i != dropped]


@dataclass(frozen=True)
class Track:
    """The rows stored under one `replicate` number: a Replicate, a Control of one, or a Solo."""

    number: int
    replicate: int
    """The track whose round-1 Stances its Shifts count from, and whose keyed write gates and
    feed draws it uses: its own number, or the Replicate a Control forks. A Solo draws none."""
    dropped: int | None = None
    """A Control's Event, as its index in `Simulation.events`; None otherwise."""
    start: int = 1
    """The first round it plays. A Control's earlier rounds are copies of its Replicate's."""
    solo_of: int | None = None
    """The Replicate a Solo plays without a forum; None otherwise."""


def refusals(
    panel: Panel | None,
    events: Sequence[Event],
    personas: int,
    rounds: int,
    replicates: int,
    solos: int,
    models: Sequence[ModelRef],
) -> list[Refusal]:
    """Why `polloi simulate` would refuse this run before creating it. A Panel that failed to load
    is None, and its own size goes unchecked."""
    refused: list[Refusal] = []
    low, high = PERSONAS
    if not low <= personas <= high:
        refused.append(
            Refusal(
                "personas",
                "a Simulation takes {low} to {high} Personas, not {n}",
                {"low": low, "high": high, "n": personas},
            )
        )
    elif panel is not None and personas > len(panel.cards):
        refused.append(
            Refusal(
                "personas",
                "Panel {name} has {have} Personas, fewer than {n}",
                {"name": panel.name, "have": len(panel.cards), "n": personas},
            )
        )
    if not 1 <= rounds <= MAX_ROUNDS:
        refused.append(
            Refusal(
                "rounds",
                "a Simulation runs 1 to {most} rounds, not {n}",
                {"most": MAX_ROUNDS, "n": rounds},
            )
        )
    if not 1 <= replicates <= MAX_REPLICATES:
        refused.append(
            Refusal(
                "replicates",
                "{replicates} must be 1 to {most}, not {n}",
                {"most": MAX_REPLICATES, "n": replicates},
            )
        )
    elif not 0 <= solos <= replicates:
        refused.append(
            Refusal(
                "solos",
                "{solos} must be 0 to {most}, at most one per Replicate, not {n}",
                {"most": replicates, "n": solos},
            )
        )
    refused += [
        Refusal(
            "models",
            "{model} cannot play a Simulation, which runs on cloud engines only",
            {"model": ref},
        )
        for ref in models
        if "simulation" not in ENGINES[ref.engine].roles
    ]
    if rounds >= 1:
        refused += [
            Refusal(
                "events",
                'Event "{label}" is at round {at}, after the last round',
                {"label": e.label, "at": e.round},
            )
            for e in events
            if e.round > rounds
        ]
    return refused


@dataclass(frozen=True)
class SimPersona:
    card: PersonaCard[Material]
    handle: str
    model: ModelRef


def cast_personas(
    cards: Sequence[PersonaCard[Material]], models: Sequence[ModelRef], seed: int
) -> list[SimPersona]:
    """Draw stable handles, and deal model families round-robin over the Personas grouped by
    political lean, so no family stands for one side.

    Handles hold letters, not digits: models took `user_57` for item [57] and voted on it."""
    rng = random.Random(f"{seed}:cast")
    handles = [
        f"user_{ascii_lowercase[k // 26]}{ascii_lowercase[k % 26]}"
        for k in rng.sample(range(26 * 26), len(cards))
    ]
    by_lean: dict[str, list[PersonaCard[Material]]] = {}
    for card in cards:
        lean = card.core.get("lean")
        by_lean.setdefault(lean.value if lean else "", []).append(card)
    order: list[PersonaCard[Material]] = []
    for lean in sorted(by_lean):
        rng.shuffle(by_lean[lean])
        order += by_lean[lean]
    deck = list(families(models).values())
    rng.shuffle(deck)
    model = {
        card.persona: deck[i % len(deck)][i // len(deck) % len(deck[i % len(deck)])]
        for i, card in enumerate(order)
    }
    return [
        SimPersona(card, handle, model[card.persona])
        for card, handle in zip(sorted(cards, key=lambda c: c.persona), handles, strict=True)
    ]


def save_cast(db: sqlite3.Connection, run_id: str, cast: Sequence[SimPersona]) -> None:
    db.executemany(
        "INSERT INTO sim_personas (run_id, persona, handle, model) VALUES (?, ?, ?, ?)",
        ((run_id, p.card.persona, p.handle, str(p.model)) for p in cast),
    )


def load_cast(db: sqlite3.Connection, run_id: str, panel: Panel) -> list[SimPersona]:
    cards = {c.persona: c for c in panel.cards}
    rows = db.execute(
        "SELECT persona, handle, model FROM sim_personas WHERE run_id = ? ORDER BY persona",
        (run_id,),
    )
    return [SimPersona(cards[r["persona"]], r["handle"], ModelRef.parse(r["model"])) for r in rows]


def may_write(seed: int, replicate: int, round: int, card: PersonaCard[Material]) -> bool:
    gate = random.Random(f"{seed}:gate:{replicate}:{round}:{card.persona}")
    return gate.random() < WRITE_CHANCE[card.activity.value]


def feed_rng(seed: int, replicate: int, round: int, persona: int) -> random.Random:
    return random.Random(f"{seed}:feed:{replicate}:{round}:{persona}")


@dataclass(frozen=True)
class Turn:
    persona: SimPersona
    gate: Gate
    messages: list[Any]
    visible: frozenset[int]


def _memory(
    db: sqlite3.Connection, run_id: str, replicate: int, round: int, persona: int
) -> list[Remembered]:
    rows = db.execute(
        "SELECT feed, reply FROM turns WHERE run_id = ? AND replicate = ? AND persona = ?"
        " AND round BETWEEN ? AND ? ORDER BY round",
        (run_id, replicate, persona, round - WINDOW, round - 1),
    )
    return [
        Remembered(r["feed"], Act.from_json(json.loads(r["reply"])) if r["reply"] else None)
        for r in rows
    ]


def _open_round(
    db: sqlite3.Connection,
    run_id: str,
    sim: Simulation,
    cast: Sequence[SimPersona],
    track: Track,
    forum: Forum,
) -> None:
    """Write every turn of the round with its gate, feed, and messages, in one transaction.

    Gates and feed draws are keyed by the track's Replicate, so a Control draws as its
    Replicate does wherever their forums hold the same posts. A Solo draws neither: it never
    writes, and its feed is the round's Events alone."""
    round = forum.round
    handles = {p.card.persona: p.handle for p in cast}
    turns: list[tuple[Any, ...]] = []
    slots: list[tuple[Any, ...]] = []
    for p in cast:
        persona = p.card.persona
        key = (run_id, track.number, round, persona)
        if track.solo_of is not None:
            gate: Gate = "read"
            feed = solo_feed(round, sim.pinned(round))
            ask = solo_instruction(sim.stance_question)
        else:
            seen = {
                post
                for (post,) in db.execute(
                    "SELECT post FROM feed_slots WHERE run_id = ? AND replicate = ? AND persona = ?",
                    (run_id, track.number, persona),
                )
            }
            unseen = sum(post.persona != persona and post.id not in seen for post in forum.posts)
            rng = feed_rng(sim.seed, track.replicate, round, persona)
            slots_drawn = draw_feed(forum, persona, seen, rng)
            gate = "read"
            if may_write(sim.seed, track.replicate, round, p.card):
                gate = "post_or_reply" if unseen >= UNSEEN else "post"
            pinned = sim.pinned(round, track.dropped)
            feed = render_feed(forum, slots_drawn, pinned, handles, persona)
            ask = instruction(round, gate, sim.stance_question)
            slots += [(*key, i, s.kind, s.post) for i, s in enumerate(slots_drawn)]
        messages = turn_messages(
            system_prompt(p.card, p.handle, sim.situation),
            _memory(db, run_id, track.number, round, persona),
            feed,
            ask,
        )
        prompt = json.dumps(messages, ensure_ascii=False)
        turns.append((*key, gate != "read", gate == "post_or_reply", feed, prompt))
    db.execute("BEGIN IMMEDIATE")
    try:
        db.executemany(
            "INSERT INTO turns (run_id, replicate, round, persona, may_write, may_reply, feed,"
            " prompt) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            turns,
        )
        db.executemany(
            "INSERT INTO feed_slots (run_id, replicate, round, persona, slot, kind, post)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            slots,
        )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def _planned_turns(
    db: sqlite3.Connection,
    run_id: str,
    cast: Sequence[SimPersona],
    replicate: int,
    forum: Forum,
) -> list[Turn]:
    key = (run_id, replicate, forum.round)
    slots: dict[int, list[FeedSlot]] = {}
    for r in db.execute(
        "SELECT persona, kind, post FROM feed_slots WHERE run_id = ? AND replicate = ?"
        " AND round = ? ORDER BY persona, slot",
        key,
    ):
        slots.setdefault(r["persona"], []).append(FeedSlot(r["kind"], r["post"]))
    by_persona = {p.card.persona: p for p in cast}
    return [
        Turn(
            by_persona[r["persona"]],
            "read" if not r["may_write"] else "post_or_reply" if r["may_reply"] else "post",
            json.loads(r["prompt"]),
            visible(forum, slots.get(r["persona"], [])),
        )
        for r in db.execute(
            "SELECT persona, may_write, may_reply, prompt FROM turns WHERE run_id = ?"
            " AND replicate = ? AND round = ? AND status = 'planned' ORDER BY persona",
            key,
        )
    ]


def _settled(db: sqlite3.Connection, run_id: str) -> int:
    """Turns with an answer, less those a Control copied from its Replicate."""
    (n,) = db.execute(
        "SELECT COUNT(*) FROM turns t WHERE run_id = ? AND status != 'planned' AND NOT EXISTS"
        " (SELECT 1 FROM controls c WHERE c.run_id = t.run_id AND c.replicate = t.replicate"
        " AND t.round < c.round)",
        (run_id,),
    ).fetchone()
    return n


async def simulate_track(
    caller: Caller,
    run: "Run",
    sim: Simulation,
    cast: Sequence[SimPersona],
    track: Track,
    progress: "OnProgress",
    total: int,
) -> None:
    """Play the track's unfinished rounds in order, then say its line. Every Persona acts
    each round on the forum as it stood when the round began; the round's posts appear from the
    next round. `total` is the run's call count, for `progress`."""
    for round in range(track.start, sim.rounds + 1):
        if round not in _done_rounds(caller.db, run.id).get(track.number, ()):
            await _play_round(caller, run, sim, cast, track, round, progress, total)
            _say(round_line(caller.db, run.id, sim, track, round))
    _say(track_line(caller.db, run.id, sim, track, len(cast)))


async def _play_round(
    caller: Caller,
    run: "Run",
    sim: Simulation,
    cast: Sequence[SimPersona],
    track: Track,
    round: int,
    progress: "OnProgress",
    total: int,
) -> None:
    """Open the round if no turn of it exists, call its planned turns, then apply them all."""
    db = caller.db
    replicate = track.number
    forum = Forum.load(db, run.id, replicate, round)
    if not db.execute(
        "SELECT 1 FROM turns WHERE run_id = ? AND replicate = ? AND round = ?",
        (run.id, replicate, round),
    ).fetchone():
        _open_round(db, run.id, sim, cast, track, forum)
    settled = _settled(db, run.id)
    progress(settled, total)

    async def one(turn: Turn) -> None:
        nonlocal settled
        persona = turn.persona.card.persona
        act = await persona_turn(
            caller,
            run.id,
            f"turn:{replicate}:{round}:{persona}",
            turn.persona.model,
            turn.messages,
            turn.visible,
            turn.gate,
        )
        _save_turn(db, run.id, replicate, round, persona, act)
        settled += 1
        progress(settled, total)

    async with asyncio.TaskGroup() as group:
        for turn in _planned_turns(db, run.id, cast, replicate, forum):
            group.create_task(one(turn))
    apply_round(db, run.id, replicate, round, _acts(db, run.id, replicate, round))


def _save_turn(
    db: sqlite3.Connection,
    run_id: str,
    replicate: int,
    round: int,
    persona: int,
    act: Act | Missing,
) -> None:
    ok = isinstance(act, Act)
    db.execute(
        "UPDATE turns SET status = ?, reply = ?"
        " WHERE run_id = ? AND replicate = ? AND round = ? AND persona = ?",
        (
            "ok" if ok else "missing",
            json.dumps(act.to_json()) if ok else None,
            run_id,
            replicate,
            round,
            persona,
        ),
    )


def _acts(db: sqlite3.Connection, run_id: str, replicate: int, round: int) -> dict[int, Act]:
    rows = db.execute(
        "SELECT persona, reply FROM turns WHERE run_id = ? AND replicate = ? AND round = ?"
        " AND status = 'ok'",
        (run_id, replicate, round),
    )
    return {r["persona"]: Act.from_json(json.loads(r["reply"])) for r in rows}


def _done_rounds(db: sqlite3.Connection, run_id: str) -> dict[int, list[int]]:
    done: dict[int, list[int]] = {}
    for replicate, round in db.execute(
        "SELECT replicate, round FROM rounds WHERE run_id = ? ORDER BY replicate, round",
        (run_id,),
    ):
        done.setdefault(replicate, []).append(round)
    return done


def _stances(db: sqlite3.Connection, run_id: str, replicate: int, rounds: range) -> int:
    (n,) = db.execute(
        "SELECT COUNT(*) FROM stances WHERE run_id = ? AND replicate = ? AND round BETWEEN ? AND ?",
        (run_id, replicate, rounds.start, rounds.stop - 1),
    ).fetchone()
    return n


def track_name(sim: Simulation, track: Track) -> str:
    if track.solo_of is not None:
        return f"Solo of Replicate {track.solo_of}"
    if track.dropped is None:
        return f"Replicate {track.number}"
    return f'Control of Replicate {track.replicate} without "{sim.events[track.dropped].label}"'


def round_line(
    db: sqlite3.Connection, run_id: str, sim: Simulation, track: Track, round: int
) -> str:
    replicate = track.dropped is None and track.solo_of is None
    name = [] if replicate else [track_name(sim, track)]
    events = [f'Event "{e.label}" pinned' for e in sim.pinned(round, track.dropped)]
    stances = _stances(db, run_id, track.number, range(round, round + 1))
    return " · ".join([f"Round {round}/{sim.rounds}", *name, *events, f"{stances} Stances"])


def track_line(
    db: sqlite3.Connection, run_id: str, sim: Simulation, track: Track, personas: int
) -> str:
    """How far the track got, counting only the rounds it plays itself."""
    played = range(track.start, sim.rounds + 1)
    rounds = len([r for r in _done_rounds(db, run_id).get(track.number, ()) if r in played])
    started = db.execute(
        "SELECT 1 FROM turns WHERE run_id = ? AND replicate = ? AND round >= ?",
        (run_id, track.number, track.start),
    ).fetchone()
    if rounds == len(played):
        where = "done"
    elif not started:
        where = "not started"
    else:
        where = f"at round {track.start - 1 + rounds} of {sim.rounds}"
    stances = _stances(db, run_id, track.number, played)
    return f"{track_name(sim, track)} {where} · stances {stances} of {personas * len(played)}"


def _say(line: str) -> None:
    """A round, Replicate, or Control line; on a terminal it starts with a carriage return to
    cover the call count."""
    print(("\r" if sys.stdout.isatty() else "") + line, flush=True)
