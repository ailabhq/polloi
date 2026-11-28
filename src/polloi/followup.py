"""Follow-ups: the user questions one Persona after a run, starting from what that Persona said in
it. A Follow-up is its own run of kind `followup`, so it never writes the parent's rows and never
reaches a Report."""

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polloi import budget, config, followup_turns, next_step, panels, poll, runner, runs
from polloi.create import Planned, Refused
from polloi.engines import EngineDown, ModelRef
from polloi.panels.cards import AudienceSource, ExpertDocs, Panel
from polloi.panels.persona import card_of
from polloi.refusal import Advice, Field, NewFollowup, Refusal
from polloi.report import diffusion_report, poll_report
from polloi.sim.simulate import Simulation
from polloi.store import now

FRAMING = "Afterwards, the person who ran this asks you more."
"""Said after the Persona's record. Nothing a Follow-up sends tells the Persona it is simulated."""

FIELDS: Mapping[str, Field] = {
    "run": Field("RUN", "Run"),
    "persona": Field("PERSONA", "Persona"),
    "replicate": Field("--replicate", "Replicate"),
    "message": Field("MESSAGE", "Message"),
}
"""The fields of a Follow-up's start and turns: the parent run, the Persona, a Simulation's
Replicate, and the user's message."""


class FollowupRefusal(Refusal):
    fields = FIELDS


@dataclass(frozen=True)
class Qualifier:
    """A Persona that took part in the run and can be followed up."""

    persona: int
    who: str
    """An Expert's name, or the who line of the run's Report attributions."""
    model: ModelRef
    said: str | None
    """Its answer, or its first post in the Replicate; None for a participant that never posted."""


@dataclass(frozen=True)
class Knows:
    """What a Follow-up's Persona is told before the user's first message. It is fixed when the
    Follow-up is created, so later template changes never alter it."""

    of: Qualifier
    replicate: int | None
    """The Simulation's Replicate the record comes from; None for a Poll."""
    system: str
    """The system prompt it had in the run, exactly."""
    record: str
    """Its own part of the run: what it was shown, and what it said."""
    framing: str = FRAMING

    def context(self) -> dict[str, str]:
        return {"system": self.system, "record": self.record, "framing": self.framing}


@dataclass(frozen=True)
class _PollParent:
    run: runs.Run
    spec: poll.Poll
    panel: Panel


@dataclass(frozen=True)
class _SimParent:
    run: runs.Run
    sim: Simulation
    panel: Panel
    replicate: int


def _refused(
    field: str,
    text: str,
    form: str | None = None,
    *,
    advice: Advice | None = None,
    **args: object,
) -> Refused:
    return Refused((FollowupRefusal(field, text, args, form, advice),))


def parse_persona(text: str) -> int | Refused:
    """A Persona as a Report's attributions name it, such as P12."""
    if match := re.fullmatch(r"[Pp](\d+)", text.strip()):
        return int(match[1])
    return _refused(
        "persona", "{persona} must be a Persona number such as P12, not {given}", given=text
    )


def qualifiers(
    db: sqlite3.Connection, home: Path, run_id: str, replicate: int | None = None
) -> list[Qualifier] | Refused:
    """Who in the run can be followed up, by Persona number: a Poll's Voices and Experts with a
    valid answer, or a Simulation's participants with a reply in the Replicate."""
    parent = _parent(db, home, run_id, replicate)
    match parent:
        case Refused():
            return parent
        case _PollParent():
            return [
                _poll_qualifier(parent, ask, answer)
                for ask, answer in _poll_voices(db, parent).values()
                if answer is not None
            ]
        case _SimParent():
            return list(_sim_qualifiers(db, parent).values())


def knows(
    db: sqlite3.Connection, home: Path, run_id: str, persona: int, replicate: int | None = None
) -> Knows | Refused:
    """What the Persona would be told if the user followed it up: the system prompt it had in the
    run, its own record, and the framing line."""
    parent = _parent(db, home, run_id, replicate)
    match parent:
        case Refused():
            return parent
        case _PollParent():
            return _poll_knows(db, parent, persona)
        case _SimParent():
            return _sim_knows(db, parent, persona)


def create(
    db: sqlite3.Connection, home: Path, run_id: str, persona: int, replicate: int | None = None
) -> Planned | Refused:
    """A `planned` Follow-up of the Persona, with what it knows stored and no turn yet."""
    known = knows(db, home, run_id, persona, replicate)
    if isinstance(known, Refused):
        return known
    params: dict[str, Any] = {
        "parent": run_id,
        "persona": persona,
        "replicate": known.replicate,
        "model": str(known.of.model),
        "context": known.context(),
    }
    return Planned(runs.create(db, followup_turns.KIND, params))


@dataclass(frozen=True)
class Stopped:
    """The turn stopped before anything was stored: its allowance is full, or its engine cannot
    be called. The reason is the run's note too."""

    reason: str


def unsaid(message: str, persona: int) -> Refused | None:
    """The refusal of a message with nothing in it. A first message is checked before `create`,
    so a refused one stores no Follow-up."""
    if message.strip():
        return None
    return _refused("message", "{message} is empty; say what to ask P{n}", n=persona)


def store(
    db: sqlite3.Connection, cfg: config.Config, run: runs.Run, message: str
) -> followup_turns.Ask | Refused | Stopped:
    """Store the user's message as the Follow-up's next turn, or as its last turn again when that
    got no reply, and return the call that asks it. A turn refused for its cap, or by the budget
    gate, stores nothing. The caller holds the run."""
    text = message.strip()
    persona = run.params["persona"]
    if empty := unsaid(text, persona):
        return empty
    turns = followup_turns.load(db, run.id)
    if followup_turns.replied(turns) >= followup_turns.MAX_TURNS:
        return _refused(
            "run",
            "Follow-up {id} has reached its {cap} turns; start a new one with: {again}",
            "Follow-up {id} has reached its {cap} turns; start a new Follow-up with P{n}",
            advice=NewFollowup(run.params["parent"], persona, run.params["replicate"]),
            id=run.id,
            cap=followup_turns.MAX_TURNS,
            n=persona,
        )
    asked = followup_turns.ask(run, turns, text)
    cost = asked.cost()
    try:
        runner.need_keys(cfg, {asked.model.engine: cost})
        budget.check_room(db, cfg.allowances, asked.model.engine, cost=cost)
    except budget.AllowanceFull as e:
        note, cause = f"{budget.REFUSED}{e}", runs.StopCause.ALLOWANCE
    except EngineDown as e:
        note, cause = str(e), runs.StopCause.ENGINE_DOWN
    else:
        db.execute(
            "INSERT INTO followup_turns (run_id, turn, message, created_at) VALUES (?, ?, ?, ?)"
            " ON CONFLICT (run_id, turn) DO UPDATE SET message = excluded.message,"
            " created_at = excluded.created_at",
            (run.id, asked.turn, text, now()),
        )
        return asked
    runs.set_stop(db, run, note, cause)
    return Stopped(note)


def parent_version(db: sqlite3.Connection, run: runs.Run) -> str | None:
    """The model version the Persona answered with in the parent run."""
    persona, replicate = run.params["persona"], run.params["replicate"]
    if replicate is None:
        where, items = "item IN (?, ?)", (f"voice:{persona}", f"expert:{persona}")
    else:
        where, items = "item GLOB ?", (f"turn:{replicate}:*:{persona}",)
    row = db.execute(
        f"SELECT model_version FROM calls WHERE run_id = ? AND status = 'ok' AND {where}"
        " ORDER BY id DESC LIMIT 1",
        (run.params["parent"], *items),
    ).fetchone()
    return row[0] if row else None


def made_from(db: sqlite3.Connection, parent: str) -> list[runs.Run]:
    """The Follow-ups made from the run, oldest first."""
    rows = db.execute(
        "SELECT id FROM runs WHERE kind = ? AND json_extract(params, '$.parent') = ?"
        " ORDER BY created_at, rowid",
        (followup_turns.KIND, parent),
    )
    return [runs.load(db, run_id) for (run_id,) in rows]


def _parent(
    db: sqlite3.Connection, home: Path, run_id: str, replicate: int | None
) -> _PollParent | _SimParent | Refused:
    """The run whose Personas the user would follow up, and for a Simulation the Replicate,
    which defaults to 1."""
    try:
        run = runs.load(db, run_id)
    except KeyError:
        return _refused("run", "no run {id}", id=run_id)
    if run.kind not in ("poll", "simulation"):
        return _refused(
            "run",
            "run {id} is a {kind} run; only a Poll's or a Simulation's Personas can be followed up",
            id=run.id,
            kind=run.kind,
        )
    if run.state != runs.RunState.DONE:
        return _refused(
            "run",
            "run {id} {status}, so its Personas cannot be followed up yet; {how}, then follow one up",
            advice=next_step.Stands(run, next_step.of(db, home, run)),
            id=run.id,
        )
    if run.kind == "poll":
        if replicate is not None:
            return _refused(
                "replicate", "{replicate} is for a Simulation, and run {id} is a Poll", id=run.id
            )
        spec = poll.Poll.from_params(run.params)
        return _PollParent(run, spec, panels.load(db, spec.panel))
    sim = Simulation.from_params(run.params)
    replicate = 1 if replicate is None else replicate
    # Controls are stored under numbers past the last Replicate's, so this range leaves them out.
    if not 1 <= replicate <= sim.replicates:
        return _refused(
            "replicate",
            "{replicate} must be from 1 to {count}, the run's Replicates",
            count=sim.replicates,
        )
    return _SimParent(run, sim, panels.load(db, sim.panel), replicate)


def _poll_voices(
    db: sqlite3.Connection, parent: _PollParent
) -> dict[int, tuple[poll.Ask, poll.Answer | None]]:
    """Each Voice or Expert ask by Persona, in Persona order, with its valid answer or None."""
    asked = {
        s.ask.persona: (s.ask, poll._valid(s.answer))
        for s in poll.load_asks(db, parent.run.id)
        if s.ask.persona is not None
    }
    return dict(sorted(asked.items()))


def _poll_qualifier(parent: _PollParent, ask: poll.Ask, answer: poll.Answer) -> Qualifier:
    card = card_of(parent.panel, ask.persona)
    if isinstance(card.material, ExpertDocs):
        said = f"{answer['stance']}: {answer['answer']}"
        return Qualifier(card.persona, card.material.name, ask.model, said)
    return Qualifier(
        card.persona, poll_report.who(card), ask.model, f"{answer['stance']}: {answer['text']}"
    )


def _poll_knows(db: sqlite3.Connection, parent: _PollParent, persona: int) -> Knows | Refused:
    run_id, spec = parent.run.id, parent.spec
    if persona not in (voices := _poll_voices(db, parent)):
        return _refused("persona", "P{n} did not take part in run {id}", n=persona, id=run_id)
    ask, answer = voices[persona]
    if answer is None:
        return _refused("persona", "P{n} gave no valid answer in run {id}", n=persona, id=run_id)
    if ask.kind is poll.EXPERT:
        said = [f"Your stance: {answer['stance']}", f"Your answer: {answer['answer']}"]
        if answer["would_change"]:
            said.append(f"What would change your mind: {answer['would_change']}")
    else:
        said = [
            f"Your answer: {_as_shown(spec.question, ask.shown, answer['stance'])}",
            f"Your reason: {answer['text']}",
        ]
    # The call's user message, less its reply format, so a reply never copies that format.
    shown = f"Situation:\n{spec.situation}\n\n{spec.question.present(spec.text, ask.shown)}"
    record = f"You were asked:\n\n{shown}\n\n" + "\n".join(said)
    system = ask.kind.prompt(spec, parent.panel, ask).system
    return Knows(_poll_qualifier(parent, ask, answer), None, system, record)


def _as_shown(question: poll.Question, shown: tuple[str, ...], stance: str) -> str:
    """A Voice's answer as the call showed it: an A/B Voice saw its variants as X and Y."""
    if isinstance(question, poll.AB):
        return poll.LABELS[shown.index(stance)]
    return stance


def _sim_who(parent: _SimParent, persona: int) -> str:
    source = parent.panel.source
    top = source.top if isinstance(source, AudienceSource) else None
    return diffusion_report.who(card_of(parent.panel, persona), top)


def _sim_qualifiers(db: sqlite3.Connection, parent: _SimParent) -> dict[int, Qualifier]:
    rows = db.execute(
        "SELECT s.persona, s.model, ("
        " SELECT p.text FROM posts p WHERE p.run_id = s.run_id AND p.replicate = ?"
        " AND p.persona = s.persona ORDER BY p.round, p.id LIMIT 1"
        ") FROM sim_personas s WHERE s.run_id = ? AND EXISTS ("
        " SELECT 1 FROM turns t WHERE t.run_id = s.run_id AND t.replicate = ?"
        " AND t.persona = s.persona AND t.status = 'ok'"
        ") ORDER BY s.persona",
        (parent.replicate, parent.run.id, parent.replicate),
    )
    return {
        persona: Qualifier(persona, _sim_who(parent, persona), ModelRef.parse(model), first)
        for persona, model, first in rows
    }


def _sim_knows(db: sqlite3.Connection, parent: _SimParent, persona: int) -> Knows | Refused:
    run_id, replicate = parent.run.id, parent.replicate
    handles: dict[int, str] = dict(
        db.execute(
            "SELECT persona, handle FROM sim_personas WHERE run_id = ?", (run_id,)
        ).fetchall()
    )
    qualifier = _sim_qualifiers(db, parent).get(persona)
    if qualifier is None:
        # Looked up here, not bound into SQL: a number past SQLite's integers would not bind.
        if persona in handles:
            return _refused(
                "replicate",
                "P{n} has no reply in Replicate {r} of run {id}",
                n=persona,
                r=replicate,
                id=run_id,
            )
        return _refused("persona", "P{n} did not take part in run {id}", n=persona, id=run_id)
    key = (run_id, replicate, persona)
    turns = db.execute(
        "SELECT round, prompt FROM turns WHERE run_id = ? AND replicate = ? AND persona = ?"
        " ORDER BY round",
        key,
    ).fetchall()
    stances: dict[int, float] = dict(
        db.execute(
            "SELECT round, stance FROM stances WHERE run_id = ? AND replicate = ? AND persona = ?",
            key,
        ).fetchall()
    )
    wrote: dict[int, list[str]] = {}
    for round, text, to, answered in db.execute(
        "SELECT p.round, p.text, q.persona, q.text FROM posts p LEFT JOIN posts q"
        " ON q.run_id = p.run_id AND q.replicate = p.replicate AND q.id = p.parent"
        " WHERE p.run_id = ? AND p.replicate = ? AND p.persona = ? ORDER BY p.round, p.id",
        key,
    ):
        if to is None:
            line = f"You posted: {text}"
        else:
            whose = "your own" if to == persona else f"{handles[to]}'s"
            line = f'You replied to {whose} post "{answered}": {text}'
        wrote.setdefault(round, []).append(line)
    record = [
        "What you saw and wrote on the forum, round by round, and where you stood each round,"
        " privately, from 0 (strongly against) to 10 (strongly for), on:"
        f" {parent.sim.stance_question}"
    ]
    for round, _prompt in turns:
        record += ["", f"Round {round}"]
        record += [f"Pinned, from {e.source}: {e.text}" for e in parent.sim.pinned(round)]
        record += wrote.get(round, [])
        stance = stances.get(round)
        record.append(
            "You gave no valid reply." if stance is None else f"Where you stood: {stance:g}"
        )
    system = json.loads(turns[0]["prompt"])[0]["content"]
    return Knows(qualifier, replicate, system, "\n".join(record))
