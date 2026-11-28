"""Forecasts after they are asked: the Reference and re-ask link, outcomes, and scores.

SQLite is the source of truth. Nothing here feeds back into a run: no prompt reads these tables.
"""

import itertools
import json
import shlex
import sqlite3
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import httpx2

from polloi import manifold, panels, poll
from polloi.panels.cards import ExpertDocs, Panel
from polloi.panels.persona import card_of
from polloi.refusal import Advice, Asks, Pick, Refusal, Retry, Words
from polloi.report.charts import Chart, Follows, Point, Series, drawn
from polloi.report.markdown import inline

if TYPE_CHECKING:
    from polloi import runs

BUCKETS = 5
ALWAYS_HALF = 0.25
"""The Brier score of always answering 50%."""
PANEL = "Panel's view"
"""The scorecard's name for the figure it scores: what the Panel's Estimates combine to, never
the Reference, which can lead a yes/no headline."""
YES_NO_CALIBRATION = f"| {PANEL} | Forecasts | mean probability | came true |"


class Outcome(StrEnum):
    YES = "yes"
    NO = "no"
    VOID = "void"


@dataclass(frozen=True)
class Reference:
    """An outside forecast, such as a prediction market's price, taken when the question was
    asked."""

    p: float
    source: str
    fetched_at: str | None = None
    """When it was fetched from the Resolution source; None for one given by hand."""


@dataclass(frozen=True)
class ResolutionSource:
    """The Manifold market a Forecast question was linked to when first asked, which settles it."""

    market_id: str
    url: str
    title: str


@dataclass(frozen=True)
class SharesReference:
    """A multi-outcome or numeric Forecast's Reference: a share per option, in option order,
    summing to 1."""

    shares: tuple[float, ...]
    source: str


@dataclass(frozen=True)
class Resolution:
    outcome: Outcome | str
    """yes, no, or void; or, for a multi-outcome or numeric Forecast, an option as asked."""
    note: str | None
    recorded_on: str

    @property
    def truth(self) -> float | None:
        """For a yes/no Forecast, 1 for yes, 0 for no, and None for void."""
        return {"yes": 1.0, "no": 0.0}.get(self.outcome)


def _outcome(stored: str) -> Outcome | str:
    return Outcome(stored) if stored in Outcome else stored


def brier(p: float, truth: float) -> float:
    return (p - truth) ** 2


def half_brier(shares: Sequence[float], happened: int) -> float:
    """½ × multi-class Brier over every option; `brier` of the first option at 2 options."""
    return sum((p - (i == happened)) ** 2 for i, p in enumerate(shares)) / 2


def rps(shares: Sequence[float], happened: int) -> float:
    """The ranked probability score over ranges, lowest first: the squared miss of the chance at
    or below each boundary, averaged over the boundaries; `brier` at 2 ranges."""
    below = list(itertools.accumulate(shares))[:-1]
    return sum((c - (i >= happened)) ** 2 for i, c in enumerate(below)) / len(below)


def score(p: float | None, resolution: Resolution | None) -> float | None:
    """The Brier score of `p`, or None when there is no probability, no outcome, or a void."""
    truth = resolution.truth if resolution else None
    return None if p is None or truth is None else brier(p, truth)


def shares_score(
    shares: Mapping[str, float] | None, ordered: bool, resolution: Resolution | None
) -> float | None:
    """½ × multi-class Brier of `shares`, in option order, or RPS for ranges; None when there are
    no shares, no outcome, or a void."""
    if shares is None or resolution is None or resolution.outcome not in shares:
        return None
    happened = list(shares).index(resolution.outcome)
    return (rps if ordered else half_brier)(list(shares.values()), happened)


def link(
    db: sqlite3.Connection,
    run_id: str,
    reask: str | None,
    reference: Reference | SharesReference | None,
    source: ResolutionSource | None = None,
) -> None:
    """Record a new Forecast run, under the question of the run it re-asks, if any. `source` is
    the Resolution source of a question asked for the first time."""
    question = run_id if reask is None else question_of(db, reask)
    one = reference if isinstance(reference, Reference) else None
    db.execute(
        "INSERT INTO forecasts (run_id, question, reference, reference_source, reference_fetched_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (run_id, question, *((one.p, one.source, one.fetched_at) if one else (None, None, None))),
    )
    if isinstance(reference, SharesReference):
        db.execute(
            "INSERT INTO forecast_references (run_id, shares, source) VALUES (?, ?, ?)",
            (run_id, json.dumps(reference.shares), reference.source),
        )
    if source is not None:
        db.execute(
            "INSERT INTO resolution_sources (question, market_id, url, title) VALUES (?, ?, ?, ?)",
            (question, source.market_id, source.url, source.title),
        )


def question_of(db: sqlite3.Connection, run_id: str) -> str:
    """The first run of `run_id`'s question; KeyError when `run_id` is not a Forecast."""
    row = db.execute("SELECT question FROM forecasts WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    return row["question"]


def reference(db: sqlite3.Connection, run_id: str) -> Reference | None:
    row = db.execute(
        "SELECT reference, reference_source, reference_fetched_at FROM forecasts WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if row is None or row["reference"] is None:
        return None
    return Reference(row["reference"], row["reference_source"], row["reference_fetched_at"])


def resolution_source(db: sqlite3.Connection, run_id: str) -> ResolutionSource | None:
    """The Resolution source of `run_id`'s question, if it has one."""
    row = db.execute(
        "SELECT s.market_id, s.url, s.title FROM resolution_sources s"
        " JOIN forecasts f ON f.question = s.question WHERE f.run_id = ?",
        (run_id,),
    ).fetchone()
    return None if row is None else ResolutionSource(row["market_id"], row["url"], row["title"])


def shares_reference(db: sqlite3.Connection, run_id: str) -> SharesReference | None:
    row = db.execute(
        "SELECT shares, source FROM forecast_references WHERE run_id = ?", (run_id,)
    ).fetchone()
    return None if row is None else SharesReference(tuple(json.loads(row["shares"])), row["source"])


def resolutions(db: sqlite3.Connection, run_id: str) -> list[Resolution]:
    """Every outcome recorded for `run_id`'s question, oldest first; the last one stands."""
    rows = db.execute(
        "SELECT r.outcome, r.note, r.recorded_on FROM resolutions r"
        " JOIN forecasts f ON f.question = r.question WHERE f.run_id = ? ORDER BY r.id",
        (run_id,),
    )
    return [Resolution(_outcome(r["outcome"]), r["note"], r["recorded_on"]) for r in rows]


def resolution(db: sqlite3.Connection, run_id: str) -> Resolution | None:
    found = resolutions(db, run_id)
    return found[-1] if found else None


def record(
    db: sqlite3.Connection, run_id: str, outcome: Outcome | str, note: str | None, today: date
) -> tuple[Resolution | None, Resolution]:
    """Set the outcome of `run_id`'s question, keeping any earlier outcome as history. Returns
    the outcome it replaced and the one that stands; recording the standing outcome again adds
    nothing."""
    before = resolution(db, run_id)
    if before and (before.outcome, before.note) == (outcome, note):
        return before, before
    question = question_of(db, run_id)
    db.execute(
        "INSERT INTO resolutions (question, outcome, note, recorded_on) VALUES (?, ?, ?, ?)",
        (question, outcome, note, today.isoformat()),
    )
    return before, Resolution(_outcome(outcome), note, today.isoformat())


def linked(db: sqlite3.Connection, run_id: str) -> list[str]:
    """Every run of `run_id`'s question, earliest first."""
    rows = db.execute(
        "SELECT f.run_id FROM forecasts f JOIN runs r ON r.id = f.run_id"
        " WHERE f.question = ? ORDER BY r.created_at, r.rowid",
        (question_of(db, run_id),),
    )
    return [r["run_id"] for r in rows]


@dataclass(frozen=True)
class Line:
    """A line of what resolving did: a result, or a warning or error about one Report file."""

    text: str
    level: Literal["result", "warning", "error"] = "result"
    form: str | None = field(default=None, compare=False)
    """The sentence a web page shows where `text` speaks of the command line; None shows `text`."""
    args: Mapping[str, object] | None = None
    """The values of `text`'s placeholders; None when `text` is the sentence as it stands."""
    advice: Advice | None = None
    """What `text` tells the operator to do, in the placeholders its front end fills."""

    @classmethod
    def continuing(cls, lead: str, refusal: Refusal, args: Mapping[str, object]) -> "Line":
        """A warning that carries on from `lead` with the refusal's own sentence, in its case,
        for both the command line and a page. `args` fill `lead`'s placeholders."""
        return cls(
            lead + refusal.text,
            "warning",
            lead + (refusal.form or refusal.text),
            {**refusal.args, **args},
            refusal.advice,
        )

    def cli(self, words: Words) -> str:
        """The sentence as `polloi` prints it."""
        return self._fill(self.text, words)

    def labelled(self, words: Words) -> str:
        """The sentence as a web page shows it."""
        return self._fill(self.form or self.text, words)

    def _fill(self, text: str, words: Words) -> str:
        if self.args is None:
            return text
        said: Mapping[str, str] = {} if self.advice is None else words(self.advice)
        return text.format_map({**self.args, **said})


@dataclass(frozen=True)
class Resolved:
    """The outcome is stored. The lines say what became of each run of the question."""

    lines: tuple[Line, ...]

    @property
    def failed(self) -> bool:
        """A Report header was left without the outcome, and resolving again fixes it."""
        return any(line.level == "error" for line in self.lines)


@dataclass(frozen=True)
class Refused:
    refusals: tuple[Refusal, ...]
    """Every refusal, in field order; never empty."""


def _choices(options: Sequence[str]) -> tuple[str, ...]:
    return (*(options or (Outcome.YES, Outcome.NO)), Outcome.VOID)


def _spacing_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _named(given: str, choices: Sequence[str]) -> list[str]:
    """The choices `given` names: the one equal to it up to case and outer spaces, or else every
    one equal to it up to case and any spacing."""
    for key in (poll.choice_key, _spacing_key):
        if found := [c for c in choices if key(c) == key(given)]:
            return found
    return []


def _outcome_refusal(
    run_id: str, given: str | None, options: Sequence[str], named: Sequence[str] = ()
) -> Refusal:
    """No outcome, one that names no choice, or one whose spacing alone tells several apart."""
    choices = _choices(options)
    args = {"id": run_id, "listed": f"{', '.join(choices[:-1])}, or {Outcome.VOID}"}
    pick = Pick(run_id, choices)
    if given is None:
        return Refusal(
            "outcome",
            "say how it resolved: {resolve}",
            args,
            form="pick how it resolved: {listed}",
            advice=pick,
        )
    why = "run {id} cannot resolve as {given}"
    if named:
        why = "{given} could be any of {named}"
    return Refusal(
        "outcome",
        f"{why}; say how it resolved: {{resolve}}",
        {**args, "given": shlex.quote(given), "named": ", ".join(map(shlex.quote, named))},
        form=f"{why}; pick {{listed}}",
        advice=pick,
    )


def resolve(
    db: sqlite3.Connection,
    home: Path,
    run_id: str,
    outcome: str | None,
    note: str | None,
    today: date,
) -> Resolved | Refused:
    """Record how `run_id`'s question resolved, then write the outcome into the Report header of
    each run of the question. The outcome is yes, no, or void, or one of a multi-outcome or
    numeric Forecast's options or void, each matched ignoring case and spacing. Only a `done`
    Forecast that no live process holds is resolved; with any refusal, nothing is recorded."""
    from polloi import runs  # header.py imports this module, and runs.py imports header.py

    unsaid = [_outcome_refusal(run_id, None, ())] if outcome is None else []
    try:
        named = runs.load(db, run_id)
    except KeyError:
        return Refused((*unsaid, Refusal("run", "no run {id}", {"id": run_id})))
    try:
        question_of(db, run_id)
    except KeyError:
        return Refused((*unsaid, Refusal("run", "run {id} is not a Forecast", {"id": run_id})))
    asked = poll.Poll.from_params(named.params).question
    assert isinstance(asked, poll.Forecast)
    named_as = [] if outcome is None else _named(outcome, _choices(asked.options))
    found: list[Refusal] = []
    if len(named_as) != 1:
        found.append(_outcome_refusal(run_id, outcome, asked.options, named_as))
    if (held := _held(db, home, named)) is not None:
        found.append(held)
    if found:
        return Refused(tuple(found))

    (picked,) = named_as
    before, now = record(db, run_id, picked, " ".join((note or "").split()) or None, today)
    was = ""
    if before and before != now:
        was = f" (was {before.outcome}, recorded {before.recorded_on})"
    return Resolved(tuple(_spread(db, home, run_id, now, was)))


def _held(db: sqlite3.Connection, home: Path, run: "runs.Run") -> Refusal | None:
    """Why `run` cannot take an outcome now: it is not `done`, or a live process holds it. A lock
    polloi cannot read never stops a `done` run, as it never stopped `polloi resolve`."""
    from polloi import (
        next_step,
        runs,
    )  # header.py imports this module, and runs.py imports header.py

    step = next_step.of(db, home, run)
    match step:
        case next_step.Nothing() | next_step.WriteReport():
            return None
        case next_step.CannotTell(otherwise=next_step.Nothing() | next_step.WriteReport()):
            return None
        case next_step.Wait() if run.state == runs.RunState.DONE:
            return Refusal(
                "run",
                "run {id} {status}; {how}, then resolve it",
                {"id": run.id},
                advice=next_step.Stands(run, step),
            )
        case _:
            return Refusal(
                "run",
                "run {id} {status}, so it has no Forecast to resolve yet; {how}, then resolve it",
                {"id": run.id},
                advice=next_step.Stands(run, step),
            )


def _spread(
    db: sqlite3.Connection, home: Path, run_id: str, now: Resolution, aside: str
) -> list[Line]:
    """Write the standing outcome into the Report header of each run of `run_id`'s question,
    `run_id` first. `aside` follows the question on `run_id`'s line."""
    from polloi import (
        next_step,
        runs,
    )  # header.py imports this module, and runs.py imports header.py
    from polloi.report import header

    again = Retry(run_id, now.outcome, now.note)
    lines: list[Line] = []
    others = [r for r in linked(db, run_id) if r != run_id]
    for each in [run_id, *others]:
        run = runs.load(db, each)
        if run.state != runs.RunState.DONE:
            lines.append(
                Line(
                    "Same question, run {run} · {state}; its Report gets the outcome when it"
                    " finishes; {how}",
                    args={"run": each},
                    advice=next_step.Stands(run, next_step.of(db, home, run)),
                )
            )
            continue
        built = header.build(db, run)
        polled = built.of
        assert isinstance(polled, header.PollFields) and polled.forecast
        if polled.forecast.brier is not None:
            name = "RPS" if polled.forecast.ordered else "Brier"
            scored = f"{name} {polled.forecast.brier:.2f}"
        elif now.outcome is Outcome.VOID:
            scored = "void, not scored"
        elif polled.experts is not None:
            scored = "Experts Panel, not scored"
        else:
            scored = "no valid Estimates, not scored"
        written, trouble = _write_header(home, each, built.fields(), again)
        if trouble:
            lines.append(trouble)
        lead = f"Recorded {now.outcome} for {polled.question}{aside}"
        if each != run_id:
            lead = f"Same question, run {each}"
        lines.append(Line(f"{lead} · {scored} · {written}"))
    return lines


class Fetched(NamedTuple):
    """What asking Manifold about the linked Forecasts did."""

    lines: tuple[Line, ...]
    """What `polloi resolve` prints before the overdue list."""
    reached: bool
    """True when Manifold answered any lookup of the pass, even to say a market is gone or too
    large; False only when its first lookup went unanswered."""
    waiting: tuple[tuple[str, str], ...] = ()
    """The first run and market URL of each linked question Manifold answered for and has not
    resolved."""


_SETTLED: Mapping[str, Outcome] = {
    "YES": Outcome.YES,
    "NO": Outcome.NO,
    "CANCEL": Outcome.VOID,
    "MKT": Outcome.VOID,
}


def _settled(
    market: manifold.Market, url: str, options: Sequence[str], answer_ids: Sequence[str]
) -> tuple[Outcome | str, str] | None:
    """The outcome a resolved market gives its Forecast, and the note that says so. A yes/no
    Forecast takes what _SETTLED gives YES and NO; a typed one takes the option whose answer
    won, found by the ids its answers had when it was asked (`answer_ids`, in option order), and
    never from a market that answers otherwise. CANCEL and MKT are void for either. None for a
    resolution with no such meaning."""
    outcome: Outcome | str | None = _SETTLED.get(market.resolution or "")
    note = f"auto: {url}"
    if outcome is not Outcome.VOID and (options or market.answers):
        outcome = None
        if options:
            now = {a.id: poll.choice_key(a.text) for a in market.answers}
            kept = len(answer_ids) == len(options) and all(
                now.get(i) == poll.choice_key(o) for i, o in zip(answer_ids, options, strict=True)
            )
            winner = market.winner
            if kept and winner and winner.id in answer_ids:
                outcome = options[list(answer_ids).index(winner.id)]
            elif kept and winner:
                outcome = Outcome.VOID
                note += (
                    f' · Manifold\'s winner "{winner.text}" was added after the question was asked'
                )
    if outcome is None:
        return None
    if market.resolution == "CANCEL":
        note += " · Manifold cancelled the market"
    elif market.resolution == "MKT":
        settled = None if market.answers else market.resolution_probability
        note += " · Manifold settled MKT" + (f" at {settled:.0%}" if settled is not None else "")
    return outcome, note


def _resolved_as(market: manifold.Market) -> str:
    """How Manifold resolved `market`, naming a winning answer by its text."""
    winner = market.winner
    return f'"{winner.text}"' if winner else str(market.resolution)


def fetch_linked(
    db: sqlite3.Connection,
    home: Path,
    today: date,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> Fetched:
    """Ask Manifold about each linked Forecast question with no outcome, first asked first, and
    record the outcome of each whose market has resolved, as resolving its first run by hand
    would. It never replaces an outcome, even one recorded while Manifold answered. A question
    whose first run is not `done`, or that a live process holds, is left for a later call. The
    first lookup Manifold does not answer ends the pass, and what it recorded before stays. With
    no linked question awaiting an outcome, it makes no request."""
    from polloi import runs

    lines: list[Line] = []
    waiting = unsettled(db)
    open_markets: list[tuple[str, str]] = []
    for i, (question, url, market_id) in enumerate(waiting):
        try:
            market = manifold.by_id(market_id, transport)
        except manifold.NotFound:
            lines.append(
                Line(f"Manifold no longer has {url}; resolve run {question} by hand", "warning")
            )
            continue
        except manifold.TooLarge as e:
            lines.append(
                Line(
                    f"Manifold's answer for {url} is {e}, larger than any market; resolve run"
                    f" {question} by hand",
                    "warning",
                )
            )
            continue
        except manifold.Unreachable as e:
            left = len(waiting) - i
            many = f"{left} linked Forecast{'s' if left > 1 else ''}"
            lines.append(
                Line(
                    "cannot reach Manifold ({error}), so {many} went unchecked; {asks} asks again"
                    " next time",
                    "warning",
                    "couldn't reach Manifold ({error}), so {many} went unchecked; what it recorded"
                    " before stays, and Check Manifold asks again",
                    {"error": e, "many": many},
                    Asks(),
                )
            )
            return Fetched(tuple(lines), reached=i > 0, waiting=tuple(open_markets))
        if market.resolution is None:
            open_markets.append((question, url))
            continue
        first = runs.load(db, question)
        asked = poll.Poll.from_params(first.params).question
        assert isinstance(asked, poll.Forecast)
        settled = _settled(market, url, asked.options, first.params.get("answer_ids", ()))
        if settled is None:
            what = "one of its options or void" if asked.options else "yes, no, or void"
            lines.append(
                Line(
                    f"Manifold resolved {url} {_resolved_as(market)}, which is not {what};"
                    f" resolve run {question} by hand",
                    "warning",
                )
            )
            continue
        if (held := _held(db, home, first)) is not None:
            lead = "Manifold resolved {url} {resolved}, but "
            lines.append(
                Line.continuing(lead, held, {"url": url, "resolved": _resolved_as(market)})
            )
            continue
        db.execute("BEGIN IMMEDIATE")
        try:
            now = None if resolution(db, question) else record(db, question, *settled, today)[1]
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        if now is not None:
            lines += _spread(db, home, question, now, " from Manifold")
    return Fetched(tuple(lines), reached=True, waiting=tuple(open_markets))


def unsettled(db: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """Each linked question with no outcome, first asked first: its first run, its market's URL
    and id."""
    rows = db.execute(
        "SELECT s.question, s.url, s.market_id FROM resolution_sources s"
        " JOIN runs r ON r.id = s.question"
        " WHERE s.question NOT IN (SELECT question FROM resolutions)"
        " ORDER BY r.created_at, r.rowid"
    )
    return [(r["question"], r["url"], r["market_id"]) for r in rows]


def _write_header(
    home: Path, run_id: str, fields: Mapping[str, Any], retry: Retry
) -> tuple[str, Line | None]:
    """Set the outcome fields in the run's Report. Returns what became of its header, and the
    warning or error that says why it was not updated."""
    from polloi.report import header

    path = home / "reports" / f"{run_id}.md"
    if path.parent.is_file():
        return "header not updated", Line(
            "cannot update {path}, as {parent} is a file, not a folder; move it away, then {rerun}",
            "error",
            args={"path": path, "parent": path.parent},
            advice=retry,
        )
    if not path.exists():
        return "no Report file", Line(f"no Report at {path}; the outcome is stored", "warning")
    try:
        path.write_text(header.rewrite(path.read_text("utf-8"), fields), "utf-8")
    except IsADirectoryError:
        return "header not updated", Line(
            "{path} is a folder, not a Report; move it away, then {rerun}",
            "error",
            args={"path": path},
            advice=retry,
        )
    except OSError as e:
        return "header not updated", Line(
            "cannot update the Report header in {path} ({error}); fix that, then run: {again}",
            "error",
            args={"path": path, "error": e.strerror},
            advice=retry,
        )
    except ValueError as e:
        return "header not updated", Line(
            "cannot update the Report header in {path}: {error}; restore it, then run: {again},"
            " or {rerun}",
            "error",
            args={"path": path, "error": e},
            advice=retry,
        )
    return "header updated", None


@dataclass(frozen=True)
class Asked:
    """One run of a Forecast question. Only a `done` run has a headline, families, and models."""

    run: str
    state: str
    """The run's state, such as `done` or `paused`."""
    text: str
    asked: str
    resolves: str
    reference: Reference | None
    """A yes/no Forecast's Reference."""
    probability: float | None
    """A yes/no run's mean of the family medians; None for an Experts Panel."""
    families: Mapping[str, float]
    """Each model family's median Estimate, by family name."""
    models: tuple[str, ...]
    """The exact model versions the run called."""
    experts: tuple[tuple[str, str], ...] | None
    """Each Expert's name and stance, for an Experts Panel."""
    options: tuple[str, ...] = ()
    """A multi-outcome or numeric Forecast's options; empty for yes/no."""
    ordered: bool = False
    """The options are ranges, lowest first."""
    chances: poll.SharesResult | None = None
    """A done multi-outcome or numeric run's headline and family chances per option; None for
    an Experts Panel."""
    shares_reference: SharesReference | None = None
    """A multi-outcome or numeric Forecast's Reference."""

    @property
    def headline(self) -> str:
        """A done yes/no run's headline, as its Report leads with it."""
        return poll.yes_no_headline(self.probability, self.reference)


@dataclass(frozen=True)
class Question:
    runs: tuple[Asked, ...]
    """Earliest created first, finished or not; the first run is the one scored, once done."""
    resolution: Resolution | None

    @property
    def first(self) -> Asked:
        return self.runs[0]

    def overdue(self, today: date) -> bool:
        return self.resolution is None and date.fromisoformat(self.first.resolves) < today


def questions(db: sqlite3.Connection) -> list[Question]:
    """Every Forecast question, in the order first asked."""
    rows = db.execute(
        "SELECT f.run_id, f.question, f.reference, f.reference_source, r.state, r.params,"
        " fr.shares, fr.source FROM forecasts f JOIN runs r ON r.id = f.run_id"
        " LEFT JOIN forecast_references fr ON fr.run_id = f.run_id ORDER BY r.created_at, r.rowid"
    ).fetchall()
    standing: dict[str, Resolution] = {}
    for r in db.execute("SELECT question, outcome, note, recorded_on FROM resolutions ORDER BY id"):
        standing[r["question"]] = Resolution(_outcome(r["outcome"]), r["note"], r["recorded_on"])
    loaded: dict[str, Panel] = {}
    grouped: dict[str, list[Asked]] = {}
    for row in rows:
        spec = poll.Poll.from_params(json.loads(row["params"]))
        done = row["state"] == "done"
        stored = poll.load_asks(db, row["run_id"]) if done else []
        experts: tuple[tuple[str, str], ...] | None = None
        probability: float | None = None
        families: Mapping[str, float] = {}
        chances: poll.SharesResult | None = None
        if any(s.ask.kind is poll.EXPERT for s in stored):
            if spec.panel not in loaded:
                loaded[spec.panel] = panels.load(db, spec.panel)
            experts = _stances(loaded[spec.panel], stored)
        elif done:
            match poll.result(spec, stored):
                case poll.ProbabilityResult() as result:
                    probability, families = result.probability, result.medians
                case poll.SharesResult() as result:
                    chances = result
                case _:
                    pass
        question = spec.question
        assert isinstance(question, poll.Forecast)
        grouped.setdefault(row["question"], []).append(
            Asked(
                row["run_id"],
                row["state"],
                spec.text,
                str(question.asked),
                str(question.resolves),
                Reference(row["reference"], row["reference_source"])
                if row["reference"] is not None
                else None,
                probability,
                families,
                _versions(db, row["run_id"]) if done else (),
                experts,
                question.options,
                question.ordered,
                chances,
                SharesReference(tuple(json.loads(row["shares"])), row["source"])
                if row["shares"] is not None
                else None,
            )
        )
    return [Question(tuple(runs), standing.get(q)) for q, runs in grouped.items()]


def _versions(db: sqlite3.Connection, run_id: str) -> tuple[str, ...]:
    """The exact model versions that answered the run's Estimates."""
    rows = db.execute(
        "SELECT model_version FROM calls WHERE run_id = ?1 AND item IN"
        " (SELECT item FROM asks WHERE run_id = ?1 AND kind = 'estimate') ORDER BY id",
        (run_id,),
    )
    return tuple(dict.fromkeys(r["model_version"] for r in rows))


def _stances(panel: Panel, stored: Sequence[poll.Stored]) -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for s in stored:
        expert = card_of(panel, s.ask.persona).material
        assert isinstance(expert, ExpertDocs)
        answer = poll._valid(s.answer)
        out.append((expert.name, answer["stance"] if answer else "no valid answer"))
    return tuple(out)


@dataclass(frozen=True)
class Score:
    """One scorer's mean score on the Forecasts it gave a chance for, and the Panel's view's on
    those same Forecasts, so the two compare like for like. The score is Brier, or RPS in the
    Numeric section."""

    name: str
    forecasts: int
    brier: float | None
    panel: float | None


@dataclass(frozen=True)
class Bucket:
    low: int
    high: int
    forecasts: int
    """Yes/no Forecasts, or options in a one-vs-rest table."""
    mean: float | None
    came_true: float | None

    @property
    def label(self) -> str:
        return f"{self.low} to {self.high}%"


@dataclass(frozen=True)
class Section:
    """The multi-outcome or the numeric Forecasts, scored apart from yes/no, as one table over
    mixed types would drift with the question mix."""

    ordered: bool
    scored: tuple[Question, ...]
    scores: tuple[Score, ...]
    """The Panel's view, each family, the Reference, and equal shares on the same Forecasts."""
    beat: tuple[int, int]
    buckets: tuple[Bucket, ...]
    """One-vs-rest: every option of every scored Forecast, by the Panel's view's share of it."""

    @property
    def title(self) -> str:
        return "Numeric" if self.ordered else "Multi-outcome"

    @property
    def score(self) -> str:
        return "RPS" if self.ordered else "Brier"


@dataclass(frozen=True)
class Scorecard:
    today: date
    scored: tuple[Question, ...]
    """The yes/no Forecasts scored; each Section holds its own."""
    void: tuple[Question, ...]
    awaiting: tuple[Question, ...]
    not_scored: tuple[Question, ...]
    """Resolved with no score: Experts Panels, runs with no valid Estimate, and first runs not
    yet done."""
    reasked: tuple[Question, ...]
    scores: tuple[Score, ...]
    beat: tuple[int, int]
    """The Panel's view beat the Reference on k of n Forecasts."""
    buckets: tuple[Bucket, ...]
    sections: tuple[Section, ...]
    """Multi-outcome, then Numeric, each only when a Forecast of that type exists."""

    @property
    def overdue(self) -> tuple[Question, ...]:
        return tuple(q for q in self.awaiting if q.overdue(self.today))


@dataclass(frozen=True)
class _Entry:
    """A scored Forecast: its first run, the Panel's view, and 1 or 0 for how it resolved."""

    first: Asked
    panel: float
    truth: float


@dataclass(frozen=True)
class _Shares:
    """A scored multi-outcome or numeric Forecast: its first run, the Panel's view's and each
    family's chances in option order, and the index of the option that happened."""

    first: Asked
    panel: tuple[float, ...]
    families: Mapping[str, tuple[float, ...]]
    happened: int


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _score(name: str, entries: Sequence[_Entry], pick: Callable[[Asked], float | None]) -> Score:
    rows = [(p, e) for e in entries if (p := pick(e.first)) is not None]
    return Score(
        name,
        len(rows),
        _mean([brier(p, e.truth) for p, e in rows]),
        _mean([brier(e.panel, e.truth) for _, e in rows]),
    )


def _bucket(p: float) -> int:
    """0 to 4; a probability on an edge, such as 0.2, opens the upper bucket."""
    return min(int(round(p * BUCKETS, 9)), BUCKETS - 1)


def _buckets(rows: Sequence[tuple[float, float]]) -> tuple[Bucket, ...]:
    """Each (chance, 1 or 0 for whether it came true) row in the bucket of its chance."""
    by_bucket: list[list[tuple[float, float]]] = [[] for _ in range(BUCKETS)]
    for row in rows:
        by_bucket[_bucket(row[0])].append(row)
    width = 100 // BUCKETS
    return tuple(
        Bucket(
            i * width,
            (i + 1) * width,
            len(rs),
            _mean([p for p, _ in rs]),
            _mean([truth for _, truth in rs]),
        )
        for i, rs in enumerate(by_bucket)
    )


def _shares_entry(q: Question) -> _Shares | None:
    a, r = q.first, q.resolution
    if r is None or r.outcome not in a.options or a.chances is None or a.chances.shares is None:
        return None

    def in_order(shares: Mapping[str, float]) -> tuple[float, ...]:
        return tuple(shares[o] for o in a.options)

    return _Shares(
        a,
        in_order(a.chances.shares),
        {n: in_order(s) for n, s in a.chances.family_shares.items()},
        a.options.index(r.outcome),
    )


def _section(questions: Sequence[Question], ordered: bool) -> Section:
    scoring = rps if ordered else half_brier
    found = [(q, e) for q in questions if (e := _shares_entry(q))]
    entries = [e for _, e in found]

    def scored(name: str, pick: Callable[[_Shares], Sequence[float] | None]) -> Score:
        rows = [(s, e) for e in entries if (s := pick(e)) is not None]
        return Score(
            name,
            len(rows),
            _mean([scoring(s, e.happened) for s, e in rows]),
            _mean([scoring(e.panel, e.happened) for _, e in rows]),
        )

    def reference(e: _Shares) -> Sequence[float] | None:
        return e.first.shares_reference.shares if e.first.shares_reference else None

    family_names = sorted({name for e in entries for name in e.families})
    against = [(e, r) for e in entries if (r := reference(e))]
    return Section(
        ordered,
        tuple(q for q, _ in found),
        (
            scored(PANEL, lambda e: e.panel),
            *(scored(n, lambda e, n=n: e.families.get(n)) for n in family_names),
            scored("Reference", reference),
            scored("uniform", lambda e: (1 / len(e.panel),) * len(e.panel)),
        ),
        (
            sum(scoring(e.panel, e.happened) < scoring(r, e.happened) for e, r in against),
            len(against),
        ),
        _buckets([(p, float(i == e.happened)) for e in entries for i, p in enumerate(e.panel)]),
    )


def scorecard(db: sqlite3.Connection, today: date) -> Scorecard:
    every = questions(db)
    resolved = [
        q for q in every if not q.first.options and q.resolution and q.resolution.truth is not None
    ]
    scored = [q for q in resolved if q.first.probability is not None]
    entries = [
        _Entry(q.first, q.first.probability, q.resolution.truth)
        for q in scored
        if q.first.probability is not None and q.resolution and q.resolution.truth is not None
    ]
    family_names = sorted({name for e in entries for name in e.first.families})
    scores = [
        _score(PANEL, entries, lambda a: a.probability),
        *(_score(n, entries, lambda a, n=n: a.families.get(n)) for n in family_names),
        _score("Reference", entries, lambda a: a.reference.p if a.reference else None),
    ]
    against = [(e, e.first.reference.p) for e in entries if e.first.reference]
    beat = sum(brier(e.panel, e.truth) < brier(r, e.truth) for e, r in against)
    typed = {
        o: [q for q in every if q.first.options and q.first.ordered is o] for o in (False, True)
    }
    sections = tuple(_section(qs, o) for o, qs in typed.items() if qs)
    counted = {q.first.run for q in [*scored, *(q for s in sections for q in s.scored)]}
    return Scorecard(
        today,
        tuple(scored),
        tuple(q for q in every if q.resolution and q.resolution.outcome is Outcome.VOID),
        tuple(q for q in every if q.resolution is None),
        tuple(
            q
            for q in every
            if q.resolution
            and q.resolution.outcome is not Outcome.VOID
            and q.first.run not in counted
        ),
        tuple(q for q in every if len(q.runs) > 1),
        tuple(scores),
        (beat, len(against)),
        _buckets([(e.panel, e.truth) for e in entries]),
        sections,
    )


def _pct(p: float | None) -> str:
    return "-" if p is None else f"{round(100 * p)}%"


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _bold(q: Question) -> str:
    return f"**{inline(q.first.text)}**"


def render(card: Scorecard, unfinished: Callable[[Asked], str]) -> str:
    """The scorecard as Markdown. `unfinished` is the front end's words for a run that is not
    `done`: how it stands, and how it gets on."""
    overdue = card.overdue
    lines = [
        "# Forecast scorecard",
        "",
        f"Rebuilt from the store on {card.today}. The score is Brier: 0 is perfect, and always"
        f" answering 50% scores {ALWAYS_HALF}. Each question counts once, by its first run;"
        " void and Experts Panel Forecasts are never scored.",
        "",
        "## Counts",
        "",
        f"- Scored: {len(card.scored) + sum(len(s.scored) for s in card.sections)}",
        f"- Void: {len(card.void)}",
        f"- Awaiting outcome: {len(card.awaiting)}, of them {len(overdue)} overdue",
        *(
            f"  - Overdue since {q.first.resolves}: {inline(q.first.text)} (run {q.first.run})"
            + (f"; {unfinished(q.first)}" if q.first.state != "done" else "")
            for q in overdue
        ),
        f"- Resolved, not scored: {len(card.not_scored)}",
        f"- Re-asked: {len(card.reasked)}",
        "",
        "## Brier",
        "",
        *_score_table(card.scores, "Brier"),
        "",
        f"{PANEL} beat Reference on {card.beat[0]} of {card.beat[1]}.",
        "",
        "## Calibration",
        "",
        *_calibration_table(card.buckets, YES_NO_CALIBRATION),
        "",
        "## Forecasts",
        "",
        *([_scored_line(q) for q in card.scored] or ["None scored yet."]),
        "",
    ]
    if card.not_scored:
        lines += [
            "### Resolved, not scored",
            "",
            *(_not_scored_line(q, unfinished) for q in card.not_scored),
            "",
        ]
    lines += [
        "## Re-asked",
        "",
        *([_reasked_line(q) for q in card.reasked] or ["No question re-asked yet."]),
    ]
    for section in card.sections:
        lines += ["", *_section_lines(section)]
    return "\n".join(lines) + "\n"


def _section_lines(s: Section) -> list[str]:
    what = "range" if s.ordered else "option"
    score = "RPS, the ranked probability score" if s.ordered else "½ × multi-class Brier"
    return [
        f"## {s.title}",
        "",
        f"The score is {score}: 0 is perfect, and at 2 {what}s it equals Brier. The uniform row"
        f" gives every {what} an equal share, on the same Forecasts.",
        "",
        *_score_table(s.scores, s.score),
        "",
        f"{PANEL} beat Reference on {s.beat[0]} of {s.beat[1]}.",
        "",
        "### Calibration",
        "",
        f"One-vs-rest: a Forecast with K {what}s gives K rows, one per {what}, so the rows are not"
        " independent.",
        "",
        *_calibration_table(s.buckets, _section_calibration_head(s)),
        "",
        "### Forecasts",
        "",
        *([_shares_line(q, s.score) for q in s.scored] or ["None scored yet."]),
    ]


def _section_calibration_head(s: Section) -> str:
    what = "range" if s.ordered else "option"
    return f"| {PANEL} share | {what}s | mean share | came true |"


def _score_table(scores: Sequence[Score], score: str) -> list[str]:
    return [
        f"| scorer | Forecasts | {score} | {PANEL} on the same Forecasts |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {s.name} | {s.forecasts} | {_num(s.brier)} | {_num(s.panel)} |" for s in scores),
    ]


def _calibration_table(buckets: Sequence[Bucket], head: str) -> list[str]:
    return [
        head,
        "| --- | ---: | ---: | ---: |",
        *(f"| {b.label} | {b.forecasts} | {_pct(b.mean)} | {_pct(b.came_true)} |" for b in buckets),
    ]


def _brier(name: str, values: Mapping[str, float | None]) -> Series:
    return Series(
        name, tuple(Point(x, round(v, 3), _num(v)) for x, v in values.items() if v is not None)
    )


def _share(name: str, values: Mapping[str, float | None]) -> Series:
    return Series(
        name, tuple(Point(x, round(100 * v), _pct(v)) for x, v in values.items() if v is not None)
    )


def _section_charts(s: Section) -> list[Chart]:
    """A multi-outcome or numeric section's score bars, which hold the uniform row, and its
    one-vs-rest calibration, each after its table."""
    scores = [
        _brier(s.score, {c.name: c.brier for c in s.scores}),
        _brier(f"{PANEL} on the same Forecasts", {c.name: c.panel for c in s.scores}),
    ]
    buckets = {b.label: b for b in s.buckets}
    what = "ranges" if s.ordered else "options"
    calibration = [
        Series(what, tuple(Point(x, b.forecasts, str(b.forecasts)) for x, b in buckets.items())),
        _share("mean share", {x: b.mean for x, b in buckets.items()}),
        _share("came true", {x: b.came_true for x, b in buckets.items()}),
    ]
    return drawn("section-score", scores, Follows(tuple(_score_table(s.scores, s.score)))) + drawn(
        "section-calibration",
        calibration,
        Follows(tuple(_calibration_table(s.buckets, _section_calibration_head(s)))),
    )


def charts(card: Scorecard) -> list[Chart]:
    """The Brier bars and the calibration points, each after its table, as one series per
    column with one point per row, valued as the scorecard prints them, then the same two for
    each multi-outcome or numeric section."""
    brier = [
        _brier("Brier", {s.name: s.brier for s in card.scores}),
        _brier(f"{PANEL} on the same Forecasts", {s.name: s.panel for s in card.scores}),
    ]
    buckets = {b.label: b for b in card.buckets}
    calibration = [
        Series(
            "Forecasts", tuple(Point(x, b.forecasts, str(b.forecasts)) for x, b in buckets.items())
        ),
        _share("mean probability", {x: b.mean for x, b in buckets.items()}),
        _share("came true", {x: b.came_true for x, b in buckets.items()}),
    ]
    return [
        *drawn("brier", brier, Follows(tuple(_score_table(card.scores, "Brier")))),
        *drawn(
            "calibration",
            calibration,
            Follows(tuple(_calibration_table(card.buckets, YES_NO_CALIBRATION))),
        ),
        *(chart for s in card.sections for chart in _section_charts(s)),
    ]


def _scored_line(q: Question) -> str:
    a = q.first
    assert q.resolution
    families = " · ".join(f"{n} {_pct(p)}" for n, p in sorted(a.families.items()))
    ref = f"{_pct(a.reference.p)} ({inline(a.reference.source)})" if a.reference else "none"
    return (
        f"- {_bold(q)} asked {a.asked}, run {a.run}. Outcome {q.resolution.outcome},"
        f" Brier {_num(score(a.probability, q.resolution))}.\n"
        f"  {PANEL} {_pct(a.probability)} · {families}. Reference {ref}.\n"
        f"  Models: {', '.join(a.models) or 'none recorded'}."
    )


def _shares_line(q: Question, score: str) -> str:
    a = q.first
    assert q.resolution and a.chances and a.chances.shares is not None
    reference = a.shares_reference
    ref = (
        f"{inline(a.chances.said(dict(zip(a.options, reference.shares, strict=True))))}"
        f" ({inline(reference.source)})"
        if reference
        else "none"
    )
    return (
        f"- {_bold(q)} asked {a.asked}, run {a.run}. Outcome {inline(q.resolution.outcome)},"
        f" {score} {_num(shares_score(a.chances.shares, a.ordered, q.resolution))}.\n"
        f"  {PANEL} {inline(a.chances.headline)}. Reference {ref}.\n"
        f"  Models: {', '.join(a.models) or 'none recorded'}."
    )


def _not_scored_line(q: Question, unfinished: Callable[[Asked], str]) -> str:
    a = q.first
    assert q.resolution
    if a.state != "done":
        why = unfinished(a)
    elif a.experts is not None:
        why = " · ".join(f"{inline(name)}: {inline(stance)}" for name, stance in a.experts)
    else:
        why = "no valid Estimates"
    outcome = inline(q.resolution.outcome)
    return f"- {_bold(q)} asked {a.asked}, run {a.run}. Outcome {outcome}. {why}."


def _reasked_line(q: Question) -> str:
    asks = " → ".join(f"{_said(a)} on {a.asked} (run {a.run})" for a in q.runs)
    first, last = q.runs[0].probability, q.runs[-1].probability
    moved = (
        "" if first is None or last is None else f", moved {round(100 * (last - first)):+d} points"
    )
    outcome = inline(q.resolution.outcome) if q.resolution else "awaiting"
    return f"- {_bold(q)} {asks}{moved}. Outcome {outcome}."


def _said(a: Asked) -> str:
    """What a run of a re-asked question said, or its state in words while it is not done."""
    from polloi import runs  # header.py imports this module, and runs.py imports header.py

    if a.state != "done":
        return runs.STATE_WORDS.get(runs.RunState(a.state), a.state)
    return inline(a.chances.headline) if a.chances else _pct(a.probability)
