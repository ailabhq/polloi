"""Creating Polls, Simulations, and Audience drafts as `planned` runs, for every front end. Each
create function checks its whole input and returns every refusal, or the run it created."""

import secrets
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Literal

import httpx2

from polloi import config, forecast, manifold, panels, runs
from polloi.anchors import Anchor, parse_anchors
from polloi.engines import ENGINES, ModelRef
from polloi.inputs import clashes
from polloi.panels.audience import draft_params
from polloi.panels.cards import ExpertsPanel, Panel, subset
from polloi.poll import (
    AB,
    FAVOURABILITY,
    VOICES,
    Forecast,
    OneIdea,
    Poll,
    Question,
    choice_key,
    save_asks,
)
from polloi.poll import plan as plan_asks
from polloi.refusal import Refusal, rank
from polloi.seed import Seed, parse_seed
from polloi.sim import replicates, simulate
from polloi.words import plural

Kind = Literal["one-idea", "ab", "forecast"]
MAX_OPTIONS = 12
QUESTIONS: dict[Kind, type[Question]] = {
    "one-idea": OneIdea,
    "ab": AB,
    "forecast": Forecast,
}


@dataclass(frozen=True)
class Note:
    """What the user is told as a run is created, such as a Panel smaller than the Voices
    asked for, tied to the field it is about."""

    field: str
    text: str


@dataclass(frozen=True)
class Planned:
    run: runs.Run
    notes: tuple[Note, ...] = ()
    market: manifold.Market | None = None
    """The Manifold market a new Forecast was linked to, as looked up when it was asked."""


@dataclass(frozen=True)
class Refused:
    refusals: tuple[Refusal, ...]
    """Every refusal, in field order; never empty."""
    notes: tuple[Note, ...] = ()
    """The notes on fields before the first refusal's, which `polloi` prints before it."""


@dataclass(frozen=True)
class PollInput:
    panel: str
    seed_file: Path
    kind: Kind = "one-idea"
    options: tuple[str, ...] | None = None
    """A one-idea question's options, None asking the favourability scale; or a Forecast's,
    None asking yes/no."""
    ordered: bool = False
    """A Forecast's options are ranges, lowest first."""
    variants: tuple[str, str] | None = None
    """An A/B question's two variant texts."""
    anchors: str | None = None
    """The Anchors as the text a user supplies; None gives none."""
    resolves: date | None = None
    reference: float | tuple[float, ...] | None = None
    """A yes/no Forecast's probability, or a share per option."""
    reference_source: str | None = None
    reask: str | None = None
    """The run whose Forecast question this one asks again."""
    link: str | None = None
    """A Manifold market's URL or slug: a Forecast's Resolution source, whose answers are a
    multi-outcome or numeric Forecast's options."""
    voices: bool = False
    size: int | None = None
    models: tuple[ModelRef, ...] = ()
    """Empty asks the config's Persona models."""
    live: bool = False


@dataclass(frozen=True)
class SimulationInput:
    panel: str
    seed_file: Path
    personas: int
    rounds: int
    replicates: int
    models: tuple[ModelRef, ...] = ()
    """Empty plays the config's Persona models."""
    solos: int | None = None
    """None gives every Replicate a Solo."""


@dataclass(frozen=True)
class _Linked:
    """A Forecast asked with a Resolution source, given with --link or kept by a re-ask."""

    market: manifold.Market | None
    """The market as looked up just now; None when it is refused."""
    new: bool
    """Given with --link, so it is stored with the question."""


def poll(
    db: sqlite3.Connection,
    cfg: config.Config,
    given: PollInput,
    refused: Sequence[Refusal] = (),
    transport: httpx2.AsyncBaseTransport | None = None,
) -> Planned | Refused:
    """`refused` holds what the caller refused while reading its own fields, such as an --ab
    file it could not read; it stands for those fields, which go unchecked here. With any
    refusal, nothing is created. A Resolution source is looked up on Manifold through
    `transport`, before anything is written."""
    found: list[Refusal] = []
    notes: list[Note] = []
    panel = _panel(db, given.panel, found)
    today = date.today()
    linked = _linked(db, given, today, found, transport)
    market = linked.market if linked else None
    if market is not None and market.closes is not None and given.resolves is None:
        given = replace(given, resolves=market.closes.astimezone().date())
    if linked and linked.new and market and market.answers:
        options = tuple(a.text for a in market.answers)
        given = replace(given, options=options, ordered=manifold.ORDERED[market.outcome_type])
    question = _question(given, today, found, linked is not None and market is None)
    unread = any(r.field == "seed_file" for r in refused)
    seed = None if unread else _seed(given.seed_file, found)
    text = seed.question if seed is not None else None
    if seed is not None and text is None:
        found.append(
            Refusal(
                "seed_file",
                "{path} needs a question: in its front matter",
                {"path": given.seed_file},
                form="{path} needs a question in its front matter",
            )
        )
    question, reask, reference = _forecast_link(db, given, question, text, found, notes, linked)
    anchors = _anchors(given, panel, found)
    models = tuple(dict.fromkeys(given.models or cfg.persona_models))
    personas = 0
    if panel is not None:
        experts = isinstance(panel, ExpertsPanel)
        role, who = (
            ("expert", "an Experts Panel, which runs on cloud engines only")
            if experts
            else ("poll", "a Poll")
        )
        found += [
            Refusal("models", "{model} cannot answer for {who}", {"model": ref, "who": who})
            for ref in models
            if role not in ENGINES[ref.engine].roles
        ]
        voices = experts or given.voices or QUESTIONS[given.kind].voices_by_default
        least = 1 if experts else 0
        if given.size is not None and not voices:
            found.append(
                Refusal(
                    "size",
                    "{size} sets the Voice count, and a Forecast has Voices only with {voices}",
                    form="{size} needs {voices} on a Forecast",
                )
            )
        elif given.size is not None and given.size < least:
            found.append(Refusal("size", "{size} must be at least {least}", {"least": least}))
        default = len(panel.cards) if experts else VOICES if voices else 0
        wanted = given.size if given.size is not None else default
        personas = min(wanted, len(panel.cards))
        if personas < wanted:
            have = plural(personas, "Persona")
            notes.append(
                Note("size", f"Panel {panel.name} has {have}, so {personas} answer, not {wanted}.")
            )
    if found or refused:
        taken = {r.field for r in refused}
        return _refused([*refused, *(r for r in found if r.field not in taken)], notes)
    assert panel is not None and question is not None and seed is not None and text is not None
    spec = Poll(
        panel.name,
        question,
        text,
        seed.text,
        secrets.randbelow(2**31),
        models,
        batch=not given.live,
        anchors=anchors,
    )
    asks = plan_asks(spec, panel, personas)
    params = {
        **spec.params(),
        "seed_file": given.seed_file.name,
        "report_model": str(cfg.report_model),
    }
    if market is not None and market.answers and linked and linked.new:
        params["answer_ids"] = [a.id for a in market.answers]
    db.execute("BEGIN IMMEDIATE")
    try:
        run = runs.create(db, "poll", params)
        save_asks(db, run.id, asks)
        if isinstance(question, Forecast):
            source = None
            if market is not None and linked and linked.new:
                source = forecast.ResolutionSource(market.id, market.url, market.title)
            forecast.link(db, run.id, reask, reference, source)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return Planned(run, tuple(notes), market if linked and linked.new else None)


def simulation(
    db: sqlite3.Connection,
    cfg: config.Config,
    given: SimulationInput,
    refused: Sequence[Refusal] = (),
) -> Planned | Refused:
    """`refused` holds what the caller refused while reading its own fields, as for `poll`."""
    found: list[Refusal] = []
    panel = _panel(db, given.panel, found)
    unread = any(r.field == "seed_file" for r in refused)
    seed = None if unread else _seed(given.seed_file, found)
    stance = seed.stance_question if seed is not None else None
    if seed is not None and stance is None:
        found.append(
            Refusal(
                "seed_file",
                "{path} needs a stance_question: in its front matter",
                {"path": given.seed_file},
                form="{path} needs a stance_question in its front matter",
            )
        )
    models = tuple(dict.fromkeys(given.models or cfg.persona_models))
    solos = given.replicates if given.solos is None else given.solos
    found += simulate.refusals(
        panel,
        seed.events if seed is not None else (),
        given.personas,
        given.rounds,
        given.replicates,
        solos,
        models,
    )
    if found or refused:
        taken = {r.field for r in refused}
        return _refused([*refused, *(r for r in found if r.field not in taken)], [])
    assert panel is not None and seed is not None and stance is not None
    sim = simulate.Simulation(
        panel.name,
        stance,
        seed.text,
        seed.events,
        given.rounds,
        given.replicates,
        models,
        secrets.randbelow(2**31),
    )
    cast = simulate.cast_personas(subset(panel, given.personas, sim.seed), sim.models, sim.seed)
    params = {
        **sim.params(),
        "seed_file": given.seed_file.name,
        "report_model": str(cfg.report_model),
        "fallbacks_recorded": True,
    }
    db.execute("BEGIN IMMEDIATE")
    try:
        run = runs.create(db, "simulation", params)
        simulate.save_cast(db, run.id, cast)
        replicates.save_tracks(db, run.id, sim, solos)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return Planned(run)


def draft(
    db: sqlite3.Connection, cfg: config.Config, sentence: str, out: Path
) -> Planned | Refused:
    if out.exists():
        exists = Refusal(
            "out",
            "{path} exists; pick another {out} file",
            {"path": out, "name": out.stem},
            form="an {out} named {name} already exists; pick another name",
        )
        return Refused((exists,))
    if not out.parent.is_dir():
        nowhere = Refusal(
            "out",
            "no folder {folder} for the {out} file",
            {"folder": out.parent},
            form="no folder {folder} for the {out}",
        )
        return Refused((nowhere,))
    return Planned(runs.create(db, "draft", draft_params(sentence, out, cfg.report_model)))


def _refused(refusals: Sequence[Refusal], notes: Sequence[Note]) -> Refused:
    ordered = tuple(sorted(refusals, key=lambda r: rank(r.field)))
    first = rank(ordered[0].field)
    return Refused(ordered, tuple(n for n in notes if rank(n.field) < first))


def _panel(db: sqlite3.Connection, name: str, found: list[Refusal]) -> Panel | None:
    try:
        return panels.load(db, name)
    except KeyError:
        found.append(Refusal("panel", "no Panel {name}", {"name": name}))
        return None


def _seed(path: Path, found: list[Refusal]) -> Seed | None:
    try:
        return parse_seed(path.read_text(encoding="utf-8"), str(path))
    except OSError as e:
        found.append(
            Refusal(
                "seed_file",
                "{error}",
                {"error": e, "path": path, "why": e.strerror or e},
                form="cannot read {path}: {why}",
            )
        )
    except UnicodeDecodeError as e:
        found.append(
            Refusal(
                "seed_file", "{error}", {"error": e, "path": path}, form="{path} is not UTF-8 text"
            )
        )
    except ValueError as e:
        found.append(Refusal("seed_file", "{error}", {"error": e}))
    return None


def _question(
    given: PollInput, today: date, found: list[Refusal], source_refused: bool
) -> Question | None:
    """`source_refused` says a Resolution source was refused before it could give the close date
    that stands in for a missing --resolves, so that is not refused as well."""
    if given.kind != "forecast" and given.resolves is not None:
        found.append(_forecast_only("resolves"))
    if given.kind != "forecast" and given.voices:
        found.append(
            Refusal("voices", "{voices} is for a Forecast; Reaction tests have Voices already")
        )
    if given.ordered and (
        given.kind != "forecast" or (given.options is None and given.reask is None)
    ):
        found.append(Refusal("ordered", "{ordered} is for a Forecast with {options}"))
    match given.kind:
        case "forecast":
            options = () if given.options is None else _forecast_options(given.options, found)
            if given.variants is not None:
                found.append(Refusal("ab", "{ab} compares two variants, not a Forecast's outcome"))
            if given.resolves is None:
                if not source_refused:
                    found.append(
                        Refusal(
                            "resolves",
                            "a Forecast needs {resolves} DATE, the day its answer is known",
                            form="a Forecast needs a {resolves} date, the day its answer is known",
                        )
                    )
            elif given.resolves <= today:
                found.append(
                    Refusal(
                        "resolves",
                        "{resolves} {when} must come after today, {today}",
                        {"when": given.resolves, "today": today},
                    )
                )
            elif options is not None:
                return Forecast(today, given.resolves, options, given.ordered)
        case "ab":
            a, b = (v.strip() for v in given.variants or ("", ""))
            if not a or not b:
                found.append(
                    Refusal(
                        "ab", "an {ab} variant file is empty", form="both {ab} variants need text"
                    )
                )
            elif clash := clashes((a, b)):
                found.append(
                    Refusal(
                        "ab",
                        "the two {ab} variants must differ; {given} given more than once",
                        {"given": "; ".join(clash)},
                    )
                )
            else:
                return AB((a, b))
        case "one-idea":
            if given.options is None:
                return OneIdea(FAVOURABILITY)
            options = _options(given.options, found)
            if options is not None:
                return OneIdea(options)
    return None


def _options(given: Sequence[str], found: list[Refusal]) -> tuple[str, ...] | None:
    options = [o.strip() for o in given if o.strip()]
    if clash := clashes(options, choice_key):
        found.append(
            Refusal(
                "options",
                "{options} (ignoring case and spacing) must differ; {given} given more than once",
                {"given": "; ".join(clash)},
                form="{options} must differ; {given} given more than once",
            )
        )
    elif len(options) < 2:
        found.append(
            Refusal(
                "options",
                '{options} needs two or more options, such as "Yes|No"',
                form="{options} needs two or more options",
            )
        )
    else:
        return tuple(options)
    return None


def _forecast_options(given: Sequence[str], found: list[Refusal]) -> tuple[str, ...] | None:
    """A multi-outcome Forecast's options: at most MAX_OPTIONS, as a long tail of near-zero
    shares pulls its score toward zero, and none named `void`, the outcome of a Forecast that
    cannot be settled."""
    options = _options(given, found)
    if options is None:
        return None
    if len(options) > MAX_OPTIONS:
        found.append(
            Refusal(
                "options",
                "a Forecast takes at most {most} {options}, not {n}",
                {"most": MAX_OPTIONS, "n": len(options)},
            )
        )
    elif any(choice_key(o) == forecast.Outcome.VOID for o in options):
        found.append(
            Refusal(
                "options",
                '{options} cannot hold "void", the outcome of a Forecast that cannot be settled',
            )
        )
    else:
        return options
    return None


def _anchors(given: PollInput, panel: Panel | None, found: list[Refusal]) -> tuple[Anchor, ...]:
    if given.anchors is None:
        return ()
    if given.kind == "ab":
        found.append(Refusal("anchors", "{anchors} are for split Estimates, not an {ab} question"))
    elif given.kind != "one-idea":
        found.append(Refusal("anchors", "{anchors} are for split Estimates, not a Forecast"))
    elif isinstance(panel, ExpertsPanel):
        found.append(
            Refusal("anchors", "{anchors} are for split Estimates, and an Experts Panel gets none")
        )
    else:
        parsed = parse_anchors(given.anchors)
        if isinstance(parsed, tuple):
            return parsed
        found += parsed
    return ()


def _forecast_link(
    db: sqlite3.Connection,
    given: PollInput,
    question: Question | None,
    text: str | None,
    found: list[Refusal],
    notes: list[Note],
    source: _Linked | None,
) -> tuple[Question | None, str | None, forecast.Reference | forecast.SharesReference | None]:
    """The question with the options a re-ask inherits, the run it re-asks, and its Reference,
    which a Resolution source's market gives at its prices now, one per option for a market with
    answers. A re-ask asks the Seed's question `text` again; None when the Seed has none."""
    if given.kind != "forecast":
        found += [
            _forecast_only(name)
            for name, value in (
                ("reference", given.reference),
                ("reference_source", given.reference_source),
                ("reask", given.reask),
                ("link", given.link),
            )
            if value is not None
        ]
        return question, None, None
    reask = None
    if given.reask is not None:
        own = "options" if given.options is not None else "ordered" if given.ordered else None
        if own is not None:
            found.append(
                Refusal(
                    own, "a re-ask keeps the options of the run it re-asks, so drop {" + own + "}"
                )
            )
        linked = _reask(db, given, given.reask, text, found, notes)
        if linked is not None:
            reask, before = linked
            if isinstance(question, Forecast):
                question = replace(question, options=before.options, ordered=before.ordered)
    options = question.options if isinstance(question, Forecast) else None
    if source is None:
        return question, reask, _reference(given, options, found)
    market = source.market
    if market is None or options is None or (given.reask is not None and reask is None):
        return question, reask, None
    fetched_at = market.fetched_at.isoformat(timespec="microseconds")
    if market.probability is not None:
        return question, reask, forecast.Reference(market.probability, market.url, fetched_at)
    prices = {choice_key(a.text): a.probability for a in market.answers}
    if set(prices) != {choice_key(o) for o in options}:
        found.append(
            Refusal(
                "reask",
                "{reask} {run}: its Resolution source {given} has answers now that differ from"
                " the options the question was asked with; ask a new Forecast",
                {"run": given.reask, "given": market.url},
            )
        )
        return question, reask, None
    total = sum(prices.values())
    shares = tuple(prices[choice_key(o)] / total for o in options)
    return question, reask, forecast.SharesReference(shares, market.url)


def _linked(
    db: sqlite3.Connection,
    given: PollInput,
    today: date,
    found: list[Refusal],
    transport: httpx2.AsyncBaseTransport | None,
) -> _Linked | None:
    """The Resolution source of a Forecast, given with --link or kept by the question it
    re-asks, looked up on Manifold now; None for a Forecast without one."""
    if given.kind != "forecast":
        return None
    kept = None if given.reask is None else forecast.resolution_source(db, given.reask)
    if given.link is not None and given.reask is not None:
        found.append(
            Refusal(
                "link",
                "a re-ask keeps the Resolution source of the run it re-asks, if any,"
                " so drop {link}",
            )
        )
        return None
    if given.link is None and kept is None:
        return None
    new = kept is None
    own = "options" if given.options is not None else "ordered" if given.ordered else None
    if given.link is not None and own is not None:
        found.append(
            Refusal("link", "{link} takes the options from the market, so drop {" + own + "}")
        )
        return _Linked(None, new)
    if given.reference is not None or given.reference_source is not None:
        found.append(
            Refusal(
                "reference" if given.reference is not None else "reference_source",
                "the Reference is the Resolution source's price, so drop {reference} and"
                " {reference_source}",
            )
        )
        return _Linked(None, new)
    if kept is not None:
        field, about = "reask", "{reask} {run}: its Resolution source {given}"
        args: dict[str, object] = {"run": given.reask, "given": kept.url}
        lookup = partial(manifold.by_id, kept.market_id)
    else:
        assert given.link is not None
        field, about = "link", "{link} {given}"
        args = {"given": given.link.strip()}
        slug = manifold.slug(given.link)
        if slug is None:
            found.append(
                Refusal(
                    field,
                    "{link} {given} is not a Manifold market's URL; give one such as"
                    " https://manifold.markets/name/market, or the market's slug",
                    args,
                    form="{link} {given} is not a Manifold market's URL or slug",
                )
            )
            return _Linked(None, new)
        lookup = partial(manifold.by_slug, slug)
    try:
        market = lookup(transport)
    except manifold.NotFound:
        found.append(Refusal(field, about + ": Manifold has no such market", args))
        return _Linked(None, new)
    except manifold.TooLarge as e:
        found.append(
            Refusal(
                field,
                about + ": Manifold's answer is {error}, larger than any market, so it is not read",
                {**args, "error": e},
            )
        )
        return _Linked(None, new)
    except manifold.Unreachable as e:
        found.append(
            Refusal(field, about + ": cannot reach Manifold ({error})", {**args, "error": e})
        )
        return _Linked(None, new)
    if (why := _unaskable(market)) is None:
        if market.resolution is not None:
            why = " already resolved {resolution}; ask a Forecast on an open market"
        elif market.closed:
            why = " closed on {closed}; ask a Forecast on an open market"
    if why is not None:
        closed = market.closes.astimezone().date() if market.closes else None
        winner = market.winner
        facts = {
            "kind": market.outcome_type,
            "resolution": f'"{winner.text}"' if winner else market.resolution,
            "closed": closed,
            "n": len(market.answers),
            "most": MAX_OPTIONS,
            "clash": "; ".join(clashes([a.text for a in market.answers], choice_key)),
        }
        found.append(Refusal(field, about + why, {**args, **facts}))
        return _Linked(None, new)
    if (
        given.resolves is None
        and market.closes is not None
        and market.closes.astimezone().date() <= today
    ):
        found.append(
            Refusal(
                field,
                about + " closes today, so its close gives no {resolves} date after today;"
                " pass {resolves} DATE, the day its answer is known",
                args,
                form=about + " closes today; pick a {resolves} date, the day its answer is known",
            )
        )
        return _Linked(None, new)
    return _Linked(market, new)


def _unaskable(market: manifold.Market) -> str | None:
    """Why a Forecast cannot ask about the market's outcome: it is neither yes/no nor one whose
    answers make a Forecast's options, exactly one of which happens."""
    if market.outcome_type == manifold.YES_NO:
        return None
    if market.outcome_type not in manifold.ORDERED:
        return (
            " is a {kind} market, and a Forecast links only to a yes/no (BINARY), multiple-choice"
            " (MULTIPLE_CHOICE) or numeric (MULTI_NUMERIC) one"
        )
    texts = [a.text for a in market.answers]
    if not market.sums_to_one:
        return (
            " is a {kind} market whose answers each resolve on their own, and a Forecast links"
            " only to one where exactly one answer happens"
        )
    if not 2 <= len(texts) <= MAX_OPTIONS:
        return " has {n} answers, and a Forecast takes 2 to {most} options"
    if clashes(texts, choice_key):
        return " has answers a Forecast cannot tell apart: {clash}, ignoring case and spacing"
    if any(choice_key(t) == forecast.Outcome.VOID for t in texts):
        return ' has an answer named "void", the outcome of a Forecast that cannot be settled'
    if sum(a.probability for a in market.answers) == 0:
        return " prices every answer at 0%, so it has no prices to take as the Reference"
    return None


def _reference(
    given: PollInput, options: tuple[str, ...] | None, found: list[Refusal]
) -> forecast.Reference | forecast.SharesReference | None:
    """A probability for a yes/no Forecast, or a share per option, summing to 1 within 0.02,
    rescaled to exactly 1. `options` is None when the question was refused, so the shares go
    uncounted."""
    given_p = given.reference
    shares: tuple[float, ...] | None = None
    if isinstance(given_p, tuple):
        total = sum(given_p)
        if not all(0 <= s <= 1 for s in given_p):
            found.append(Refusal("reference", "each share in {reference} must be from 0 to 1"))
        elif options == ():
            found.append(
                Refusal("reference", "a yes/no Forecast takes one {reference}, such as 0.42")
            )
        elif options is not None and len(given_p) != len(options):
            found.append(
                Refusal(
                    "reference",
                    "{reference} gives {k} shares for {n} {options}",
                    {"k": len(given_p), "n": len(options)},
                )
            )
        elif not 0.98 <= total <= 1.02:
            found.append(
                Refusal(
                    "reference", "{reference} shares add up to {total:g}, not 1", {"total": total}
                )
            )
        else:
            shares = tuple(s / total for s in given_p)
    elif given_p is not None and not 0 <= given_p <= 1:
        found.append(
            Refusal(
                "reference",
                "{reference} must be a probability from 0 to 1, not {p}",
                {"p": given_p},
            )
        )
    elif given_p is not None and options:
        found.append(
            Refusal(
                "reference",
                '{reference} takes a share per option, such as "0.2|0.5|0.3"',
                form="{reference} takes a share per option",
            )
        )
    if (given_p is None) != (given.reference_source is None):
        missing = "reference" if given_p is None else "reference_source"
        found.append(Refusal(missing, "{reference} and {reference_source} go together"))
    if given_p is None or given.reference_source is None:
        return None
    source = " ".join(given.reference_source.split())
    if not source:
        found.append(
            Refusal("reference_source", "{reference_source} needs text, such as the market's name")
        )
        return None
    if isinstance(given_p, tuple):
        return None if shares is None else forecast.SharesReference(shares, source)
    return forecast.Reference(given_p, source)


def _reask(
    db: sqlite3.Connection,
    given: PollInput,
    run_id: str,
    text: str | None,
    found: list[Refusal],
    notes: list[Note],
) -> tuple[str, Forecast] | None:
    """The re-asked run and its question."""
    try:
        linked = runs.load(db, run_id)
    except KeyError:
        found.append(
            Refusal(
                "reask", "{reask}: no run {run}", {"run": run_id}, form="no run {run} to re-ask"
            )
        )
        return None
    try:
        forecast.question_of(db, linked.id)
    except KeyError:
        found.append(
            Refusal(
                "reask",
                "{reask} {run} is not a Forecast run",
                {"run": linked.id},
                form="cannot re-ask run {run}, which is not a Forecast",
            )
        )
        return None
    settled = forecast.resolution(db, linked.id)
    if settled:
        found.append(
            Refusal(
                "reask",
                "{reask} {run}: its question already resolved {outcome};"
                " ask a new Forecast instead",
                {"run": linked.id, "outcome": settled.outcome},
                form="cannot re-ask run {run}, whose question already resolved {outcome};"
                " ask a new Forecast instead",
            )
        )
        return None
    before = Poll.from_params(linked.params)
    if text is not None and before.text.strip().casefold() != text.strip().casefold():
        found.append(
            Refusal(
                "reask",
                '{reask} {run} asked "{asked}", but {path} asks "{text}";'
                " a re-ask asks the same question, so drop {reask} to ask a new Forecast",
                {"run": linked.id, "asked": before.text, "path": given.seed_file, "text": text},
                form='cannot re-ask run {run}, which asked "{asked}", while the Seed asks "{text}"',
            )
        )
        return None
    assert isinstance(before.question, Forecast)
    if given.resolves is not None and before.question.resolves != given.resolves:
        notes.append(
            Note(
                "reask",
                f"Re-asking run {linked.id}, which resolves {before.question.resolves};"
                f" this run resolves {given.resolves}.",
            )
        )
    return linked.id, before.question


def _forecast_only(field: str) -> Refusal:
    return Refusal(
        field,
        "{" + field + "} is for a Forecast ({forecast})",
        form="{" + field + "} is for a Forecast",
    )
