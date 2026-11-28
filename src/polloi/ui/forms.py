"""The UI's forms: Poll and Simulation, the Panel draw and the Audience draft, and a
Forecast's Resolve form. Each says what it offers and how a
submitted form reads as the core's input. A field hidden for the picked question kind or source
counts as not filled in, so it never reaches the core, and a typed path the form refuses is never
opened."""

import hashlib
import json
import os
import re
import shlex
import sqlite3
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Literal

from starlette.datastructures import ImmutableMultiDict

from polloi import config, create, forecast, manifold, next_step, panels, runs
from polloi.budget import allowance_of
from polloi.create import PollInput, SimulationInput
from polloi.engines import ENGINES, ModelRef, Role, missing_key
from polloi.panels import draw, experts
from polloi.panels.cards import (
    AudienceSource,
    ExpertsSource,
    Panel,
    Source,
    card_json,
    label,
    source_json,
)
from polloi.panels.draw import DrawInput, DrawRefusal
from polloi.panels.records import TRANSCRIPT_SUFFIXES
from polloi.refusal import FIELDS, Field, Refusal
from polloi.seed import Seed
from polloi.sim.simulate import MAX_REPLICATES, MAX_ROUNDS, PERSONAS
from polloi.ui import files, start
from polloi.words import plural

Form = Literal["poll", "simulation"]
Typed = ImmutableMultiDict[str, str]
"""A form as the browser sent it, every field as text."""

LABELS = {name: field.label for name, field in FIELDS.items()}
"""Each field's label, as the form shows it and its refusals name it."""
UNDER = {"events": "seed_file", "forecast": "kind"}
"""The form field a refusal shows under, for the fields a form has no input of its own for."""
FORECASTS = (("yes-no", "Yes/no"), ("multi", "Multi-outcome"), ("numeric", "Numeric ranges"))
"""The Forecast types the Poll form offers, by the value its radio posts."""
SIMULATION = {"personas": 20, "rounds": 10, "replicates": 10}
"""What a Simulation form starts with, and what a field left empty asks, as `polloi simulate`."""
LIMITS = {
    "personas": f"{PERSONAS[0]} to {PERSONAS[1]}",
    "rounds": f"1 to {MAX_ROUNDS}",
    "replicates": f"1 to {MAX_REPLICATES}",
}
LOCAL = "ollama-local"
"""The engine with no catalogue, whose model the Poll form takes as typed text."""
SEEDS = files.FOLDERS["seeds"]
PATHS: dict[Form, str] = {"poll": "/polls/new", "simulation": "/simulations/new"}


@dataclass(frozen=True)
class Choice:
    """A Panel the form offers."""

    name: str
    personas: str
    source: str
    experts: bool


@dataclass(frozen=True)
class Model:
    """A row of the models table."""

    ref: ModelRef
    allowance: str | None
    """The allowance it books to, by the name the Start panel gives it; None when free."""
    needs: str | None
    """The environment variable its engine needs and does not have."""

    @property
    def roles(self) -> frozenset[Role]:
        return ENGINES[self.ref.engine].roles


@dataclass(frozen=True)
class Offer:
    """What a form offers to pick from."""

    panels: tuple[Choice, ...]
    seeds: tuple[files.Row, ...]
    models: tuple[Model, ...]
    where: Path
    """The folder the Seeds are in."""


@dataclass(frozen=True)
class Faults:
    """A refused form's refusals: under each field, and as a summary that links to them."""

    beside: dict[str, list[str]]
    summary: tuple[tuple[str, str], ...]
    """Each refusal's field to link to and its sentence with the field's label."""


@dataclass(frozen=True)
class Made:
    """A run a form planned, kept while this polloi ui runs: what was typed, so Discard and edit
    reopens the form with it, and what the Start panel tells about it."""

    form: Form
    typed: Typed
    notes: tuple[str, ...]
    command: str
    """The `polloi` command that plans and runs the same in one step."""
    texts: tuple[str, ...]
    """What to tell of the run's stored texts, such as A/B variants or Anchors, which the
    command reads from files."""


def offer(db: sqlite3.Connection, home: Path, cfg: config.Config, form: Form) -> Offer:
    role: Role = "simulation" if form == "simulation" else "poll"
    choices = tuple(
        Choice(
            p.name, plural(p.size, "Persona"), label(p.source), isinstance(p.source, ExpertsSource)
        )
        for p in panels.all_panels(db)
    )
    seeds = tuple(files.listing(home, SEEDS, db))
    return Offer(choices, seeds, tuple(_models(cfg, role)), home / SEEDS.dir)


def _models(cfg: config.Config, role: Role) -> Iterable[Model]:
    """Every model with a catalogue that can play `role`, the config's Persona models first."""
    listed = [
        ModelRef(engine, name) for engine, spec in ENGINES.items() for name in spec.catalogue or ()
    ]
    for ref in dict.fromkeys([*cfg.persona_models, *listed]):
        engine = ENGINES[ref.engine]
        if role not in engine.roles:
            continue
        allowance = allowance_of(ref.engine, cfg.allowances)
        yield Model(
            ref,
            start.ALLOWANCES.get(allowance, allowance) if allowance else None,
            missing_key(ref.engine, cfg.endpoints[ref.engine]),
        )


def fresh(form: Form, cfg: config.Config, query: Typed) -> Typed:
    """A new form: the config's Persona models ticked, Batch, a Simulation's defaults, and the
    Panel and Seed a link picked, such as a Seed's Poll this."""
    picked = [(k, query[q]) for q, k in (("panel", "panel"), ("seed", "seed_file")) if q in query]
    models = [("models", str(m)) for m in cfg.persona_models]
    if form == "poll":
        kinds = [("kind", "one-idea"), ("forecast_type", "yes-no"), ("send", "batch")]
        return ImmutableMultiDict([*picked, *kinds, *models])
    numbers = [(k, str(v)) for k, v in SIMULATION.items()]
    return ImmutableMultiDict([*picked, *numbers, *models])


def poll_input(form: Typed, home: Path) -> tuple[PollInput, list[Refusal]]:
    """The Poll the form asks for, and what the form itself refuses, which `create.poll` takes
    as standing for those fields. A Resolution source given with a Forecast's options or
    Reference is left for the core to refuse, as `polloi poll` does."""
    refused: list[Refusal] = []
    picked = form.get("kind")
    kind: create.Kind = picked if picked in create.QUESTIONS else "one-idea"
    forecast = kind == "forecast"
    typed = form.get("forecast_type") in ("multi", "numeric")
    link = (form.get("link", "").strip() or None) if forecast else None
    options = None
    if kind == "one-idea":
        options = _options(form, "options", refused)
    elif forecast and typed:
        options = _options(form, "forecast_options", refused)
        if options is None and link is None:
            options = ()
    source = form.get("reference_source", "")
    given = PollInput(
        _panel(form, refused),
        _seed(form, home, refused, "question"),
        kind,
        options=options,
        ordered=forecast and options is not None and form.get("forecast_type") == "numeric",
        variants=(form.get("variant_a", ""), form.get("variant_b", "")) if kind == "ab" else None,
        anchors=(form.get("anchors", "").strip() or None) if kind == "one-idea" else None,
        resolves=_date(form, "resolves", refused) if forecast else None,
        reference=(_shares(form, refused) if typed else _probability(form, refused))
        if forecast
        else None,
        reference_source=source if forecast and source.strip() else None,
        reask=(form.get("reask", "").strip() or None) if forecast else None,
        link=link,
        voices=forecast and form.get("voices") == "1",
        size=_whole(form, "size", refused),
        models=_picked(form, refused),
        live=form.get("send") == "live",
    )
    return given, refused


def simulation_input(form: Typed, home: Path) -> tuple[SimulationInput, list[Refusal]]:
    """The Simulation the form asks for, and what the form itself refuses, which
    `create.simulation` takes as standing for those fields. An empty number asks the default."""
    refused: list[Refusal] = []
    number = {
        k: SIMULATION[k] if (n := _whole(form, k, refused)) is None else n for k in SIMULATION
    }
    given = SimulationInput(
        _panel(form, refused),
        _seed(form, home, refused, "stance_question"),
        personas=number["personas"],
        rounds=number["rounds"],
        replicates=number["replicates"],
        models=_picked(form, refused),
    )
    return given, refused


def faults(refusals: Sequence[Refusal], under: Mapping[str, str] = UNDER) -> Faults:
    beside: dict[str, list[str]] = {}
    for r in refusals:
        beside.setdefault(under.get(r.field, r.field), []).append(r.beside(start.words))
    return Faults(
        beside, tuple((under.get(r.field, r.field), r.labelled(start.words)) for r in refusals)
    )


def poll_under(form: Typed) -> Mapping[str, str]:
    """A Forecast's options and shares have inputs of their own, apart from a Reaction test's
    options and a yes/no Forecast's one probability."""
    if form.get("kind") != "forecast":
        return UNDER
    typed = form.get("forecast_type") in ("multi", "numeric")
    return {
        **UNDER,
        "ordered": "forecast_type",
        **({"options": "forecast_options", "reference": "shares"} if typed else {}),
    }


def record(
    form: Form, typed: Typed, given: PollInput | SimulationInput, notes: Iterable[str]
) -> Made:
    texts: list[str] = []
    match given:
        case PollInput():
            args = ["polloi", "poll", *_common(given)]
            match given.kind:
                case "ab":
                    args += ["--ab", "A.md", "B.md"]
                    texts.append(
                        "The UI stored both variant texts in the run. The CLI reads them from"
                        " two files, named A.md and B.md here."
                    )
                case "forecast":
                    args.append("--forecast")
                case _:
                    pass
            if given.options is not None and given.kind != "ab":
                args += ["--options", "|".join(o.strip() for o in given.options)]
            args += ["--ordered"] if given.ordered else []
            if given.anchors is not None:
                args += ["--anchors", "anchors.md"]
                texts.append(
                    "The UI stored the Anchors text in the run. The CLI reads it from a file,"
                    " named anchors.md here."
                )
            args += _flag("--resolves", given.resolves)
            args += ["--voices"] if given.voices else []
            args += _flag("--link", given.link)
            shares = given.reference
            args += _flag(
                "--reference",
                "|".join(f"{s:g}" for s in shares) if isinstance(shares, tuple) else shares,
            )
            args += _flag("--reference-source", given.reference_source)
            args += _flag("--reask", given.reask)
            args += _flag("--size", given.size)
            args += _models_flag(given.models)
            args += ["--live"] if given.live else []
        case SimulationInput():
            args = ["polloi", "simulate", *_common(given)]
            args += ["--personas", str(given.personas), "--rounds", str(given.rounds)]
            args += ["--replicates", str(given.replicates), *_models_flag(given.models)]
    return Made(form, typed, tuple(notes), shlex.join(args), tuple(texts))


def market_note(market: manifold.Market) -> str:
    """What the Start panel tells of the Manifold market a Forecast was linked to: its type, its
    close date, and its price, which is the Forecast's Reference."""
    kind = {manifold.YES_NO: "yes/no", "MULTIPLE_CHOICE": "multiple choice"}.get(
        market.outcome_type, "numeric"
    )
    closes = f"closes {market.closes.astimezone().date()}" if market.closes else "never closes"
    if market.probability is not None:
        price = f"{round(100 * market.probability)}% yes"
    else:
        total = sum(a.probability for a in market.answers)
        price = " · ".join(
            f"{a.text} {round(100 * a.probability / total)}%" for a in market.answers
        )
    return (
        f"Linked to the Manifold market {market.title} ({market.url}), a {kind} market that"
        f" {closes}. Its price is the Reference: {price}."
    )


def _common(given: PollInput | SimulationInput) -> list[str]:
    return ["--panel", given.panel, "--seed-file", str(given.seed_file)]


def _flag(flag: str, value: object) -> list[str]:
    return [] if value is None else [flag, str(value)]


def _models_flag(models: Sequence[ModelRef]) -> list[str]:
    return ["--models", *map(str, models)] if models else []


def _panel(form: Typed, refused: list[Refusal]) -> str:
    name = form.get("panel", "")
    if not name:
        refused.append(Refusal("panel", "pick a {panel}"))
    return name


def _seed(
    form: Typed, home: Path, refused: list[Refusal], needs: Literal["question", "stance_question"]
) -> Path:
    """The picked Seed file, read only through `files.find`, which opens no file outside the
    Seeds folder, past its size cap, or that is not a regular file. Every way it can fail is
    refused here, so the core reads only a Seed that parses and asks what the form needs."""
    name = form.get("seed_file", "")
    opened = files.find(home, SEEDS, name) if name else None
    args = {"name": name}
    if not name:
        refused.append(Refusal("seed_file", "pick a {seed_file}"))
    elif opened is None:
        refused.append(Refusal("seed_file", "no {seed_file} file {name}", args))
    elif opened.text is None:
        refused.append(Refusal("seed_file", "{problem}", {"problem": opened.problem}))
    elif not isinstance(opened.parsed, Seed):
        refused.append(
            Refusal(
                "seed_file", "{name} doesn't parse: {problem}", {**args, "problem": opened.problem}
            )
        )
    elif needs == "question" and opened.parsed.question is None:
        refused.append(
            Refusal("seed_file", "{name} has no question, so it can start only a Simulation", args)
        )
    elif needs == "stance_question" and opened.parsed.stance_question is None:
        refused.append(
            Refusal("seed_file", "{name} has no stance question, so it can start only a Poll", args)
        )
    return home / SEEDS.dir / name


def _options(form: Typed, field: str, refused: list[Refusal]) -> tuple[str, ...] | None:
    """One option per line, split only at line breaks the form's textarea makes; None asks the
    favourability scale. The CLI splits its options at |, so an option holding one is refused."""
    options = tuple(o for o in form.get(field, "").split("\n") if o.strip())
    if any("|" in o for o in options):
        refused.append(
            Refusal(
                "options", "an option cannot hold |, which the CLI reads as a break between two"
            )
        )
    return options or None


def _whole(form: Typed, field: str, refused: list[Refusal]) -> int | None:
    text = form.get(field, "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        refused.append(_not(field, "a whole number", text))
        return None


def _date(form: Typed, field: str, refused: list[Refusal]) -> date | None:
    text = form.get(field, "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        refused.append(_not(field, "a date such as 2027-03-01", text))
        return None


def _probability(form: Typed, refused: list[Refusal]) -> float | None:
    text = form.get("reference", "").strip()
    if not text:
        return None
    try:
        p = float(text)
    except ValueError:
        p = None
    if p is None or not 0 <= p <= 1:
        refused.append(_not("reference", "a probability from 0 to 1", text))
        return None
    return p


def _shares(form: Typed, refused: list[Refusal]) -> tuple[float, ...] | None:
    """A share per option, split at |, as `polloi poll --reference` reads them."""
    text = form.get("shares", "").strip()
    if not text:
        return None
    try:
        shares = tuple(float(s) for s in text.split("|"))
    except ValueError:
        shares = ()
    if not shares or not all(0 <= s <= 1 for s in shares):
        what = "a share from 0 to 1 per option, such as 0.2|0.5|0.3"
        refused.append(_not("reference", what, text))
        return None
    return shares


def _not(field: str, what: str, text: str) -> Refusal:
    return Refusal(field, "{" + field + "} must be " + what + ", not {given}", {"given": text})


def _picked(form: Typed, refused: list[Refusal]) -> tuple[ModelRef, ...]:
    """The ticked models, then the local model typed in, if any."""
    local = form.get("models_local", "").strip().removeprefix(f"{LOCAL}:")
    picked: list[ModelRef] = []
    for text in [*form.getlist("models"), *([f"{LOCAL}:{local}"] if local else [])]:
        try:
            picked.append(ModelRef.parse(text))
        except ValueError:
            refused.append(Refusal("models", "there is no model {model}", {"model": text}))
    return tuple(picked)


DrawSource = Literal["audience", "records", "experts"]
SOURCES: tuple[DrawSource, ...] = ("audience", "records", "experts")
DRAW_LABELS = {name: field.label for name, field in draw.FIELDS.items()}
AUDIENCE_SIZE = 100
"""What Size starts at for an Audience, which needs one. Records and Experts start empty, which
takes every item."""
MAX_READ = 64 * 1024 * 1024
"""The most bytes a typed Records or Experts path may hold for polloi ui to read it, so one path
cannot stall a request; `polloi panel draw` reads more."""
EXPERT_FILES = (*experts.DOCS, "SKILL.md", "distill.json")
"""The files an Experts draw reads in each folder."""
AUDIENCES = files.FOLDERS["audiences"]
RESERVED = "new"
"""The one slug no new Panel may take: /panels/new is the draw form, not that Panel's page."""


@dataclass(frozen=True)
class DrawOffer:
    audiences: tuple[files.Row, ...]
    where: Path
    """The folder the Audiences are in."""


def digest(panel: Panel) -> str:
    """Everything a Panel holds but its name, so Save Panel, which draws again, can tell that
    the source changed since the preview and the Panel is not the one shown."""
    kind, source = source_json(panel.source)
    held = [kind, source, panel.seed, [card_json(c) for c in panel.cards]]
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()


def draw_offer(db: sqlite3.Connection, home: Path) -> DrawOffer:
    return DrawOffer(tuple(files.listing(home, AUDIENCES, db)), home / AUDIENCES.dir)


def fresh_draw(query: Typed) -> Typed:
    """A new draw form: an Audience, the one a link picked if any, with its Size."""
    picked = [("audience", query["audience"])] if "audience" in query else []
    size = ("audience_size", str(AUDIENCE_SIZE))
    return ImmutableMultiDict([("source", "audience"), *picked, size])


def draw_under(form: Typed) -> Mapping[str, str]:
    """An Audience's Size has its own input, as it starts at 100 where the others start empty."""
    return {"size": "audience_size"} if form.get("source") == "audience" else {}


def preview(
    db: sqlite3.Connection, home: Path, form: Typed, seed: str = "seed"
) -> draw.Draw | tuple[Refusal, ...]:
    """The Panel the draw form asks for, unsaved, or every refusal of it in field order. `seed`
    is the field the seed is read from, which is the preview's own seed when saving it."""
    refused: list[Refusal] = []
    picked = form.get("source")
    source: DrawSource | None = next((s for s in SOURCES if s == picked), None)
    audience = records = None
    folders: tuple[Path, ...] = ()
    match source:
        case "audience":
            audience = _audience(db, home, form.get("audience", ""), refused)
        case "records":
            records = _records(form.get("records", ""), refused)
        case "experts":
            folders = _experts(form.get("experts", ""), refused)
        case None:
            refused.append(DrawRefusal("source", "pick a {source}"))
    given = DrawInput(
        form.get("name", "").strip() or _named(db, audience, records, folders),
        audience,
        records,
        folders,
        _draw_whole(form, "audience_size" if source == "audience" else "size", "size", refused),
        _draw_whole(form, seed, "seed", refused),
    )
    if given.name == RESERVED:
        taken = "a Panel cannot be named {name}, because /panels/{name} is this form's address"
        refused.append(DrawRefusal("name", f"{taken}; pick another name", {"name": RESERVED}))
    if not refused:
        drawn = draw.preview(db, home, given)
        return drawn if isinstance(drawn, draw.Draw) else tuple(_plain(r, form) for r in drawn)
    # The core checks the name, size, and seed with no source, so it reads no path.
    core = draw.preview(db, home, replace(given, audience=None, records=None, experts=()))
    assert isinstance(core, tuple)
    standing = {r.field for r in refused} | {"source"}
    found = [*refused, *(r for r in core if r.field not in standing)]
    order = list(draw.FIELDS)
    return tuple(_plain(r, form) for r in sorted(found, key=lambda r: order.index(r.field)))


def _audience(db: sqlite3.Connection, home: Path, name: str, refused: list[Refusal]) -> Path | None:
    """The picked Audience file, when it parses and its dataset, if any, is cached."""
    if not name:
        refused.append(DrawRefusal("audience", "pick an {audience} file"))
        return None
    row = next((r for r in files.listing(home, AUDIENCES, db) if r.file == name), None)
    if row is None:
        text, args = "there is no {audience} file {name}", {"name": name}
    elif row.opened.parsed is None:
        text, args = (
            "{name} doesn't parse: {problem}",
            {"name": name, "problem": row.opened.problem},
        )
    elif row.uncached is not None:
        text = "{name} draws from {data}, which is not cached yet; cache it in a terminal with {command}"
        args = {"name": name, "data": row.uncached.title, "command": row.command}
    else:
        return home / AUDIENCES.dir / name
    refused.append(DrawRefusal("audience", text, args))
    return None


def _typed_path(text: str, field: str, refused: list[Refusal]) -> Path | None:
    try:
        path = Path(text).expanduser()
    except RuntimeError:
        path = None
    if path is None or not path.is_absolute():
        sentence = "{given} is not a full path; start it with / or ~/"
        refused.append(DrawRefusal(field, sentence, {"given": text}))
        return None
    return path


def _stat(path: Path) -> os.stat_result | str | None:
    """What is at `path`, None when nothing is, or why polloi ui cannot tell. A stat never opens,
    so a FIFO cannot hang it."""
    try:
        return path.stat()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        return f"cannot read {path}: {_why(e)}"


def _odd(path: Path) -> str:
    return f"{path} is not a regular file or folder, so polloi ui does not open it"


def _records(text: str, refused: list[Refusal]) -> Path | None:
    """The typed Records path, when it is a regular file or a folder whose transcripts together
    are small enough to read. A FIFO or a device would hang the read, so it is refused unread."""
    if not text.strip():
        what = "type the path of a CSV, a transcript, or a folder of transcripts"
        refused.append(DrawRefusal("records", what))
        return None
    path = _typed_path(text.strip(), "records", refused)
    if path is None:
        return None
    found = _stat(path)
    size: int | str
    if found is None:
        size = f"there is no file or folder at {path}"
    elif isinstance(found, str):
        size = found
    elif stat.S_ISREG(found.st_mode):
        size = found.st_size
    elif stat.S_ISDIR(found.st_mode):
        size = _transcripts(path)
    else:
        size = _odd(path)
    if isinstance(size, str):
        refused.append(DrawRefusal("records", "{problem}", {"problem": size}))
        return None
    return path if _within(path, size, "records", refused) else None


def _transcripts(folder: Path) -> int | str:
    """The bytes of the transcripts a Records draw reads in `folder`, which skips any that is
    not a regular file."""
    try:
        names = [
            p
            for p in folder.iterdir()
            if p.suffix.lower() in TRANSCRIPT_SUFFIXES and not p.name.startswith(".")
        ]
    except OSError as e:
        return f"cannot read {folder}: {_why(e)}"
    found = (_stat(p) for p in names)
    return sum(
        s.st_size for s in found if isinstance(s, os.stat_result) and stat.S_ISREG(s.st_mode)
    )


def _experts(text: str, refused: list[Refusal]) -> tuple[Path, ...]:
    """The typed Expert folders, one per line, when each is a folder whose skill files are
    regular files small enough to read."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        refused.append(DrawRefusal("experts", "type one skill folder per line"))
        return ()
    folders: list[Path] = []
    for line in lines:
        folder = _typed_path(line, "experts", refused)
        if folder is None:
            continue
        problem = _expert(folder)
        if isinstance(problem, str):
            refused.append(DrawRefusal("experts", "{problem}", {"problem": problem}))
        elif _within(folder, problem, "experts", refused):
            folders.append(folder)
    return tuple(folders) if len(folders) == len(lines) else ()


def _expert(folder: Path) -> int | str:
    """The bytes of the skill files an Experts draw reads in `folder`, or why it may not."""
    found = _stat(folder)
    if found is None:
        return f"there is no folder at {folder}"
    if isinstance(found, str):
        return found
    if not stat.S_ISDIR(found.st_mode):
        return f"{folder} is not a folder"
    total = 0
    for name in EXPERT_FILES:
        found = _stat(folder / name)
        if isinstance(found, str):
            return found
        if found is None:
            continue
        if not stat.S_ISREG(found.st_mode):
            return _odd(folder / name)
        total += found.st_size
    return total


def _within(path: Path, size: int, field: str, refused: list[Refusal]) -> bool:
    if size <= MAX_READ:
        return True
    args = {"path": path, "mb": f"{size / 1e6:,.0f}", "most": f"{MAX_READ / 1e6:,.0f}"}
    text = (
        "{path} holds {mb} MB, and polloi ui reads at most {most} MB; draw it in a terminal with"
        " polloi panel draw"
    )
    refused.append(DrawRefusal(field, text, args))
    return False


def _named(
    db: sqlite3.Connection, audience: Path | None, records: Path | None, folders: Sequence[Path]
) -> str:
    """A new Panel's name from its source, with the next free -2, -3 when it is taken."""
    if audience is not None:
        stem = audience.stem
    elif records is not None:
        stem = records.stem
    else:
        stem = "-".join(f.name for f in folders)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[: panels.SLUG].strip("-")
    return panels.next_free(db, slug or "panel")


def _draw_whole(form: Typed, key: str, field: str, refused: list[Refusal]) -> int | None:
    text = form.get(key, "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        sentence = "{" + field + "} must be a whole number, not {given}"
        refused.append(DrawRefusal(field, sentence, {"given": text}))
        return None


def _plain(refusal: Refusal, form: Typed) -> Refusal:
    """The core's refusal of a source it could not read, in words for the form: a reader's own
    error may name no path, or speak of an Audience file's syntax as if it were typed here."""
    problem = refusal.args.get("problem")
    if refusal.field in SOURCES and refusal.text == "{problem}" and isinstance(problem, str):
        shown = {"problem": _as_typed(problem, form, refusal.field)}
        return DrawRefusal(refusal.field, "{problem}", shown)
    error = refusal.args.get("error")
    if refusal.field not in SOURCES or not isinstance(error, Exception):
        return refusal
    typed = ", ".join(line.strip() for line in form.get(refusal.field, "").splitlines() if line)
    match error:
        case FileNotFoundError(filename=str() as path):
            said = f"there is no file or folder at {path}"
        case OSError(filename=path):
            said = f"cannot read {path or typed}: {_why(error)}"
        case UnicodeDecodeError():
            said = f"{typed} holds text that is not UTF-8"
        case _ if refusal.field == "audience":
            said = f"{typed} cannot be drawn: {error}"
        case _:
            said = str(error)
    return DrawRefusal(refusal.field, "{error}", {"error": _as_typed(said, form, refusal.field)})


def _as_typed(text: str, form: Typed, field: str) -> str:
    """`text` with each path the field's lines name written as typed, not as the reader
    expanded or resolved it, such as /private/var/x for /var/x or a home folder for ~."""
    if field == "audience":
        return text
    for line in (line.strip() for line in form.get(field, "").splitlines()):
        try:
            path = Path(line).expanduser()
        except RuntimeError:
            continue
        if not path.is_absolute():
            continue
        for shown in sorted({str(path.resolve()), str(path)} - {line}, key=len, reverse=True):
            text = text.replace(shown, line)
    return text


def _why(error: Exception) -> str:
    match error:
        case OSError(strerror=str() as why):
            return why[:1].lower() + why[1:]
        case _:
            return str(error)


class DraftRefusal(Refusal):
    fields = {**FIELDS, "sentence": Field("SENTENCE", "Sentence")}


def draft(
    db: sqlite3.Connection, cfg: config.Config, home: Path, form: Typed
) -> create.Planned | tuple[Refusal, ...]:
    """The `planned` draft run the form asks for, which writes a new file in audiences/."""
    refused: list[Refusal] = []
    sentence = form.get("sentence", "").strip()
    if not sentence:
        say = "say who the Audience is, such as UK adults who commute by bike"
        refused.append(DraftRefusal("sentence", say))
    name = form.get("out", "").strip().removesuffix(".md")
    if not (files.SLUG.fullmatch(name) and len(name) <= files.MAX_SLUG):
        text = (
            "an {out} file name is up to {most} lower-case letters, digits, and single hyphens,"
            " such as bike-commuters"
        )
        refused.append(DraftRefusal("out", text, {"most": files.MAX_SLUG}))
    if refused:
        return tuple(refused)
    made = create.draft(db, cfg, sentence, home / AUDIENCES.dir / f"{name}.md")
    return made.refusals if isinstance(made, create.Refused) else made


@dataclass(frozen=True)
class AudienceFile:
    """The file in audiences/ of the name a Panel's Audience was drawn from."""

    name: str
    edited: bool | str
    """Whether it no longer holds the text drawn, or why polloi ui cannot tell."""

    @property
    def href(self) -> str:
        return AUDIENCES.href(self.name)


def audience_file(home: Path, source: Source) -> AudienceFile | None:
    if not isinstance(source, AudienceSource):
        return None
    opened = files.find(home, AUDIENCES, source.file)
    if opened is None:
        return None
    edited = str(opened.problem) if opened.text is None else opened.text != source.text
    return AudienceFile(source.file, edited)


def used(db: sqlite3.Connection) -> dict[str, list[str]]:
    """The runs that used each Panel, newest first."""
    found: dict[str, list[str]] = {}
    for panel, run in db.execute(
        "SELECT json_extract(params, '$.panel'), id FROM runs"
        " WHERE kind IN ('poll', 'simulation') ORDER BY created_at DESC"
    ):
        found.setdefault(panel, []).append(run)
    return found


@dataclass(frozen=True)
class Resolving:
    """A Forecast question's Resolve form, which posts through `run`, with every outcome
    recorded for the question so far, and a refused form's typed values and refusals."""

    question: forecast.Question
    run: str
    history: tuple[forecast.Resolution, ...] = ()
    """Oldest first; the last one stands."""
    typed: Typed = field(default_factory=Typed)
    faults: Faults = field(default_factory=lambda: Faults({}, ()))
    resume: str | None = None
    """The command that finishes the run, when a refused form's run is one its page offers to
    start or resume, which a run a live process holds is not."""

    @property
    def outcomes(self) -> tuple[str, ...]:
        """What the question can resolve as: its options, ranges lowest first, or yes and no; and
        void."""
        options = self.question.first.options or (forecast.Outcome.YES, forecast.Outcome.NO)
        return (*map(str, options), str(forecast.Outcome.VOID))

    @property
    def others(self) -> tuple[str, ...]:
        """The other runs of the question, which take the same outcome."""
        return tuple(a.run for a in self.question.runs if a.run != self.run)

    def refused(
        self, db: sqlite3.Connection, home: Path, typed: Typed, refusals: Sequence[Refusal]
    ) -> "Resolving":
        run = runs.load(db, self.run)
        then = start.offer(next_step.of(db, home, run))
        resume = start.syntax(run.id, then) if then and then.button != "report" else None
        plain = Typed([(k, "".join(_unshown(v))) for k, v in typed.multi_items()])
        return replace(self, typed=plain, faults=faults(refusals, {}), resume=resume)


def resolving(db: sqlite3.Connection, run_id: str) -> Resolving | None:
    """The Resolve form of `run_id`'s question, posting through `run_id`; None when the run is
    not a Forecast."""
    try:
        forecast.question_of(db, run_id)
    except KeyError:
        return None
    question = next(q for q in forecast.questions(db) if any(a.run == run_id for a in q.runs))
    return Resolving(question, run_id, tuple(forecast.resolutions(db, run_id)))


class ResolveRefusal(Refusal):
    fields = {**FIELDS, "note": Field("--note", "Note")}


def resolve_input(
    form: Typed, offered: Sequence[str]
) -> tuple[str | None, str | None, list[Refusal]]:
    """The outcome picked, None for none or one the form does not offer, the note, and the
    form's own refusals. A note may hold the whitespace the core folds into spaces, but no other
    control character, such as a NUL, which no `polloi resolve --note` argument can hold."""
    picked = form.get("outcome")
    outcome = next((o for o in offered if o == picked), None)
    note = form.get("note") or None
    refused: list[Refusal] = []
    if controls := sorted(set(note or "") - set(_unshown(note or ""))):
        text = "{note} held control characters a note cannot hold ({which}); the note below is without them"
        which = ", ".join(f"U+{ord(c):04X}" for c in controls)
        refused.append(ResolveRefusal("note", text, {"which": which}))
    return outcome, note, refused


def _unshown(text: str) -> Iterable[str]:
    """`text` without its C0 control characters other than whitespace."""
    return (c for c in text if c >= " " or c.isspace())
