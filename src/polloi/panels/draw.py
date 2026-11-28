"""A Panel drawn from its one source, with the facts its draw has to tell, previewed before it is
saved."""

import secrets
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Literal

from polloi import inputs, panels
from polloi.panels.audience import (
    Unsettled,
    draw_niche,
    front_matter,
    niche_audience,
    read_audience,
)
from polloi.panels.cards import (
    AudiencePanel,
    AudienceSource,
    ExpertsPanel,
    Panel,
    RecordsPanel,
    TooMany,
)
from polloi.panels.datasets import Cached, Dataset, read_cache
from polloi.panels.experts import draw_experts
from polloi.panels.microdata import TooFewRows, draw_microdata, general_audience
from polloi.panels.records import draw_records
from polloi.refusal import Field, Refusal

Given = tuple[Literal["audience", "records"], Path] | tuple[Literal["experts"], list[Path]]

FIELDS: Mapping[str, Field] = {
    "source": Field("--audience, --records, or --experts", "Source"),
    "name": Field("NAME", "Name"),
    "size": Field("--size", "Size"),
    "seed": Field("--seed", "Seed"),
    "audience": Field("--audience", "Audience"),
    "records": Field("--records", "Records"),
    "experts": Field("--experts", "Experts"),
}
"""The Panel draw's fields, in the order `polloi panel draw` checks them."""

SEEDS = range(-(2**63), 2**63)
"""The seeds a Panel can be saved with, which are the integers SQLite stores."""


class DrawRefusal(Refusal):
    fields = FIELDS


@dataclass(frozen=True)
class DrawInput:
    """A Panel draw as asked: a name, a source that must be exactly one of the three, and the
    size and seed."""

    name: str
    audience: Path | None = None
    records: Path | None = None
    experts: tuple[Path, ...] = ()
    size: int | None = None
    seed: int | None = None
    """None draws with a new random seed."""


@dataclass(frozen=True)
class Weighted:
    """A general-population draw that uses a weight other than the dataset's usual one."""

    why: str


@dataclass(frozen=True)
class Imputed:
    """Attributes a niche Audience leaves out, which every card imputes."""

    names: tuple[str, ...]


@dataclass(frozen=True)
class Rescaled:
    """A niche Audience's spreads whose shares do not sum to 100, with each sum."""

    sums: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Short:
    """Records or Expert folders too few for the asked size; `have` is what there was."""

    unit: Literal["records", "folders"]
    have: int
    asked: int


Notice = Weighted | Imputed | Rescaled | Short


@dataclass(frozen=True)
class Draw:
    """A Panel drawn and not yet saved. Its headline, sample block, and spreads come from
    `panels.headline`, `spreads.sample`, and `spreads.of`, as a saved Panel's do."""

    panel: Panel
    notices: tuple[Notice, ...]
    """In print order, each kind at most once. They are not saved."""


def preview(db: sqlite3.Connection, home: Path, given: DrawInput) -> Draw | tuple[Refusal, ...]:
    """The Panel `given` draws, unsaved, or every refusal of it in field order. A refusal of the
    draw itself, such as an Audience file that does not parse, comes only once the fields pass."""
    sources: list[Given] = [
        *((("audience", given.audience),) if given.audience is not None else ()),
        *((("records", given.records),) if given.records is not None else ()),
        *((("experts", list(given.experts)),) if given.experts else ()),
    ]
    found: list[Refusal] = []
    if len(sources) != 1:
        found.append(
            DrawRefusal(
                "source",
                "a Panel takes one source; pass one of {audience}, {records}, or {experts}",
            )
        )
    if panels.exists(db, given.name):
        found.append(_taken(given.name))
    elif not panels.slug_ok(given.name):
        found.append(
            DrawRefusal(
                "name",
                'the Panel name "{given}" must be 1 to {most} lowercase letters, digits, and'
                " hyphens",
                {"given": given.name, "most": panels.SLUG},
            )
        )
    if given.size is not None and not 1 <= given.size <= inputs.MAX_PANEL:
        found.append(
            DrawRefusal(
                "size", "{size} must be from 1 to {most}", {"most": f"{inputs.MAX_PANEL:,}"}
            )
        )
    elif given.audience is not None and given.size is None:
        found.append(DrawRefusal("size", "{audience} needs {size}"))
    if given.seed is not None and given.seed not in SEEDS:
        found.append(
            DrawRefusal(
                "seed",
                "{seed} must be from {least} to {most}",
                {"least": f"{SEEDS.start:,}", "most": f"{SEEDS.stop - 1:,}"},
            )
        )
    if found:
        return tuple(found)
    [source] = sources
    seed = given.seed if given.seed is not None else secrets.randbelow(2**31)
    try:
        return draw(given.name, source, given.size, seed, lambda data: read_cache(db, home, data))
    except TooMany as e:
        return (
            DrawRefusal(
                "size",
                "{error}",
                {"error": e, "have": f"{e.have:,}", "most": f"{inputs.MAX_PANEL:,}"},
                form="{have} Personas is more than a Panel holds; the most is {most}, so set a"
                " {size} to draw a sample",
            ),
        )
    except TooFewRows as e:
        return (DrawRefusal("size", "{error}", {"error": e}),)
    except Unsettled as e:
        args = {"error": e, "named": e.naming(FIELDS["seed"].label)}
        return (DrawRefusal("audience", "{error}", args, form="{named}"),)
    except (OSError, ValueError) as e:
        return (DrawRefusal(source[0], "{error}", {"error": e}),)


def save(db: sqlite3.Connection, drawn: Draw) -> Refusal | None:
    """Saves the Panel `preview` drew, or refuses it when its name was taken since. A front end
    that cannot keep the preview draws it again with its seed, which gives the same Panel."""
    try:
        panels.save(db, drawn.panel)
    except panels.PanelExists:
        return _taken(drawn.panel.name)
    return None


def _taken(name: str) -> Refusal:
    return DrawRefusal(
        "name",
        "Panel {taken} exists, and a Panel never changes in place; pick a new name",
        {"taken": name},
    )


def draw(
    name: str, given: Given, size: int | None, seed: int, cache: Callable[[Dataset], Cached]
) -> Draw:
    """The Panel `given` draws, unsaved. `cache` reads a dataset's imported rows, for a
    general-population Audience. An Audience needs a size."""
    match given:
        case ("audience", path):
            if size is None:
                raise ValueError("an Audience draw needs a size")
            return _audience(name, path, size, seed, cache)
        case ("records", path):
            cards, source = draw_records(path, size, seed)
            notices = _short("records", source.records, len(cards), size)
            return Draw(RecordsPanel(name, seed, source, cards), notices)
        case ("experts", folders):
            cards, source = draw_experts(folders, size, seed)
            notices = _short("folders", len(cards), len(cards), size)
            return Draw(ExpertsPanel(name, seed, source, cards), notices)


def _short(
    unit: Literal["records", "folders"], have: int, drawn: int, size: int | None
) -> tuple[Notice, ...]:
    return (Short(unit, have, size),) if size is not None and drawn < size else ()


def _audience(
    name: str, path: Path, size: int, seed: int, cache: Callable[[Dataset], Cached]
) -> Draw:
    text = read_audience(path)
    front, description = front_matter(text, str(path))
    if "dataset" in front:
        general = general_audience(front, description)
        cards, sample = draw_microdata(general, cache(general.dataset), size, seed)
        source = AudienceSource(path.name, text, general.top, sample)
        why = general.dataset.weight_for(general.countries).why
        return Draw(AudiencePanel(name, seed, source, cards), (Weighted(why),) if why else ())
    audience = niche_audience(front, description)
    cards = draw_niche(audience, size, seed)
    source = AudienceSource(path.name, text, audience.top)
    imputed = tuple(n for n, attr in cards[0].attrs.items() if attr.provenance == "imputed")
    sums = ((n, sum(s.values())) for n, s in audience.spreads.items())
    rescaled = tuple((n, t) for n, t in sums if not isclose(t, 100))
    notices = (
        *((Imputed(imputed),) if imputed else ()),
        *((Rescaled(rescaled),) if rescaled else ()),
    )
    return Draw(AudiencePanel(name, seed, source, cards), notices)
