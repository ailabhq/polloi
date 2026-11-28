"""What a Panel's Personas are like, as data that `polloi panel show` and the UI both print: the
spread of each attribute, or an Experts Panel's table, and a general-population Panel's sample."""

import contextlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from polloi import inputs
from polloi.panels.audience import Spread, parse_audience
from polloi.panels.cards import CORE, AudienceSource, ExpertsPanel, Panel, Transcript
from polloi.panels.datasets import DATASETS, Sample
from polloi.panels.microdata import oversized

UNLISTED_ROWS = 6
"""Values an attribute shows beyond the ones its Audience file lists, before the rest are summed."""

BLANK = "(blank)"
"""The value a Persona whose card leaves the attribute blank counts under. A value that reads
`(blank)` counts with them, as `polloi panel show` has always counted it."""


@dataclass(frozen=True)
class Value:
    value: str
    count: int
    share: float
    """Percent of the Panel's Personas."""
    listed: float | None
    """Percent the Audience file lists, or None where it lists none."""


@dataclass(frozen=True)
class Attribute:
    name: str
    values: tuple[Value, ...]
    others: int
    """Values left out of `values`."""
    others_count: int
    """Personas with one of those values."""


@dataclass(frozen=True)
class Spreads:
    attributes: tuple[Attribute, ...]
    transcripts: int
    longest: int
    """Characters in the longest transcript after cutting, 0 when there are none."""


@dataclass(frozen=True)
class Expert:
    name: str
    version: str
    core: bool
    """Whether the folder sets the core attributes."""
    folder: str


@dataclass(frozen=True)
class Experts:
    experts: tuple[Expert, ...]


@dataclass(frozen=True)
class SampleBlock:
    sample: Sample
    size: int
    imputed: tuple[tuple[str, int], ...]
    """Each imputed attribute with how many Personas have it imputed."""
    blank: tuple[tuple[str, int], ...]
    """Each core attribute the dataset carries that some Personas leave blank, with how many."""
    oversized: bool
    """Whether `size` is so large a share of `sample.rows` that the Panel stands for the survey
    sample more than for the population."""


def of(panel: Panel) -> Spreads | Experts:
    if isinstance(panel, ExpertsPanel):
        return Experts(
            tuple(
                Expert(c.material.name, c.material.version, bool(c.core), c.material.folder)
                for c in panel.cards
            )
        )
    spreads = listed(panel)
    seen = dict.fromkeys(name for card in panel.cards for name in card.attrs)
    first = (*CORE, "activity")
    names = [n for n in first if n in seen] + [n for n in seen if n not in first]
    size = len(panel.cards)
    attributes: list[Attribute] = []
    for name in names:
        counts = Counter(
            card.attrs[name].value if name in card.attrs else BLANK for card in panel.cards
        )
        spread = spreads.get(name, {})
        order = [*spread, *(v for v, _ in counts.most_common() if v not in spread)]
        shown = order[: len(spread) + UNLISTED_ROWS]
        total = sum(spread.values())
        values = tuple(
            Value(
                v,
                counts[v],
                100 * counts[v] / size,
                100 * spread[v] / total if v in spread else None,
            )
            for v in shown
        )
        rest = order[len(shown) :]
        attributes.append(Attribute(name, values, len(rest), sum(counts[v] for v in rest)))
    transcripts = [c.material for c in panel.cards if isinstance(c.material, Transcript)]
    longest = max((len(t.text) for t in transcripts), default=0)
    return Spreads(tuple(attributes), len(transcripts), longest)


def sample(panel: Panel) -> SampleBlock | None:
    """The sample a general-population Panel was drawn from, or None for any other Panel."""
    if not isinstance(panel.source, AudienceSource) or panel.source.sample is None:
        return None
    cards = panel.cards
    drawn = panel.source.sample
    imputed = Counter(n for c in cards for n, a in c.attrs.items() if a.provenance == "imputed")
    blank = Counter(n for c in cards for n in carried(panel) if n not in c.core)
    return SampleBlock(
        drawn,
        len(cards),
        tuple(imputed.items()),
        tuple(blank.items()),
        oversized(len(cards), drawn),
    )


def carried(panel: Panel) -> tuple[str, ...]:
    """The core attributes the Panel's cards can hold: those its dataset carries for a
    general-population Panel, else all of them."""
    source = panel.source
    if isinstance(source, AudienceSource) and source.sample and source.sample.dataset in DATASETS:
        return DATASETS[source.sample.dataset].carries
    return CORE


def listed(panel: Panel) -> Mapping[str, Spread]:
    """The shares a niche Audience Panel's stored file lists for each attribute, standard
    bands included; empty for any other Panel."""
    if isinstance(panel.source, AudienceSource) and panel.source.sample is None:
        # A Panel drawn before polloi refused a repeated key keeps text it now refuses.
        with contextlib.suppress(inputs.InputError):
            return parse_audience(panel.source.text).drawn_spreads()
    return {}
