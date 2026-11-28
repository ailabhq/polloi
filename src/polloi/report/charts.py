"""Chart data beside a Report: the values the Report prints, rounded as it prints them, with
the Report's own text for each, and the exact Markdown lines each chart attaches to.
No chart holds a number the Report does not print."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Kind = Literal[
    "curve",
    "event-control",
    "churn",
    "spread",
    "split",
    "family-split",
    "picks",
    "forecast",
    "shares",
    "brier",
    "calibration",
    "section-score",
    "section-calibration",
]


@dataclass(frozen=True)
class Point:
    x: int | str
    """A round, or the family, option, scorer, or bucket the value belongs to."""
    value: float
    text: str
    """The Report's text for the value, word for word."""
    low: float | None = None
    high: float | None = None
    """The band's ends, when the Report prints a band."""


@dataclass(frozen=True)
class Series:
    name: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class Rule:
    """A line across the chart at `at`: an Event's round on the curve, a chance of yes on a
    Forecast."""

    name: str
    at: float
    text: str


@dataclass(frozen=True)
class Top:
    """Goes above the Report. `lines` are the text plot it stands for, if any."""

    lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class Replaces:
    """Stands in for `lines`. Two Events can print the same block, so a chart finds its own
    place this way: take the one Report line equal to `under`, a heading the Report prints
    once (or the Report's start when `under` is empty), then the first run of `lines` after
    it. That run is the only one in `under`'s section."""

    lines: tuple[str, ...]
    under: str = ""


@dataclass(frozen=True)
class Follows:
    lines: tuple[str, ...]


Attach = Top | Replaces | Follows


@dataclass(frozen=True)
class Chart:
    kind: Kind
    series: tuple[Series, ...]
    attach: Attach
    rules: tuple[Rule, ...] = ()


def drawn(
    kind: Kind, series: Iterable[Series], attach: Attach, rules: Iterable[Rule] = ()
) -> list[Chart]:
    """The chart with its series that have points, or no chart when none has one."""
    kept = tuple(s for s in series if s.points)
    return [Chart(kind, kept, attach, tuple(rules))] if kept else []
