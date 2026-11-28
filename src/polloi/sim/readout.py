import math
import sqlite3
import statistics
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from polloi import panels
from polloi.engines import families
from polloi.seed import Event
from polloi.sim import forum_checks
from polloi.sim.replicates import tracks
from polloi.sim.simulate import Simulation, Track, load_cast
from polloi.words import plural

if TYPE_CHECKING:
    from polloi.runs import Run

T975 = (
    *(12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228),
    *(2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086),
    *(2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042),
    *(2.040, 2.037, 2.035, 2.032, 2.030, 2.028, 2.026, 2.024, 2.023, 2.021),
    *(2.020, 2.018, 2.017, 2.015, 2.014, 2.013, 2.012, 2.011, 2.010),
)
"""t(0.975, df) for df 1 to 49, at index df - 1: the inverse t CDF, rounded to 3 places."""
Z975 = statistics.NormalDist().inv_cdf(0.975)
T_SERIES = (
    (Z975**3 + Z975) / 4,
    (5 * Z975**5 + 16 * Z975**3 + 3 * Z975) / 96,
    (3 * Z975**7 + 19 * Z975**5 + 17 * Z975**3 - 15 * Z975) / 384,
    (79 * Z975**9 + 776 * Z975**7 + 1482 * Z975**5 - 1920 * Z975**3 - 945 * Z975) / 92160,
)
"""Terms in 1/df to 1/df⁴ of the Cornish-Fisher expansion of t(0.975, df) about z (Abramowitz
and Stegun 26.7.5). From df 50 on it is within 3e-9 of the inverse t CDF."""
UNIT = "simulated stance points"
NO_BAND = "no band (1 Replicate)"
PLACES = 4
"""Every verdict word and count reads values as they print at this many decimal places, so float
noise far below what anyone reads cannot turn one. A value then prints with the fewest places
that give the same word."""

Stances = Mapping[int, Mapping[int, float]]
"""Round, then Persona, to Stance."""


@dataclass(frozen=True)
class Values:
    """One Replicate's or Control's values at one round, over one group of Personas."""

    direction: float | None
    churn: float | None
    spread: float | None
    personas: int


@dataclass(frozen=True)
class Banded:
    """A mean over Replicates and its t·SE half-width, which one Replicate cannot give."""

    mean: float
    band: float | None
    values: tuple[float, ...]
    """One per Replicate."""


@dataclass(frozen=True)
class Contrast:
    """The forum effect: the Replicates' mean final-round direction minus the Solos', with a
    two-sample t·SE half-width at Welch's df, which needs two of each."""

    mean: float
    band: float | None
    replicates: tuple[float, ...]
    solos: tuple[float, ...]


@dataclass(frozen=True)
class Group:
    """The final-round readout over every Persona with families weighted equally, or over one
    family. None where no Replicate had a value."""

    direction: Banded | None
    churn: Banded | None
    spread: Banded | None
    effects: tuple[Banded | None, ...]
    """Each Event's effect against its Controls, in Seed order."""
    forum: Contrast | None = None
    """None where the run has no Solos, or the Replicates or the Solos have no direction."""


@dataclass(frozen=True)
class Readout:
    sim: Simulation
    personas: int
    overall: Group
    families: dict[str, Group]
    values: dict[tuple[int, str], dict[int, Values]]
    """Each Replicate's, Control's, and Solo's values by round, keyed by its `replicate` number
    and family; family '' is every Persona, families weighted equally."""
    stances_ok: tuple[int, int]
    """Usable Stances, and the Stances the run asked for."""
    tracks: tuple[Track, ...]
    """The Replicates, Controls, and Solos the run stored."""
    checks: forum_checks.ForumChecks | None = None
    """The forum checks, which only `load` reads, as they count posts and feed slots."""


def t975(df: int) -> float:
    if df <= len(T975):
        return T975[df - 1]
    return Z975 + sum(term / df**k for k, term in enumerate(T_SERIES, 1))


def band(values: Sequence[float]) -> float | None:
    """The t(0.975, R-1) · SD / √R half-width over R Replicates' values."""
    n = len(values)
    if n < 2:
        return None
    return t975(n - 1) * statistics.stdev(values) / math.sqrt(n)


def banded(values: Sequence[float]) -> Banded | None:
    return Banded(statistics.fmean(values), band(values), tuple(values)) if values else None


def welch_band(a: Sequence[float], b: Sequence[float]) -> float | None:
    """The t(0.975, df) · SE half-width of mean(a) - mean(b), where SE² = var(a)/len(a) +
    var(b)/len(b) and df is Welch's, as it prints at PLACES, rounded down."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    if va + vb == 0:
        return 0.0
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return t975(int(shown(df))) * math.sqrt(va + vb)


def contrast(replicates: Sequence[float], solos: Sequence[float]) -> Contrast | None:
    if not replicates or not solos:
        return None
    mean = statistics.fmean(replicates) - statistics.fmean(solos)
    return Contrast(mean, welch_band(replicates, solos), tuple(replicates), tuple(solos))


def shown(value: float, places: int = PLACES) -> Decimal:
    """`value` exactly as it prints at `places` decimal places."""
    return Decimal(value).quantize(Decimal(1).scaleb(-places))


def beyond(b: Banded | Contrast, places: int = PLACES) -> bool:
    return b.band is not None and abs(shown(b.mean, places)) > shown(b.band, places)


def direction_word(b: Banded, places: int = PLACES) -> str:
    if not beyond(b, places):
        return "no clear change"
    return "toward for" if b.mean > 0 else "toward against"


def spread_word(b: Banded, places: int = PLACES) -> str:
    if b.band is None:
        return "held"
    ratio, band = shown(b.mean, places), shown(b.band, places)
    if ratio + band < 1:
        return "converged"
    if ratio - band > 1:
        return "polarised"
    return "held"


def effect_word(b: Banded, places: int = PLACES) -> str:
    return "moved" if beyond(b, places) else "no clear effect"


def forum_word(c: Contrast, places: int = PLACES) -> str:
    if not beyond(c, places):
        return "no clear effect"
    return "moved toward for" if c.mean > 0 else "moved toward against"


def _pooled(values: Mapping[int, float], family: Mapping[int, str]) -> float:
    """The mean of each family's mean, so every family weighs the same: each Persona weighs
    1 / (families × its family's Personas)."""
    by: dict[str, list[float]] = {}
    for persona, value in values.items():
        by.setdefault(family[persona], []).append(value)
    return statistics.fmean(statistics.fmean(v) for v in by.values())


def _pooled_sd(values: Mapping[int, float], family: Mapping[int, str]) -> float:
    """The SD with the weights `_pooled` gives: the root of the pooled squared deviation from
    the pooled mean."""
    mean = _pooled(values, family)
    return math.sqrt(_pooled({p: (v - mean) ** 2 for p, v in values.items()}, family))


def _values(
    base: Mapping[int, float],
    now: Mapping[int, float],
    members: Collection[int],
    family: Mapping[int, str],
) -> Values:
    """Shifts from `base`, each Persona's round-1 Stance. A Persona with no round-1 Stance, or
    none now, is left out. Every value weighs each family the same."""
    kept = {p: s for p, s in now.items() if p in members and p in base}
    if not kept:
        return Values(None, None, None, 0)
    shifts = {p: s - base[p] for p, s in kept.items()}
    first = {p: base[p] for p in kept}
    spread = None
    if len(set(first.values())) > 1:
        spread = _pooled_sd(kept, family) / _pooled_sd(first, family)
    return Values(
        _pooled(shifts, family),
        _pooled({p: abs(v) for p, v in shifts.items()}, family),
        spread,
        len(kept),
    )


def compute(
    sim: Simulation,
    family: Mapping[int, str],
    stances: Mapping[int, Stances],
    run_tracks: Sequence[Track],
) -> Readout:
    """The readout from every cast Persona's family, the Stances stored under each `replicate`
    number, and the run's tracks. A Control's Shifts count from its Replicate's round-1
    Stances, and a Solo's from its own."""
    order = [f for f in families(sim.models) if f in family.values()]
    groups = {"": set(family), **{f: {p for p, g in family.items() if g == f} for f in order}}
    values: dict[tuple[int, str], dict[int, Values]] = {}
    ok = asked = 0
    for track in run_tracks:
        base = stances.get(track.replicate, {}).get(1, {})
        own = stances.get(track.number, {})
        played = range(track.start, sim.rounds + 1)
        asked += len(family) * len(played)
        ok += sum(p in base for r in played for p in own.get(r, {}))
        for name, members in groups.items():
            values[track.number, name] = {
                r: _values(base, own.get(r, {}), members, family) for r in played
            }

    def group(name: str) -> Group:
        finals = [values[r, name][sim.rounds] for r in range(1, sim.replicates + 1)]
        solos = [values[t.number, name][sim.rounds] for t in run_tracks if t.solo_of is not None]
        effects: list[list[float]] = [[] for _ in sim.events]
        for control in run_tracks:
            if control.dropped is None:
                continue
            with_event, without = values[control.replicate, name], values[control.number, name]
            gaps = [
                d - c
                for r, v in without.items()
                if (d := with_event[r].direction) is not None and (c := v.direction) is not None
            ]
            if gaps:
                effects[control.dropped].append(statistics.fmean(gaps))
        directions = [v.direction for v in finals if v.direction is not None]
        return Group(
            banded(directions),
            banded([v.churn for v in finals if v.churn is not None]),
            banded([v.spread for v in finals if v.spread is not None]),
            tuple(banded(e) for e in effects),
            contrast(directions, [v.direction for v in solos if v.direction is not None]),
        )

    return Readout(
        sim,
        len(family),
        group(""),
        {f: group(f) for f in order},
        values,
        (ok, asked),
        tuple(run_tracks),
    )


def load(db: sqlite3.Connection, run: "Run") -> Readout:
    sim = Simulation.from_params(run.params)
    cast = load_cast(db, run.id, panels.load(db, sim.panel))
    stances: dict[int, dict[int, dict[int, float]]] = {}
    for replicate, round, persona, stance in db.execute(
        "SELECT replicate, round, persona, stance FROM stances WHERE run_id = ?", (run.id,)
    ):
        stances.setdefault(replicate, {}).setdefault(round, {})[persona] = stance
    family = {p.card.persona: p.model.family for p in cast}
    checks = forum_checks.load(
        db, run.id, sim.replicates, sim.rounds, bool(run.params.get("fallbacks_recorded"))
    )
    return replace(compute(sim, family, stances, tracks(db, run.id, sim)), checks=checks)


def save(db: sqlite3.Connection, run_id: str, readout: Readout) -> None:
    """Replace the run's stored per-round values with these, in one transaction."""
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("DELETE FROM readout WHERE run_id = ?", (run_id,))
        db.executemany(
            "INSERT INTO readout"
            " (run_id, replicate, round, family, direction, churn, spread, personas)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (run_id, replicate, round, name, v.direction, v.churn, v.spread, v.personas)
                for (replicate, name), by_round in readout.values.items()
                for round, v in by_round.items()
            ),
        )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def recompute(db: sqlite3.Connection, run: "Run") -> Readout:
    readout = load(db, run)
    save(db, run.id, readout)
    return readout


Measure = Literal["direction", "spread"]
SIDES: dict[Measure, tuple[str, str]] = {
    "direction": ("toward for", "toward against"),
    "spread": ("converged", "polarised"),
}
"""The two verdict words on which families can disagree, for each measure."""


def disagreement(
    readout: Readout, measure: Measure = "direction"
) -> tuple[list[str], list[str]] | None:
    """The families on each side of `measure`, moved toward for and toward against or converged
    and polarised, each beyond its own band, when both sides have one."""

    def word(g: Group) -> str | None:
        if measure == "direction":
            return direction_word(g.direction) if g.direction else None
        return spread_word(g.spread) if g.spread else None

    a, b = ([f for f, g in readout.families.items() if word(g) == w] for w in SIDES[measure])
    return (a, b) if a and b else None


def disagreements(readout: Readout) -> dict[Measure, tuple[list[str], list[str]]]:
    return {m: sides for m in SIDES if (sides := disagreement(readout, m))}


def _places[B: (Banded, Contrast)](b: B, word: Callable[[B, int], str], least: int) -> int:
    """The fewest decimal places, from `least`, at which the printed value and band give the
    verdict word they give at PLACES, so a value beyond its band prints beyond it."""
    want = word(b, PLACES)
    return next((p for p in range(least, PLACES) if word(b, p) == want), PLACES)


def _signed(value: float, places: int) -> str:
    """With its sign, unless it prints as zero."""
    text = f"{value:+.{places}f}"
    return text if float(text) else text[1:]


def _direction(b: Banded | None) -> str:
    if b is None:
        return "Direction: no Shifts, as no Persona has a round-1 Stance"
    n = len(b.values)
    word = direction_word(b)
    up = f"{sum(shown(v) > 0 for v in b.values)} of {n} moved for"
    down = f"{sum(shown(v) < 0 for v in b.values)} of {n} moved against"
    counts = {"toward for": up, "toward against": down}.get(word, f"{up}, {down}")
    places = _places(b, direction_word, 1)
    value = _signed(b.mean, places)
    if b.band is None:
        return f"Direction: {word}, {value} {UNIT}, {NO_BAND}; {counts}"
    band = f"{b.band:.{places}f}"
    return f"Direction: {word}, {value} ± {band} {UNIT} ({plural(n, 'Replicate')}); {counts}"


def _spread(b: Banded | None) -> str:
    if b is None:
        return "Spread: no ratio, as every round-1 Stance was the same"
    n = len(b.values)
    word = spread_word(b)
    narrowed = f"{sum(shown(v) < 1 for v in b.values)} of {n} narrowed"
    widened = f"{sum(shown(v) > 1 for v in b.values)} of {n} widened"
    counts = {"converged": narrowed, "polarised": widened}.get(word, f"{narrowed}, {widened}")
    places = _places(b, spread_word, 2)
    ratio = f"{b.mean:.{places}f}"
    if b.band is None:
        return f"Spread: {word}, ratio {ratio} of round 1, {NO_BAND}; {counts}"
    band = f"{b.band:.{places}f}"
    return f"Spread: {word}, ratio {ratio} ± {band} of round 1 ({plural(n, 'Replicate')}); {counts}"


def _churn(b: Banded | None) -> str:
    if b is None:
        return "Churn: no Shifts, as no Persona has a round-1 Stance"
    if b.band is None:
        return f"Churn: {b.mean:.1f} {UNIT}, {NO_BAND}"
    return f"Churn: {b.mean:.1f} ± {b.band:.1f} {UNIT} ({plural(len(b.values), 'Replicate')})"


def _effect(event: Event, b: Banded | None, controlled: bool) -> str:
    head = f"{event.label} (round {event.round})"
    if not controlled:
        return f"{head}: no Control, as this run predates Controls"
    if b is None:
        return f"{head}: no effect, as no Replicate and its Control both have Shifts"
    n = len(b.values)
    word = effect_word(b)
    up, down = sum(shown(v) > 0 for v in b.values), sum(shown(v) < 0 for v in b.values)
    of = f"of {plural(n, 'Replicate')}"
    whose = "its" if n == 1 else "their"
    above = f"{up} {of} above {whose} Control"
    below = f"{down} {of} below {whose} Control"
    both = f"{above}, {down} of {n} below"
    counts = (above if b.mean > 0 else below) if word == "moved" else both
    places = _places(b, effect_word, 1)
    value = _signed(b.mean, places)
    if b.band is None:
        return f"{head}: {word}, {value} against its Control, {NO_BAND}; {counts}"
    return f"{head}: {word}, {value} ± {b.band:.{places}f} against its Controls; {counts}"


def _forum(c: Contrast | None) -> str:
    if c is None:
        return "Forum effect: none, as the Replicates or the Solos have no Shifts"
    word = forum_word(c)
    places = _places(c, forum_word, 1)
    value = _signed(c.mean, places)
    of = f"{plural(len(c.replicates), 'Replicate')} minus {plural(len(c.solos), 'Solo')}"
    if c.band is None:
        alone = NO_BAND if len(c.replicates) < 2 else "no band (1 Solo)"
        return f"Forum effect: {word}, {value} {UNIT}, {alone}; {of}"
    return f"Forum effect: {word}, {value} ± {c.band:.{places}f} {UNIT}; {of}"


def lines(readout: Readout) -> list[str]:
    """The verdict lines, all words chosen by code."""
    sim = readout.sim
    controlled = {t.dropped for t in readout.tracks if t.dropped is not None}
    controls = sum(t.dropped is not None for t in readout.tracks)
    solos = sum(t.solo_of is not None for t in readout.tracks)

    def effects(g: Group) -> list[str]:
        return [
            _effect(e, b, i in controlled)
            for i, (e, b) in enumerate(zip(sim.events, g.effects, strict=True))
        ]

    counted = f" · {plural(solos, 'Solo')}" if solos else ""
    out = [
        f"Readout · {plural(sim.replicates, 'Replicate')} · {plural(controls, 'Control')}"
        f"{counted} · {readout.personas} Personas · Shifts from each Persona's round-1 Stance,"
        f" in {UNIT}, not human-sized",
        _direction(readout.overall.direction),
        _spread(readout.overall.spread),
        _churn(readout.overall.churn),
        *effects(readout.overall),
        *([_forum(readout.overall.forum)] if solos else []),
    ]
    for measure, (a, b) in disagreements(readout).items():
        first, second = SIDES[measure]
        out.append(
            f"Families disagree: {', '.join(a)} {first}; {', '.join(b)} {second}; each beyond"
            " its own band"
        )
    if readout.families:
        out.append("By family:")
    for name, g in readout.families.items():
        out.append(f"  {name} · {_direction(g.direction)}")
        out.append(f"  {name} · {_spread(g.spread)}")
        out.append(f"  {name} · {_churn(g.churn)}")
        out += [f"  {name} · {line}" for line in effects(g)]
    if readout.checks:
        out += [f"Forum checks · {plural(sim.replicates, 'Replicate')}:"]
        out += [f"  {line}" for line in forum_checks.lines(readout.checks)]
    ok, asked = readout.stances_ok
    out.append(f"stances_ok {ok} of {asked}")
    return out
