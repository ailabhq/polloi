import itertools
import json
import math
import random
import reprlib
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import yaml
from openai.types.chat import ChatCompletionMessageParam

from polloi import inputs
from polloi.engines import ATTEMPTS, MISSING, Caller, Missing, ModelRef, strip_fences
from polloi.panels.cards import ACTIVITY, CORE, Attr, PersonaCard, allocate

if TYPE_CHECKING:
    from polloi.runs import OnProgress, Run

TEMPERAMENTS = (
    "easygoing",
    "skeptical",
    "anxious",
    "competitive",
    "practical",
    "idealistic",
    "impulsive",
    "cautious",
)
STANDARD: Mapping[str, Mapping[str, float]] = {
    "age": dict.fromkeys(("18-24", "25-34", "35-44", "45-54", "55-64", "65+"), 1.0),
    "gender": dict.fromkeys(("woman", "man"), 1.0),
    "region": dict.fromkeys(("urban", "suburban", "rural"), 1.0),
    "income": {"low": 3.0, "middle": 4.0, "high": 3.0},
    "education": dict.fromkeys(("ISCED 0-2", "ISCED 3-4", "ISCED 5+"), 1.0),
    "lean": dict.fromkeys(("left", "centre", "right", "no stated lean"), 1.0),
    "openness": dict.fromkeys(("low", "medium", "high"), 1.0),
    "temperament": dict.fromkeys(TEMPERAMENTS, 1.0),
}
"""Bands for a core attribute an Audience leaves out. Income bands are decile groups 1-3,
4-7, and 8-10, hence 30/40/30. Region has no country here, so it is the kind of place."""
KEYS = {"name", "top", "attributes", "rules"}
MAX_SHARE = 1_000_000
MAX_BYTES = 64 * 1024
MAX_ATTRIBUTES = 24
MAX_LABELS = 40
MAX_RULES = 100
MAX_RULE_NAMES = 8
"""The largest Audience a draw takes. Within these limits every refusal ends within 5 seconds."""
MAX_COMBINATIONS = 10_000
RAKE_ROUNDS = 30
REPAIR_STEPS = 20_000
REPAIR_STEPS_PER_PERSONA = 20
REPAIR_TRIES = 8
MIX_SWEEPS = 4
SEARCH_STEPS = 5_000
"""Steps for the plain exact search after the first repair fails. When it finds a table it
does so within a few thousand steps; past that it thrashes."""
SEARCH_WORK = 3_000_000
"""Steps times label combinations for an exact search over pruned combinations, capped at
SEARCH_MOST steps, so a search over few combinations, whose steps are cheap, runs longer."""
SEARCH_MOST = 100_000
TRY_STEPS = 2_000
"""Steps for a first repair with heat, which is all a rule set that is not tight needs."""
RESTART_STEPS = 30_000
"""Steps for one restart with heat. A tight rule set that needs restarts often takes 10,000
to 25,000 of them."""
NAME_STEPS = 300_000
"""Steps for naming the rules of a conflict."""
SPARE_STEPS = 60_000
"""Steps for restarts after no conflict is proven."""
WORK = 50_000_000
"""Work for settling the rules of one draw, so a refusal ends within seconds whatever the
Audience within the size limits. A unit is about one test of one rule against one Persona's
labels, some 5 to 75 ns on an Apple M4. Each step charges for the attributes, labels, and rule
conditions it walks, before walking them. Mixing a Panel to be drawn is not charged. The
Panels drawn in testing needed at most 44.3 million."""
PAIR_CELLS = 36
"""The most label pairs of two attributes that the capacity check weighs each label of a third
attribute against."""
CAPACITY_WORK = WORK // 10
"""Work that the capacity check takes from WORK at most. It checks its scopes in order until
one fails or this runs out, and then the draw goes on to search."""
HEAT = 0.6
"""A repair with heat keeps a trade that breaks d more rules with chance exp(-d / HEAT), so it
can climb out of a dead end that the first repair stays stuck in."""

Spread = Mapping[str, float]
Combination = tuple[str, ...]
Side = tuple[tuple[int, tuple[bool, ...]], ...]
"""One side of a rule, compiled: each attribute's position and which of its labels match."""
Bits = tuple[tuple[str, int], ...]
"""One side of a rule as bits: each attribute's name and its listed labels, where label n of
the attribute's spread is bit 1 << n."""


class AudienceError(inputs.InputError):
    pass


class Unsettled(AudienceError):
    """No Panel was found before the work ran out, and the rules were not proven to conflict,
    so another seed may draw one."""

    def __init__(self, found: str, rules: str) -> None:
        self.found, self.rules = found, rules
        super().__init__(self.naming("--seed"))

    def naming(self, seed: str) -> str:
        """The sentence, with the seed called `seed`."""
        return (
            f"{self.found} Another {seed} may draw it, though a draw this hard can fail on every"
            f" seed. {self.rules}"
        )


class _Undecided(Exception):
    """An exact search ran out of steps or had too many combinations to try."""


class _Spent(Exception):
    """A work budget ran out."""


class _Work:
    """Work left. Work charged within a smaller budget counts against the larger too, and a
    charge that takes either below zero raises _Spent."""

    def __init__(self, left: int, within: "_Work | None" = None) -> None:
        self.left = left
        self.within = within

    def charge(self, units: int) -> None:
        self.left -= units
        if self.within is not None:
            self.within.charge(units)
        if self.left < 0:
            raise _Spent


class _Steps:
    """Search steps left, shared by every search that draws on them."""

    def __init__(self, left: int) -> None:
        self.left = left

    def __iter__(self) -> Iterator[int]:
        while self.left > 0:
            self.left -= 1
            yield self.left


@dataclass(frozen=True)
class Rule:
    when: Mapping[str, frozenset[str]]
    then: Mapping[str, frozenset[str]]
    bits: tuple[Bits, Bits] = field(compare=False, repr=False)

    def broken_by(self, values: Mapping[str, str]) -> bool:
        def holds(condition: Mapping[str, frozenset[str]]) -> bool:
            return all(values[name] in labels for name, labels in condition.items())

        return holds(self.when) and not holds(self.then)

    @cached_property
    def names(self) -> frozenset[str]:
        return frozenset({*self.when, *self.then})

    def __str__(self) -> str:
        def side(condition: Mapping[str, frozenset[str]]) -> str:
            return " and ".join(f"{n} {' or '.join(sorted(ls))}" for n, ls in condition.items())

        return f"when {side(self.when)} then {side(self.then)}"


@dataclass(frozen=True)
class Audience:
    name: str | None
    top: str
    spreads: Mapping[str, Spread]
    rules: tuple[Rule, ...]
    description: str

    def drawn_spreads(self) -> dict[str, Spread]:
        """The listed spreads, then standard bands for each core attribute and activity it
        leaves out."""
        unlisted = {**STANDARD, "activity": ACTIVITY}
        return {
            **self.spreads,
            **{name: spread for name, spread in unlisted.items() if name not in self.spreads},
        }


def read_audience(path: Path) -> str:
    """The text of an Audience file, with each line ending read as \\n. The size limit counts
    the bytes as stored, before CRLF endings are read as one byte."""
    data = path.read_bytes()
    _within_bytes(len(data))
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def front_matter(text: str, name: str | None = None) -> tuple[dict[Any, Any], str]:
    """An Audience file's front matter mapping and the description below it. `name` is the
    file's path, for the line a YAML error points to."""
    _within_bytes(len(text.encode()))
    return inputs.front_matter(text, "an Audience file", name)


def parse_audience(text: str, name: str | None = None) -> Audience:
    return niche_audience(*front_matter(text, name))


def niche_audience(front: Mapping[Any, Any], description: str) -> Audience:
    """The niche Audience in an Audience file's parsed front matter and description."""
    unknown = set(front) - KEYS
    if unknown:
        raise AudienceError(f"unknown front matter key(s): {', '.join(sorted(map(str, unknown)))}")
    spreads = _spreads(front.get("attributes"))
    top = str(front.get("top", next(iter(spreads))))
    if top not in spreads:
        raise AudienceError(f"top attribute {top!r} is not listed under attributes")
    rules_raw: Any = front.get("rules") or []
    if not isinstance(rules_raw, list):
        raise AudienceError("rules must be a list")
    rules_list = cast(list[Any], rules_raw)
    if len(rules_list) > MAX_RULES:
        raise AudienceError(
            f"Audience has {len(rules_list)} rules; the most a niche Audience may have is"
            f" {MAX_RULES}"
        )
    rules = tuple(_rule(r, spreads) for r in rules_list)
    for n, rule in enumerate(rules, 1):
        if len(rule.names) > MAX_RULE_NAMES:
            raise AudienceError(
                f"Audience rule {n} names {len(rule.names)} attributes in its when and then;"
                f" the most one rule may name is {MAX_RULE_NAMES}"
            )
    name = front.get("name")
    return Audience(
        name=None if name is None else str(name),
        top=top,
        spreads=spreads,
        rules=rules,
        description=description,
    )


def _within_bytes(size: int) -> None:
    if size > MAX_BYTES:
        raise AudienceError(
            f"Audience file is {size:,} bytes; the most an Audience file may be is"
            f" {MAX_BYTES:,} (64 KiB)"
        )


def _spreads(raw: Any) -> dict[str, Spread]:
    if not isinstance(raw, dict) or not raw:
        raise AudienceError("attributes must map each attribute to its spread")
    attributes = cast(dict[Any, Any], raw)
    if len(attributes) > MAX_ATTRIBUTES:
        raise AudienceError(
            f"Audience has {len(attributes)} attributes; the most a niche Audience may have is"
            f" {MAX_ATTRIBUTES}"
        )
    spreads: dict[str, Spread] = {}
    for name, spread in attributes.items():
        if not isinstance(spread, dict) or not spread:
            raise AudienceError(f"attribute {name} needs a spread of label: share")
        shares = cast(dict[Any, Any], spread)
        if len(shares) > MAX_LABELS:
            raise AudienceError(
                f"Audience attribute {name} has {len(shares)} labels; the most one attribute"
                f" may have is {MAX_LABELS}"
            )
        weights: dict[str, float] = {}
        for label, share in shares.items():
            if isinstance(share, bool) or not isinstance(share, int | float):
                raise AudienceError(f"{name}: share of {label!r} must be a number, got {share!r}")
            if not 0 < share <= MAX_SHARE:
                raise AudienceError(
                    f"{name}: share of {label!r} must be above 0 and at most {MAX_SHARE:,},"
                    f" got {reprlib.repr(share)}"
                )
            weights[str(label)] = float(share)
        if name == "activity" and not set(weights) <= set(ACTIVITY):
            raise AudienceError(f"activity labels are {', '.join(ACTIVITY)}")
        spreads[str(name)] = weights
    return spreads


def _rule(raw: Any, spreads: Mapping[str, Spread]) -> Rule:
    if not isinstance(raw, dict) or set(cast(dict[Any, Any], raw)) != {"when", "then"}:
        raise AudienceError(f"a rule has a when and a then, got {raw!r}")
    rule = cast(dict[str, Any], raw)
    when, then = (_condition(rule[side], spreads) for side in ("when", "then"))

    def bits(condition: Mapping[str, frozenset[str]]) -> Bits:
        return tuple(
            (name, sum(1 << n for n, label in enumerate(spreads[name]) if label in labels))
            for name, labels in condition.items()
        )

    return Rule(when, then, (bits(when), bits(then)))


def _condition(raw: Any, spreads: Mapping[str, Spread]) -> dict[str, frozenset[str]]:
    if not isinstance(raw, dict) or not raw:
        raise AudienceError(f"a rule condition maps attributes to labels, got {raw!r}")
    condition: dict[str, frozenset[str]] = {}
    for name, labels in cast(dict[Any, Any], raw).items():
        name = str(name)
        if name not in spreads:
            raise AudienceError(f"rule names {name!r}, which is not listed under attributes")
        wanted = (
            {str(x) for x in cast(list[Any], labels)} if isinstance(labels, list) else {str(labels)}
        )
        missing = wanted - set(spreads[name])
        if missing:
            raise AudienceError(
                f"rule names {name} {', '.join(sorted(missing))}, not in its spread"
            )
        condition[name] = frozenset(wanted)
    return condition


def draw_niche(audience: Audience, size: int, seed: int) -> tuple[PersonaCard[None], ...]:
    """Each attribute's labels are dealt in exact largest-remainder counts and shuffled with
    the seed. Attributes that rules tie together are then swapped between Personas until no
    rule is broken. Raises AudienceError when the rules cannot hold at these counts, or when
    it can neither draw nor prove that they cannot within one budget of WORK."""
    rng = random.Random(seed)
    spreads = audience.drawn_spreads()
    listed = set(audience.spreads)
    counts = {name: allocate(spread, size) for name, spread in spreads.items()}
    columns: dict[str, list[str]] = {}
    work = _Work(WORK)
    for names, rules in _tied(list(spreads), audience.rules, work):
        dealt = _settle(names, counts, rules, rng, work)
        for i, name in enumerate(names):
            columns[name] = [combo[i] for combo in dealt]
    cards: list[PersonaCard[None]] = []
    for persona in range(1, size + 1):
        values = {name: column[persona - 1] for name, column in columns.items()}
        attrs = {
            name: Attr(values[name], values[name], "derived" if name in listed else "imputed")
            for name in spreads
        }
        cards.append(
            PersonaCard(
                persona=persona,
                core={name: attrs[name] for name in CORE},
                activity=attrs["activity"],
                extra={n: a for n, a in attrs.items() if n not in CORE and n != "activity"},
                material=None,
            )
        )
    return tuple(cards)


def _tied(
    names: Sequence[str], rules: Sequence[Rule], work: _Work
) -> list[tuple[Combination, tuple[Rule, ...]]]:
    """The attributes split into groups that rules tie together, each with its rules."""
    work.charge(len(names) * (len(names) + 2 * len(rules)) + sum(len(r.names) for r in rules))
    group = {name: {name} for name in names}
    for rule in rules:
        merged = set[str]().union(*(group[name] for name in rule.names))
        for name in merged:
            group[name] = merged
    groups: list[tuple[Combination, tuple[Rule, ...]]] = []
    for name in names:
        if any(name in tied for tied, _ in groups):
            continue
        tied = tuple(n for n in names if n in group[name])
        within = set(tied)
        groups.append((tied, tuple(r for r in rules if r.names <= within)))
    return groups


def _settle(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    work: _Work,
) -> list[Combination]:
    """Each Persona's labels for these attributes, in Persona order. Refuses with proof when it
    has one, naming rules that conflict, and otherwise says it could not decide, which it does
    once the work runs out."""
    size = sum(counts[names[0]].values())
    scopes = [*((n,) for n in names), *itertools.combinations(names, 2)]
    found: list[Combination] | Literal[False] | None = None
    try:
        failing = _failing(scopes, counts, rules, work)
        if failing is not None:
            needed, sure = _fewest(*failing, counts, work)
            raise _refusal(names, size, needed, proven=True, sure=sure)
        failing = _capacity(names, counts, rules, work)
        if failing is not None:
            needed, _ = _fewest(*failing, counts, work)
            needed, _, sure = _culprits(names, counts, needed, rng, True, work)
            raise _refusal(names, size, needed, proven=True, sure=sure)
        steps = range(REPAIR_STEPS_PER_PERSONA * size + REPAIR_STEPS)
        found = _repair(names, counts, rules, rng, steps, work)
        if found is None:
            try:
                joint = _joint(names, counts, rules, iter(range(SEARCH_STEPS)), work)
            except _Undecided:
                found = _decide(names, counts, rules, rng, _Steps(TRY_STEPS + SEARCH_MOST), work)
            else:
                found = False if joint is None else _dealt(joint, rng)
        if found is None:
            found = _restarts(names, counts, rules, rng, _Steps(RESTART_STEPS), work)
    except _Spent:
        pass
    if isinstance(found, list):
        return found
    needed, proven, sure = _culprits(names, counts, rules, rng, found is False, work)
    if not proven:
        try:
            dealt = _restarts(names, counts, rules, rng, _Steps(SPARE_STEPS), work)
        except _Spent:
            dealt = None
        if dealt is not None:
            return dealt
    raise _refusal(names, size, needed, proven, sure)


def _capacity(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    work: _Work,
) -> tuple[Combination, list[Rule]] | None:
    """The first scope that _failing finds over every rule within CAPACITY_WORK, or None. The
    scopes are each attribute, each pair, and then each attribute against a pair of others with
    at most PAIR_CELLS label pairs, first the pairs whose attributes both share a rule with it."""
    work.charge(2 * (len(names) ** 3 + len(names) * len(rules)))
    width = {n: sum(1 for k in counts[n].values() if k) for n in names}
    linked = {n: set[str]().union(*(r.names for r in rules if n in r.names)) for n in names}
    pairs = list(itertools.combinations(names, 2))
    triples = [
        (n, a, b)
        for a, b in pairs
        if width[a] * width[b] <= PAIR_CELLS
        for n in names
        if n not in (a, b)
    ]
    triples.sort(key=lambda t: not {t[1], t[2]} <= linked[t[0]])
    scopes = [*((n,) for n in names), *pairs, *triples]
    try:
        return _failing(scopes, counts, rules, _Work(CAPACITY_WORK, work), chained=True)
    except _Spent:
        if work.left < 0:
            raise
        return None


def _refusal(
    names: Combination, size: int, rules: Sequence[Rule], proven: bool, sure: bool
) -> AudienceError:
    attrs = [name for name in names if any(name in rule.names for rule in rules)]
    listed = "; ".join(map(str, rules))
    if not proven:
        return Unsettled(
            f"found no Panel of {size} that keeps the listed shares of {', '.join(attrs)} under"
            " these rules before its work ran out, and could not prove they conflict.",
            f"{'Without any one of these rules it draws' if sure else 'The rules'}: {listed}",
        )
    return AudienceError(
        f"no Panel of {size} keeps the listed shares of {' and '.join(attrs)} under"
        f" {'this rule' if len(rules) == 1 else 'these rules together'}"
        f"{'' if sure else ', though the search stopped before it showed each one is needed'}:"
        f" {listed}"
    )


def _culprits(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    proven: bool,
    work: _Work,
) -> tuple[list[Rule], bool, bool]:
    """The rules to name when no Panel was found, whether they provably conflict, and whether
    each is shown to be needed. Drops one rule at a time while the rest still provably
    conflict, first the rules whose loss most shrinks the search. A rule whose loss lets a
    Panel draw is in every conflict. Without a proof, names those rules if there are any.
    Once the rules provably conflict no Panel is drawn, so the draws that show a rule is
    needed may be scaled down. Once the work runs out, the rules it has not decided stay."""
    steps = _Steps(NAME_STEPS)
    needed, kept = list(rules), list[Rule]()
    try:
        work.charge(2 * len(rules) ** 2)
        for rule in sorted(
            rules, key=lambda r: _widest(names, counts, [x for x in rules if x is not r], work)
        ):
            fewer = [r for r in needed if r is not rule]
            verdict = _verdict(names, counts, fewer, rng, steps, work, scaled=proven)
            if verdict is False:
                needed, proven = fewer, True
            elif verdict:
                kept.append(rule)
    except _Spent:
        pass
    if not proven:
        return kept or needed, False, bool(kept)
    return needed, True, len(kept) == len(needed)


def _widest(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    work: _Work,
) -> int:
    """The most label combinations in any group these rules tie together."""
    work.charge(2 * len(names) * len(rules))
    named = [n for n in names if any(n in r.names for r in rules)]
    return max(
        (
            math.prod(sum(1 for k in counts[n].values() if k) for n in group)
            for group, _ in _tied(named, rules, work)
        ),
        default=0,
    )


def _verdict(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    steps: _Steps,
    work: _Work,
    scaled: bool,
) -> bool | None:
    """Whether the counts fit under these rules: True with a Panel found, False with proof, and
    None when the steps run out first. Each group the rules tie together is decided alone.
    Scaled, each group first tries its counts divided by their greatest common divisor: that
    Panel, repeated, fits the full counts, and its repair needs no more steps as the Panel
    grows. It proves no conflict, so a group it does not draw is decided at full size."""
    verdict: bool | None = True
    work.charge(8 * len(names) * len(rules))
    named = [n for n in names if any(n in r.names for r in rules)]
    for group, local in _tied(named, rules, work):
        found = None
        times = math.gcd(*(k for n in group for k in counts[n].values()))
        if scaled and times > 1:
            small = {n: {label: k // times for label, k in counts[n].items()} for n in group}
            found = _decide(group, small, local, rng, steps, work, trial=True) or None
        if found is None:
            found = _decide(group, counts, local, rng, steps, work, trial=True)
        if found is False:
            return False
        if found is None:
            verdict = None
    return verdict


def _decide(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    steps: _Steps,
    work: _Work,
    trial: bool = False,
) -> list[Combination] | Literal[False] | None:
    """A Panel for one tied group, False when its rules provably cannot hold, or None when it
    cannot tell. Repairs briefly with heat, then searches exactly over the combinations left
    after pruning. A trial Panel only shows that the rules can hold, as _repair says."""
    if _failing([*((n,) for n in names), *itertools.combinations(names, 2)], counts, rules, work):
        return False
    dealt = _repair(
        names, counts, rules, rng, itertools.islice(steps, TRY_STEPS), work, HEAT, trial
    )
    if dealt is not None:
        return dealt
    most = SEARCH_WORK // math.prod(sum(1 for k in counts[n].values() if k) for n in names)
    try:
        joint = _joint(
            names, counts, rules, itertools.islice(steps, min(most, SEARCH_MOST)), work, prune=True
        )
    except _Undecided:
        return None
    return False if joint is None else _dealt(joint, rng)


def _restarts(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    steps: _Steps,
    work: _Work,
) -> list[Combination] | None:
    while steps.left:
        dealt = _repair(
            names, counts, rules, rng, itertools.islice(steps, RESTART_STEPS), work, HEAT
        )
        if dealt is not None:
            return dealt
    return None


def _dealt(joint: Mapping[Combination, int], rng: random.Random) -> list[Combination]:
    dealt = [combo for combo, k in joint.items() for _ in range(k)]
    rng.shuffle(dealt)
    return dealt


def _fewest(
    scope: Combination,
    rules: Sequence[Rule],
    counts: Mapping[str, Mapping[str, int]],
    work: _Work,
) -> tuple[list[Rule], bool]:
    """Rules whose counts still do not fit the scope, from which no single rule can be dropped,
    and True; or, once the work runs out, the rules it has narrowed them to, and False."""
    needed = list(rules)
    try:
        for rule in rules:
            fewer = [r for r in needed if r is not rule]
            if not _fits(scope, counts, fewer, work):
                needed = fewer
    except _Spent:
        return needed, False
    return needed, True


def _failing(
    scopes: Sequence[Combination],
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    work: _Work,
    chained: bool = False,
) -> tuple[Combination, list[Rule]] | None:
    """The first scope whose attributes' counts cannot fit together, with the rules that keep
    them from it; None when every scope fits. Unchained, only the rules within a scope of one
    or two attributes count, and they decide it exactly. Chained, every rule counts, followed
    through the other attributes as far as their implications reach, which proves a conflict
    but cannot rule one out."""
    for scope in scopes:
        work.charge(2 * len(rules))
        within = set(scope)
        local = list(rules) if chained else [rule for rule in rules if rule.names <= within]
        if local and not _fits(scope, counts, local, work):
            return scope, local
    return None


def _fits(
    scope: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    work: _Work,
) -> bool:
    """Whether a scope's counts fit together when one Persona's labels for its attributes must
    leave every attribute the rules name some label to hold. One attribute fits when each of
    its labels can be held, and two when their labels pair off. Three fit when, for each label
    of the first, the label pairs of the other two that a Persona holding it may take have room
    in those two attributes' counts for every Persona holding it."""
    work.charge(6 * len(rules) + sum(len(rule.names) for rule in rules))
    named = {*scope, *(name for rule in rules for name in rule.names)}
    work.charge(2 * sum(len(counts[name]) for name in named))
    need = {name: {label: k for label, k in counts[name].items() if k} for name in named}
    bit = {name: {label: 1 << n for n, label in enumerate(counts[name])} for name in named}
    start = {name: sum(bit[name][label] for label in labels) for name, labels in need.items()}
    per_pass = len(need) + sum(
        6
        + len(rule.when)
        + len(rule.then)
        + sum(map(len, (*rule.when.values(), *rule.then.values()))) // 4
        for rule in rules
    )

    def cells(names: Combination, held: Mapping[str, int]) -> list[Combination]:
        return [
            cell
            for cell in itertools.product(*(need[name] for name in names))
            if _follow(
                {**held, **{n: bit[n][x] for n, x in zip(names, cell, strict=True)}},
                rules,
                work,
                per_pass,
            )
        ]

    if len(scope) == 1:
        return len(cells(scope, start)) == len(need[scope[0]])
    if len(scope) == 2:
        pair = cast(list[tuple[str, str]], cells(scope, start))
        return _ships(need[scope[0]], need[scope[1]], dict.fromkeys(pair, 0), 0, work)
    first, a, b = scope
    size = sum(need[a].values())
    for label, holding in need[first].items():
        pairs = cast(list[tuple[str, str]], cells((a, b), {**start, first: bit[first][label]}))
        # None is the Personas without the label: they take what the label's holders leave of
        # each attribute, so the counts ship exactly when its holders fit in the pairs.
        reach: dict[tuple[str | None, str | None], int] = {
            **dict.fromkeys(pairs, 0),
            **{(x, None): 0 for x in need[a]},
            **{(None, y): 0 for y in need[b]},
        }
        supply: dict[str | None, int] = {**need[a], None: size - holding}
        demand: dict[str | None, int] = {**need[b], None: size - holding}
        if not _ships(supply, demand, reach, 0, work):
            return False
    return True


def _follow(held: Mapping[str, int], rules: Sequence[Rule], work: _Work, per_pass: int) -> bool:
    """Whether one Persona can hold a label from each of these sets, given as label bits.
    Narrows the sets by each rule whose when must hold, and by the contrapositive of each rule
    whose then cannot hold, until none narrows; False once a set is left empty. Each pass costs
    per_pass: the sets, and per rule its conditions and the labels they list."""
    held = dict(held)
    narrowed = True
    while narrowed:
        work.charge(per_pass)
        narrowed = False
        for rule in rules:
            when, then = rule.bits
            # The then narrows the sets while every when holds for sure. With one when unsure,
            # a then that cannot hold narrows that set to the labels outside the when.
            keep = then
            for name, listed in when:
                labels = held[name]
                if not labels & listed:
                    break
                if labels & ~listed:
                    if keep is not then:
                        break
                    keep = ((name, ~listed),)
            else:
                if keep is not then:
                    for name, listed in then:
                        if not held[name] & listed:
                            break
                    else:
                        continue
                for name, listed in keep:
                    kept = held[name] & listed
                    if not kept:
                        return False
                    if kept != held[name]:
                        held[name], narrowed = kept, True
    return True


def _repair(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    rng: random.Random,
    steps: Iterable[int],
    work: _Work,
    heat: float = 0.0,
    trial: bool = False,
) -> list[Combination] | None:
    """Deals each attribute on its own, then trades one attribute's labels between two
    Personas at a time until no rule is broken; None when the steps run out.

    A trade keeps every count exact. One Persona breaking a rule is picked at random, and
    then a partner holding a label that would help it, picked in proportion to that label's
    count, so the Personas pushed aside are a fair sample. A trade is kept when the two break
    fewer rules, or as many, which lets the search cross plateaus. With heat, a trade that
    breaks more is sometimes kept too. Once no rule is broken, random trades that keep every
    rule mix the Panel. Without them the Panel stays near where the repair stopped, and two
    attributes linked through a third drift from the table closest to independent that the
    rules allow.

    The mixing is charged only for a trial, a Panel that just shows some rules can hold.
    Mixing the Panel to be drawn is not, so a Panel found is never refused for want of work.
    """
    labels = [[label for label, k in counts[name].items() if k] for name in names]
    size = sum(counts[names[0]].values())
    # A test walks a rule's conditions until one fails, so a rule whose 16 all hold costs
    # about three of one with 2.
    tests = [1 + (len(rule.when) + len(rule.then)) // 4 for rule in rules]
    every = sum(tests)
    work.charge(size * (6 * len(names) + every) + sum(map(len, labels)) * len(rules))
    columns: list[list[int]] = []
    for name, own in zip(names, labels, strict=True):
        column = [x for x, label in enumerate(own) for _ in range(counts[name][label])]
        rng.shuffle(column)
        columns.append(column)
    rows: list[list[int]] = [list(row) for row in zip(*columns, strict=True)]

    def side(condition: Mapping[str, frozenset[str]]) -> Side:
        return tuple(
            (i, tuple(label in condition[name] for label in labels[i]))
            for i, name in enumerate(names)
            if name in condition
        )

    checks = [(side(rule.when), side(rule.then)) for rule in rules]
    near = [
        [k for k, (when, then) in enumerate(checks) if any(j == i for j, _ in when + then)]
        for i in range(len(names))
    ]
    touching = [[checks[k] for k in ks] for ks in near]
    touched = [sum(tests[k] for k in ks) for ks in near]
    trying = [REPAIR_TRIES * (4 * touched[i] + 16 + len(own)) for i, own in enumerate(labels)]

    def broken(row: list[int], check: tuple[Side, Side]) -> bool:
        when, then = check
        for i, ok in when:
            if not ok[row[i]]:
                return False
        for i, ok in then:  # noqa: SIM110 - any() over a generator makes each step a fifth slower
            if not ok[row[i]]:
                return True
        return False

    def cost(p: int, i: int, x: int) -> int:
        row = rows[p]
        held, row[i] = row[i], x
        n = 0
        for check in touching[i]:
            if broken(row, check):
                n += 1
        row[i] = held
        return n

    holders: list[list[list[int]]] = [[[] for _ in own] for own in labels]
    slot = [[0] * len(rows) for _ in names]
    for p, row in enumerate(rows):
        for i, x in enumerate(row):
            slot[i][p] = len(holders[i][x])
            holders[i][x].append(p)
    faults = [sum(broken(row, check) for check in checks) for row in rows]
    bad = [p for p, n in enumerate(faults) if n]
    at = [-1] * len(rows)
    for k, p in enumerate(bad):
        at[p] = k

    def refault(p: int, change: int) -> None:
        was = faults[p]
        faults[p] += change
        if was and not faults[p]:
            last = bad.pop()
            if last != p:
                bad[at[p]] = last
                at[last] = at[p]
            at[p] = -1
        elif faults[p] and not was:
            at[p] = len(bad)
            bad.append(p)

    def trade(i: int, p: int, q: int, dp: int, dq: int) -> None:
        a, b = rows[p][i], rows[q][i]
        rows[p][i], rows[q][i] = b, a
        holders[i][a][slot[i][p]] = q
        holders[i][b][slot[i][q]] = p
        slot[i][p], slot[i][q] = slot[i][q], slot[i][p]
        refault(p, dp)
        refault(q, dq)

    for _ in steps:
        if not bad:
            break
        p = bad[rng.randrange(len(bad))]
        failing = [check for check in checks if broken(rows[p], check)]
        when, then = rng.choice(failing)
        i = rng.choice(when + then)[0]
        work.charge(every + len(labels[i]) * touched[i])
        a = rows[p][i]
        here = [cost(p, i, x) for x in range(len(labels[i]))]
        better = [x for x, n in enumerate(here) if n < here[a]] or [
            x for x, n in enumerate(here) if n == here[a] and x != a
        ]
        if not better and heat:
            better = [x for x in range(len(labels[i])) if x != a]
        if not better:
            continue
        work.charge(trying[i])
        weights = [len(holders[i][x]) for x in better]
        sideways: tuple[int, int, int] | None = None
        worse: tuple[int, int, int] | None = None
        for _ in range(REPAIR_TRIES):
            b = rng.choices(better, weights)[0]
            q = holders[i][b][rng.randrange(len(holders[i][b]))]
            dq = cost(q, i, a) - cost(q, i, b)
            if here[b] - here[a] + dq < 0:
                trade(i, p, q, here[b] - here[a], dq)
                break
            if here[b] - here[a] + dq == 0 and sideways is None:
                sideways = (q, here[b] - here[a], dq)
            elif here[b] - here[a] + dq > 0 and worse is None:
                worse = (q, here[b] - here[a], dq)
        else:
            if sideways is not None:
                trade(i, p, *sideways)
            elif heat and worse and rng.random() < math.exp(-(worse[1] + worse[2]) / heat):
                trade(i, p, *worse)
    if bad:
        return None
    if trial:
        work.charge(MIX_SWEEPS * len(rows) * sum(16 + 4 * t for t in touched))
    # No rule is broken now, so a trade of labels a and b can break only a rule that tells a
    # from b; mixing tests just those, which keeps it fast however many rules always hold.
    telling: dict[tuple[int, int, int], list[tuple[Side, Side]]] = {}

    def breaks(p: int, i: int, x: int, among: list[tuple[Side, Side]]) -> bool:
        row = rows[p]
        held, row[i] = row[i], x
        try:
            return any(broken(row, check) for check in among)
        finally:
            row[i] = held

    for _ in range(MIX_SWEEPS * len(rows) * len(names)):
        p, q, i = rng.randrange(len(rows)), rng.randrange(len(rows)), rng.randrange(len(names))
        a, b = rows[p][i], rows[q][i]
        if a == b:
            continue
        pair = (i, a, b) if a < b else (i, b, a)
        among = telling.get(pair)
        if among is None:
            among = telling[pair] = [
                (when, then)
                for when, then in touching[i]
                if any(ok[a] != ok[b] for j, ok in when + then if j == i)
            ]
        if not breaks(p, i, b, among) and not breaks(q, i, a, among):
            trade(i, p, q, 0, 0)
    return [tuple(own[x] for own, x in zip(labels, row, strict=True)) for row in rows]


def _joint(
    names: Combination,
    counts: Mapping[str, Mapping[str, int]],
    rules: Sequence[Rule],
    steps: Iterator[int],
    work: _Work,
    prune: bool = False,
) -> dict[Combination, int] | None:
    """How many Personas get each label combination, so that every label keeps its count and
    no combination breaks a rule; None proves no such split exists. Raises _Undecided when
    the steps run out or there are too many combinations to search.

    A depth-first search fixes one combination's count at a time, trying counts nearest the
    raked target first, and backs out of a branch once some attribute, or some pair of
    attributes, can no longer meet its counts from the combinations left, or once it reaches
    counts left that already failed from that combination on. Pruning first drops the
    combinations that no split can use, and puts those holding the rarest labels first, so
    the counts that leave the fewest choices are fixed early.
    """
    need = [{label: k for label, k in counts[name].items() if k} for name in names]
    product = math.prod(map(len, need))
    if product > MAX_COMBINATIONS:
        raise _Undecided
    work.charge(product * sum(10 + len(rule.when) + len(rule.then) for rule in rules))
    combos = [
        combo
        for combo in itertools.product(*need)
        if not any(rule.broken_by(dict(zip(names, combo, strict=True))) for rule in rules)
    ]
    if prune:
        combos = sorted(
            _alive(need, combos, work), key=lambda c: min(need[i][x] for i, x in enumerate(c))
        )
    pairs = list(itertools.combinations(range(len(names)), 2))
    work.charge(len(combos) * (3 * RAKE_ROUNDS * len(need) + len(names) + len(pairs)))
    target = _rake(combos, need)
    last: dict[tuple[int, str], int] = {}
    reach: dict[tuple[int, int], dict[tuple[str, str], int]] = {pair: {} for pair in pairs}
    for k, combo in enumerate(combos):
        for i, label in enumerate(combo):
            last[i, label] = k
        for i, j in pairs:
            reach[i, j][combo[i], combo[j]] = k
    left = [dict(n) for n in need]
    step = 3 * sum(map(len, need)) + len(names)
    taken = [0] * len(combos)
    failed: set[tuple[int, tuple[int, ...]]] = set()

    def state(k: int) -> tuple[int, tuple[int, ...]]:
        return k, tuple(n for c in left for n in c.values())

    def put(k: int, n: int) -> None:
        taken[k] += n
        for i, label in enumerate(combos[k]):
            left[i][label] -= n

    def open_from(k: int) -> bool:
        if any(
            n and last.get((i, label), -1) < k for i, c in enumerate(left) for label, n in c.items()
        ):
            return False
        return all(_ships(left[i], left[j], reach[i, j], k, work) for i, j in pairs)

    def choices(k: int) -> Iterator[int]:
        most = min(left[i][label] for i, label in enumerate(combos[k]))
        work.charge(step + most // 8)
        forced = {left[i][label] for i, label in enumerate(combos[k]) if last[i, label] == k}
        if forced:
            return iter([most] if forced == {most} else [])
        return iter(sorted(range(most + 1), key=lambda n: abs(n - target[k])))

    if not open_from(0):
        return None
    stack = [choices(0)] if combos else []
    while stack:
        k = len(stack) - 1
        put(k, -taken[k])
        for n in stack[-1]:
            if next(steps, None) is None:
                raise _Undecided
            work.charge(step)
            put(k, n)
            if state(k + 1) not in failed and open_from(k + 1):
                break
            put(k, -n)
        else:
            failed.add(state(k))
            stack.pop()
            continue
        if k + 1 == len(combos):
            return {combo: n for combo, n in zip(combos, taken, strict=True) if n}
        stack.append(choices(k + 1))
    return None


def _alive(
    need: Sequence[Mapping[str, int]], combos: list[Combination], work: _Work
) -> list[Combination]:
    """The combinations some split could use. A pair of labels that no split can give one
    Persona, given both attributes' counts, rules out every combination holding it; dropping
    those can rule out more pairs, so it repeats until none drops."""
    pairs = list(itertools.combinations(range(len(need)), 2))
    while True:
        dead: set[tuple[int, int, str, str]] = set()
        for i, j in pairs:
            cells = dict.fromkeys(((c[i], c[j]) for c in combos), 0)
            work.charge(2 * len(combos) + len(cells) * (len(need[i]) + len(need[j])))
            for a, b in cells:
                supply, demand = dict(need[i]), dict(need[j])
                supply[a] -= 1
                demand[b] -= 1
                if not _ships(supply, demand, cells, 0, work):
                    dead.add((i, j, a, b))
        alive = [c for c in combos if not any((i, j, c[i], c[j]) in dead for i, j in pairs)]
        if len(alive) == len(combos):
            return alive
        combos = alive


def _rake(combos: Sequence[Combination], need: Sequence[Mapping[str, int]]) -> list[float]:
    """Counts as close to independent as the rules allow: each combination starts at the
    product of its labels' counts, then is scaled until every label's total meets its count."""
    weight = [float(math.prod(need[i][label] for i, label in enumerate(c))) for c in combos]
    for _ in range(RAKE_ROUNDS):
        for i, wanted in enumerate(need):
            total = dict.fromkeys(wanted, 0.0)
            for combo, w in zip(combos, weight, strict=True):
                total[combo[i]] += w
            weight = [
                w * wanted[c[i]] / total[c[i]] if total[c[i]] else 0.0
                for c, w in zip(combos, weight, strict=True)
            ]
    return weight


def _ships[S, D](
    supply: Mapping[S, int],
    demand: Mapping[D, int],
    reach: Mapping[tuple[S, D], int],
    k: int,
    work: _Work,
) -> bool:
    """Whether one attribute's counts can pair off exactly with another's, using only label
    pairs that a combination from k on still holds: a max flow by augmenting paths."""
    room = {b: n for b, n in demand.items() if n}
    sent: dict[tuple[S, D], int] = {}
    for a, owed in supply.items():
        while owed:
            via: dict[D, S] = {}
            back: dict[S, D] = {}
            queue, seen, ends = [a], {a}, list[D]()
            for x in queue:
                for y in room:
                    if y in via or reach.get((x, y), -1) < k:
                        continue
                    via[y] = x
                    if room[y]:
                        ends.append(y)
                        break
                    for (x2, y2), n in sent.items():
                        if y2 == y and n and x2 not in seen:
                            seen.add(x2)
                            back[x2] = y
                            queue.append(x2)
                if ends:
                    break
            work.charge(2 * (len(queue) * len(room) + len(via) * len(sent)) + 8)
            if not ends:
                return False
            end = ends[0]
            amount, hops, y = min(owed, room[end]), list[tuple[S, D, int]](), end
            while True:
                x = via[y]
                hops.append((x, y, 1))
                if x == a:
                    break
                y = back[x]
                hops.append((x, y, -1))
                amount = min(amount, sent[x, y])
            for x, y, sign in hops:
                sent[x, y] = sent.get((x, y), 0) + sign * amount
            room[end] -= amount
            owed -= amount
    return True


DRAFT_TOKENS = (450, 600)
"""Estimated tokens in and out of the one draft call."""


def draft_messages(sentence: str) -> list[ChatCompletionMessageParam]:
    ask = (
        f"Draft an Audience for this description: {sentence}\n\n"
        "List the 5 to 8 attributes that matter most for these people. Use these names where"
        " they fit: age, gender, region, income (labels low, middle, high), education (labels"
        " ISCED 0-2, ISCED 3-4, ISCED 5+), lean (labels left, centre, right, no stated lean),"
        " openness."
        " Add other attributes, such as occupation, when they matter. Give each attribute 2 to"
        " 6 labels, each with its percentage share; the shares of one attribute add up to 100."
        " Add a combination rule only for label pairs that cannot or almost never occur"
        " together, such as a student on a high income.\n\n"
        'Reply as JSON: {"name": "short-kebab-name", "description": "2 or 3 sentences on who'
        ' these people are", "top": "the attribute that matters most", "attributes":'
        ' {"attribute": {"label": percent}}, "rules": [{"when": {"attribute": "label"},'
        ' "then": {"attribute": ["allowed label", "..."]}}]}'
    )
    return [
        {
            "role": "system",
            "content": "You draft Audience files for a survey simulator. Reply with JSON only.",
        },
        {"role": "user", "content": ask},
    ]


def parse_draft(reply: Any) -> str:
    """The Audience file text for a draft reply; raises ValueError when it would not draw."""
    if not isinstance(reply, dict):
        raise ValueError(f"expected a JSON object, got {reply!r}")
    draft = cast(dict[str, Any], reply)
    front: dict[str, Any] = {
        "name": str(draft["name"]),
        "top": str(draft["top"]),
        "attributes": draft["attributes"],
    }
    if draft.get("rules"):
        front["rules"] = draft["rules"]
    text = (
        "---\n"
        + yaml.safe_dump(front, sort_keys=False, allow_unicode=True)
        + "---\n\n"
        + str(draft.get("description") or "").strip()
        + "\n"
    )
    parse_audience(text)
    return text


def draft_params(sentence: str, out: Path, model: ModelRef) -> dict[str, Any]:
    return {"sentence": sentence, "out": str(out.resolve()), "model": str(model)}


def draft_result(db: sqlite3.Connection, run: "Run") -> str | Missing | None:
    """The drafted file text, MISSING when the model gave no valid draft, None before a reply."""
    row = db.execute(
        "SELECT status, content FROM calls WHERE run_id = ? AND status IN ('ok', 'missing')"
        " ORDER BY id DESC LIMIT 1",
        (run.id,),
    ).fetchone()
    if row is None:
        return None
    if row["status"] == "missing":
        return MISSING
    return parse_draft(json.loads(strip_fences(row["content"])))


def _draft_bytes(run: "Run", text: str) -> bytes:
    note = f'\nDrafted from "{run.params["sentence"]}". Check the spreads and rules, then draw.\n'
    return (text + note).encode()


def _draft_paths(run: "Run") -> Iterator[Path]:
    out = Path(run.params["out"])
    yield out
    for n in itertools.count(2):
        yield out.with_name(f"{out.stem}-{n}{out.suffix}")


def drafted_file(run: "Run", text: str) -> Path | None:
    """The file holding this draft: -o, or the sibling it went to because -o held another file."""
    data = _draft_bytes(run, text)
    for path in _draft_paths(run):
        if not path.exists():
            return None
        if path.is_file() and path.read_bytes() == data:
            return path


def _write_draft(run: "Run", text: str) -> None:
    """Creates the file only if absent, so a file that appeared after the draft began, even
    across a pause, stays untouched; a file already holding this draft counts as written."""
    data = _draft_bytes(run, text)
    for path in _draft_paths(run):
        try:
            with path.open("xb") as f:
                f.write(data)
            return
        except FileExistsError:
            if path.is_file() and path.read_bytes() == data:
                return


def draft_verdict(db: sqlite3.Connection, run: "Run") -> str | None:
    result = draft_result(db, run)
    if isinstance(result, Missing):
        return f"no draft: the Report model gave no valid Audience in {ATTEMPTS} tries"
    out = run.params["out"]
    if isinstance(result, str) and (written := drafted_file(run, result)) and str(written) != out:
        return f"{out} appeared after the draft began, so the draft is in {written}"
    return None


def draft_estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    if draft_result(db, run) is not None:
        return {}
    ref = ModelRef.parse(run.params["model"])
    return {ref.engine: ref.model.cost(*DRAFT_TOKENS)}


async def draft_work(caller: Caller, run: "Run", progress: "OnProgress") -> None:
    progress(0, 1)
    text = draft_result(caller.db, run)
    if text is None:
        ref = ModelRef.parse(run.params["model"])
        messages = draft_messages(run.params["sentence"])
        text = await caller.call_json(
            run.id, "draft", ref, messages, parse_draft, tokens_out=DRAFT_TOKENS[1]
        )
    if isinstance(text, str):
        _write_draft(run, text)
    progress(1, 1)
