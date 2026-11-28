import asyncio
import itertools
import json
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_cli import SlowOllama
from test_engines import FakeOllama

from polloi import cli, runs
from polloi.inputs import InputError
from polloi.panels import audience as audience_module
from polloi.panels.audience import AudienceError, draw_niche, parse_audience
from polloi.panels.cards import CORE, allocate
from polloi.store import open_db

EXAMPLE = Path(__file__).parent.parent / "examples" / "audiences" / "cycling-commuters.md"
STRICT = """---
top: occupation
attributes:
  occupation: {student: 30, worker: 60, retired: 10}
  income: {low: 40, middle: 40, high: 20}
  age: {18-24: 35, 25-64: 50, 65+: 15}
rules:
  - when: {occupation: student}
    then: {income: low}
  - when: {occupation: retired}
    then: {age: 65+}
---
"""


def shares(values: list[str]) -> dict[str, float]:
    return {label: 100 * k / len(values) for label, k in Counter(values).items()}


def test_no_draw_breaks_a_rule_over_10000_draws() -> None:
    audience = parse_audience(STRICT)
    cards = draw_niche(audience, 10_000, seed=1)
    for card in cards:
        values = {name: attr.value for name, attr in card.attrs.items()}
        assert not any(rule.broken_by(values) for rule in audience.rules), values


def test_one_seed_gives_identical_cards() -> None:
    audience = parse_audience(EXAMPLE.read_text())
    assert draw_niche(audience, 300, seed=7) == draw_niche(audience, 300, seed=7)
    assert draw_niche(audience, 300, seed=7) != draw_niche(audience, 300, seed=8)


@pytest.mark.parametrize("text", [EXAMPLE.read_text(), STRICT])
def test_spreads_land_within_3_points_over_10000_draws(text: str) -> None:
    audience = parse_audience(text)
    cards = draw_niche(audience, 10_000, seed=3)
    for name, spread in audience.drawn_spreads().items():
        got = shares([card.attrs[name].value for card in cards])
        total = sum(spread.values())
        for label, weight in spread.items():
            assert got.get(label, 0) == pytest.approx(100 * weight / total, abs=3), (name, label)


def test_every_core_attribute_is_on_an_audience_card() -> None:
    card = draw_niche(parse_audience(STRICT), 1, seed=1)[0]
    assert set(card.core) == set(CORE)
    assert {name for name, attr in card.core.items() if attr.provenance == "imputed"} == (
        set(CORE) - {"income", "age"}
    )
    assert card.activity.provenance == "imputed"
    assert card.core["income"].provenance == "derived"
    assert card.extra["occupation"].provenance == "derived"


def aud(attributes: str, rules: str) -> str:
    return f"---\nattributes:\n{attributes}\nrules:\n{rules}\n---\n"


CHAIN = aud(
    "  occupation: {student: 20, worker: 80}\n  age: {'18-24': 20, '25+': 80}\n"
    "  income: {low: 20, high: 80}\n  edu: {lo: 20, hi: 80}",
    "  - {when: {occupation: student}, then: {age: '18-24'}}\n"
    "  - {when: {age: '18-24'}, then: {income: low}}\n"
    "  - {when: {income: low}, then: {edu: lo}}",
)
TIGHT = aud(
    "  occupation: {student: 10, worker: 90}\n  age: {'18-24': 10, '25+': 90}\n"
    "  income: {low: 10, high: 90}",
    "  - {when: {occupation: student}, then: {age: '18-24'}}\n"
    "  - {when: {occupation: student}, then: {income: low}}",
)
BIKERS = aud(
    "  age: {18-24: 10, 25-34: 25, 35-44: 25, 45-54: 20, 55-64: 15, 65+: 5}\n"
    "  region: {London: 20, South East: 15, North West: 12, East of England: 10, Scotland: 8,"
    " Yorkshire: 8, West Midlands: 7, South West: 7, East Midlands: 6, Wales: 4, North East: 3}\n"
    "  income: {low: 25, middle: 45, high: 30}\n"
    "  occupation: {professional: 30, managerial: 15, trades: 10, sales: 15, student: 10,"
    " retired: 5, unemployed: 5, other: 10}",
    "  - {when: {occupation: student}, then: {income: [low, middle]}}\n"
    "  - {when: {occupation: retired}, then: {age: [55-64, 65+]}}\n"
    "  - {when: {age: 65+}, then: {occupation: [retired, other]}}",
)
MIN = aud(
    "  age: {18-24: 14, 25-34: 22, 35-44: 20, 45-54: 17, 55-64: 15, 65+: 12}\n"
    "  education: {ISCED 0-2: 12, ISCED 3-4: 40, ISCED 5-6: 38, ISCED 7-8: 10}\n"
    "  occupation: {student: 9, office worker: 30, trades: 12, healthcare: 10, teaching: 7,"
    " retail: 10, retired: 12, unemployed: 4, homemaker: 3, other: 3}\n"
    "  tenure: {own outright: 30, mortgage: 30, private rent: 25, social rent: 15}",
    "  - {when: {occupation: student}, then: {age: [18-24, 25-34]}}\n"
    "  - {when: {age: 18-24}, then: {tenure: [private rent, social rent, mortgage]}}\n"
    "  - {when: {occupation: [healthcare, teaching]},"
    " then: {education: [ISCED 3-4, ISCED 5-6, ISCED 7-8]}}",
)
HAND = aud(
    "  age: {18-24: 14, 25-34: 22, 35-44: 20, 45-54: 17, 55-64: 15, 65+: 12}\n"
    "  income: {low: 25, lower-middle: 25, middle: 25, upper-middle: 15, high: 10}\n"
    "  education: {ISCED 0-2: 12, ISCED 3-4: 40, ISCED 5-6: 38, ISCED 7-8: 10}\n"
    "  occupation: {student: 9, office worker: 30, trades: 12, healthcare: 10, teaching: 7,"
    " retail: 10, retired: 12, unemployed: 4, homemaker: 3, other: 3}\n"
    "  region: {London: 15, South East: 14, North West: 11, Midlands: 16, North East: 12,"
    " South West: 9, East: 9, Scotland: 8, Wales: 6}\n"
    "  tenure: {own outright: 30, mortgage: 30, private rent: 25, social rent: 15}",
    "  - {when: {occupation: student}, then: {age: [18-24, 25-34]}}\n"
    "  - {when: {occupation: retired}, then: {age: [55-64, 65+]}}\n"
    "  - {when: {occupation: student}, then: {income: [low, lower-middle]}}\n"
    "  - {when: {age: 18-24}, then: {tenure: [private rent, social rent, mortgage]}}\n"
    "  - {when: {occupation: [healthcare, teaching]},"
    " then: {education: [ISCED 3-4, ISCED 5-6, ISCED 7-8]}}",
)
LONDON = HAND.replace(
    "\n---",
    "\n  - {when: {region: London}, then: {tenure: [mortgage, private rent, social rent]}}\n---",
)
NURSES = aud(
    "  age: {18-24: 8, 25-34: 28, 35-44: 24, 45-54: 22, 55-64: 15, 65+: 3}\n"
    "  role: {student nurse: 8, healthcare assistant: 20, staff nurse: 38, senior nurse: 14,"
    " advanced practitioner: 6, matron: 3, community nurse: 8, agency nurse: 3}\n"
    "  band: {band 3-4: 22, band 5: 36, band 6: 22, band 7: 13, band 8a: 5, band 8b+: 2}\n"
    "  years: {under 2: 8, 2-5: 28, 6-10: 22, 11-20: 24, over 20: 18}\n"
    "  employer: {NHS acute: 55, NHS community: 18, private hospital: 10, care home: 12,"
    " agency: 5}",
    "  - {when: {age: 18-24}, then: {role: student nurse}}\n"
    "  - {when: {years: under 2}, then: {age: 18-24}}\n"
    "  - {when: {role: student nurse},"
    " then: {band: band 3-4, employer: [NHS acute, NHS community]}}\n"
    "  - {when: {band: band 3-4, employer: [NHS acute, NHS community]},"
    " then: {role: [student nurse, healthcare assistant]}}\n"
    "  - {when: {band: [band 8a, band 8b+]},"
    " then: {role: [matron, advanced practitioner, senior nurse]}}\n"
    "  - {when: {role: student nurse}, then: {age: [18-24, 25-34]}}\n"
    "  - {when: {age: 18-24}, then: {years: [under 2, 2-5]}}\n"
    "  - {when: {years: under 2}, then: {band: [band 3-4, band 5]}}\n"
    "  - {when: {role: agency nurse}, then: {employer: agency}}\n"
    "  - {when: {role: healthcare assistant, employer: [NHS acute, NHS community]},"
    " then: {band: band 3-4}}",
)
CYCLE = aud(
    "  age: {18-24: 14, 25-34: 22, 35-44: 20, 45-54: 17, 55-64: 15, 65+: 12}\n"
    "  income: {low: 25, lower-middle: 25, middle: 25, upper-middle: 15, high: 10}\n"
    "  education: {ISCED 0-2: 12, ISCED 3-4: 40, ISCED 5-6: 38, ISCED 7-8: 10}\n"
    "  occupation: {student: 9, office worker: 30, trades: 12, healthcare: 10, teaching: 7,"
    " retail: 10, retired: 12, unemployed: 4, homemaker: 3, other: 3}\n"
    "  region: {London: 15, South East: 14, North West: 11, Midlands: 16, North East: 12,"
    " South West: 9, East: 9, Scotland: 8, Wales: 6}\n"
    "  tenure: {own outright: 30, mortgage: 30, private rent: 25, social rent: 15}",
    "  - {when: {occupation: student}, then: {age: [18-24, 25-34]}}\n"
    "  - {when: {occupation: retired}, then: {age: [55-64, 65+]}}\n"
    "  - {when: {age: 18-24}, then: {tenure: [private rent, social rent, mortgage]}}\n"
    "  - {when: {occupation: [healthcare, teaching]},"
    " then: {education: [ISCED 3-4, ISCED 5-6, ISCED 7-8]}}\n"
    "  - {when: {occupation: student}, then: {age: 18-24}}\n"
    "  - {when: {age: 18-24}, then: {tenure: private rent}}\n"
    "  - {when: {tenure: private rent}, then: {income: [low, lower-middle]}}\n"
    "  - {when: {income: [low, lower-middle]}, then: {occupation: [office worker, trades,"
    " healthcare, teaching, retail, retired, unemployed, homemaker, other]}}",
)
CYCLE_RULES = [
    "when occupation student then age 18-24",
    "when age 18-24 then tenure private rent",
    "when tenure private rent then income low or lower-middle",
    "when income low or lower-middle then occupation healthcare or homemaker or office worker"
    " or other or retail or retired or teaching or trades or unemployed",
]
NURSES_CYCLE = aud(
    "  age: {18-24: 10, 25-34: 26, 35-44: 24, 45-54: 22, 55-64: 15, 65+: 3}\n"
    "  gender: {woman: 88, man: 10, non-binary: 1, prefer not to say: 1}\n"
    "  region: {London: 16, South East: 14, North West: 12, Midlands: 17,"
    " North East and Yorkshire: 13, South West: 9, East: 8, Scotland: 7, Wales: 4}\n"
    "  role: {student nurse: 8, healthcare assistant: 20, staff nurse: 38, senior nurse: 14,"
    " advanced practitioner: 6, matron: 3, community nurse: 8, agency nurse: 3}\n"
    "  band: {band 3-4: 22, band 5: 36, band 6: 22, band 7: 13, band 8a: 5, band 8b+: 2}\n"
    "  years: {under 2: 14, 2-5: 22, 6-10: 22, 11-20: 24, over 20: 18}\n"
    "  shift: {days: 40, nights: 15, rotating: 35, on call: 10}\n"
    "  employer: {NHS acute: 55, NHS community: 18, private hospital: 10, care home: 12,"
    " agency: 5}\n"
    "  education: {none or GCSE: 12, diploma: 20, degree: 50, masters: 15, doctorate: 3}\n"
    "  commute: {car: 52, bus: 18, rail: 12, walk: 10, cycle: 8}",
    "  - {when: {role: student nurse}, then: {age: [18-24, 25-34]}}\n"
    "  - {when: {age: 18-24}, then: {years: [under 2, 2-5]}}\n"
    "  - {when: {years: under 2}, then: {band: [band 3-4, band 5]}}\n"
    "  - {when: {role: [advanced practitioner, matron]},"
    " then: {band: [band 7, band 8a, band 8b+], education: [masters, doctorate]}}\n"
    "  - {when: {role: agency nurse}, then: {employer: agency}}\n"
    "  - {when: {role: healthcare assistant, employer: [NHS acute, NHS community]},"
    " then: {band: band 3-4}}\n"
    "  - {when: {region: London, band: [band 3-4, band 5]},"
    " then: {commute: [bus, rail, walk, cycle]}}\n"
    "  - {when: {role: student nurse}, then: {age: 18-24}}\n"
    "  - {when: {age: 18-24}, then: {years: under 2}}\n"
    "  - {when: {years: under 2}, then: {role: healthcare assistant}}",
)
NURSES_CYCLE_RULES = [
    "when role student nurse then age 18-24",
    "when age 18-24 then years under 2",
    "when years under 2 then role healthcare assistant",
]
LOOP = ("pet", "diet", "sport", "music", "car", "phone", "drink", "hobby")
LOOP_RULES = [
    *(f"when {a} keen then {b} keen" for a, b in itertools.pairwise(LOOP)),
    "when hobby keen then pet cool or unsure",
]
LOOP_CYCLE = aud(
    "\n".join(f"  {name}: {{keen: 20, cool: 60, unsure: 20}}" for name in LOOP),
    "\n".join(
        f"  - {{when: {{{a}: keen}}, then: {{{b}: {label}}}}}"
        for a, b, label in [
            *((a, b, "keen") for a, b in itertools.pairwise(LOOP)),
            ("hobby", "pet", "[cool, unsure]"),
        ]
    ),
)
SQUEEZE = aud(
    "  q0: {q0v0: 18, q0v1: 57, q0v2: 42}\n"
    "  q1: {q1v0: 20, q1v1: 5, q1v2: 21}\n"
    "  q2: {q2v0: 34, q2v1: 19, q2v2: 47, q2v3: 56, q2v4: 41, q2v5: 20}",
    "  - {when: {q1: [q1v2]}, then: {q1: [q1v2, q1v0]}}\n"
    "  - {when: {q0: [q0v2]}, then: {q1: [q1v0, q1v1]}}\n"
    "  - {when: {q2: [q2v2, q2v1, q2v3]}, then: {q0: [q0v0, q0v1]}}\n"
    "  - {when: {q0: [q0v0], q1: [q1v2, q1v1, q1v0]}, then: {q2: [q2v4, q2v2, q2v3]}}\n"
    "  - {when: {q1: [q1v0]}, then: {q2: [q2v1, q2v0, q2v2, q2v3]}}",
)
"""Each q0v2 Persona takes q2v0 or q1v1: at 2,000 that is 314 + 217 = 531 against 718."""
SQUEEZE_RULES = [
    "when q0 q0v2 then q1 q1v0 or q1v1",
    "when q2 q2v1 or q2v2 or q2v3 then q0 q0v0 or q0v1",
    "when q1 q1v0 then q2 q2v0 or q2v1 or q2v2 or q2v3",
]
FILLERS = [f"f{i}" for i in range(8)]
SQUEEZE_PADDED = aud(
    "\n".join(
        f"  {name}: {{{', '.join(f'{name}v{j}: {10 + j}' for j in range(6))}}}" for name in FILLERS
    )
    + "\n"
    + SQUEEZE.split("attributes:\n", 1)[1].split("\nrules:", 1)[0],
    "\n".join(
        f"  - {{when: {{{a}: {a}v0}}, then: {{{b}: [{', '.join(f'{b}v{j}' for j in range(5))}]}}}}"
        for a, b in itertools.pairwise([*FILLERS, "q2"])
    )
    + "\n"
    + SQUEEZE.split("rules:\n", 1)[1].rsplit("\n---", 1)[0],
)
"""SQUEEZE tied by a chain of rules to eight more attributes of six labels each."""
MOD7 = aud(
    "  a: {a0: 109, a1: 308, a2: 175, a3: 85, a4: 98, a5: 283, a6: 942}\n"
    "  b: {b0: 82, b1: 161, b2: 378, b3: 231, b4: 149, b5: 306, b6: 693}\n"
    "  c: {c0: 642, c1: 77, c2: 183, c3: 321, c4: 520, c5: 138, c6: 119}",
    "\n".join(
        f"  - {{when: {{a: a{i}, b: b{j}}}, then: {{c: c{(i + j) % 7}}}}}"
        for i, j in itertools.product(range(7), repeat=2)
    ),
)
"""Every Persona's c is (a + b) mod 7, so over any Panel the label numbers of a plus those of b,
less those of c, sum to a multiple of 7. These counts leave 1 over, so no Panel exists, though
every check of one Persona, a pair, or a label's room passes."""
WIDE = aud(
    "\n".join(f"  e{n}: {{a: 1, b: 1}}" for n in range(24)),
    "\n".join(
        f"  - {{when: {{{', '.join(f'e{(k + n) % 24}: a' for n in range(7))}}},"
        f" then: {{e{(k + 7) % 24}: [a, b]}}}}"
        for k in range(54)
    ),
)
"""24 attributes tied by 54 rules that never bind, so mixing the drawn Panel is most of the work."""


@pytest.mark.parametrize(
    ("text", "size"),
    [
        (CHAIN, 200),
        (TIGHT, 500),
        (BIKERS, 20),
        (BIKERS, 1000),
        (STRICT, 7),
        (MIN, 150),
        (MIN, 500),
        (LONDON, 40),
        (LONDON, 2000),
        (NURSES, 200),
        (WIDE, 2000),
    ],
)
def test_rules_hold_and_every_share_is_dealt_exactly(text: str, size: int) -> None:
    audience = parse_audience(text)
    cards = draw_niche(audience, size, seed=1)
    for card in cards:
        values = {name: attr.value for name, attr in card.attrs.items()}
        assert not any(rule.broken_by(values) for rule in audience.rules), values
    for name, spread in audience.drawn_spreads().items():
        dealt = Counter(card.attrs[name].value for card in cards)
        assert dealt == Counter(allocate(spread, size)), name


def test_the_seed_changes_the_label_combinations_that_rules_tie() -> None:
    audience = parse_audience(EXAMPLE.read_text())
    tied = [
        Counter((card.attrs["age"].value, card.attrs["occupation"].value) for card in cards)
        for cards in (draw_niche(audience, 200, seed=1), draw_niche(audience, 200, seed=2))
    ]
    assert tied[0] != tied[1]


def test_rules_invent_no_relationship_between_attributes_they_only_link() -> None:
    audience = parse_audience(HAND)
    ranks = {
        name: {label: k for k, label in enumerate(audience.spreads[name])}
        for name in ("age", "income")
    }
    correlations = [
        statistics.correlation(
            *(
                [ranks[name][card.attrs[name].value] for card in draw_niche(audience, 20, seed)]
                for name in ("age", "income")
            ),
            method="ranked",
        )
        for seed in range(1, 21)
    ]
    assert abs(statistics.mean(correlations)) < 0.3


def test_counts_round_by_largest_remainder_with_no_floor_of_one() -> None:
    region = parse_audience(BIKERS).spreads["region"]
    assert list(allocate(region, 20).values()) == [4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1]
    assert allocate({"most": 99, "rare": 1}, 20) == {"most": 20, "rare": 0}


@pytest.mark.parametrize(
    ("text", "named"),
    [
        (
            aud(
                "  occupation: {student: 10, worker: 90}\n  income: {low: 50, high: 50}\n"
                "  age: {young: 50, old: 50}",
                "  - {when: {occupation: student}, then: {income: low}}\n"
                "  - {when: {occupation: student}, then: {income: high}}\n"
                "  - {when: {age: old}, then: {occupation: worker}}",
            ),
            ["occupation student then income low", "occupation student then income high"],
        ),
        (
            aud(
                "  occupation: {student: 50, worker: 50}\n  income: {low: 10, high: 90}",
                "  - {when: {occupation: student}, then: {income: low}}",
            ),
            ["occupation student then income low"],
        ),
    ],
)
def test_rules_the_shares_cannot_meet_are_refused_by_name(text: str, named: list[str]) -> None:
    with pytest.raises(AudienceError) as refused:
        draw_niche(parse_audience(text), 200, seed=1)
    assert all(rule in str(refused.value) for rule in named)
    assert "age" not in str(refused.value)


@pytest.mark.parametrize(
    ("text", "size", "named"),
    [
        (CYCLE, 200, CYCLE_RULES),
        (
            CYCLE.replace(
                "\n---",
                "\n  - {when: {region: London}, then: {tenure: [mortgage, private rent, social rent]}}"
                "\n---",
            ),
            200,
            CYCLE_RULES,
        ),
        (NURSES_CYCLE, 200, NURSES_CYCLE_RULES),
        (NURSES_CYCLE, 2000, NURSES_CYCLE_RULES),
        (LOOP_CYCLE, 2000, LOOP_RULES),
        *((SQUEEZE, size, SQUEEZE_RULES) for size in (200, 1999, 2000)),
        (SQUEEZE_PADDED, 2000, SQUEEZE_RULES),
    ],
)
def test_a_conflict_among_many_attributes_is_named_within_5_seconds(
    text: str, size: int, named: list[str]
) -> None:
    start = time.perf_counter()
    with pytest.raises(AudienceError) as refused:
        draw_niche(parse_audience(text), size, seed=1)
    took = time.perf_counter() - start
    claim, listed = str(refused.value).split(": ", 1)
    assert claim.startswith(f"no Panel of {size} keeps")
    assert claim.endswith("under these rules together"), "each named rule is shown needed"
    assert listed.split("; ") == named
    assert took < 5


def test_a_conflict_no_check_proves_is_refused_once_the_work_budget_runs_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done: list[int] = []
    refused: list[int] = []
    charge = audience_module._Work.charge  # pyright: ignore[reportPrivateUsage]

    def counted(work: Any, units: int) -> None:
        try:
            charge(work, units)
        except audience_module._Spent:  # pyright: ignore[reportPrivateUsage]
            if work.within is None:
                refused.append(units)
            raise
        if work.within is None:
            done.append(units)

    monkeypatch.setattr(audience_module._Work, "charge", counted)  # pyright: ignore[reportPrivateUsage]
    start = time.process_time()
    with pytest.raises(AudienceError, match="Another --seed may draw it, though a draw this hard"):
        draw_niche(parse_audience(MOD7), 2000, seed=1)
    took = time.process_time() - start
    assert refused, "the budget ran out"
    assert sum(done) <= audience_module.WORK < sum(done) + refused[0]
    assert took < 5


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("attributes: {}\n", "front matter"),
        ("---\nattributes: {age: {18-24: 1}}\ndataset: ess\n---\n", "unknown"),
        ("---\nattributes: {age: {18-24: 0}}\n---\n", "above 0"),
        ("---\nattributes: {age: {18-24: 1.0e+308, 25+: 1}}\n---\n", "at most"),
        (f"---\nattributes: {{age: {{18-24: {10**400}, 25+: 1}}}}\n---\n", "at most"),
        ("---\nattributes: {age: {18-24: 1.0e+308, 25+: 1.0e+308}}\n---\n", "at most"),
        ("---\nattributes: {age: {18-24: .nan}}\n---\n", "at most"),
        ("---\nattributes: {activity: {busy: 1}}\n---\n", "activity labels"),
        (
            "---\nattributes: {age: {young: 1}}\nrules: [{when: {age: old}, then: {age: young}}]\n---\n",
            "not in its spread",
        ),
        ("---\nattributes: {age: &a {old: 1}, sex: *a}\n---\n", "cannot use YAML aliases such as"),
        (
            "---\nattributes: " + "[" * 2000 + "]" * 2000 + "\n---\n",
            "nests more than 100 levels deep",
        ),
    ],
)
def test_bad_audience_files_are_refused(text: str, error: str) -> None:
    with pytest.raises(InputError, match=error):
        parse_audience(text)


def sized(attributes: int = 1, labels: int = 2, rules: int = 0, named: int = 2) -> str:
    """An Audience with this many attributes, labels in the first, rules, and attributes
    named in each rule."""
    spreads = [
        f"  a{n}: {{{', '.join(f'l{i}: 1' for i in range(labels if n == 0 else 2))}}}"
        for n in range(max(attributes, named))
    ]
    rule = f"  - {{when: {{a0: l0}}, then: {{{', '.join(f'a{n}: l1' for n in range(1, named))}}}}}"
    return aud("\n".join(spreads), "\n".join([rule] * rules) or "  []")


def padded(size: int) -> str:
    text = sized()
    return text + "x" * (size - len(text) - 1) + "\n"


def nested(levels: int, style: str, inner: str) -> str:
    """An Audience whose name nests mappings and lists in this style, this many levels deep
    counting the top mapping, with this innermost value."""
    wrappers = levels - 1 - (inner != "x")
    if style == "flow":
        value = " " + "[" * wrappers + inner + "]" * wrappers
    else:
        entry = "k:" if style == "block map" else "-"
        value = "".join(f"\n{'  ' * n}{entry}" for n in range(1, wrappers + 1))
        value += f"\n{'  ' * (wrappers + 1)}{inner}"
    return sized().replace("---\n", f"---\nname:{value}\n", 1)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (padded(65_536), None),
        (padded(65_537), "Audience file is 65,537 bytes; the most an Audience file may be"),
        (sized(attributes=24), None),
        (
            sized(attributes=25),
            "Audience has 25 attributes; the most a niche Audience may have is 24",
        ),
        (sized(labels=40), None),
        (sized(labels=41), "Audience attribute a0 has 41 labels; the most one attribute may have"),
        (sized(rules=100), None),
        (sized(rules=101), "Audience has 101 rules; the most a niche Audience may have is 100"),
        (sized(rules=1, named=8), None),
        (sized(rules=1, named=9), "Audience rule 1 names 9 attributes in its when and then; the"),
    ],
)
def test_an_audience_past_a_size_limit_is_refused_at_parse_naming_it(
    text: str, error: str | None
) -> None:
    if error is None:
        parse_audience(text)
    else:
        with pytest.raises(AudienceError, match=error):
            parse_audience(text)


@pytest.mark.parametrize("style", ["flow", "block map", "block list"])
@pytest.mark.parametrize("inner", ["x", "[]", "{}"])
@pytest.mark.parametrize("levels", [100, 101])
def test_front_matter_may_nest_100_mappings_and_lists_whatever_the_innermost_holds(
    levels: int, inner: str, style: str
) -> None:
    text = nested(levels, style, inner)
    if levels == 100:
        parse_audience(text)
    else:
        with pytest.raises(
            InputError,
            match="the front matter nests more than 100 levels deep; the most an Audience file",
        ):
            parse_audience(text)


def test_panel_draw_exits_2_with_one_line_naming_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    path = tmp_path / "wide.md"
    path.write_text(sized(attributes=31))
    assert cli.main(["panel", "draw", "p", "--audience", str(path), "--size", "2000"]) == 2
    assert capsys.readouterr().err == (
        "polloi: Audience has 31 attributes; the most a niche Audience may have is 24\n"
    )


def test_panel_draw_says_which_attributes_shares_it_rescaled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    path = tmp_path / "shares.md"
    path.write_text(
        "---\nattributes:\n  region: {London: 34, Elsewhere: 66}\n"
        "  income: {low: 1, high: 3}\n  age: {18-24: 40, 65+: 50}\n---\n"
    )
    assert cli.main(["panel", "draw", "p", "--audience", str(path), "--size", "40"]) == 0
    notices = [x for x in capsys.readouterr().out.splitlines() if x.startswith("Shares")]
    assert notices == [
        "Shares rescaled to 100%, as they do not sum to 100: income (sum 4), age (sum 90)"
    ]

    path.write_text("---\nattributes:\n  region: {London: 34.5, Elsewhere: 65.5}\n---\n")
    assert cli.main(["panel", "draw", "q", "--audience", str(path), "--size", "40"]) == 0
    assert "Shares" not in capsys.readouterr().out


def test_an_attribute_given_twice_is_refused_naming_the_file_and_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    path = tmp_path / "twice.md"
    spreads = "\n".join(f"  a{n}: {{x: 1, y: 1}}" for n in range(24))
    path.write_text(aud(f"{spreads}\n  a3: {{x: 1, y: 9}}", "  []"))
    assert cli.main(["panel", "draw", "p", "--audience", str(path), "--size", "10"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"polloi: {path}:27: ") and "'a3'" in err
    assert err.count("\n") == 1


def test_a_yaml_error_is_one_line_naming_the_file_and_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    path = tmp_path / "unclosed.md"
    path.write_text("---\nname: x\nattributes:\n  age: {old: 1\n  sex: {m: 1}\n---\n")
    assert cli.main(["panel", "draw", "p", "--audience", str(path), "--size", "10"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"polloi: {path}:5: the front matter is not valid YAML")
    assert err.count("\n") == 1


@pytest.mark.parametrize("size", [65_536, 65_537])
def test_a_crlf_file_is_measured_in_the_bytes_it_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], size: int
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    text = sized().replace("\n", "\r\n")
    path = tmp_path / "crlf.md"
    path.write_bytes((text + "x" * (size - len(text) - 2) + "\r\n").encode())
    assert path.stat().st_size == size
    code = cli.main(["panel", "draw", "p", "--audience", str(path), "--size", "10"])
    if size == 65_536:
        assert code == 0
    else:
        assert code == 2
        assert capsys.readouterr().err == (
            "polloi: Audience file is 65,537 bytes; the most an Audience file may be is 65,536"
            " (64 KiB)\n"
        )


def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    real_sleep = asyncio.sleep

    async def instant(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", instant)


DRAFT = {
    "name": "uk-bike-commuters",
    "description": "UK adults who ride to work.",
    "top": "region",
    "attributes": {
        "age": {"18-34": 45, "35-54": 40, "55+": 15},
        "region": {"London": 40, "elsewhere": 60},
        "occupation": {"student": 10, "employed": 85, "retired": 5},
    },
    "rules": [{"when": {"occupation": "retired"}, "then": {"age": ["55+"]}}],
}


def test_draft_makes_one_call_and_writes_a_file_that_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    fake = FakeOllama({"deepseek-v4-pro:cloud": [json.dumps(DRAFT)]})
    out = tmp_path / "draft.md"

    assert (
        cli.main(
            ["audience", "draft", "UK adults who commute by bike", "-o", str(out)], fake.transport
        )
        == 0
    )

    assert len(fake.chats) == 1
    db = open_db(tmp_path / "home")
    assert db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 1
    assert "Wrote Audience draft" in capsys.readouterr().out
    audience = parse_audience(out.read_text())
    assert audience.top == "region"
    assert len(draw_niche(audience, 50, seed=1)) == 50

    assert cli.main(["audience", "draft", "anything", "-o", str(out)], fake.transport) == 2
    assert len(fake.chats) == 1


def test_a_draft_holds_its_run_and_pauses_on_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("POLLOI_HOME", str(home))
    out = tmp_path / "draft.md"
    SlowOllama.chatting.clear()
    SlowOllama.release.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowOllama)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (home / "config.toml").write_text(
        f'[engines.ollama-cloud]\nbase_url = "http://127.0.0.1:{server.server_port}/v1"\n'
    )
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from polloi.cli import main; sys.exit(main())",
                *["audience", "draft", "UK adults who commute by bike", "-o", str(out)],
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert SlowOllama.chatting.wait(30), "the draft never reached its call"
        (run_id,) = open_db(home).execute("SELECT id FROM runs").fetchone()
        assert cli.main(["resume", run_id], FakeOllama().transport) == 2
        assert f"running in process {child.pid}" in capsys.readouterr().err
        child.send_signal(signal.SIGTERM)
        assert child.wait(30) == 128 + signal.SIGTERM
    finally:
        SlowOllama.release.set()
        server.shutdown()
    assert runs.load(open_db(home), run_id).state == runs.RunState.PAUSED
    assert not out.exists()

    fake = FakeOllama({"deepseek-v4-pro:cloud": [json.dumps(DRAFT)]})
    assert cli.main(["resume", run_id], fake.transport) == 0
    assert runs.load(open_db(home), run_id).state == runs.RunState.DONE
    assert parse_audience(out.read_text()).top == "region"


def test_panel_draw_refuses_a_taken_name_and_a_second_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    draw = ["panel", "draw", "p", "--audience", str(EXAMPLE), "--size", "20", "--seed", "7"]
    assert cli.main(draw) == 0
    assert (
        "Saved Panel p · 20 Personas · Audience cycling-commuters.md · seed 7"
        in capsys.readouterr().out
    )
    before = open_db(tmp_path).execute("SELECT card FROM personas ORDER BY persona").fetchall()

    assert cli.main([*draw[:-2], "--seed", "8"]) == 2
    assert "pick a new name" in capsys.readouterr().err
    after = open_db(tmp_path).execute("SELECT card FROM personas ORDER BY persona").fetchall()
    assert [tuple(r) for r in after] == [tuple(r) for r in before]

    records = str(EXAMPLE.parent.parent / "records" / "interviews.csv")
    assert cli.main(["panel", "draw", "q", "--audience", str(EXAMPLE), "--records", records]) == 2
    assert "a Panel takes one source" in capsys.readouterr().err


def statuses(home: Path) -> list[str]:
    return [r[0] for r in open_db(home).execute("SELECT status FROM calls ORDER BY id")]


def test_a_draft_reply_with_a_huge_share_is_an_invalid_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    no_backoff(monkeypatch)
    huge = json.dumps(DRAFT).replace('"London": 40', '"London": 1e308')
    assert "1e308" in huge
    fake = FakeOllama({"deepseek-v4-pro:cloud": [huge, json.dumps(DRAFT)]})
    out = tmp_path / "draft.md"
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], fake.transport) == 0
    assert statuses(tmp_path / "home") == ["invalid", "ok"]
    assert len(draw_niche(parse_audience(out.read_text()), 10, seed=1)) == 10


def test_a_file_that_appears_mid_draft_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    out = tmp_path / "draft.md"
    fake = FakeOllama({"deepseek-v4-pro:cloud": [json.dumps(DRAFT)]})

    def user_saves_first(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/chat/completions"):
            out.write_text("my own notes")
        return fake.handle(request)

    transport = httpx2.MockTransport(user_saves_first)
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], transport) == 2
    assert out.read_text() == "my own notes"
    sibling = tmp_path / "draft-2.md"
    assert str(sibling) in capsys.readouterr().out
    assert parse_audience(sibling.read_text()).top == "region"


def test_a_file_that_appears_while_a_draft_is_paused_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("POLLOI_HOME", str(home))
    no_backoff(monkeypatch)
    out = tmp_path / "draft.md"
    down = FakeOllama({"deepseek-v4-pro:cloud": [503, 503, 503]})
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], down.transport) == 4
    (run_id,) = open_db(home).execute("SELECT id FROM runs").fetchone()
    out.write_text("my own notes")

    up = FakeOllama({"deepseek-v4-pro:cloud": [json.dumps(DRAFT)]})
    capsys.readouterr()
    assert cli.main(["resume", run_id], up.transport) == 2
    assert out.read_text() == "my own notes"
    assert parse_audience((tmp_path / "draft-2.md").read_text()).top == "region"
    err = capsys.readouterr().err
    assert f"{out} appeared after the draft began and is untouched" in err
    assert "during the draft" not in err


def test_a_draft_into_a_missing_folder_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    fake = FakeOllama({"deepseek-v4-pro:cloud": [json.dumps(DRAFT)]})
    out = tmp_path / "missing" / "draft.md"
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], fake.transport) == 2
    assert fake.chats == []
