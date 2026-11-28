import math
import random
import re
from collections.abc import Mapping

import pytest

from polloi.engines import ModelRef
from polloi.seed import Event
from polloi.sim.readout import (
    NO_BAND,
    Banded,
    Group,
    Readout,
    Stances,
    band,
    compute,
    disagreement,
    lines,
    spread_word,
    welch_band,
)
from polloi.sim.replicates import plan
from polloi.sim.simulate import Simulation

MODELS = tuple(
    ModelRef.parse(m)
    for m in ("ollama-cloud:gemma4", "ollama-cloud:gpt-oss:20b", "ollama-cloud:deepseek-v4.1-flash")
)
STUDY = Event("Traffic study", 3, "Brookfield Gazette", "The study says 6 minutes more.")


def sim(replicates: int, events: tuple[Event, ...] = (STUDY,), rounds: int = 4) -> Simulation:
    return Simulation("p", "Close it?", "Brookfield.", events, rounds, replicates, MODELS, 1)


def computed(
    s: Simulation, family: Mapping[int, str], stances: Mapping[int, Stances], solos: int = 0
) -> Readout:
    """The readout of a run that stored the Controls and Solos `polloi simulate` plans."""
    return compute(s, family, stances, plan(s, solos))


@pytest.mark.parametrize(
    ("values", "by_hand", "rounded"),
    [
        ([1.0, 3.0], 12.706 * math.sqrt(2) / math.sqrt(2), 12.706),
        ([1.0, 2.0, 3.0], 4.303 * 1 / math.sqrt(3), 2.4843),
        ([float(v) for v in range(1, 11)], 2.262 * math.sqrt(82.5 / 9) / math.sqrt(10), 2.1657),
        ([0.0, 1.0] * 20, 2.023 * math.sqrt(10 / 39) / math.sqrt(40), 0.16197),
    ],
    ids=["R=2", "R=3", "R=10", "R=40"],
)
def test_the_band_is_t_975_times_the_standard_error(
    values: list[float], by_hand: float, rounded: float
) -> None:
    """t(0.975, R-1) from a printed table, 12.706, 4.303, 2.262, and 2.023 for 1, 2, 9, and 39
    degrees of freedom, times the SD worked out by hand, over √R."""
    assert band(values) == pytest.approx(by_hand, abs=1e-9)
    assert band(values) == pytest.approx(rounded, abs=1e-4)


def test_one_replicate_has_no_band_and_says_so() -> None:
    assert band([0.7]) is None
    one = {1: {1: {1: 5.0, 2: 5.0}, 4: {1: 4.0, 2: 3.0}}, 2: {4: {1: 5.0, 2: 5.0}}}
    text = lines(computed(sim(1), {1: "gemma4", 2: "gemma4"}, one))
    assert f"Direction: no clear change, -1.5 simulated stance points, {NO_BAND};" in text[1]
    assert "0 of 1 moved for, 1 of 1 moved against" in text[1]
    assert (
        f"Traffic study (round 3): no clear effect, -1.5 against its Control, {NO_BAND}"
        in (text[4])
    )


def test_one_replicate_and_one_control_are_counted_in_the_singular() -> None:
    one = {1: {1: {1: 5.0, 2: 5.0}, 4: {1: 4.0, 2: 3.0}}, 2: {4: {1: 5.0, 2: 5.0}}}
    text = lines(computed(sim(1), {1: "gemma4", 2: "gemma4"}, one))
    assert text[0].startswith("Readout · 1 Replicate · 1 Control · 2 Personas · ")
    assert text[4].endswith("; 0 of 1 Replicate above its Control, 1 of 1 below")


@pytest.mark.parametrize(
    ("replicates", "t"),
    [(51, 2.008559112), (101, 1.983971518), (1001, 1.962339081)],
)
def test_the_band_past_the_t_table_uses_t_for_its_degrees_of_freedom(
    replicates: int, t: float
) -> None:
    """P8 stored runs of any size. t(0.975, R-1) is scipy's t.ppf(0.975, R-1)."""
    values = [0.0, 1.0] * (replicates // 2) + [0.5]
    sd = math.sqrt(sum((v - 0.5) ** 2 for v in values) / (replicates - 1))
    assert band(values) == pytest.approx(t * sd / math.sqrt(replicates), rel=1e-8)


def test_spread_weighs_families_equally_in_both_sds() -> None:
    """Four gemma4 Personas narrow from 4, 6, 4, 6 to all 5, and two gpt-oss Personas hold 0
    and 10. Each Persona weighs 1 / (2 families × its family's Personas): 1/8 or 1/4."""
    family = {1: "gemma4", 2: "gemma4", 3: "gemma4", 4: "gemma4", 5: "gpt-oss", 6: "gpt-oss"}
    first = {1: 4.0, 2: 6.0, 3: 4.0, 4: 6.0, 5: 0.0, 6: 10.0}
    last = {1: 5.0, 2: 5.0, 3: 5.0, 4: 5.0, 5: 0.0, 6: 10.0}
    spread = computed(sim(1, events=()), family, {1: {1: first, 4: last}}).overall.spread
    by_hand = math.sqrt(4 / 8 * 0**2 + 2 / 4 * 5**2) / math.sqrt(4 / 8 * 1**2 + 2 / 4 * 5**2)
    assert spread is not None and spread.mean == pytest.approx(by_hand, abs=1e-12)


def verdicts(direction: Banded, spread: Banded, effect: Banded) -> list[str]:
    s = sim(3)
    group = Group(direction, None, spread, (effect,))
    return lines(Readout(s, 20, group, {}, {}, (0, 0), tuple(plan(s, 0))))


def printed(line: str) -> tuple[float, float]:
    match = re.search(r"(-?[\d.]+) ± ([\d.]+)", line)
    assert match, line
    return float(match[1]), float(match[2])


@pytest.mark.parametrize(
    ("mean", "half", "ratio", "ratio_half"),
    [(-0.536, 0.478, 0.954, 0.0455), (0.449, 0.4486, 1.0451, 0.045), (-0.25, 0.25, 0.95, 0.05)],
    ids=["README gpt-oss", "beyond by 0.0004", "on the edge"],
)
def test_printed_values_sit_where_their_verdict_says(
    mean: float, half: float, ratio: float, ratio_half: float
) -> None:
    text = verdicts(
        Banded(mean, half, (mean,) * 3),
        Banded(ratio, ratio_half, (ratio,) * 3),
        Banded(mean, half, (mean,) * 3),
    )
    shown, band_shown = printed(text[1])
    assert (abs(shown) > band_shown) == ("toward" in text[1]), text[1]
    shown, band_shown = printed(text[4])
    assert (abs(shown) > band_shown) == (": moved," in text[4]), text[4]
    shown, band_shown = printed(text[2])
    word = (
        "converged" if shown + band_shown < 1 else "polarised" if shown - band_shown > 1 else "held"
    )
    assert f"Spread: {word}, " in text[2], text[2]


def test_a_value_that_rounds_to_zero_prints_without_a_sign() -> None:
    text = verdicts(
        Banded(-0.029, 0.4, (-0.029,) * 3),
        Banded(1.0, 0.1, (1.0,) * 3),
        Banded(-0.04, 0.3, (-0.04,) * 3),
    )
    assert "Direction: no clear change, 0.0 ± 0.4 " in text[1]
    assert ": no clear effect, 0.0 ± 0.3 against" in text[4]


@pytest.mark.parametrize(
    ("ratio", "half", "word"),
    [
        (0.75, 0.125, "converged"),
        (0.75, 0.25, "held"),
        (1.25, 0.25, "held"),
        (1.5, 0.25, "polarised"),
        (0.5, None, "held"),
    ],
    ids=["ratio+band<1", "ratio+band=1", "ratio-band=1", "ratio-band>1", "no band"],
)
def test_spread_verdicts_turn_only_past_their_edges(
    ratio: float, half: float | None, word: str
) -> None:
    assert spread_word(Banded(ratio, half, (ratio,))) == word


HELD_AT_1 = "held, ratio 1.00 ± 0.00 of round 1 (3 Replicates); 0 of 3 narrowed, 0 of 3 widened"


@pytest.mark.parametrize(
    ("ratio", "half", "line"),
    [
        (1.0000000000000002, 0.0, HELD_AT_1),
        (0.9999999999999997, 0.0, HELD_AT_1),
        (
            2.1400005,
            1.1399999999999995,
            "held, ratio 2.14 ± 1.14 of round 1 (3 Replicates); 0 of 3 narrowed, 3 of 3 widened",
        ),
    ],
    ids=["a hair over 1", "a hair under 1", "g-23af4b"],
)
def test_float_noise_at_a_spread_edge_turns_no_verdict_or_count(
    ratio: float, half: float, line: str
) -> None:
    """Identical Replicates whose ratio is 1 but for float noise hold. A ratio and band that
    print as 2.14 ± 1.14 reach exactly 1 and hold, though their floats sit past it."""
    flat = Banded(0.0, 0.1, (0.0,) * 3)
    assert verdicts(flat, Banded(ratio, half, (ratio,) * 3), flat)[2] == f"Spread: {line}"


def test_the_readout_reads_the_same_whichever_personas_hold_which_stances() -> None:
    """A run's seed decides which Persona holds which Stance, and nothing fixes the order its
    rows come in. Every Persona here drops 2 by the last round, so spread holds at exactly 1."""
    family = {p: ("gemma4", "gpt-oss", "deepseek")[p % 3] for p in range(1, 21)}

    def stances(key: int) -> dict[int, dict[int, dict[int, float]]]:
        rng = random.Random(key)
        starts = [3.0 + p % 5 for p in range(20)]
        rng.shuffle(starts)
        order = list(family)
        rng.shuffle(order)
        start = dict(zip(order, starts, strict=True))
        out = {r: {1: start, 4: {p: s - 2 for p, s in start.items()}} for r in (1, 2, 3)}
        return out | {r + 3: {4: start} for r in (1, 2, 3)}

    readouts = {tuple(lines(computed(sim(3), family, stances(key)))) for key in range(40)}
    assert len(readouts) == 1, readouts
    (text,) = readouts
    assert text[2] == f"Spread: {HELD_AT_1}"


def test_no_clear_change_gives_both_counts() -> None:
    finals = [0.5, -0.5, 0.2]
    stances = {
        r: {1: {1: 5.0, 2: 5.0}, 4: {1: 5.0 + d, 2: 5.0 + d}} for r, d in enumerate(finals, 1)
    }
    for control in (4, 5, 6):
        stances[control] = {4: {1: 5.0, 2: 5.0}}
    text = lines(computed(sim(3), {1: "gemma4", 2: "gemma4"}, stances))
    assert text[1].startswith("Direction: no clear change, +0.1 ± ")
    assert text[1].endswith("(3 Replicates); 2 of 3 moved for, 1 of 3 moved against")
    assert text[4].endswith("; 2 of 3 Replicates above their Control, 1 of 3 below")


def replicates(
    family_shift: dict[str, list[float]], family: dict[int, str]
) -> dict[int, dict[int, dict[int, float]]]:
    """Three Replicates whose Personas shift by their family's value in that Replicate."""
    stances: dict[int, dict[int, dict[int, float]]] = {}
    for r in range(3):
        start = {p: 5.0 + p % 2 for p in family}
        end = {p: start[p] + family_shift[f][r] for p, f in family.items()}
        stances[r + 1] = {1: start, 4: end}
        stances[r + 4] = {4: start}
    return stances


FAMILIES = {1: "gemma4", 2: "gemma4", 3: "gpt-oss", 4: "gpt-oss", 5: "deepseek", 6: "deepseek"}


def test_families_disagree_only_when_two_move_opposite_ways_each_beyond_its_band() -> None:
    apart = {"gemma4": [2.0, 2.2, 1.8], "gpt-oss": [-2.0, -1.9, -2.1], "deepseek": [0.0] * 3}
    readout = computed(sim(3), FAMILIES, replicates(apart, FAMILIES))
    assert disagreement(readout) == (["gemma4"], ["gpt-oss"])
    assert "Families disagree: gemma4 toward for; gpt-oss toward against" in "\n".join(
        lines(readout)
    )

    noisy = {**apart, "gpt-oss": [-2.0, 1.0, -2.1]}
    assert disagreement(computed(sim(3), FAMILIES, replicates(noisy, FAMILIES))) is None
    same = {**apart, "gpt-oss": [2.0, 1.9, 2.1]}
    assert disagreement(computed(sim(3), FAMILIES, replicates(same, FAMILIES))) is None


def test_the_headline_weighs_families_equally() -> None:
    family = {1: "gemma4", 2: "gpt-oss", 3: "gpt-oss", 4: "gpt-oss"}
    stances = {1: {1: {p: 5.0 for p in family}, 4: {1: 9.0, 2: 5.0, 3: 5.0, 4: 5.0}}}
    stances[2] = {4: stances[1][1]}
    direction = computed(sim(1), family, stances).overall.direction
    assert direction is not None and direction.mean == 2.0


def test_a_persona_without_a_round_one_stance_leaves_every_count_of_its_replicate() -> None:
    family = {1: "gemma4", 2: "gemma4", 3: "gemma4"}
    stances = {
        1: {1: {1: 5.0, 2: 5.0}, 2: {1: 6.0, 2: 6.0, 3: 0.0}, 3: {1: 6.0, 3: 0.0}, 4: {1: 6.0}},
        2: {3: {1: 5.0, 2: 5.0, 3: 0.0}, 4: {1: 5.0, 2: 5.0, 3: 0.0}},
    }
    readout = computed(sim(1), family, stances)
    by_round = readout.values[1, ""]
    assert [by_round[r].personas for r in range(1, 5)] == [2, 2, 1, 1]
    assert by_round[2].direction == 1.0 and by_round[4].direction == 1.0
    control = readout.values[2, ""]
    assert [control[r].personas for r in (3, 4)] == [2, 2]
    assert readout.stances_ok == (2 + 2 + 1 + 1 + 2 + 2, 3 * 4 + 3 * 2)


def test_a_missing_later_stance_leaves_that_round_only() -> None:
    family = {1: "gemma4", 2: "gemma4"}
    stances = {
        1: {1: {1: 5.0, 2: 7.0}, 2: {1: 6.0}, 3: {1: 6.0, 2: 9.0}, 4: {1: 6.0, 2: 9.0}},
        2: {3: {1: 5.0, 2: 7.0}, 4: {1: 5.0, 2: 7.0}},
    }
    readout = computed(sim(1), family, stances)
    by_round = readout.values[1, ""]
    assert by_round[2].personas == 1 and by_round[2].direction == 1.0
    assert by_round[4].personas == 2 and by_round[4].direction == 1.5
    effect = readout.overall.effects[0]
    assert effect is not None and effect.mean == 1.5
    assert readout.stances_ok == (7 + 4, 8 + 4)


def test_an_event_effect_averages_the_gap_to_its_control_over_rounds_k_to_the_end() -> None:
    family = {1: "gemma4"}
    stances = {
        1: {1: {1: 5.0}, 2: {1: 5.0}, 3: {1: 3.0}, 4: {1: 4.0}},
        2: {3: {1: 5.0}, 4: {1: 6.0}},
    }
    effect = computed(sim(1), family, stances).overall.effects[0]
    assert effect is not None and effect.mean == ((3 - 5) + (4 - 6)) / 2


@pytest.mark.parametrize(
    ("replicates", "solos", "by_hand"),
    [
        ([1.0, 2.0, 3.0], [0.0, 0.0, 1.0, 1.0], 3.182 * math.sqrt(1 / 3 + 1 / 12)),
        ([0.0, 2.0], [0.0, 1.0, 2.0], 12.706 * math.sqrt(1 + 1 / 3)),
    ],
    ids=["df 3", "df 32/19 rounds down to 1"],
)
def test_the_forum_band_is_t_975_at_welchs_df_times_the_two_sample_standard_error(
    replicates: list[float], solos: list[float], by_hand: float
) -> None:
    """Welch's df by hand: (5/12)² / ((1/3)²/2 + (1/12)²/3) = 3, and (4/3)² / (1²/1 + (1/3)²/2)
    = 32/19. t(0.975, 3) = 3.182 and t(0.975, 1) = 12.706 from a printed table."""
    assert welch_band(replicates, solos) == pytest.approx(by_hand, abs=1e-9)
    assert welch_band(replicates, solos[:1]) is None


def solo_run(
    shifts: list[float], solo_shifts: list[float]
) -> dict[int, dict[int, dict[int, float]]]:
    """Replicates from 5 and Solos from 4, each Persona shifting by its track's value by round 4;
    Controls hold."""
    stances: dict[int, dict[int, dict[int, float]]] = {}
    for r, shift in enumerate(shifts, 1):
        stances[r] = {1: {1: 5.0, 2: 5.0}, 4: {1: 5.0 + shift, 2: 5.0 + shift}}
        stances[r + len(shifts)] = {3: {1: 5.0, 2: 5.0}, 4: {1: 5.0, 2: 5.0}}
    for s, shift in enumerate(solo_shifts, 2 * len(shifts) + 1):
        stances[s] = {
            1: {1: 4.0, 2: 4.0},
            **{r: {1: 4.0 + shift, 2: 4.0 + shift} for r in (2, 3, 4)},
        }
    return stances


def test_the_forum_effect_is_the_replicates_minus_the_solos_each_from_its_own_round_1() -> None:
    family = {1: "gemma4", 2: "gemma4"}
    readout = computed(sim(3), family, solo_run([1.0, 1.2, 0.8], [0.0, 0.1, -0.1]), solos=3)
    forum = readout.overall.forum
    assert forum is not None and forum.mean == pytest.approx(1.0)
    assert forum.solos == pytest.approx((0.0, 0.1, -0.1))
    text = lines(readout)
    assert text[0].startswith("Readout · 3 Replicates · 3 Controls · 3 Solos · 2 Personas · ")
    assert text[5] == (
        "Forum effect: moved toward for, +1.0 ± 0.6 simulated stance points;"
        " 3 Replicates minus 3 Solos"
    )
    assert readout.stances_ok == (3 * 4 + 3 * 4 + 3 * 8, 2 * (3 * 4 + 3 * 2 + 3 * 4))


def test_a_forum_effect_within_its_band_is_no_clear_effect_and_one_solo_gives_no_band() -> None:
    family = {1: "gemma4", 2: "gemma4"}
    unclear = lines(computed(sim(3), family, solo_run([1.0, -1.0, 0.5], [0.0, 0.2, 0.1]), solos=3))
    assert unclear[5].startswith("Forum effect: no clear effect, ")
    one = lines(computed(sim(3), family, solo_run([1.0, 1.2, 0.8], [0.0]), solos=1))
    assert one[5] == (
        "Forum effect: no clear effect, +1.0 simulated stance points, no band (1 Solo);"
        " 3 Replicates minus 1 Solo"
    )
