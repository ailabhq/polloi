from collections import Counter
from dataclasses import replace

import pytest

from polloi.report import diffusion_report, header
from polloi.seed import Event
from polloi.sim import readout as R
from polloi.sim.forum_checks import ForumChecks, Round, fallback_line, lines, percent
from polloi.sim.simulate import Simulation, Track

SIM = Simulation(
    "c1",
    "Close Main Street?",
    "Brookfield.",
    (Event("Traffic study", 4, "Gazette", "News."),),
    4,
    3,
    (),
    7,
)
FLAT = R.Banded(0.0, 0.2, (0.0,) * 3)


def readout(checks: ForumChecks | None, families: dict[str, R.Group] | None = None) -> R.Readout:
    group = R.Group(FLAT, R.Banded(1.0, 0.1, (1.0,) * 3), R.Banded(1.0, 0.1, (1.0,) * 3), (None,))
    tracks = (Track(1, 1), Track(4, 1, 0, 4))
    return R.Readout(SIM, 20, group, families or {}, {}, (240, 240), tracks, checks)


def slots(fell: int, recorded: bool = True) -> ForumChecks:
    """100 newest and random slots in rounds 3 and 4, `fell` of them fallbacks, after a round 2
    in which every newest and random slot fell back."""
    kept = 100 - fell
    late = {
        "newest": kept // 2,
        "random": kept - kept // 2,
        "fallback:newest": fell // 2,
        "fallback:random": fell - fell // 2,
        "fallback:replies_to_you": 50,
    }
    half = {k: v // 2 for k, v in late.items()}
    rest = {k: v - v // 2 for k, v in late.items()}
    by_round = {
        1: Counter[str](),
        2: Counter({"fallback:newest": 60, "fallback:random": 60}),
        3: Counter(half),
        4: Counter(rest),
    }
    return ForumChecks({r: Round(5, 5, c, None, 1.0) for r, c in by_round.items()}, recorded)


@pytest.mark.parametrize(("fell", "fires"), [(0, False), (25, False), (26, True), (90, True)])
def test_the_fallback_callout_fires_past_a_quarter_of_newest_and_random_slots_from_round_3(
    fell: int, fires: bool
) -> None:
    got = readout(slots(fell))
    raised = [c for c in diffusion_report.callouts(got) if c.startswith("**Feed fallbacks above")]
    assert bool(raised) is fires
    assert (header.FALLBACK_FLAG in diffusion_report.flags(got)) is fires
    gaps = [g for g in diffusion_report.check_gaps(got) if "fell back" in g]
    assert bool(gaps) is fires
    if fires:
        assert f"{fell}% of newest and random feed slots" in raised[0]
    line = fallback_line(slots(fell))
    assert line.startswith(
        f"Feed fallbacks: {fell}% of newest and random slots fell back to a random post from"
        f" round 3 on ({fell} in 100 slots; newest "
    )
    assert "); rounds 2 to 4: 100%, " in line
    assert line.endswith("; replies-to-you slots that fell back 100%")


def test_a_share_just_past_the_limit_never_prints_as_the_limit() -> None:
    assert percent(25, 100) == "25%"
    assert percent(251, 1000) == "25.1%"
    assert percent(2501, 10000) == "25.01%"
    assert percent(249, 1000) == "24.9%"
    assert percent(38, 100) == "38%"


def test_a_run_stored_before_fallback_kinds_says_not_recorded_and_raises_no_callout() -> None:
    got = readout(slots(90, recorded=False))
    assert lines(slots(90, recorded=False))[1] == (
        "Feed fallbacks: not recorded, as this run was stored before polloi kept a fallback slot"
        " apart from a random one"
    )
    assert diffusion_report.callouts(got) == []
    assert diffusion_report.flags(got) == []
    assert diffusion_report.check_gaps(got) == [
        "Feed fallbacks: not recorded, as this run was stored before polloi kept a fallback slot"
        " apart from a random one."
    ]


def family(spread: float) -> R.Group:
    return R.Group(FLAT, FLAT, R.Banded(spread, 0.1, (spread,) * 3), (None,))


def test_families_disagree_when_one_converged_and_another_polarised() -> None:
    split = readout(None, {"gemma4": family(1.4), "gpt-oss": family(0.6), "deepseek": family(1.0)})
    assert R.disagreement(split, "spread") == (["gpt-oss"], ["gemma4"])
    assert R.disagreement(split) is None
    assert (
        "Families disagree: gpt-oss converged; gemma4 polarised; each beyond its own band"
        in R.lines(split)
    )
    (callout,) = diffusion_report.callouts(split)
    assert callout.startswith(
        "**Families disagree on spread.** gpt-oss 0.60 ± 0.10 converged; gemma4 1.40 ± 0.10"
        " polarised; each beyond its own band."
    )
    assert diffusion_report.flags(split) == [header.DIFFUSION_FLAG]
    assert diffusion_report.check_gaps(split) == [
        "Families disagree on spread, so the overall spread averages over a split. See By family."
    ]

    held = readout(None, {"gemma4": family(1.4), "gpt-oss": family(1.0), "deepseek": family(1.05)})
    assert R.disagreement(held, "spread") is None
    assert diffusion_report.callouts(held) == [] and diffusion_report.flags(held) == []


def test_no_check_changes_a_verdict_word_or_the_headline() -> None:
    plain = readout(None)
    failing = replace(
        readout(slots(90)),
        families={"gemma4": family(1.4), "gpt-oss": family(0.6)},
    )
    assert diffusion_report.headline(failing) == diffusion_report.headline(plain)
    assert R.lines(failing)[:4] == R.lines(plain)[:4]
