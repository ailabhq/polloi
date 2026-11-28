"""The scorecard's Multi-outcome and Numeric sections, and the yes/no scorecard `main` printed."""

import sqlite3
from datetime import date
from pathlib import Path

import pytest
from fixtures.seed_forecasts import DEEPSEEK, GEMMA, GPT, add, rendered

from polloi import forecast
from polloi.forecast import Outcome, Reference, SharesReference
from polloi.store import open_db

TODAY = date(2026, 11, 17)
TEAMS = ("Lions", "Tigers", "Bears")
RANGES = ("Under 10", "10 to 20", "20 to 30", "Over 30")


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path / "store")


def section(card: forecast.Scorecard, title: str) -> forecast.Section:
    [found] = [s for s in card.sections if s.title == title]
    return found


def scores(s: forecast.Section) -> dict[str, tuple[int, float | None, float | None]]:
    return {x.name: (x.forecasts, x.brier, x.panel) for x in s.scores}


def buckets(s: forecast.Section) -> list[tuple[int, float | None, float | None]]:
    return [(b.forecasts, b.mean, b.came_true) for b in s.buckets]


def test_each_type_gets_its_scorer_table_beat_line_and_one_vs_rest_calibration(
    db: sqlite3.Connection,
) -> None:
    """Lions/Tigers/Bears Panel's view 40/40/20, gemma4 50/30/20, gpt-oss 30/50/20, Reference
    60/20/20, Lions won: ½ Brier 0.28, 0.19, 0.39, 0.12, uniform 1/3. Red/Blue 80/20, Blue won:
    0.64, uniform 0.25. Ranges 10/20/30/40 against a uniform Reference, 20 to 30 won: RPS
    0.26/3 for the Panel's view and 0.125 for the Reference and uniform."""
    add(
        db,
        {GEMMA: [(50, 30, 20)], GPT: [(30, 50, 20)]},
        options=TEAMS,
        outcome="Lions",
        reference=SharesReference((0.6, 0.2, 0.2), "bookmaker"),
    )
    add(db, {GEMMA: [(80, 20)]}, options=("Red", "Blue"), outcome="Blue")
    add(
        db,
        {GEMMA: [(10, 20, 30, 40)]},
        options=RANGES,
        ordered=True,
        outcome="20 to 30",
        reference=SharesReference((0.25,) * 4, "market"),
    )
    card = forecast.scorecard(db, TODAY)
    multi, numeric = card.sections
    assert (multi.title, numeric.title) == ("Multi-outcome", "Numeric")
    assert scores(multi) == {
        "Panel's view": (2, pytest.approx(0.46), pytest.approx(0.46)),
        "gemma4": (2, pytest.approx(0.415), pytest.approx(0.46)),
        "gpt-oss": (1, pytest.approx(0.39), pytest.approx(0.28)),
        "Reference": (1, pytest.approx(0.12), pytest.approx(0.28)),
        "uniform": (2, pytest.approx((1 / 3 + 0.25) / 2), pytest.approx(0.46)),
    }
    assert multi.beat == (0, 1)
    assert buckets(multi) == [
        (0, None, None),
        (2, pytest.approx(0.2), 0.5),
        (2, pytest.approx(0.4), 0.5),
        (0, None, None),
        (1, pytest.approx(0.8), 0.0),
    ]
    rps = pytest.approx(0.26 / 3)
    assert scores(numeric) == {
        "Panel's view": (1, rps, rps),
        "gemma4": (1, rps, rps),
        "Reference": (1, pytest.approx(0.125), rps),
        "uniform": (1, pytest.approx(0.125), rps),
    }
    assert numeric.beat == (1, 1)
    assert buckets(numeric) == [
        (1, pytest.approx(0.1), 0.0),
        (2, pytest.approx(0.25), 0.5),
        (1, pytest.approx(0.4), 0.0),
        (0, None, None),
        (0, None, None),
    ]
    text = rendered(card)
    assert "| uniform | 2 | 0.292 | 0.460 |" in text
    assert "| Reference | 1 | 0.125 | 0.087 |" in text
    assert "| 20 to 40% | 2 | 25% | 50% |" in text


def test_counts_cover_every_type_and_only_unscorable_forecasts_stay_not_scored(
    db: sqlite3.Connection,
) -> None:
    add(db, {GEMMA: [70]}, outcome=Outcome.YES)
    add(db, {GEMMA: [(50, 30, 20)]}, options=TEAMS, outcome="Tigers")
    add(db, {GEMMA: [(50, 30, 20)]}, options=TEAMS, outcome=Outcome.VOID)
    add(db, {GEMMA: [None]}, options=TEAMS, outcome="Bears", text="Unanswered?")
    add(db, {GEMMA: [(10, 20, 30, 40)]}, options=RANGES, ordered=True)
    card = forecast.scorecard(db, TODAY)
    text = rendered(card)
    for line in (
        "- Scored: 2\n",
        "- Void: 1\n",
        "- Awaiting outcome: 1, of them 0 overdue\n",
        "- Resolved, not scored: 1\n",
    ):
        assert line in text
    assert "**Unanswered?** asked 2026-11-17" in text.split("### Resolved, not scored")[1]
    assert [len(s.scored) for s in card.sections] == [1, 0]
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## Counts",
        "## Brier",
        "## Calibration",
        "## Forecasts",
        "## Re-asked",
        "## Multi-outcome",
        "## Numeric",
    ]
    assert text.endswith("### Forecasts\n\nNone scored yet.\n")


def test_a_type_with_no_forecast_has_no_section(db: sqlite3.Connection) -> None:
    add(db, {GEMMA: [(50, 30, 20)]}, options=TEAMS, outcome="Lions")
    card = forecast.scorecard(db, TODAY)
    assert [s.title for s in card.sections] == ["Multi-outcome"]
    assert "Numeric" not in rendered(card)


def test_a_scored_typed_forecast_is_listed_with_its_score_panels_view_and_reference(
    db: sqlite3.Connection,
) -> None:
    run = add(
        db,
        {GEMMA: [(10, 20, 30, 40)]},
        options=RANGES,
        ordered=True,
        outcome="Over 30",
        reference=SharesReference((0.4, 0.3, 0.2, 0.1), "market"),
    )
    text = rendered(forecast.scorecard(db, TODAY))
    assert f"run {run}. Outcome Over 30, RPS {(0.01 + 0.09 + 0.36) / 3:.3f}." in text
    assert (
        "Panel's view Under 10 10% · 10 to 20 20% · 20 to 30 30% · Over 30 40%."
        " Reference Under 10 40% · 10 to 20 30% · 20 to 30 20% · Over 30 10% (market)."
    ) in text


def test_option_text_with_markup_reaches_the_scorecard_as_text(db: sqlite3.Connection) -> None:
    marked = ("<b>Lions & co</b>", "Tigers")
    scored = add(
        db,
        {GEMMA: [(60, 40)]},
        options=marked,
        outcome=marked[0],
        reference=SharesReference((0.5, 0.5), "book"),
        text="Scored?",
    )
    add(db, {GEMMA: [(30, 70)]}, options=marked, reask=scored, text="Scored?")
    add(db, {GEMMA: [None]}, options=marked, outcome=marked[0], text="Unanswered?")
    text = rendered(forecast.scorecard(db, TODAY))
    assert "<b>" not in text and "Lions & co" not in text
    shown = "&lt;b>Lions &amp; co&lt;/b>"
    assert f"Outcome {shown}, Brier" in text
    assert f"Panel's view {shown} 60% · Tigers 40%. Reference {shown} 50% · Tigers 50%" in text
    assert f"Tigers 70% · {shown} 30% on 2026-11-17" in text
    assert f"Outcome {shown}. no valid Estimates." in text


def test_a_reasked_typed_question_shows_each_runs_chances(db: sqlite3.Connection) -> None:
    first = add(db, {GEMMA: [(50, 30, 20)]}, options=TEAMS)
    add(db, {GEMMA: [(20, 30, 50)]}, options=TEAMS, reask=first)
    text = rendered(forecast.scorecard(db, TODAY))
    assert "Lions 50% · Tigers 30% · Bears 20% on 2026-11-17" in text
    assert "Bears 50% · Tigers 30% · Lions 20% on 2026-11-17" in text


MAIN_YES_NO = """\
# Forecast scorecard

Rebuilt from the store on 2026-11-17. The score is Brier: 0 is perfect, and always answering 50% \
scores 0.25. Each question counts once, by its first run; void and Experts Panel Forecasts are \
never scored.

## Counts

- Scored: 3
- Void: 1
- Awaiting outcome: 1, of them 1 overdue
  - Overdue since 2026-11-01: Will D? (run RUN3)
- Resolved, not scored: 1
- Re-asked: 1

## Brier

| scorer | Forecasts | Brier | Panel's view on the same Forecasts |
| --- | ---: | ---: | ---: |
| Panel's view | 3 | 0.278 | 0.278 |
| deepseek | 2 | 0.531 | 0.372 |
| gemma4 | 2 | 0.090 | 0.154 |
| gpt-oss | 2 | 0.365 | 0.372 |
| Reference | 1 | 0.360 | 0.218 |

Panel's view beat Reference on 1 of 1.

## Calibration

| Panel's view | Forecasts | mean probability | came true |
| --- | ---: | ---: | ---: |
| 0 to 20% | 0 | - | - |
| 20 to 40% | 1 | 30% | 0% |
| 40 to 60% | 1 | 53% | 100% |
| 60 to 80% | 1 | 73% | 0% |
| 80 to 100% | 0 | - | - |

## Forecasts

- **Will E?** asked 2026-11-17, run RUN5. Outcome no, Brier 0.090.
  Panel's view 30% · gemma4 30%. Reference none.
  Models: gemma4:31b@seeded.
- **Will A?** asked 2026-11-17, run RUN0. Outcome yes, Brier 0.218.
  Panel's view 53% · deepseek 20% · gemma4 70% · gpt-oss 70%. Reference 40% (Kalshi).
  Models: gemma4:31b@seeded, gpt-oss:20b@seeded, deepseek-v4.1-flash@seeded.
- **Will *F*?** asked 2026-11-17, run RUN4. Outcome no, Brier 0.526.
  Panel's view 73% · deepseek 65% · gpt-oss 80%. Reference none.
  Models: gpt-oss:20b@seeded, deepseek-v4.1-flash@seeded.

### Resolved, not scored

- **Will C?** asked 2026-11-17, run RUN2. Outcome no. no valid Estimates.

## Re-asked

- **Will E?** 30% on 2026-11-17 (run RUN5) → 55% on 2026-11-17 (run RUN6), moved +25 points. \
Outcome no.
"""


def test_a_yes_no_only_store_prints_the_scorecard_main_printed(db: sqlite3.Connection) -> None:
    """MAIN_YES_NO is an earlier render of this store, run ids replaced in order, with two
    later changes: the yes/no figure is the mean of the family medians, so Will A?
    goes from 70% to 53%, and the scorecard calls it the Panel's view, never the headline."""
    first = add(db, {GEMMA: [30]}, text="Will E?")
    again = add(db, {GEMMA: [55]}, reask=first, text="Will E?")
    forecast.record(db, again, Outcome.NO, "settled", date(2026, 11, 10))
    ids = [
        add(
            db,
            {GEMMA: [60, 70, 90], GPT: [70, 70, 80], DEEPSEEK: [10, 20, 70]},
            outcome=Outcome.YES,
            reference=Reference(0.4, "Kalshi"),
            text="Will A?",
        ),
        add(db, {GEMMA: [10]}, outcome=Outcome.VOID, text="Will B?"),
        add(db, {GEMMA: [None]}, outcome=Outcome.NO, text="Will C?"),
        add(db, {GPT: [35]}, text="Will D?", resolves=date(2026, 11, 1)),
        add(db, {GPT: [80], DEEPSEEK: [65]}, outcome=Outcome.NO, text="Will *F*?"),
        first,
        again,
    ]
    card = forecast.scorecard(db, TODAY)
    text = rendered(card)
    for i, run_id in enumerate(ids):
        text = text.replace(run_id, f"RUN{i}")
    assert card.sections == ()
    assert text == MAIN_YES_NO
