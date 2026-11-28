"""A chart draws only what its Report prints: each point's text word for word in the Report
line or table cell for its own round, option, family, scorer, or bucket, its value and band as
that text prints them, and the Report lines it attaches to found at exactly one place."""

import re
import sqlite3
import zlib
from asyncio import sleep as real_sleep
from collections.abc import Sequence
from datetime import date
from itertools import takewhile
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fixtures import seed_forecasts
from fixtures.seed_forecasts import rendered
from test_diffusion_report import BROOKFIELD, SIMULATE, DiffusionFake, as_stored_before_reports
from test_poll import AUDIENCE, FORECAST, GEMMA, GPT, MAIN_STREET, OPTIONS, PollFake, expert_panel
from test_poll_report import AB, ONE_IDEA

from polloi import cli, forecast, poll, runs
from polloi.report import diffusion_report, header, poll_report
from polloi.report.charts import Attach, Chart, Follows, Point, Replaces, Series, Top
from polloi.report.markdown import inline
from polloi.report.poll_report import callout
from polloi.report.prose import NoReport
from polloi.store import open_db

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
HEADING = re.compile(r"(#+) ")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


class VariedFake(PollFake):
    """Each Estimate's split, lift, and chance of yes follow a hash of its request, so models
    and orders answer differently."""

    key = 0

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.key = zlib.crc32(request.content)
        return super().handle(request)

    def reply(self, ask: str) -> dict[str, Any]:
        if '"split"' in ask:
            first = 10 + self.key % 50
            return {"split": dict(zip(OPTIONS, (first, 30, 70 - first), strict=True))}
        if '"yes_percent"' in ask:
            return {
                "case_for_yes": "The council voted for it.",
                "case_for_no": "The county meets soon.",
                "yes_percent": 5 + self.key % 90,
            }
        if '"winner"' in ask:
            return {"winner": "XY"[self.key % 2], "lift_percent": 3 + self.key % 40}
        if '"chances"' in ask:
            listed = re.findall(r"^- (.+)$", ask.split("\nOptions:\n", 1)[-1], re.M)
            first = 10 + self.key % 50
            rest = (100 - first) // (len(listed) - 1)
            shares = [first, *[rest] * (len(listed) - 2), 100 - first - rest * (len(listed) - 2)]
            return {"chances": dict(zip(listed, shares, strict=True)), "reasoning": "Unclear."}
        return super().reply(ask)


def run_of(home: Path, kind: str) -> tuple[sqlite3.Connection, runs.Run]:
    db = open_db(home)
    (run_id,) = db.execute("SELECT id FROM runs WHERE kind = ?", (kind,)).fetchone()
    return db, runs.load(db, run_id)


def located(text: str, attach: Attach) -> int:
    """The Report line a chart goes at, by the rule in `Replaces`, after checking that the
    rule's heading is printed once and the chart's lines once in the heading's section."""
    have = text.splitlines()
    under = attach.under if isinstance(attach, Replaces) else ""
    start, end = 0, len(have)
    if under:
        assert have.count(under) == 1, under
        start = have.index(under) + 1
        depth = len(under) - len(under.lstrip("#"))
        for i in range(start, end):
            heading = HEADING.match(have[i])
            if heading and len(heading[1]) <= depth:
                end = i
                break
    lines = list(attach.lines)
    found = [i for i in range(start, end) if have[i : i + len(lines)] == lines]
    assert len(found) == 1, (under, lines, len(found))
    return found[0]


def table_cells(lines: Sequence[str]) -> dict[str, dict[str, str]]:
    """A Markdown table's cells by the row's first cell, then the column's heading."""
    rows = [[c.strip() for c in line.strip("|").split(" | ")] for line in lines]
    heads, body = rows[0], rows[2:]
    return {row[0]: dict(zip(heads, row, strict=True)) for row in body}


def table_at(text: str, head: str) -> list[str]:
    have = text.splitlines()
    start = next(i for i, line in enumerate(have) if line.startswith(head))
    return list(takewhile(lambda line: line.startswith("|"), have[start:]))


def row_line(lines: Sequence[str], row: str) -> str:
    (line,) = [line for line in lines if line.startswith(f"{row} ")]
    return line


def aligned(lines: Sequence[str], head: str, column: str, row: str) -> str:
    """A text table's cell in `row` under `column`, its cells right-aligned to their heading."""
    header = next(line for line in lines if line.startswith(head))
    heading = re.search(rf"(?<!\S){re.escape(column)}(?!\S)", header)
    assert heading, (column, header)
    return row_line(lines, row)[: heading.end()].rsplit("  ", 1)[-1].strip()


def printed_at(chart: Chart, series: Series, p: Point, text: str) -> str:
    """The Report cell or line that prints point `p` of `series`, found by the point's x."""
    lines, x = chart.attach.lines, str(p.x)
    match chart.kind:
        case "curve" | "churn" | "spread":
            return table_cells(table_at(text, "| round |"))[x][inline(series.name)]
        case "brier" | "calibration" | "section-score" | "section-calibration":
            return table_cells(lines)[x][series.name]
        case "event-control":
            return aligned(lines, "round", x, "Event − Control")
        case "split":
            headline = next(line for line in text.splitlines() if line.startswith("**"))
            shares = dict(s.rsplit(" ", 1) for s in headline.strip("*").split(" · "))
            return shares[x]
        case "family-split":
            return aligned(lines, "option", series.name, x)
        case "picks" if series.name in poll.VARIANTS:
            return aligned(lines, "family", "pick", x)
        case "shares" if series.name == "Reference":
            reference = header.load(text)[0]["reference"]
            return f"{round(100 * reference[[q.x for q in chart.series[0].points].index(p.x)])}%"
        case "shares":
            return aligned(lines, "option", series.name, x)
        case "forecast" if series.name == "median":
            return aligned(lines, "family", "median", x)
        case "picks" | "forecast":
            return row_line(lines, x)


def assert_printed(charts: list[Chart], text: str) -> None:
    """Each chart's lines are found at one place, no two charts replace the same lines, and
    each point's text is printed word for word where the Report prints its x, with its value
    and band ends the numbers that text prints."""
    assert charts
    places = [(c.attach, located(text, c.attach)) for c in charts if c.attach.lines]
    replaced = [at for attach, at in places if isinstance(attach, Replaces)]
    assert len(set(replaced)) == len(replaced), replaced
    for chart in charts:
        for series in chart.series:
            assert series.points
            for p in series.points:
                where = printed_at(chart, series, p, text)
                assert re.search(rf"(?<!\S){re.escape(p.text)}(?!\S)", where), (chart.kind, p)
                numbers = [float(n) for n in NUMBER.findall(p.text)]
                if numbers:
                    assert p.value == numbers[0], (chart.kind, p)
                banded = "±" in p.text
                assert (p.low is not None, p.high is not None) == (banded, banded), (chart.kind, p)
                if banded:
                    band = numbers[1]
                    assert (p.low, p.high) == pytest.approx((p.value - band, p.value + band))


def test_a_split_polls_charts_hold_only_the_reports_shares(home: Path) -> None:
    assert cli.main(ONE_IDEA, VariedFake().transport) == 0
    db, run = run_of(home, "poll")
    charts = poll_report.charts(db, run)
    assert [(c.kind, type(c.attach)) for c in charts] == [
        ("split", Top),
        ("family-split", Replaces),
    ]
    assert_printed(charts, poll_report.render(db, run))
    by_family = charts[1]
    assert {s.name for s in by_family.series} == {"gemma4", "gpt-oss", "deepseek"}
    assert by_family.attach.lines[0] == "```text" and by_family.attach.lines[-1] == "```"


def test_an_ab_polls_picks_are_the_tables_counts_and_its_lifts_its_printed_lifts(
    home: Path,
) -> None:
    assert cli.main(AB, VariedFake().transport) == 0
    db, run = run_of(home, "poll")
    (chart,) = poll_report.charts(db, run)
    assert chart.kind == "picks" and isinstance(chart.attach, Replaces)
    assert_printed([chart], poll_report.render(db, run))
    series = {s.name: s.points for s in chart.series}
    rows = {line.split()[0]: line for line in chart.attach.lines[2:-2]}
    for v in poll.VARIANTS:
        for p in series[v]:
            assert p.value == rows[str(p.x)].count(f" {v} +")
        lifts = series.get(f"{v} lift", ())
        assert all(p.text.startswith(f"{v} +") for p in lifts)
    assert sum(p.value for v in poll.VARIANTS for p in series[v]) == 9


def test_a_family_split_evenly_is_a_tie_in_the_table_and_the_callout() -> None:
    def pick(winner: str) -> poll.Answer:
        return {"winner": winner, "lift_pct": 5, "reasoning": ""}

    result = poll.AB(("a", "b")).combine(
        [(GEMMA, pick("A")), (GEMMA, pick("B")), (GPT, pick("B")), (GPT, pick("B"))]
    )
    assert result.picks == {"gemma4": {"A": 1, "B": 1}, "gpt-oss": {"A": 0, "B": 2}}
    assert re.search(r"^gemma4 .*  tie  A \+5% · B \+5%$", "\n".join(result.table()), re.M)
    assert callout(result) == (
        "**Families disagree.** gemma4 picks A and B equally in 2 Estimates;"
        " gpt-oss picks B in 2 of 2 Estimates (TVD 0.50, above 0.15)."
    )


def test_a_forecasts_chart_holds_each_chance_the_medians_and_the_panels_view(home: Path) -> None:
    args = [*["poll", "--panel", "c1", "--seed-file", str(FORECAST)]]
    args += ["--forecast", "--resolves", "2099-03-01", "--reference", "0.42"]
    assert cli.main([*args, "--reference-source", "Kalshi"], VariedFake().transport) == 0
    db, run = run_of(home, "poll")
    (chart,) = poll_report.charts(db, run)
    assert chart.kind == "forecast" and isinstance(chart.attach, Replaces)
    text = poll_report.render(db, run)
    assert_printed([chart], text)
    fields, body = header.load(text)
    view, reference = chart.rules
    assert view.text in body.split("\n\n")[1]
    assert view.at == float(NUMBER.findall(view.text)[0])
    assert reference.at == round(100 * fields["reference"])
    assert f"{reference.at}%" in reference.text and fields["reference_source"] in reference.text


TYPED: list[tuple[tuple[str, ...], list[str], tuple[float, ...]]] = [
    (("Lions", "Tigers", "Bears", "Wolves"), [], (0.1, 0.4, 0.3, 0.2)),
    (
        ("0 to 10", "10 to 20", "20 to 30", "30 to 40", "40 up"),
        ["--ordered"],
        (0.1, 0.2, 0.4, 0.2, 0.1),
    ),
]


@pytest.mark.parametrize(
    ("options", "ordered", "reference"), TYPED, ids=["multi-outcome", "numeric"]
)
def test_a_typed_forecasts_chart_holds_the_headline_each_family_and_the_reference_in_option_order(
    home: Path, options: tuple[str, ...], ordered: list[str], reference: tuple[float, ...]
) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"]
    args += ["--resolves", "2099-03-01", "--options", "|".join(options), *ordered]
    args += ["--reference", "|".join(map(str, reference)), "--reference-source", "Odds"]
    assert cli.main(args, VariedFake().transport) == 0
    db, run = run_of(home, "poll")
    (chart,) = poll_report.charts(db, run)
    assert chart.kind == "shares" and isinstance(chart.attach, Replaces)
    assert_printed([chart], poll_report.render(db, run))
    names = [s.name for s in chart.series]
    assert names == ["headline", "gemma4", "gpt-oss", "deepseek", "Reference"]
    assert all([p.x for p in s.points] == list(options) for s in chart.series)
    assert [p.value for p in chart.series[-1].points] == [round(100 * s) for s in reference]


def test_a_typed_forecast_with_no_valid_estimate_has_no_chart(home: Path) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"]
    args += ["--resolves", "2099-03-01", "--options", "A|B|C"]
    assert cli.main(args, PollFake(dies_after=0).transport) != 0
    db, run = run_of(home, "poll")
    assert poll_report.charts(db, run) == []


def test_the_scorecards_multi_outcome_and_numeric_sections_each_chart_their_scores_and_calibration(
    tmp_path: Path,
) -> None:
    db = open_db(tmp_path)
    seed_forecasts.add(db, {seed_forecasts.GEMMA: [60]}, outcome=forecast.Outcome.YES)
    for options, ordered, outcome in (
        (("A", "B", "C"), False, "B"),
        (("low", "mid", "high"), True, "high"),
    ):
        estimates = {
            seed_forecasts.GEMMA: [[50, 30, 20], [40, 40, 20]],
            seed_forecasts.GPT: [[60, 20, 20]],
        }
        odds = forecast.SharesReference((0.5, 0.3, 0.2), "Odds")
        seed_forecasts.add(
            db, estimates, options=options, ordered=ordered, outcome=outcome, reference=odds
        )
    card = forecast.scorecard(db, date(2026, 11, 17))
    charts = forecast.charts(card)
    assert [c.kind for c in charts] == [
        "brier",
        "calibration",
        "section-score",
        "section-calibration",
        "section-score",
        "section-calibration",
    ]
    assert_printed(charts, rendered(card))
    for chart, name in ((charts[2], "Brier"), (charts[4], "RPS")):
        assert chart.series[0].name == name
        assert "uniform" in [p.x for p in chart.series[0].points]


def test_an_experts_poll_has_no_chart(home: Path, tmp_path: Path) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    assert cli.main(args, VariedFake().transport) == 0
    db, run = run_of(home, "poll")
    assert poll_report.charts(db, run) == []


EARLY = "events:\n  - label: Radio phone-in\n    round: 2\n    source: Radio\n    text: A caller.\n"


@pytest.mark.parametrize("events", [1, 2], ids=["one Event", "two Events"])
def test_a_simulations_curve_has_the_run_then_each_events_controls_then_the_solos(
    home: Path, tmp_path: Path, events: int
) -> None:
    args = SIMULATE
    if events == 2:
        seed = tmp_path / "seed.md"
        seed.write_text(BROOKFIELD.read_text(encoding="utf-8").replace("events:\n", EARLY, 1))
        args = [*SIMULATE[:4], str(seed), *SIMULATE[5:]]
    assert cli.main(args, DiffusionFake().transport) == 0
    db, run = run_of(home, "simulation")
    charts = diffusion_report.charts(db, run)
    text = diffusion_report.render(db, run)
    assert_printed(charts, text)
    kinds = [c.kind for c in charts]
    assert kinds == ["curve", *["event-control"] * events, "churn", "spread"]
    curve = charts[0]
    assert len(curve.series) == 1 + events + 1 and curve.series[-1].name == "Solo"
    assert curve.series[-1].points[0].x == 1
    assert curve.attach.lines[0] == "```text" and "◀" in "".join(curve.attach.lines)
    for rule in curve.rules:
        assert re.search(rf"^ *{int(rule.at)}  .*◀ .*{re.escape(rule.text)}", text, re.M)
    assert isinstance(charts[-1].attach, Follows)
    assert charts[-1].attach.lines[0].startswith("| round | direction |")


TWIN = EARLY + EARLY.removeprefix("events:\n").replace("Radio phone-in", "Radio phone-in two")
"""Two Events in the same round whose gaps to their Controls print the same."""
SPACED = EARLY + EARLY.removeprefix("events:\n").replace("Radio phone-in", "'Radio  phone-in'")
"""Twins whose labels differ only in spacing, so their headings print the same label."""
ESCAPED = EARLY.replace("Radio phone-in", "'#1 caller'") + EARLY.removeprefix("events:\n").replace(
    "Radio phone-in", "'\\#1 caller'"
)
"""Twins whose labels differ only by the escape the heading adds, so they print the same."""


@pytest.mark.parametrize("twins", [TWIN, SPACED, ESCAPED], ids=["labels", "spaces", "escape"])
def test_events_that_print_the_same_gap_each_place_their_chart_in_their_own_section(
    home: Path, tmp_path: Path, twins: str
) -> None:
    seed = tmp_path / "seed.md"
    seed.write_text(BROOKFIELD.read_text(encoding="utf-8").replace("events:\n", twins, 1))
    assert cli.main([*SIMULATE[:4], str(seed), *SIMULATE[5:]], DiffusionFake().transport) == 0
    db, run = run_of(home, "simulation")
    text = diffusion_report.render(db, run)
    charts = diffusion_report.charts(db, run)
    assert_printed(charts, text)
    pair = [c for c in charts if c.kind == "event-control"][:2]
    assert pair[0].attach.lines == pair[1].attach.lines
    have = text.splitlines()
    sections = [
        next(line for line in reversed(have[: located(text, c.attach)]) if line.startswith("## "))
        for c in pair
    ]
    assert sections == [f"## {inline(c.series[0].name)}" for c in pair]
    assert sections[0] != sections[1]


def test_a_one_replicate_simulations_charts_print_no_band(home: Path) -> None:
    args = [*SIMULATE[:5], "--replicates", "1", "--rounds", "6"]
    assert cli.main(args, DiffusionFake().transport) == 0
    db, run = run_of(home, "simulation")
    charts = diffusion_report.charts(db, run)
    assert_printed(charts, diffusion_report.render(db, run))
    assert [c.kind for c in charts] == ["curve", "event-control", "churn", "spread"]
    points = [p for c in charts for s in c.series for p in s.points]
    assert all(p.low is None and p.high is None for p in points)


def test_a_simulation_without_solos_has_no_solo_series(home: Path) -> None:
    assert cli.main([*SIMULATE, "--solos", "0"], DiffusionFake().transport) == 0
    db, run = run_of(home, "simulation")
    charts = diffusion_report.charts(db, run)
    assert_printed(charts, diffusion_report.render(db, run))
    assert [s.name for s in charts[0].series] == ["direction", "Control"]


def test_a_simulation_without_a_report_still_has_its_curve(home: Path) -> None:
    assert cli.main(SIMULATE, DiffusionFake().transport) == 0
    db, run = run_of(home, "simulation")
    before = diffusion_report.charts(db, run)
    as_stored_before_reports(home, run.id)
    db, run = run_of(home, "simulation")
    with pytest.raises(NoReport):
        diffusion_report.render(db, run)
    assert diffusion_report.charts(db, run) == before


def test_the_scorecards_charts_hold_its_brier_and_calibration_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "seeded"))
    seed_forecasts.main(20)
    card = forecast.scorecard(open_db(tmp_path / "seeded"), date(2026, 11, 17))
    charts = forecast.charts(card)
    assert [(c.kind, type(c.attach)) for c in charts] == [
        ("brier", Follows),
        ("calibration", Follows),
    ]
    assert_printed(charts, rendered(card))
    brier = {s.name: s for s in charts[0].series}["Brier"]
    assert [p.x for p in brier.points] == [s.name for s in card.scores if s.brier is not None]
