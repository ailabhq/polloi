"""Resolving multi-outcome and numeric Forecasts to an option, and scoring them with ½ × multi-class
Brier or RPS. Yes/no Forecasts resolve and score as they always have."""

import asyncio
from datetime import date
from pathlib import Path

import pytest
from test_forecast import FORECAST_POLL as YES_NO_POLL
from test_forecast import QUESTION, SentFake
from test_forecast_types import FORECAST_POLL, RANGES, TEAMS, FamilyFake, only_run, options
from test_forecast_types import report_of as report_fields
from test_poll import AUDIENCE

from polloi import cli, forecast
from polloi.forecast import brier, half_brier, rps
from polloi.store import open_db
from polloi.ui import start

real_sleep = asyncio.sleep

# Every family gives the options, sorted, these chances, so each headline is known: Lions 50%,
# Tigers 20%, Bears 30%; and Under 10 30%, 10 to 20 20%, 20 to 30 40%, Over 30 10%.
TEAM_SHARES = {f: (30, 50, 20) for f in ("gemma4", "gpt-oss", "deepseek")}
RANGE_SHARES = {f: (20, 40, 10, 30) for f in ("gemma4", "gpt-oss", "deepseek")}


def test_half_brier_and_rps_match_hand_values() -> None:
    assert half_brier((0.5, 0.3, 0.2), 1) == pytest.approx((0.25 + 0.49 + 0.04) / 2)
    assert rps((0.5, 0.3, 0.2), 0) == pytest.approx((0.25 + 0.04) / 2)
    assert rps((0.5, 0.3, 0.2), 1) == pytest.approx((0.25 + 0.04) / 2)
    assert rps((0.5, 0.3, 0.2), 2) == pytest.approx((0.25 + 0.64) / 2)
    assert rps((0.1, 0.2, 0.3, 0.4), 3) == pytest.approx((0.01 + 0.09 + 0.36) / 3)


@pytest.mark.parametrize("p", [0.0, 0.13, 0.5, 0.71, 1.0])
def test_both_scores_equal_brier_at_two_options(p: float) -> None:
    for happened, truth in ((0, 1.0), (1, 0.0)):
        assert half_brier((p, 1 - p), happened) == pytest.approx(brier(p, truth))
        assert rps((p, 1 - p), happened) == pytest.approx(brier(p, truth))


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "30", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


@pytest.fixture
def teams(home: Path) -> str:
    assert cli.main([*FORECAST_POLL, *options(*TEAMS)], FamilyFake(TEAM_SHARES).transport) == 0
    return only_run(home).id


@pytest.fixture
def ranges(home: Path) -> str:
    args = [*FORECAST_POLL, *options(*RANGES), "--ordered"]
    assert cli.main(args, FamilyFake(RANGE_SHARES).transport) == 0
    return only_run(home).id


def test_a_multi_outcome_forecast_resolves_to_an_option_matched_ignoring_case_and_spacing(
    home: Path, teams: str, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["resolve", teams, "  lIONS "]) == 0
    score = ((0.5 - 1) ** 2 + 0.2**2 + 0.3**2) / 2
    assert capsys.readouterr().out == (
        f"Recorded Lions for {QUESTION} · Brier {score:.2f} · header updated\n"
    )
    fields, _ = report_fields(home)
    assert (fields["outcome"], fields["brier"]) == ("Lions", round(score, 4))
    assert "rps" not in fields


def test_a_numeric_forecast_is_scored_with_rps_under_its_own_key(
    home: Path, ranges: str, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["resolve", ranges, "20   TO 30"]) == 0
    score = (0.3**2 + 0.5**2 + (0.9 - 1) ** 2) / 3
    assert f"Recorded 20 to 30 for {QUESTION} · RPS {score:.2f} ·" in capsys.readouterr().out
    fields, _ = report_fields(home)
    assert (fields["outcome"], fields["rps"]) == ("20 to 30", round(score, 4))
    assert "brier" not in fields


@pytest.mark.parametrize("word", ["yes", "no", "Pumas"])
def test_an_outcome_that_is_not_an_option_is_refused_with_the_options_listed(
    home: Path, teams: str, capsys: pytest.CaptureFixture[str], word: str
) -> None:
    capsys.readouterr()
    assert cli.main(["resolve", teams, word]) == 2
    assert capsys.readouterr().err == (
        f"polloi: run {teams} cannot resolve as {word}; say how it resolved:"
        f" polloi resolve {teams} Lions|Tigers|Bears|void\n"
    )
    assert forecast.resolutions(open_db(home), teams) == []


def test_a_missing_outcome_lists_the_ranges_quoted_as_typed(
    home: Path, ranges: str, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["resolve", ranges]) == 2
    assert capsys.readouterr().err == (
        f"polloi: say how it resolved: polloi resolve {ranges}"
        " 'Under 10'|'10 to 20'|'20 to 30'|'Over 30'|void\n"
    )


def test_a_form_lists_the_options_without_command_syntax(home: Path, teams: str) -> None:
    result = forecast.resolve(open_db(home), home, teams, None, None, date.today())
    assert isinstance(result, forecast.Refused)
    [asked] = result.refusals
    assert asked.beside(start.words) == "Pick how it resolved: Lions, Tigers, Bears, or void"


def test_options_told_apart_only_by_spacing_need_the_exact_one(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cities = ("New  York", "New York", "Boston")
    by_family = {f: (20, 30, 50) for f in ("gemma4", "gpt-oss", "deepseek")}
    assert cli.main([*FORECAST_POLL, *options(*cities)], FamilyFake(by_family).transport) == 0
    run_id = only_run(home).id
    capsys.readouterr()
    assert cli.main(["resolve", run_id, "new   york"]) == 2
    assert capsys.readouterr().err.startswith(
        "polloi: 'new   york' could be any of 'New  York', 'New York'; say how it resolved:"
    )
    assert cli.main(["resolve", run_id, "new york"]) == 0
    assert "Recorded New York for" in capsys.readouterr().out


def test_the_scorecard_scores_a_resolved_numeric_forecast_with_the_rps_resolve_printed(
    home: Path, ranges: str, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["resolve", ranges, "over 30"]) == 0
    printed = capsys.readouterr().out.split(" · RPS ")[1][:4]
    assert cli.main(["scorecard"]) == 0
    text = (home / "scorecard.md").read_text()
    assert "- Scored: 1\n" in text and "- Resolved, not scored: 0\n" in text
    numeric = text.split("\n## Numeric\n")[1]
    rps = (0.3**2 + 0.5**2 + 0.9**2) / 3
    assert printed == f"{rps:.2f}"
    assert f"| Panel's view | 1 | {rps:.3f} | {rps:.3f} |" in numeric
    assert f"run {ranges}. Outcome Over 30, RPS {rps:.3f}." in numeric
    assert "## Multi-outcome" not in text


def test_a_multi_outcome_forecast_takes_void_unscored(
    home: Path, teams: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["resolve", teams, "VOID"]) == 0
    assert "· void, not scored ·" in capsys.readouterr().out
    fields, _ = report_fields(home)
    assert (fields["outcome"], fields["brier"]) == ("void", None)


def test_a_correction_to_another_option_keeps_the_first_in_the_log(
    home: Path, teams: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["resolve", teams, "lions", "--note", "first read"]) == 0
    assert cli.main(["resolve", teams, "bears"]) == 0
    today = date.today().isoformat()
    score = (0.5**2 + 0.2**2 + (0.3 - 1) ** 2) / 2
    assert (
        f"Recorded Bears for {QUESTION} (was Lions, recorded {today}) · Brier {score:.2f}"
        in capsys.readouterr().out
    )
    logged = forecast.resolutions(open_db(home), teams)
    assert [(r.outcome, r.note) for r in logged] == [("Lions", "first read"), ("Bears", None)]
    assert report_fields(home)[0]["outcome"] == "Bears"


def test_an_overdue_forecast_with_options_says_it_takes_an_option(
    home: Path, teams: str, capsys: pytest.CaptureFixture[str]
) -> None:
    open_db(home).execute(
        "UPDATE runs SET params = json_set(params, '$.question.resolves', '2000-01-01')"
    )
    capsys.readouterr()
    assert cli.main(["resolve"]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "Record one with: polloi resolve RUN yes|no|void",
        "A Forecast with options takes one: polloi resolve RUN OPTION|void",
    ]


def test_yes_no_resolve_lines_and_refusals_are_unchanged(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The texts `main` printed, byte for byte, for a yes/no Forecast; any case now matches too."""
    assert cli.main(YES_NO_POLL, SentFake().transport) == 0
    run_id = only_run(home).id
    capsys.readouterr()
    assert cli.main(["resolve", run_id]) == 2
    assert capsys.readouterr().err == (
        f"polloi: say how it resolved: polloi resolve {run_id} yes|no|void\n"
    )
    result = forecast.resolve(open_db(home), home, run_id, None, None, date.today())
    assert isinstance(result, forecast.Refused)
    assert result.refusals[0].beside(start.words) == "Pick how it resolved: yes, no, or void"
    assert cli.main(["resolve", run_id, "YES"]) == 0
    assert cli.main(["resolve", run_id, "no"]) == 0
    today = date.today().isoformat()
    assert capsys.readouterr().out.splitlines() == [
        f"Recorded yes for {QUESTION} · Brier 0.09 · header updated",
        f"Recorded no for {QUESTION} (was yes, recorded {today}) · Brier 0.49 · header updated",
    ]
    assert cli.main(["resolve", run_id, "maybe"]) == 2
    assert f"cannot resolve as maybe; say how it resolved: polloi resolve {run_id} yes|no|void" in (
        capsys.readouterr().err
    )
