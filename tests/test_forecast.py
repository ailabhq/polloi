import asyncio
import shutil
import sqlite3
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fixtures import seed_forecasts
from fixtures.seed_forecasts import DEEPSEEK, DEEPSEEK_PRO, GEMMA, GPT, add, rendered
from test_next_step import held_by_another_process
from test_poll import AUDIENCE, FORECAST, MAIN_STREET, PollFake, expert_panel

from polloi import cli, forecast, runs
from polloi.forecast import Outcome, Reference
from polloi.report import header
from polloi.seed import parse_seed
from polloi.store import open_db
from polloi.ui import start

YES, NO, VOID = Outcome.YES, Outcome.NO, Outcome.VOID
TODAY = date(2026, 11, 17)
QUESTION = parse_seed(FORECAST.read_text()).question or ""
FORECAST_POLL = [
    *["poll", "--panel", "c1", "--seed-file", str(FORECAST)],
    *["--forecast", "--resolves", "2099-03-01"],
]
real_sleep = asyncio.sleep


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path / "store")


def card(db: sqlite3.Connection) -> forecast.Scorecard:
    return forecast.scorecard(db, TODAY)


def scores(db: sqlite3.Connection) -> dict[str, forecast.Score]:
    return {s.name: s for s in card(db).scores}


def test_brier_scores_the_panels_view_each_family_median_and_the_reference(
    db: sqlite3.Connection,
) -> None:
    add(
        db,
        {GEMMA: [60, 70, 90], GPT: [70, 70, 80], DEEPSEEK: [10, 20, 70]},
        outcome=YES,
        reference=Reference(0.4, "Kalshi"),
    )
    got = scores(db)
    assert got["Panel's view"].brier == pytest.approx((1 - (0.7 + 0.7 + 0.2) / 3) ** 2)
    assert got["gemma4"].brier == pytest.approx(0.09)
    assert got["gpt-oss"].brier == pytest.approx(0.09)
    assert got["deepseek"].brier == pytest.approx(0.64)
    assert got["Reference"].brier == pytest.approx(0.36)
    assert card(db).beat == (1, 1)


def test_each_score_is_compared_with_the_panels_view_on_only_the_forecasts_it_shares(
    db: sqlite3.Connection,
) -> None:
    add(db, {GEMMA: [80], GPT: [80]}, outcome=YES, reference=Reference(0.5, "Kalshi"))
    add(db, {GEMMA: [30]}, outcome=YES)
    got = scores(db)
    view = got["Panel's view"]
    assert (view.forecasts, view.brier) == (2, pytest.approx(0.265))
    assert (got["Reference"].forecasts, got["Reference"].brier) == (1, pytest.approx(0.25))
    assert got["Reference"].panel == pytest.approx(0.04)
    assert (got["gpt-oss"].forecasts, got["gpt-oss"].panel) == (1, pytest.approx(0.04))
    assert got["gemma4"].forecasts == 2
    assert "Panel's view beat Reference on 1 of 1." in rendered(card(db))


def test_void_forecasts_are_counted_on_their_own_and_never_scored(
    db: sqlite3.Connection,
) -> None:
    add(db, {GEMMA: [90]}, outcome=YES)
    add(db, {GEMMA: [10]}, outcome=VOID, reference=Reference(0.9, "Kalshi"))
    scorecard = card(db)
    assert (len(scorecard.scored), len(scorecard.void)) == (1, 1)
    assert {s.name: s.forecasts for s in scorecard.scores} == {
        "Panel's view": 1,
        "gemma4": 1,
        "Reference": 0,
    }
    assert [b.forecasts for b in scorecard.buckets] == [0, 0, 0, 0, 1]
    assert "- Void: 1" in rendered(scorecard)


def test_a_reasked_question_shares_one_outcome_and_counts_once_by_its_earliest_run(
    db: sqlite3.Connection,
) -> None:
    first = add(db, {GEMMA: [70]})
    again = add(db, {GEMMA: [90]}, reask=first)
    forecast.record(db, again, YES, None, TODAY)
    assert forecast.resolution(db, first) == forecast.resolution(db, again)
    scorecard = card(db)
    assert len(scorecard.scored) == 1 and len(scorecard.reasked) == 1
    assert scores(db)["Panel's view"].brier == pytest.approx(0.09)
    assert "70% on 2026-11-17" in rendered(scorecard)
    assert "moved +20 points" in rendered(scorecard)


def test_families_score_by_family_name_across_model_versions(db: sqlite3.Connection) -> None:
    add(db, {DEEPSEEK: [80]}, outcome=YES)
    add(db, {DEEPSEEK_PRO: [40]}, outcome=NO)
    got = scores(db)
    assert set(got) == {"Panel's view", "deepseek", "Reference"}
    assert (got["deepseek"].forecasts, got["deepseek"].brier) == (2, pytest.approx(0.1))


@pytest.mark.parametrize(
    ("percents", "bucket"),
    [([19], 0), ([20], 1), ([19, 21], 1), ([79], 3), ([80], 4), ([100], 4), ([0], 0)],
)
def test_calibration_buckets_open_at_their_lower_edge(
    db: sqlite3.Connection, percents: list[int], bucket: int
) -> None:
    add(db, {GEMMA: percents}, outcome=YES)
    assert [b.forecasts for b in card(db).buckets] == [int(i == bucket) for i in range(5)]


def test_an_empty_store_shows_every_section_and_bucket_with_zero_counts(
    db: sqlite3.Connection,
) -> None:
    text = rendered(card(db))
    sections = [line for line in text.splitlines() if line.startswith("## ")]
    assert sections == ["## Counts", "## Brier", "## Calibration", "## Forecasts", "## Re-asked"]
    for low in range(0, 100, 20):
        assert f"| {low} to {low + 20}% | 0 | - | - |" in text
    assert "- Scored: 0" in text and "Panel's view beat Reference on 0 of 0." in text
    assert "always answering 50% scores 0.25" in text


def test_a_forecast_with_no_valid_estimate_is_resolved_but_not_scored(
    db: sqlite3.Connection,
) -> None:
    add(db, {GEMMA: [None]}, outcome=YES)
    scorecard = card(db)
    assert (len(scorecard.scored), len(scorecard.not_scored)) == (0, 1)
    assert "no valid Estimates" in rendered(scorecard)


class YesFake(PollFake):
    """Every Estimate gives `yes` percent, and the engine dies after `dies_after` chats."""

    def __init__(self, yes: int, dies_after: int | None = None) -> None:
        super().__init__(dies_after)
        self.yes = yes

    def reply(self, ask: str) -> dict[str, Any]:
        if '"yes_percent"' in ask:
            return {
                "case_for_yes": "The council voted for it.",
                "case_for_no": "The county meets in December.",
                "yes_percent": self.yes,
            }
        return super().reply(ask)


class SentFake(YesFake):
    """Estimates give 70% yes, and every request body is kept as sent."""

    def __init__(self) -> None:
        super().__init__(70)
        self.sent: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.sent.append(request.content.decode())
        return super().handle(request)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "30", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def run_ids(home: Path) -> list[str]:
    rows = open_db(home).execute("SELECT id FROM runs WHERE kind = 'poll' ORDER BY created_at")
    return [r[0] for r in rows]


def report(home: Path, run_id: str) -> Path:
    return home / "reports" / f"{run_id}.md"


def test_the_reference_reaches_the_header_and_never_a_prompt(home: Path) -> None:
    fake = SentFake()
    args = [*FORECAST_POLL, "--reference", "0.4321", "--reference-source", "Kalshi"]
    assert cli.main(args, fake.transport) == 0
    (run_id,) = run_ids(home)
    fields, _ = header.load(report(home, run_id).read_text())
    assert (fields["reference"], fields["reference_source"]) == (0.4321, "Kalshi")
    chats = [s for s in fake.sent if '"messages"' in s]
    assert chats and not [s for s in chats if "0.4321" in s or "Kalshi" in s]
    stored = open_db(home).execute("SELECT messages FROM report_prompts").fetchall()
    assert stored and not [m for (m,) in stored if "0.4321" in m or "Kalshi" in m]


def test_runs_show_leads_with_the_reference_and_shows_the_panels_view_beside_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*FORECAST_POLL, "--reference", "0.4321", "--reference-source", "Kalshi"]
    assert cli.main(args, SentFake().transport) == 0
    capsys.readouterr()
    assert cli.main(["runs", "show", run_ids(home)[0]]) == 0
    out = capsys.readouterr().out
    assert "\n43% chance of yes by the Reference · Panel's view 70%\n(Reference: Kalshi;" in out


def test_a_forecast_without_a_reference_has_no_reference_fields(home: Path) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    fields, _ = header.load(report(home, run_ids(home)[0]).read_text())
    assert "reference" not in fields and "reference_source" not in fields
    assert "resolution_source" not in fields and "market_title" not in fields
    assert fields["outcome"] is None and "brier" not in fields


def test_resolve_rewrites_only_the_header_and_a_report_rebuild_keeps_the_outcome(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    before = report(home, run_id).read_text()
    capsys.readouterr()
    assert cli.main(["resolve", run_id, "yes", "--note", "Council minutes, 2 Feb"]) == 0
    assert capsys.readouterr().out == f"Recorded yes for {QUESTION} · Brier 0.09 · header updated\n"
    resolved = report(home, run_id).read_text()
    fields, body = header.load(resolved)
    assert header.load(before)[1] == body
    assert fields["outcome"] == "yes" and fields["brier"] == 0.09
    assert fields["outcome_note"] == "Council minutes, 2 Feb"
    assert fields["resolved_on"] == date.today().isoformat()
    assert cli.main(["report", run_id]) == 0
    assert report(home, run_id).read_text() == resolved


def test_a_correction_keeps_the_old_outcome_and_its_date(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    assert cli.main(["resolve", run_id, "yes"]) == 0
    assert cli.main(["resolve", run_id, "yes"]) == 0
    assert cli.main(["resolve", run_id, "no"]) == 0
    today = date.today().isoformat()
    assert f"Recorded no for {QUESTION} (was yes, recorded {today}) · Brier 0.49" in (
        capsys.readouterr().out
    )
    rows = open_db(home).execute("SELECT outcome, recorded_on FROM resolutions ORDER BY id")
    assert [tuple(r) for r in rows] == [("yes", today), ("no", today)]
    assert header.load(report(home, run_id).read_text())[0]["outcome"] == "no"


def test_a_void_forecast_gets_a_null_brier(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    assert cli.main(["resolve", run_id, "void"]) == 0
    assert "· void, not scored ·" in capsys.readouterr().out
    fields, _ = header.load(report(home, run_id).read_text())
    assert fields["outcome"] == "void" and fields["brier"] is None


def test_resolving_a_reask_records_the_outcome_on_every_run_of_its_question(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    assert cli.main([*FORECAST_POLL, "--reask", first], SentFake().transport) == 0
    again = run_ids(home)[1]
    capsys.readouterr()
    assert cli.main(["resolve", first, "no"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == (
        f"Same question, run {again} · Brier 0.49 · header updated"
    )
    for run_id in (first, again):
        assert header.load(report(home, run_id).read_text())[0]["outcome"] == "no"
    assert cli.main([*FORECAST_POLL, "--reask", again], SentFake().transport) == 2
    assert "already resolved no" in capsys.readouterr().err


def test_a_missing_report_warns_and_the_outcome_is_still_stored(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    report(home, run_id).unlink()
    assert cli.main(["resolve", run_id, "yes"]) == 0
    out = capsys.readouterr()
    assert "warning: no Report" in out.err and out.out.rstrip().endswith("no Report file")
    resolution = forecast.resolution(open_db(home), run_id)
    assert resolution and resolution.outcome is YES


def test_an_overdue_forecast_is_listed_and_never_scored(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    open_db(home).execute(
        "UPDATE runs SET params = json_set(params, '$.question.resolves', ?)", (yesterday,)
    )
    capsys.readouterr()
    assert cli.main(["resolve"]) == 0
    assert f"{run_id}  resolves {yesterday}  {QUESTION}" in capsys.readouterr().out
    assert cli.main(["scorecard"]) == 0
    out = capsys.readouterr().out
    assert f"Overdue since {yesterday}: {QUESTION} (run {run_id})" in out
    assert "- Scored: 0" in out
    assert (home / "scorecard.md").read_text() in out


def test_an_experts_forecast_is_listed_with_each_stance_and_never_scored(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(FORECAST), "--forecast"]
    assert cli.main([*args, "--resolves", "2099-03-01"], SentFake().transport) == 0
    (run_id,) = run_ids(home)
    assert cli.main(["resolve", run_id, "yes"]) == 0
    assert cli.main(["scorecard"]) == 0
    out = capsys.readouterr().out
    assert "· Experts Panel, not scored ·" in out
    assert "### Resolved, not scored" in out and "pat: Somewhat favourable" in out
    assert "- Scored: 0" in out


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (["--reference", "0.4"], "--reference and --reference-source go together"),
        (["--reference", "0.4", "--reference-source", " "], "--reference-source needs text"),
        (["--reask", "nope"], "--reask: no run nope"),
    ],
)
def test_forecast_flags_are_checked_before_any_run(
    home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], error: str
) -> None:
    assert cli.main([*FORECAST_POLL, *extra], SentFake().transport) == 2
    assert error in capsys.readouterr().err
    assert run_ids(home) == []


def test_a_reference_outside_0_to_1_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([*FORECAST_POLL, "--reference", "42", "--reference-source", "Kalshi"])
    assert "not a probability from 0 to 1" in capsys.readouterr().err


def test_reference_flags_are_for_a_forecast_only(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET)]
    assert cli.main([*args, "--reference", "0.4", "--reference-source", "K"]) == 2
    assert "--reference is for a Forecast" in capsys.readouterr().err


def test_the_seeder_writes_resolved_forecasts_the_scorecard_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "seeded"))
    seed_forecasts.main(20)
    scorecard = card(open_db(tmp_path / "seeded"))
    assert len(scorecard.scored) == 20
    assert sum(b.forecasts for b in scorecard.buckets) == 20
    assert scorecard.beat[1] == 10


def outcome(home: Path, run_id: str) -> Any:
    return header.load(report(home, run_id).read_text())[0]["outcome"]


def read_only(path: Path) -> None:
    path.chmod(0o444)


def folder(path: Path) -> None:
    path.unlink()
    path.mkdir()


def no_front_matter(path: Path) -> None:
    path.write_text(path.read_text().removeprefix("---\n"))


def bad_yaml(path: Path) -> None:
    path.write_text(path.read_text().replace("outcome: null", "outcome: [", 1))


@pytest.mark.parametrize(
    ("breaks", "why"),
    [
        (read_only, "Permission denied); fix that, then run: polloi resolve {run} yes"),
        (folder, "is a folder, not a Report; move it away, then write the Report again with:"),
        (no_front_matter, "starts with YAML front matter between --- lines; restore it"),
        (
            bad_yaml,
            "front matter is not valid YAML; restore it, then run: polloi resolve {run} yes",
        ),
    ],
)
def test_a_report_resolve_cannot_update_gets_one_line_and_a_rerun_finishes_the_headers(
    home: Path, capsys: pytest.CaptureFixture[str], breaks: Callable[[Path], None], why: str
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    assert cli.main([*FORECAST_POLL, "--reask", first], SentFake().transport) == 0
    again = run_ids(home)[1]
    broken = report(home, again)
    kept = broken.read_text()
    breaks(broken)
    capsys.readouterr()
    assert cli.main(["resolve", again, "yes"]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("polloi: ") and str(broken) in line and why.format(run=again) in line
    assert outcome(home, first) == "yes"
    if broken.is_dir():
        broken.rmdir()
    else:
        broken.chmod(0o644)
    broken.write_text(kept)
    assert cli.main(["resolve", again, "yes"]) == 0
    assert (outcome(home, first), outcome(home, again)) == ("yes", "yes")
    assert open_db(home).execute("SELECT count(*) FROM resolutions").fetchone()[0] == 1


def test_resolve_names_a_reports_path_that_is_a_file(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    report(home, run_id).unlink()
    (home / "reports").rmdir()
    (home / "reports").write_text("")
    capsys.readouterr()
    assert cli.main(["resolve", run_id, "yes"]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("polloi: ") and f"{home / 'reports'} is a file" in line
    assert line.endswith(f"polloi report {run_id}")


def test_a_scorecard_that_cannot_be_written_gets_one_line_and_exit_2(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = home / "scorecard.md"
    path.mkdir()
    assert cli.main(["scorecard"]) == 2
    out = capsys.readouterr()
    (line,) = out.err.splitlines()
    assert (
        line.startswith("polloi: ") and str(path) in line and line.endswith("run: polloi scorecard")
    )
    assert out.out.startswith("# Forecast scorecard")


@pytest.mark.parametrize("state", ["paused", "running", "planned"])
def test_resolve_refuses_a_forecast_whose_run_has_not_finished(
    home: Path, capsys: pytest.CaptureFixture[str], state: str
) -> None:
    assert cli.main(FORECAST_POLL, YesFake(70, dies_after=2).transport) == cli.EXIT_PAUSED
    (run_id,) = run_ids(home)
    open_db(home).execute("UPDATE runs SET state = ? WHERE id = ?", (state, run_id))
    capsys.readouterr()
    assert cli.main(["resolve", run_id, "yes"]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    why = "stopped when its process ended without saving" if state == "running" else f"is {state}"
    assert line.startswith(f"polloi: run {run_id} {why}") and f"polloi resume {run_id}" in line
    assert forecast.resolution(open_db(home), run_id) is None


def test_resolve_on_a_run_a_live_process_holds_says_to_wait_not_to_resume(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, YesFake(70, dies_after=2).transport) == cli.EXIT_PAUSED
    (run_id,) = run_ids(home)
    open_db(home).execute("UPDATE runs SET state = 'running' WHERE id = ?", (run_id,))
    capsys.readouterr()
    with held_by_another_process(home, run_id) as holder:
        assert cli.main(["resolve", run_id, "yes"]) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith(f"polloi: run {run_id} is running in process {holder.pid}")
    assert "wait for it to finish, then resolve it" in line and "polloi resume" not in line


def overdue_run(home: Path, cause: runs.StopCause = runs.StopCause.ENGINE_DOWN) -> str:
    """A Forecast whose run stopped part way, past the date it resolves."""
    assert cli.main(FORECAST_POLL, YesFake(70, dies_after=2).transport) == cli.EXIT_PAUSED
    (run_id,) = run_ids(home)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    open_db(home).execute(
        "UPDATE runs SET params = json_set(params, '$.question.resolves', ?), stop_cause = ?",
        (yesterday, cause),
    )
    return run_id


@pytest.mark.parametrize(
    ("cause", "over"), [(runs.StopCause.ENGINE_DOWN, False), (runs.StopCause.ALLOWANCE, True)]
)
def test_resolve_the_overdue_list_and_the_scorecard_give_the_advice_the_cli_gives_the_run(
    home: Path, capsys: pytest.CaptureFixture[str], cause: runs.StopCause, over: bool
) -> None:
    run_id = overdue_run(home, cause)
    advice = f"finish it with: polloi resume {run_id}{' --allow-over' if over else ''}"
    for argv in (["resolve", run_id, "yes"], ["resolve"], ["scorecard"]):
        capsys.readouterr()
        cli.main(argv)
        shown = capsys.readouterr()
        assert advice in shown.out + shown.err, argv
        assert (" --allow-over" in shown.out + shown.err) is over, argv


def test_the_overdue_list_and_the_scorecard_say_to_wait_for_a_run_a_live_process_holds(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = overdue_run(home)
    open_db(home).execute("UPDATE runs SET state = 'running' WHERE id = ?", (run_id,))
    with held_by_another_process(home, run_id) as holder:
        for argv in (["resolve"], ["scorecard"]):
            capsys.readouterr()
            assert cli.main(argv) == 0
            (line,) = [x for x in capsys.readouterr().out.splitlines() if f"run {run_id} " in x]
            assert f"run {run_id} is running in process {holder.pid}; wait for it to finish" in line
            assert "polloi resume" not in line, argv


@pytest.mark.parametrize("argv", [["resolve", "RUN", "yes"], ["resolve"], ["scorecard"]])
def test_a_lock_polloi_cannot_read_on_an_unfinished_forecast_says_so_and_does_not_crash(
    home: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    run_id = overdue_run(home)
    open_db(home).execute("UPDATE runs SET state = 'running' WHERE id = ?", (run_id,))
    lock = home / "locks" / f"{run_id}.lock"
    lock.unlink(missing_ok=True)
    lock.mkdir(parents=True)
    capsys.readouterr()
    cli.main([run_id if a == "RUN" else a for a in argv])
    shown = capsys.readouterr()
    assert "Traceback" not in shown.err
    (line,) = [x for x in (shown.out + shown.err).splitlines() if f"run {run_id} " in x]
    assert "cannot read its lock" in line and f"polloi resume {run_id}" in line
    assert forecast.resolution(open_db(home), run_id) is None


def test_resolve_lists_an_overdue_forecast_that_has_not_finished_with_how_to_resume_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, YesFake(70, dies_after=2).transport) == cli.EXIT_PAUSED
    (run_id,) = run_ids(home)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    open_db(home).execute(
        "UPDATE runs SET params = json_set(params, '$.question.resolves', ?)", (yesterday,)
    )
    capsys.readouterr()
    assert cli.main(["resolve"]) == 0
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith(run_id)]
    assert line.startswith(f"{run_id}  resolves {yesterday}  {QUESTION}")
    assert "paused" in line and f"polloi resume {run_id}" in line


def test_a_reask_of_a_different_question_is_refused_naming_both(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    ashes = tmp_path / "ashes.md"
    ashes.write_text("---\nquestion: Will England win the 2027 Ashes?\n---\n\nA Seed.\n")
    args = ["poll", "--panel", "c1", "--seed-file", str(ashes), "--forecast"]
    capsys.readouterr()
    assert cli.main([*args, "--resolves", "2099-03-01", "--reask", first]) == 2
    err = capsys.readouterr().err
    assert QUESTION in err and "Will England win the 2027 Ashes?" in err
    assert run_ids(home) == [first]


def test_a_reask_matches_its_question_ignoring_case_and_outer_spaces_and_prints_a_new_date(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    shouted = tmp_path / "shouted.md"
    shouted.write_text(f'---\nquestion: "  {QUESTION.upper()}  "\n---\n\nA Seed.\n')
    args = ["poll", "--panel", "c1", "--seed-file", str(shouted), "--forecast"]
    capsys.readouterr()
    assert (
        cli.main([*args, "--resolves", "2099-06-01", "--reask", first], SentFake().transport) == 0
    )
    out = capsys.readouterr().out
    assert f"Re-asking run {first}, which resolves 2099-03-01; this run resolves 2099-06-01." in out
    assert len(run_ids(home)) == 2


def test_resolve_names_an_unknown_run_as_no_run(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["resolve", "deadbeef", "yes"]) == 2
    assert capsys.readouterr().err == "polloi: no run deadbeef\n"


def test_a_reask_chain_scores_by_its_earliest_run_even_when_that_run_finishes_last(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(FORECAST_POLL, YesFake(20, dies_after=2).transport) == cli.EXIT_PAUSED
    (first,) = run_ids(home)
    assert cli.main([*FORECAST_POLL, "--reask", first], YesFake(60).transport) == 0
    assert cli.main(["resolve", run_ids(home)[1], "yes"]) == 0
    waiting = card(open_db(home))
    assert waiting.scored == () and [q.first.run for q in waiting.not_scored] == [first]
    capsys.readouterr()
    assert cli.main(["scorecard"]) == 0
    assert (
        f"run {first} is paused; finish it with: polloi resume {first}" in capsys.readouterr().out
    )
    assert cli.main(["resume", first], YesFake(20).transport) == 0
    finished = card(open_db(home))
    assert [q.first.run for q in finished.scored] == [first]
    assert scores(open_db(home))["Panel's view"].brier == pytest.approx(0.64)


def resolve(
    home: Path, run_id: str, outcome: Outcome | None, note: str | None = None
) -> forecast.Resolved | forecast.Refused:
    return forecast.resolve(open_db(home), home, run_id, outcome, note, TODAY)


def refused(result: forecast.Resolved | forecast.Refused) -> list[tuple[str, str]]:
    assert isinstance(result, forecast.Refused)
    return [(r.field, r.cli(cli.words)) for r in result.refusals]


def recorded(home: Path) -> int:
    return open_db(home).execute("SELECT count(*) FROM resolutions").fetchone()[0]


def test_resolve_ties_a_missing_outcome_and_an_unknown_run_each_to_its_field(home: Path) -> None:
    [(no_outcome, why), (no_run, what)] = refused(resolve(home, "deadbeef", None))
    assert (no_outcome, no_run) == ("outcome", "run")
    assert "polloi resolve deadbeef yes|no|void" in why and "deadbeef" in what


def test_a_form_asks_for_a_missing_outcome_without_command_syntax(home: Path) -> None:
    result = resolve(home, "deadbeef", None)
    assert isinstance(result, forecast.Refused)
    asked = next(r for r in result.refusals if r.field == "outcome")
    for shown in (asked.beside(start.words), asked.labelled(start.words)):
        assert "polloi" not in shown and "|" not in shown


@pytest.mark.parametrize("blocked", ["lock is a folder", "locks is a file"])
def test_resolve_records_the_outcome_when_the_run_lock_cannot_be_opened(
    home: Path, blocked: str
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    locks = home / "locks"
    shutil.rmtree(locks, ignore_errors=True)
    if blocked == "lock is a folder":
        (locks / f"{run_id}.lock").mkdir(parents=True)
    else:
        locks.write_text("")
    assert cli.main(["resolve", run_id, "yes"]) == 0
    assert outcome(home, run_id) == "yes"


def test_resolve_refuses_a_run_that_is_not_a_forecast(home: Path) -> None:
    check = runs.create(open_db(home), "check", runs.check_params([], 1))
    [(field, why)] = refused(resolve(home, check.id, YES))
    assert field == "run" and "not a Forecast" in why
    assert recorded(home) == 0


def test_resolve_refuses_a_finished_forecast_while_a_live_process_holds_it(home: Path) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    with held_by_another_process(home, run_id) as holder:
        [(field, why)] = refused(resolve(home, run_id, YES))
    assert field == "run" and f"process {holder.pid}" in why
    assert recorded(home) == 0
    assert isinstance(resolve(home, run_id, YES), forecast.Resolved)
    assert outcome(home, run_id) == "yes"


@pytest.mark.parametrize(
    ("state", "said"),
    [("waiting_on_batch", "waiting on its Batch"), ("paused", "paused"), ("planned", "planned")],
)
def test_resolving_a_reasked_question_words_its_unfinished_run_without_raw_states(
    home: Path, capsys: pytest.CaptureFixture[str], state: str, said: str
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    assert cli.main([*FORECAST_POLL, "--reask", first], SentFake().transport) == 0
    again = run_ids(home)[1]
    open_db(home).execute("UPDATE runs SET state = ? WHERE id = ?", (state, again))
    capsys.readouterr()
    assert cli.main(["resolve", first, "yes"]) == 0
    assert (
        f"Same question, run {again} · {said}; its Report gets the outcome when it finishes;"
        f" finish it with: polloi resume {again}"
    ) in capsys.readouterr().out


def test_a_hand_outcome_is_appended_after_an_earlier_one_and_the_header_takes_it(
    home: Path,
) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (run_id,) = run_ids(home)
    resolve(home, run_id, YES, "first read")
    corrected = resolve(home, run_id, NO, "  council   minutes ")
    assert isinstance(corrected, forecast.Resolved) and not corrected.failed
    assert f"was yes, recorded {TODAY}" in corrected.lines[0].text
    assert [(r.outcome, r.note) for r in forecast.resolutions(open_db(home), run_id)] == [
        (YES, "first read"),
        (NO, "council minutes"),
    ]
    assert outcome(home, run_id) == "no"


def test_resolving_either_run_of_a_reasked_pair_gives_both_the_outcome(home: Path) -> None:
    assert cli.main(FORECAST_POLL, SentFake().transport) == 0
    (first,) = run_ids(home)
    assert cli.main([*FORECAST_POLL, "--reask", first], SentFake().transport) == 0
    again = run_ids(home)[1]
    result = resolve(home, again, VOID)
    assert isinstance(result, forecast.Resolved)
    assert [line.level for line in result.lines] == ["result", "result"]
    for run_id in (first, again):
        resolution = forecast.resolution(open_db(home), run_id)
        assert resolution and resolution.outcome is VOID
        assert outcome(home, run_id) == "void"
