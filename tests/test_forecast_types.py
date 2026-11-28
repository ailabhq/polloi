"""Multi-outcome and numeric Forecasts: asked over options, combined per option, and reported with
a chance per option. Yes/no Forecasts stay as they were."""

import asyncio
import json
import re
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fixtures.seed_forecasts import GEMMA, GPT, add
from test_poll import AUDIENCE, DEEPSEEK, FORECAST, PollFake, commuters, expert_panel

from polloi import cli, config, create, forecast, poll, runs
from polloi.report import header, poll_report
from polloi.store import MIGRATIONS, open_db

ASKED, RESOLVES = date(2026, 11, 17), date(2027, 3, 1)
TEAMS = ("Lions", "Tigers", "Bears")
RANGES = ("Under 10", "10 to 20", "20 to 30", "Over 30")
FORECAST_POLL = [
    *["poll", "--panel", "c1", "--seed-file", str(FORECAST)],
    *["--forecast", "--resolves", "2099-03-01"],
]
real_sleep = asyncio.sleep


def chances(options: tuple[str, ...], *shares: float) -> poll.Answer:
    return {"shares": dict(zip(options, shares, strict=True)), "reasoning": ""}


def multi(options: tuple[str, ...] = TEAMS, ordered: bool = False) -> poll.Forecast:
    return poll.Forecast(ASKED, RESOLVES, options, ordered)


def test_a_multi_outcome_headline_is_each_options_median_rescaled_to_100() -> None:
    rows = [
        (GEMMA, chances(TEAMS, 0.7, 0.2, 0.1)),
        (GEMMA, chances(TEAMS, 0.1, 0.6, 0.3)),
        (GPT, chances(TEAMS, 0.4, 0.1, 0.5)),
        (DEEPSEEK, None),
    ]
    result = multi().combine(rows)
    assert isinstance(result, poll.SharesResult)
    assert result.shares == pytest.approx({"Lions": 4 / 9, "Tigers": 2 / 9, "Bears": 3 / 9})
    assert result.headline == "Lions 44% · Bears 33% · Tigers 22%"
    assert result.note == "(median of 3 Estimates across 2 model families)"
    assert result.family_shares["gemma4"] == pytest.approx(
        {"Lions": 0.4, "Tigers": 0.4, "Bears": 0.2}
    )


def test_a_numeric_headline_takes_the_median_chance_at_or_below_each_boundary() -> None:
    """The per-range medians would be 20, 30, 20 and 10, rescaled to 25, 38, 25 and 13."""
    rows = [
        (GEMMA, chances(RANGES, 0.5, 0.3, 0.1, 0.1)),
        (GPT, chances(RANGES, 0.1, 0.1, 0.4, 0.4)),
        (DEEPSEEK, chances(RANGES, 0.2, 0.5, 0.2, 0.1)),
    ]
    result = multi(RANGES, ordered=True).combine(rows)
    assert isinstance(result, poll.SharesResult)
    assert result.shares == pytest.approx(dict(zip(RANGES, (0.2, 0.5, 0.2, 0.1), strict=True)))
    assert result.headline == "Under 10 20% · 10 to 20 50% · 20 to 30 20% · Over 30 10%"


def test_options_whose_medians_are_all_zero_take_the_mean() -> None:
    rows = [(GEMMA, chances(TEAMS, *one)) for one in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    result = multi().combine(rows)
    assert isinstance(result, poll.SharesResult)
    assert result.shares == pytest.approx(dict.fromkeys(TEAMS, 1 / 3))


def test_the_family_table_has_a_row_per_option_with_the_headline_and_each_family() -> None:
    rows = [
        (GEMMA, chances(TEAMS, 0.6, 0.3, 0.1)),
        (GPT, chances(TEAMS, 0.2, 0.3, 0.5)),
        (DEEPSEEK, None),
    ]
    table = multi().combine(rows).table()
    cells = {line.split()[0]: line.split()[1:] for line in table if line.startswith(TEAMS)}
    assert cells == {
        "Lions": ["40%", "60%", "20%", "-"],
        "Tigers": ["30%", "30%", "30%", "-"],
        "Bears": ["30%", "10%", "50%", "-"],
    }
    assert table[-1].startswith("flag: families disagree · TVD 0.40 between gemma4 and gpt-oss")


def test_an_estimate_gives_whole_percents_summing_to_about_100_rescaled_to_100() -> None:
    parse = multi().parse_estimate(TEAMS)
    got = parse({"chances": {"lions": 50, "Tigers": 25, "Bears ": 20}, "reasoning": "Form."})
    assert got["shares"] == pytest.approx({"Lions": 50 / 95, "Tigers": 25 / 95, "Bears": 20 / 95})
    for bad in (
        {"Lions": 0.5, "Tigers": 0.3, "Bears": 0.2},
        {"Lions": 50, "Tigers": 20, "Bears": 10},
        {"Lions": 60, "Tigers": 40},
        {"Lions": 40, "Tigers": 30, "Bears": 20, "Wolves": 10},
    ):
        with pytest.raises(ValueError):
            parse({"chances": bad})


def numeric_poll(seed: int, question: poll.Forecast) -> poll.Poll:
    models = (GEMMA, GPT, DEEPSEEK)
    return poll.Poll("c", question, "How many?", "A Seed.", seed, models, batch=True)


def test_ranges_reach_every_call_lowest_first_and_options_are_shuffled() -> None:
    panel = commuters()
    ordered = poll.plan(numeric_poll(11, multi(RANGES, ordered=True)), panel, 30)
    assert {a.shown for a in ordered} == {RANGES}
    unordered = poll.plan(numeric_poll(11, multi(RANGES)), panel, 30)
    by_family: dict[str, set[tuple[str, ...]]] = {}
    for a in unordered:
        if a.kind is poll.ESTIMATE:
            by_family.setdefault(a.model.family, set()).add(a.shown)
    assert [len(shown) for shown in by_family.values()] == [3, 3, 3]
    assert len({a.shown for a in unordered if a.kind is poll.VOICE}) > 1


def test_a_yes_no_forecast_stores_no_options() -> None:
    assert poll.question_json(poll.Forecast(ASKED, RESOLVES)) == {
        "kind": "forecast",
        "asked": "2026-11-17",
        "resolves": "2027-03-01",
    }


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "30", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def options(*names: str) -> list[str]:
    return ["--options", "|".join(names)]


def reference(shares: str) -> list[str]:
    return ["--reference", shares, "--reference-source", "Odds"]


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (options(*(f"o{i}" for i in range(13))), "at most 12 --options, not 13"),
        (options("Lions"), "two or more options"),
        (options("Lions", " VOID "), '"void"'),
        (["--ordered"], "--ordered is for a Forecast with --options"),
        (["--ab", str(FORECAST), str(FORECAST)], "--ab compares two variants"),
        ([*options(*TEAMS), *reference("0.4")], "a share per option"),
        (reference("0.2|0.8"), "a yes/no Forecast takes one --reference"),
        ([*options(*TEAMS), *reference("0.5|0.5")], "gives 2 shares for 3 --options"),
        ([*options(*TEAMS), *reference("0.5|0.3|0.1")], "add up to 0.9, not 1"),
    ],
    ids=[
        "13 options",
        "one option",
        "void",
        "ordered yes/no",
        "with --ab",
        "one reference for options",
        "shares for yes/no",
        "too few shares",
        "shares off 1",
    ],
)
def test_a_bad_forecast_ask_is_refused_before_any_run(
    home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], said: str
) -> None:
    fake = PollFake()
    assert cli.main([*FORECAST_POLL, *extra], fake.transport) == 2
    assert said in capsys.readouterr().err
    assert fake.chats == 0
    assert runs.all_runs(open_db(home)) == []


def test_a_reference_share_that_is_not_a_number_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main([*FORECAST_POLL, *options(*TEAMS), *reference("0.5|x|0.5")])
    assert "not a share from 0 to 1 per option" in capsys.readouterr().err


def test_ordered_options_without_a_forecast_are_refused(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), *options(*TEAMS), "--ordered"]
    assert cli.main(args) == 2
    assert "--ordered is for a Forecast with --options" in capsys.readouterr().err


class FamilyFake(PollFake):
    """Each family's Estimates give its own chances, in the order the ask lists the options; the
    prompts are kept as sent."""

    def __init__(self, by_family: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.by_family = by_family
        self.model = ""
        self.prompts: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/show":
            self.model = json.loads(request.content)["model"]
        return super().handle(request)

    def reply(self, ask: str) -> dict[str, Any]:
        self.prompts.append(ask)
        if '"chances"' in ask:
            listed = re.findall(r"^- (.+)$", ask, re.M)
            family = next(f for f in self.by_family if self.model.startswith(f))
            by_option = dict(zip(sorted(listed), self.by_family[family], strict=True))
            return {"chances": by_option, "reasoning": "The draw favours them."}
        return super().reply(ask)


def only_run(home: Path) -> runs.Run:
    (run,) = runs.all_runs(open_db(home))
    return run


def report_of(home: Path) -> tuple[dict[str, Any], str]:
    return header.load((home / "reports" / f"{only_run(home).id}.md").read_text())


def test_a_multi_outcome_forecast_reports_a_chance_per_option(home: Path) -> None:
    """Options sort as Bears, Lions, Tigers, so every family gives Lions 50%."""
    fake = FamilyFake({"gemma4": (30, 50, 20), "gpt-oss": (20, 50, 30), "deepseek": (30, 50, 20)})
    shares = reference("0.2|0.5|0.29")
    assert cli.main([*FORECAST_POLL, *options(*TEAMS), *shares, "--voices"], fake.transport) == 0
    fields, body = report_of(home)
    assert "**Lions 50% · Bears 30% · Tigers 20%**" in body
    assert re.search(r"^Lions +50% +50% +50% +50%$", body, re.M)
    assert re.findall(r"^### (.+)$", body, re.M) == [f"Expects {t}" for t in TEAMS]
    assert (fields["kind"], fields["options"], fields["ordered"]) == (
        "forecast",
        list(TEAMS),
        False,
    )
    assert fields["reference"] == [0.202, 0.5051, 0.2929]
    assert fields["reference_source"] == "Odds" and fields["outcome"] is None
    with closing(open_db(home)) as db:
        assert [c.kind for c in poll_report.charts(db, only_run(home))] == ["shares"]
    assert not [p for p in fake.prompts if "0.29" in p or "Odds" in p]


def test_a_numeric_forecast_asks_and_reports_its_ranges_lowest_first(home: Path) -> None:
    by_family = {f: (20, 40, 10, 30) for f in ("gemma4", "gpt-oss", "deepseek")}
    fake = FamilyFake(by_family)
    assert cli.main([*FORECAST_POLL, *options(*RANGES), "--ordered"], fake.transport) == 0
    estimates = [p for p in fake.prompts if '"chances"' in p]
    assert len(estimates) == 9
    assert all(re.findall(r"^- (.+)$", p, re.M) == list(RANGES) for p in estimates)
    assert all("lowest first" in p for p in estimates)
    fields, body = report_of(home)
    assert "**Under 10 30% · 10 to 20 20% · 20 to 30 40% · Over 30 10%**" in body
    assert fields["options"] == list(RANGES) and fields["ordered"] is True


def test_families_that_disagree_are_called_out_with_their_chances(home: Path) -> None:
    fake = FamilyFake({"gemma4": (10, 80, 10), "gpt-oss": (60, 20, 20), "deepseek": (60, 20, 20)})
    assert cli.main([*FORECAST_POLL, *options(*TEAMS)], fake.transport) == 0
    fields, body = report_of(home)
    assert fields["flag"] == "families_disagree"
    assert "gemma4 says Lions 80% · Tigers 10% · Bears 10%" in body
    assert "gpt-oss says Bears 60% · Lions 20% · Tigers 20%" in body


def test_an_expert_picks_the_option_it_expects(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(FORECAST), "--forecast"]
    assert (
        cli.main([*args, "--resolves", "2099-03-01", *options(*TEAMS)], PollFake().transport) == 0
    )
    assert re.search(r"^pat · (Lions|Tigers|Bears)$", capsys.readouterr().out, re.M)


def test_a_reask_keeps_the_options_and_their_order_and_refuses_its_own(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*FORECAST_POLL, *options(*RANGES), "--ordered"], PollFake().transport) == 0
    first = only_run(home)
    again = [*FORECAST_POLL, "--reask", first.id]
    for own in (options(*RANGES), ["--ordered"]):
        assert cli.main([*again, *own]) == 2
        assert "a re-ask keeps the options" in capsys.readouterr().err
    assert cli.main([*again, *reference("0.1|0.2|0.3|0.4")], PollFake().transport) == 0
    with closing(open_db(home)) as db:
        later = next(r for r in runs.all_runs(db) if r.id != first.id)
        assert later.params["question"]["options"] == list(RANGES)
        assert later.params["question"]["ordered"] is True
        assert forecast.linked(db, later.id) == [first.id, later.id]


def test_a_planned_multi_outcome_forecast_with_a_reference_can_be_discarded(home: Path) -> None:
    db = open_db(home)
    given = create.PollInput(
        "c1",
        FORECAST,
        "forecast",
        options=TEAMS,
        resolves=date(2099, 3, 1),
        reference=(0.2, 0.5, 0.3),
        reference_source="Odds",
    )
    made = create.poll(db, config.load(home, env={}), given)
    assert isinstance(made, create.Planned)
    assert forecast.shares_reference(db, made.run.id) == forecast.SharesReference(
        (0.2, 0.5, 0.3), "Odds"
    )
    runs.discard(db, home, made.run.id)
    assert runs.all_runs(db) == []


def test_the_migration_keeps_every_recorded_outcome_in_order_and_takes_an_option(
    tmp_path: Path,
) -> None:
    before = tmp_path / "before"
    before.mkdir()
    for f in MIGRATIONS.iterdir():
        if f.name.endswith(".sql") and not f.name.startswith("013"):
            (before / f.name).write_text(f.read_text())
    home = tmp_path / "home"
    db = open_db(home, before)
    run_id = add(db, {GEMMA: [40]})
    forecast.record(db, run_id, forecast.Outcome.YES, "first read", date(2027, 3, 2))
    forecast.record(db, run_id, forecast.Outcome.NO, "council minutes", date(2027, 3, 3))
    db.close()

    db = open_db(home)
    assert [(r.outcome, r.note) for r in forecast.resolutions(db, run_id)] == [
        ("yes", "first read"),
        ("no", "council minutes"),
    ]
    db.execute(
        "INSERT INTO resolutions (question, outcome, recorded_on) VALUES (?, 'Lions', '2027-03-04')",
        (run_id,),
    )
    outcomes = db.execute("SELECT outcome FROM resolutions ORDER BY id").fetchall()
    assert [r["outcome"] for r in outcomes] == ["yes", "no", "Lions"]
