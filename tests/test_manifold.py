import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_forecast import SentFake, report, run_ids
from test_next_step import held_by_another_process
from test_poll import AUDIENCE, FORECAST, MAIN_STREET

from polloi import cli, config, create, forecast, manifold, runs
from polloi.report import header
from polloi.store import open_db
from polloi.ui import start

MARKETS = Path(__file__).parent / "fixtures" / "manifold"
OPEN = json.loads((MARKETS / "binary-open.json").read_text())
CLOSES = datetime.now(UTC).replace(microsecond=0) + timedelta(days=40)
ASK = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "30", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


class LinkedFake(SentFake):
    """Answers Manifold from the recorded markets under fixtures/manifold, by slug or by id, and
    every other host as SentFake. The open market closes at `closes`, CLOSES by default, so it
    stays open; `price` sets its probability, `pad` adds a description of that many bytes, and
    `resolved_as` names the recorded market whose resolution it takes. Manifold stops answering
    after `down_after` requests, and `during` runs as each one arrives."""

    def __init__(
        self,
        price: float | None = None,
        down_after: int | None = None,
        closes: datetime = CLOSES,
        pad: int = 0,
        resolved_as: str | None = None,
        during: Callable[[], object] | None = None,
    ) -> None:
        super().__init__()
        self.price = price
        self.down_after = down_after
        self.closes = closes
        self.pad = pad
        self.resolved_as = resolved_as
        self.during = during
        self.manifold: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.host != "api.manifold.markets":
            return super().handle(request)
        down = self.down_after is not None and len(self.manifold) >= self.down_after
        self.manifold.append(request.url.path)
        if down:
            raise httpx2.ConnectError("Connection refused", request=request)
        if self.during:
            self.during()
        for file in sorted(MARKETS.glob("*.json")):
            market: dict[str, Any] = json.loads(file.read_text())
            if request.url.path in (
                f"/v0/slug/{market.get('slug')}",
                f"/v0/market/{market.get('id')}",
            ):
                if market["id"] == OPEN["id"]:
                    market["closeTime"] = self.closes.timestamp() * 1000
                    market["probability"] = self.price or market["probability"]
                    if self.pad:
                        market["description"] = "x" * self.pad
                    if self.resolved_as:
                        settled = json.loads((MARKETS / f"{self.resolved_as}.json").read_text())
                        resolution = ("isResolved", "resolution", "resolutionProbability")
                        market |= {k: settled[k] for k in resolution}
                return httpx2.Response(200, json=market)
        return httpx2.Response(404, json=json.loads((MARKETS / "not-found.json").read_text()))


def market(name: str) -> dict[str, Any]:
    return json.loads((MARKETS / f"{name}.json").read_text())


def test_a_linked_forecast_takes_the_markets_price_its_close_date_and_shows_its_source(
    home: Path,
) -> None:
    fake = LinkedFake()
    assert cli.main([*ASK, "--link", OPEN["url"]], fake.transport) == 0
    (run_id,) = run_ids(home)
    fields, _ = header.load(report(home, run_id).read_text())
    assert fields["reference"] == OPEN["probability"]
    assert fields["reference_source"] == fields["resolution_source"] == OPEN["url"]
    assert fields["market_title"] == OPEN["question"]
    assert fields["resolves"] == str(CLOSES.astimezone().date())
    assert list(fields).index("resolution_source") == list(fields).index("question") + 1
    assert forecast.reference(open_db(home), run_id).fetched_at  # type: ignore[union-attr]
    assert fake.manifold == [f"/v0/slug/{OPEN['slug']}"]


def test_the_market_never_reaches_a_prompt(home: Path) -> None:
    fake = LinkedFake(price=0.4321)
    assert cli.main([*ASK, "--link", OPEN["slug"]], fake.transport) == 0
    told = ("0.4321", "43%", OPEN["slug"], OPEN["question"], "manifold")
    chats = [s for s in fake.sent if '"messages"' in s]
    assert chats and not [s for s in chats if any(t in s for t in told)]
    stored = open_db(home).execute("SELECT messages FROM report_prompts").fetchall()
    assert stored and not [m for (m,) in stored if any(t in m for t in told)]


def test_an_explicit_resolves_date_wins_over_the_markets_close(home: Path) -> None:
    args = [*ASK, "--resolves", "2099-03-01", "--link", f"manifold.markets/x/{OPEN['slug']}"]
    assert cli.main(args, LinkedFake().transport) == 0
    fields, _ = header.load(report(home, run_ids(home)[0]).read_text())
    assert fields["resolves"] == "2099-03-01"


def closed_on(name: str) -> str:
    return str(datetime.fromtimestamp(market(name)["closeTime"] / 1000, UTC).astimezone().date())


@pytest.mark.parametrize(
    ("extra", "error", "asked"),
    [
        (["--link", market("binary-closed")["slug"]], f"closed on {closed_on('binary-closed')}", 1),
        (["--link", market("binary-resolved")["url"]], "already resolved NO", 1),
        (["--link", market("pseudo-numeric")["slug"]], "is a PSEUDO_NUMERIC market", 1),
        (["--link", "no-such-market"], "--link no-such-market: Manifold has no such market", 1),
        (["--link", "https://example.com/a/b"], "is not a Manifold market's URL", 0),
        (["--link", "https://manifold.markets/group/politics"], "is not a Manifold market's", 0),
        (["--link", "manifold.markets/browse/x"], "is not a Manifold market's URL", 0),
        (
            ["--link", "https://manifold.markets/someone/calibration"],
            "is not a Manifold market's",
            0,
        ),
        (["--link", OPEN["slug"], "--reference", "0.4", "--reference-source", "K"], "drop", 0),
        (["--link", OPEN["slug"], "--options", "a|b"], "takes the options from the market", 0),
    ],
)
def test_a_link_that_cannot_settle_a_forecast_is_refused_and_creates_no_run(
    home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], error: str, asked: int
) -> None:
    fake = LinkedFake()
    assert cli.main([*ASK, "--resolves", "2099-03-01", *extra], fake.transport) == 2
    assert error in capsys.readouterr().err
    assert run_ids(home) == [] and len(fake.manifold) == asked


def test_a_link_without_forecast_is_refused(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET), "--link", OPEN["slug"]]
    fake = LinkedFake()
    assert cli.main(args, fake.transport) == 2
    assert "--link is for a Forecast" in capsys.readouterr().err
    assert fake.manifold == []


def test_manifold_out_of_reach_refuses_the_ask_and_creates_nothing(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*ASK, "--link", OPEN["slug"]], LinkedFake(down_after=0).transport) == 2
    assert "cannot reach Manifold (Connection refused)" in capsys.readouterr().err
    assert run_ids(home) == []


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (["--reference", "0.4", "--reference-source", "K"], "drop --reference and"),
        (["--reference-source", "K"], "drop --reference and"),
        (["--options", "a|b"], "--link takes the options from the market, so drop --options"),
        (["--ordered"], "--link takes the options from the market, so drop --ordered"),
    ],
)
def test_a_flag_conflict_is_refused_before_any_request_even_with_manifold_down(
    home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], error: str
) -> None:
    fake = LinkedFake(down_after=0)
    assert cli.main([*ASK, "--link", OPEN["slug"], *extra], fake.transport) == 2
    assert error in capsys.readouterr().err
    assert fake.manifold == [] and run_ids(home) == []


def test_an_answer_larger_than_any_market_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = LinkedFake(pad=3 * 1024 * 1024)
    assert cli.main([*ASK, "--link", OPEN["slug"]], fake.transport) == 2
    assert "Manifold's answer is over 2 MiB, larger than any market" in capsys.readouterr().err
    assert run_ids(home) == []


def test_a_market_closing_today_asks_for_resolves_without_blaming_a_flag_never_given(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class OnCloseDay(date):
        @classmethod
        def today(cls) -> "OnCloseDay":
            day = CLOSES.astimezone().date()
            return cls(day.year, day.month, day.day)

    monkeypatch.setattr(create, "date", OnCloseDay)
    assert cli.main([*ASK, "--link", OPEN["slug"]], LinkedFake().transport) == 2
    err = capsys.readouterr().err
    assert f"--link {OPEN['slug']} closes today" in err and "pass --resolves DATE" in err
    assert "must come after today" not in err and run_ids(home) == []


def test_a_lookup_gives_up_after_its_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def stalls(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        raise AssertionError("not reached")

    monkeypatch.setattr(manifold, "TIMEOUT", 0.05)
    with pytest.raises(manifold.Unreachable, match="no answer in 0.05 seconds"):
        manifold.by_slug("anything", httpx2.MockTransport(stalls))


def test_a_reask_keeps_the_resolution_source_and_takes_a_fresh_reference(home: Path) -> None:
    first_fake = LinkedFake(price=0.3)
    assert cli.main([*ASK, "--link", OPEN["url"]], first_fake.transport) == 0
    (first,) = run_ids(home)
    again = LinkedFake(price=0.6)
    assert cli.main([*ASK, "--reask", first], again.transport) == 0
    (second,) = (r for r in run_ids(home) if r != first)
    assert again.manifold == [f"/v0/market/{OPEN['id']}"]
    db = open_db(home)
    references = [forecast.reference(db, r) for r in (first, second)]
    assert [r.p for r in references if r] == [0.3, 0.6]
    fields, _ = header.load(report(home, second).read_text())
    assert (fields["resolution_source"], fields["market_title"]) == (OPEN["url"], OPEN["question"])
    assert db.execute("SELECT count(*) FROM resolution_sources").fetchone()[0] == 1


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (["--link", OPEN["slug"]], "a re-ask keeps the Resolution source of the run it re-asks"),
        (["--reference", "0.4", "--reference-source", "K"], "the Reference is the Resolution"),
    ],
)
def test_a_reask_of_a_linked_question_refuses_its_own_link_or_reference(
    home: Path, capsys: pytest.CaptureFixture[str], extra: list[str], error: str
) -> None:
    assert cli.main([*ASK, "--link", OPEN["slug"]], LinkedFake().transport) == 0
    (first,) = run_ids(home)
    capsys.readouterr()
    assert cli.main([*ASK, "--reask", first, *extra], LinkedFake().transport) == 2
    assert error in capsys.readouterr().err
    assert run_ids(home) == [first]


def test_discarding_a_planned_linked_forecast_deletes_its_resolution_source(home: Path) -> None:
    db = open_db(home)
    cfg = config.load(home, env={})
    given = create.PollInput("c1", FORECAST, "forecast", link=OPEN["slug"])
    made = create.poll(db, cfg, given, transport=LinkedFake().transport)
    assert isinstance(made, create.Planned)
    assert forecast.resolution_source(db, made.run.id) is not None
    runs.discard(db, home, made.run.id)
    assert db.execute("SELECT count(*) FROM resolution_sources").fetchone()[0] == 0


def test_link_refusals_read_on_a_form_without_flag_syntax(home: Path) -> None:
    db: sqlite3.Connection = open_db(home)
    cfg = config.load(home, env={})
    later = date.today() + timedelta(days=30)
    names = (
        "binary-closed",
        "binary-resolved",
        "pseudo-numeric",
        "multiple-choice-independent",
        "multi-numeric-independent",
        "multiple-choice-mkt",
    )
    slugs = [market(name)["slug"] for name in names]
    for link in (*slugs, "nope", "a/b/c"):
        given = create.PollInput("c1", FORECAST, "forecast", resolves=later, link=link)
        result = create.poll(db, cfg, given, transport=LinkedFake().transport)
        assert isinstance(result, create.Refused)
        for text in (
            result.refusals[0].labelled(start.words),
            result.refusals[0].beside(start.words),
        ):
            assert not any(s in text for s in ("--", "|", "{")), text


@pytest.mark.parametrize(
    ("link", "slug"),
    [
        ("https://manifold.markets/someone/will-it", "will-it"),
        ("manifold.markets/someone/will-it?r=abc", "will-it"),
        ("https://www.manifold.markets/someone/will-it/", "will-it"),
        (" will-it ", "will-it"),
        ("https://example.com/someone/will-it", None),
        ("https://manifold.markets/will-it", None),
        ("will it", None),
        ("https://manifold.markets/group/politics", None),
        ("https://manifold.markets/Browse/x", None),
        ("manifold.markets/news/election", None),
        ("https://manifold.markets/topic/ai", None),
        ("https://manifold.markets/someone/calibration", None),
        ("https://manifold.markets/groupie/will-it", "will-it"),
    ],
)
def test_a_link_is_a_manifold_url_or_slug(link: str, slug: str | None) -> None:
    assert manifold.slug(link) == slug


def linked_run(home: Path) -> str:
    assert cli.main([*ASK, "--link", OPEN["slug"]], LinkedFake().transport) == 0
    return run_ids(home)[-1]


@pytest.mark.parametrize(
    ("resolved_as", "outcome", "how"),
    [
        ("binary-resolved-yes", "yes", ""),
        ("binary-resolved", "no", ""),
        ("binary-resolved-cancel", "void", " · Manifold cancelled the market"),
        ("binary-resolved-mkt", "void", " · Manifold settled MKT at 50%"),
    ],
)
def test_resolve_records_how_a_linked_market_resolved(
    home: Path, capsys: pytest.CaptureFixture[str], resolved_as: str, outcome: str, how: str
) -> None:
    run_id = linked_run(home)
    capsys.readouterr()
    assert cli.main(["resolve"], LinkedFake(resolved_as=resolved_as).transport) == 0
    resolution = forecast.resolution(open_db(home), run_id)
    assert resolution and resolution.outcome == outcome
    assert resolution.note == f"auto: {OPEN['url']}{how}"
    fields, _ = header.load(report(home, run_id).read_text())
    assert (fields["outcome"], fields["outcome_note"]) == (outcome, resolution.note)
    out = capsys.readouterr().out
    assert out.startswith(f"Recorded {outcome} for ")
    assert out.rstrip().endswith("No overdue Forecasts.")


def test_a_hand_outcome_stays_and_resolve_stops_asking_manifold_about_it(home: Path) -> None:
    run_id = linked_run(home)
    assert cli.main(["resolve", run_id, "no", "--note", "by hand"]) == 0
    fake = LinkedFake(resolved_as="binary-resolved-yes")
    assert cli.main(["resolve"], fake.transport) == 0
    assert fake.manifold == []
    resolution = forecast.resolution(open_db(home), run_id)
    assert resolution and (resolution.outcome, resolution.note) == ("no", "by hand")


def test_an_outcome_recorded_while_manifold_answers_is_never_replaced(home: Path) -> None:
    run_id = linked_run(home)

    def by_hand() -> None:
        forecast.record(open_db(home), run_id, forecast.Outcome.NO, "by hand", date.today())

    fake = LinkedFake(resolved_as="binary-resolved-yes", during=by_hand)
    assert cli.main(["resolve"], fake.transport) == 0
    assert [r.outcome for r in forecast.resolutions(open_db(home), run_id)] == ["no"]
    assert outcome_in_header(home, run_id) is None


def outcome_in_header(home: Path, run_id: str) -> object:
    return header.load(report(home, run_id).read_text())[0]["outcome"]


def test_a_hand_resolve_corrects_an_automatic_one(home: Path) -> None:
    run_id = linked_run(home)
    assert cli.main(["resolve"], LinkedFake(resolved_as="binary-resolved-cancel").transport) == 0
    assert cli.main(["resolve", run_id, "yes"]) == 0
    assert [r.outcome for r in forecast.resolutions(open_db(home), run_id)] == ["void", "yes"]
    assert outcome_in_header(home, run_id) == "yes"


def test_manifold_failing_mid_pass_keeps_what_was_recorded_and_still_lists_overdue(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = linked_run(home), linked_run(home)
    capsys.readouterr()
    fake = LinkedFake(resolved_as="binary-resolved-yes", down_after=1)
    assert cli.main(["resolve"], fake.transport) == 0
    db = open_db(home)
    assert forecast.resolution(db, first) and forecast.resolution(db, second) is None
    out = capsys.readouterr()
    assert "warning: cannot reach Manifold (Connection refused)" in out.err
    assert out.out.rstrip().endswith("No overdue Forecasts.")

    down = LinkedFake(down_after=0).transport
    lines, reached, *_ = forecast.fetch_linked(db, home, date.today(), down)
    assert not reached and [line.level for line in lines] == ["warning"]
    up = LinkedFake(resolved_as="binary-resolved-yes").transport
    lines, reached, *_ = forecast.fetch_linked(db, home, date.today(), up)
    assert reached and forecast.resolution(db, second)


@pytest.mark.parametrize("resolved_as", ["binary-resolved-yes", None])
def test_a_pass_cut_after_manifold_answered_still_says_manifold_was_reached(
    home: Path, resolved_as: str | None
) -> None:
    first, second = linked_run(home), linked_run(home)
    db = open_db(home)
    cut = LinkedFake(resolved_as=resolved_as, down_after=1).transport
    lines, reached, *_ = forecast.fetch_linked(db, home, date.today(), cut)
    assert reached and lines[-1].level == "warning"
    assert bool(forecast.resolution(db, first)) == bool(resolved_as)
    assert forecast.resolution(db, second) is None


def test_resolve_makes_no_request_without_a_linked_forecast_awaiting_an_outcome(
    home: Path,
) -> None:
    assert cli.main([*ASK, "--resolves", "2099-03-01"], LinkedFake().transport) == 0
    fake = LinkedFake()
    assert cli.main(["resolve"], fake.transport) == 0
    assert fake.manifold == []


def test_resolve_leaves_a_linked_run_that_is_not_done_for_a_later_resolve(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = open_db(home)
    given = create.PollInput("c1", FORECAST, "forecast", link=OPEN["slug"])
    made = create.poll(db, config.load(home, env={}), given, transport=LinkedFake().transport)
    assert isinstance(made, create.Planned)
    fake = LinkedFake(resolved_as="binary-resolved-yes")
    for _ in range(2):
        assert cli.main(["resolve"], fake.transport) == 0
        (line,) = capsys.readouterr().err.splitlines()
        assert f"run {made.run.id} is planned" in line
    assert len(fake.manifold) == 2 and forecast.resolution(db, made.run.id) is None


def test_resolve_leaves_a_linked_run_a_live_process_holds_until_it_lets_go(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = linked_run(home)
    capsys.readouterr()
    fake = LinkedFake(resolved_as="binary-resolved-yes")
    with held_by_another_process(home, run_id) as holder:
        assert cli.main(["resolve"], fake.transport) == 0
    assert f"run {run_id} is running in process {holder.pid}" in capsys.readouterr().err
    assert forecast.resolution(open_db(home), run_id) is None
    assert cli.main(["resolve"], fake.transport) == 0
    assert forecast.resolution(open_db(home), run_id)


@pytest.mark.parametrize(("market_id", "pad"), [("gone", 0), (OPEN["id"], 3 * 1024 * 1024)])
def test_a_market_manifold_cannot_give_is_left_to_resolve_by_hand(
    home: Path, capsys: pytest.CaptureFixture[str], market_id: str, pad: int
) -> None:
    run_id = linked_run(home)
    open_db(home).execute("UPDATE resolution_sources SET market_id = ?", (market_id,))
    capsys.readouterr()
    fake = LinkedFake(pad=pad, resolved_as="binary-resolved-yes")
    assert cli.main(["resolve"], fake.transport) == 0
    assert f"resolve run {run_id} by hand" in capsys.readouterr().err
    assert forecast.resolution(open_db(home), run_id) is None
