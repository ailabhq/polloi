from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_forecast import SentFake, report, run_ids
from test_manifold import ASK, CLOSES, home, market

from polloi import cli, forecast
from polloi.report import header
from polloi.store import open_db

__all__ = ["home"]


def opened(name: str) -> dict[str, Any]:
    """The recorded market as it stood before it resolved: open until CLOSES."""
    m = market(name)
    for key in ("resolution", "resolutionTime", "resolutionProbability", "resolverId"):
        m.pop(key, None)
    return m | {"isResolved": False, "closeTime": CLOSES.timestamp() * 1000}


class MarketFake(SentFake):
    """Answers Manifold with `market` for its slug or id, and every other host as SentFake."""

    def __init__(self, market: dict[str, Any]) -> None:
        super().__init__()
        self.market = market
        self.manifold: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.host != "api.manifold.markets":
            return super().handle(request)
        self.manifold.append(request.url.path)
        known = (f"/v0/slug/{self.market['slug']}", f"/v0/market/{self.market['id']}")
        if request.url.path in known:
            return httpx2.Response(200, json=self.market)
        return httpx2.Response(404, json={"message": "Contract not found"})


def ask(home: Path, fake: MarketFake) -> str:
    assert cli.main([*ASK, "--link", fake.market["url"]], fake.transport) == 0
    return run_ids(home)[-1]


def fields(home: Path, run_id: str) -> dict[str, Any]:
    return header.load(report(home, run_id).read_text())[0]


@pytest.mark.parametrize(
    ("name", "ordered"), [("multiple-choice-resolved", False), ("multi-numeric-resolved", True)]
)
def test_a_linked_market_gives_its_answers_as_options_and_its_prices_as_the_reference(
    home: Path, name: str, ordered: bool
) -> None:
    fake = MarketFake(opened(name))
    run_id = ask(home, fake)
    answers = fake.market["answers"]
    got = fields(home, run_id)
    assert got["options"] == [a["text"] for a in answers]
    assert got["ordered"] is ordered
    assert got["reference"] == pytest.approx([a["probability"] for a in answers], abs=1e-4)
    assert got["reference_source"] == got["resolution_source"] == fake.market["url"]
    assert got["market_title"] == fake.market["question"]
    assert got["resolves"] == str(CLOSES.astimezone().date())
    assert forecast.shares_reference(open_db(home), run_id)


def test_the_market_never_reaches_a_prompt_but_its_answers_do(home: Path) -> None:
    fake = MarketFake(opened("multiple-choice-resolved"))
    ask(home, fake)
    chats = [s for s in fake.sent if '"messages"' in s]
    told = (fake.market["slug"], fake.market["question"], "manifold")
    assert chats and not [s for s in chats if any(t in s for t in told)]
    assert all(a["text"] in "".join(chats) for a in fake.market["answers"])


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("multiple-choice-independent", "whose answers each resolve on their own"),
        ("multi-numeric-independent", "whose answers each resolve on their own"),
        ("pseudo-numeric", "is a PSEUDO_NUMERIC market"),
        ("multiple-choice-mkt", "has 30 answers, and a Forecast takes 2 to 12 options"),
    ],
)
def test_a_market_whose_answers_cannot_be_a_forecasts_options_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str], name: str, error: str
) -> None:
    fake = MarketFake(opened(name))
    assert cli.main([*ASK, "--link", fake.market["slug"]], fake.transport) == 2
    assert error in capsys.readouterr().err
    assert run_ids(home) == []


@pytest.mark.parametrize(
    ("text", "error"), [(" NEVER ", "cannot tell apart"), ("Void", 'has an answer named "void"')]
)
def test_answers_a_forecast_cannot_ask_as_options_are_refused(
    home: Path, capsys: pytest.CaptureFixture[str], text: str, error: str
) -> None:
    m = opened("multiple-choice")
    first, second, *rest = m["answers"]
    fake = MarketFake(m | {"answers": [first, second | {"text": text}, *rest]})
    assert cli.main([*ASK, "--link", m["slug"]], fake.transport) == 2
    assert error in capsys.readouterr().err
    assert run_ids(home) == []


def trimmed(m: dict[str, Any]) -> dict[str, Any]:
    """The market with its first 12 answers, the most a Forecast takes."""
    return m | {"answers": m["answers"][:12]}


@pytest.mark.parametrize(
    ("name", "outcome", "how"),
    [
        ("multiple-choice-resolved", "Jordan Pike (D)", ""),
        ("multi-numeric-resolved", "7 - 7.99", ""),
        ("multiple-choice-cancel", "void", " · Manifold cancelled the market"),
        ("multi-numeric-cancel", "void", " · Manifold cancelled the market"),
        ("multiple-choice-mkt", "void", " · Manifold settled MKT"),
    ],
)
def test_resolve_records_the_option_a_linked_market_resolved_to(
    home: Path, capsys: pytest.CaptureFixture[str], name: str, outcome: str, how: str
) -> None:
    fake = MarketFake(trimmed(opened(name)))
    run_id = ask(home, fake)
    capsys.readouterr()
    fake.market = trimmed(market(name))
    assert cli.main(["resolve"], fake.transport) == 0
    resolution = forecast.resolution(open_db(home), run_id)
    assert resolution and resolution.outcome == outcome
    assert resolution.note == f"auto: {fake.market['url']}{how}"
    got = fields(home, run_id)
    assert (got["outcome"], got["outcome_note"]) == (outcome, resolution.note)
    score = "rps" if got["ordered"] else "brier"
    assert (got[score] is None) == (outcome == "void")
    assert capsys.readouterr().out.startswith(f"Recorded {outcome} for ")


def test_a_winner_added_after_the_question_was_asked_resolves_void(home: Path) -> None:
    name = "multi-numeric-resolved"
    resolved = market(name)
    winner = next(a for a in resolved["answers"] if a["id"] == resolved["resolution"])
    asked = opened(name)
    fake = MarketFake(asked | {"answers": [a for a in asked["answers"] if a["id"] != winner["id"]]})
    run_id = ask(home, fake)
    later = (datetime.now(UTC) + timedelta(minutes=1)).timestamp() * 1000
    late = winner | {"createdTime": later}
    fake.market = resolved | {
        "answers": [late if a["id"] == winner["id"] else a for a in resolved["answers"]]
    }
    assert cli.main(["resolve"], fake.transport) == 0
    resolution = forecast.resolution(open_db(home), run_id)
    assert resolution and resolution.outcome == "void"
    assert f'Manifold\'s winner "{winner["text"]}" was added after' in str(resolution.note)


def test_a_winner_that_names_no_option_but_was_there_at_the_ask_is_left_to_resolve_by_hand(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "multiple-choice-resolved"
    fake = MarketFake(opened(name))
    run_id = ask(home, fake)
    capsys.readouterr()
    resolved = market(name)
    fake.market = resolved | {
        "answers": [
            a | {"text": "Renamed"} if a["id"] == resolved["resolution"] else a
            for a in resolved["answers"]
        ]
    }
    assert cli.main(["resolve"], fake.transport) == 0
    err = capsys.readouterr().err
    assert '"Renamed", which is not one of its options or void' in err
    assert f"resolve run {run_id} by hand" in err
    assert forecast.resolution(open_db(home), run_id) is None


def test_a_reask_keeps_the_options_and_takes_fresh_prices(home: Path) -> None:
    fake = MarketFake(opened("multiple-choice-resolved"))
    first = ask(home, fake)
    moved = [
        a | {"probability": p} for a, p in zip(fake.market["answers"], (0.3, 0.7), strict=True)
    ]
    fake.market = fake.market | {"answers": moved}
    assert cli.main([*ASK, "--reask", first], fake.transport) == 0
    second = run_ids(home)[-1]
    got = fields(home, second)
    assert got["options"] == fields(home, first)["options"]
    assert got["reference"] == [0.3, 0.7]
    assert fake.manifold[-1] == f"/v0/market/{fake.market['id']}"


def test_a_reask_is_refused_once_the_markets_answers_differ_from_the_options(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = MarketFake(opened("multiple-choice-resolved"))
    first = ask(home, fake)
    capsys.readouterr()
    added = {"id": "new", "text": "Someone else", "probability": 0.1, "createdTime": 1}
    fake.market = fake.market | {"answers": [*fake.market["answers"], added]}
    assert cli.main([*ASK, "--reask", first], fake.transport) == 2
    assert "has answers now that differ from the options" in capsys.readouterr().err
    assert run_ids(home) == [first]


def renamed(m: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    return m | {"answers": [a | {"text": names.get(a["id"], a["text"])} for a in m["answers"]]}


def test_a_winner_renamed_to_another_options_text_is_never_taken_for_that_option(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "multiple-choice-resolved"
    fake = MarketFake(opened(name))
    run_id = ask(home, fake)
    capsys.readouterr()
    resolved = market(name)
    winner = resolved["resolution"]
    other = next(a for a in resolved["answers"] if a["id"] != winner)
    fake.market = renamed(resolved, {winner: other["text"], other["id"]: "zzz"})
    assert cli.main(["resolve"], fake.transport) == 0
    assert f"resolve run {run_id} by hand" in capsys.readouterr().err
    assert forecast.resolution(open_db(home), run_id) is None


def test_a_winner_recreated_under_a_new_id_is_left_to_resolve_by_hand(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "multiple-choice-resolved"
    fake = MarketFake(opened(name))
    run_id = ask(home, fake)
    capsys.readouterr()
    resolved = market(name)
    recreated = [
        a | {"id": "recreated"} if a["id"] == resolved["resolution"] else a
        for a in resolved["answers"]
    ]
    fake.market = resolved | {"answers": recreated, "resolution": "recreated"}
    assert cli.main(["resolve"], fake.transport) == 0
    assert f"resolve run {run_id} by hand" in capsys.readouterr().err
    assert forecast.resolution(open_db(home), run_id) is None


@pytest.mark.parametrize("how", ["YES", "NO"])
def test_a_typed_forecast_whose_market_became_yes_no_is_left_to_resolve_by_hand(
    home: Path, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    fake = MarketFake(opened("multiple-choice-resolved"))
    run_id = ask(home, fake)
    capsys.readouterr()
    binary = market("binary-resolved")
    fake.market = binary | {k: fake.market[k] for k in ("id", "slug", "url")} | {"resolution": how}
    assert cli.main(["resolve"], fake.transport) == 0
    err = capsys.readouterr().err
    assert f"resolve run {run_id} by hand" in err
    assert forecast.resolution(open_db(home), run_id) is None


def test_a_market_that_prices_every_answer_at_zero_is_refused_on_the_ask(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m = opened("multiple-choice-resolved")
    fake = MarketFake(m | {"answers": [a | {"probability": 0} for a in m["answers"]]})
    assert cli.main([*ASK, "--link", m["slug"]], fake.transport) == 2
    assert "prices every answer at 0%" in capsys.readouterr().err
    assert run_ids(home) == []


def test_a_reask_is_refused_once_the_market_prices_every_answer_at_zero(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = MarketFake(opened("multiple-choice-resolved"))
    first = ask(home, fake)
    capsys.readouterr()
    fake.market = fake.market | {
        "answers": [a | {"probability": 0} for a in fake.market["answers"]]
    }
    assert cli.main([*ASK, "--reask", first], fake.transport) == 2
    assert "prices every answer at 0%" in capsys.readouterr().err
    assert run_ids(home) == [first]
