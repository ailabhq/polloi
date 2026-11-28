import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_poll import (
    AUDIENCE,
    MAIN_STREET,
    OPTIONS_ARG,
    PollFake,
    commuters,
    expert_panel,
    one_idea,
)

from polloi import cli, config, create, poll, runs
from polloi.anchors import Anchor, parse_anchors
from polloi.report import header
from polloi.store import open_db

EXAMPLE = Path(__file__).parent.parent / "examples" / "anchors" / "election-confidence.txt"
SOURCE = "Pew Research Center, American Trends Panel Wave 200, fielded 2026-09-28 to 2026-10-04"
ANCHOR = (
    "- Is the economy getting better?\n"
    "  Better 26% · Worse 39% · About the same 34%\n"
    f"  source: {SOURCE}\n"
    "  population: U.S. adults\n"
)
QUESTION = "Is the economy getting better?"
BAD = {
    "no Anchor": "\n  \n",
    "a line before the first Anchor": "Better 26%\n" + ANCHOR,
    "no question": ANCHOR.replace(f"- {QUESTION}", "-"),
    "no source": ANCHOR.replace(f"  source: {SOURCE}\n", ""),
    "no population": ANCHOR.replace("  population: U.S. adults\n", ""),
    "no split": ANCHOR.replace("  Better 26% · Worse 39% · About the same 34%\n", ""),
    "an unreadable split": ANCHOR.replace("Worse 39%", "Worse, mostly"),
    "one option": ANCHOR.replace("Better 26% · Worse 39% · About the same 34%", "Better 100%"),
    "an option twice": ANCHOR.replace("Worse 39%", "better 39%"),
    "a sum outside the band": ANCHOR.replace("Worse 39%", "Worse 29%"),
    "a source twice": ANCHOR + "  source: Ipsos Consumer Tracker, wave 150\n",
    "a population twice": ANCHOR + "  population: U.S. voters\n",
    "an option over 100": ANCHOR.replace(
        "Better 26% · Worse 39% · About the same 34%", "Yes 101% · No 0%"
    ),
    "11 Anchors": ANCHOR * 11,
}
"""Anchors text `create` refuses on its own, one fault each."""


def test_the_example_file_gives_each_anchor_its_question_split_source_and_population() -> None:
    parsed = parse_anchors(EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(parsed, tuple) and len(parsed) == 3
    assert parsed[0] == Anchor(
        "Do you think the elections this November in the United States will be run and"
        " administered…",
        (("Very well", 17), ("Somewhat well", 50), ("Not too well", 25), ("Not at all well", 7)),
        SOURCE,
        "U.S. adults",
    )


def test_a_decimal_percent_and_a_split_over_two_lines_read_as_one_split() -> None:
    text = ANCHOR.replace(" · About the same 34%", "\n  About the same 34.5%")
    [anchor] = parse_anchors(text)
    assert isinstance(anchor, Anchor)
    assert anchor.split == (("Better", 26), ("Worse", 39), ("About the same", 34.5))


@pytest.mark.parametrize("fault", BAD)
def test_each_faulty_anchors_text_is_refused_on_its_field_and_creates_no_run(
    db: sqlite3.Connection, cfg: config.Config, fault: str
) -> None:
    result = create.poll(db, cfg, create.PollInput("c1", MAIN_STREET, anchors=BAD[fault]))
    assert isinstance(result, create.Refused)
    assert [r.field for r in result.refusals] == ["anchors"]
    assert runs.all_runs(db) == []


def test_a_split_that_does_not_add_up_to_about_100_names_the_anchor_and_its_sum() -> None:
    refused = parse_anchors(ANCHOR + "\n" + BAD["a sum outside the band"])
    assert isinstance(refused, list)
    assert [r.cli(cli.words) for r in refused] == [
        "Anchor 2's percentages add up to 89, not about 100"
    ]


@pytest.mark.parametrize("total", [90, 110])
def test_a_split_at_either_end_of_the_band_is_taken(total: int) -> None:
    text = ANCHOR.replace("About the same 34%", f"About the same {total - 65}%")
    assert isinstance(parse_anchors(text), tuple)


@pytest.mark.parametrize(
    ("fault", "named"),
    [
        ("a source twice", "source:"),
        ("a population twice", "population:"),
        ("an option over 100", "Yes 101%"),
    ],
)
def test_a_repeated_line_or_an_option_over_100_names_the_anchor_and_what_is_wrong(
    fault: str, named: str
) -> None:
    refused = parse_anchors(ANCHOR + "\n" + BAD[fault])
    assert isinstance(refused, list) and len(refused) == 1
    assert refused[0].cli(cli.words).startswith("Anchor 2 ")
    assert named in refused[0].cli(cli.words)


def test_a_file_that_starts_with_a_byte_order_mark_stores_the_same_anchors(
    db: sqlite3.Connection, cfg: config.Config, tmp_path: Path
) -> None:
    marked = tmp_path / "marked.txt"
    marked.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8-sig")
    params: list[Any] = []
    for path in (EXAMPLE, marked):
        text = path.read_text(encoding="utf-8")
        result = create.poll(db, cfg, create.PollInput("c1", MAIN_STREET, anchors=text))
        assert isinstance(result, create.Planned)
        params.append(result.run.params["anchors"])
    assert params[0] == params[1]


def test_a_pasted_text_with_other_spacing_and_line_endings_stores_the_same_params(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    filed = EXAMPLE.read_text(encoding="utf-8")
    pasted = "\r\n\r\n".join(
        "\r\n".join("\t" + "  ".join(line.split()) + "  " for line in block.splitlines())
        for block in filed.split("\n\n")
    )
    params: list[Any] = []
    for text in (filed, pasted):
        result = create.poll(db, cfg, create.PollInput("c1", MAIN_STREET, anchors=text))
        assert isinstance(result, create.Planned)
        params.append(result.run.params["anchors"])
    assert params[0] == params[1]
    assert len(params[0]) == 3


def test_a_poll_without_anchors_stores_no_anchors_param(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    result = create.poll(db, cfg, create.PollInput("c1", MAIN_STREET))
    assert isinstance(result, create.Planned)
    assert "anchors" not in result.run.params


def test_the_estimate_lead_ends_with_the_anchors_under_one_heading_per_population() -> None:
    other = ANCHOR.replace("U.S. adults", "U.S. voters").replace(QUESTION, "Will you vote?")
    anchors = parse_anchors(ANCHOR + other + ANCHOR.replace(QUESTION, "Are prices rising?"))
    assert isinstance(anchors, tuple)
    spec = replace(one_idea(11), anchors=anchors)
    estimate = next(a for a in poll.plan(spec, commuters(), 0) if a.kind is poll.ESTIMATE)
    prompt = poll.ESTIMATE.prompt(spec, commuters(), estimate)
    assert prompt.lead is not None
    assert prompt.lead.endswith(
        "Situation:\nMain Street closes.\n\n"
        "Other questions from the same survey, with how U.S. adults answered:\n"
        "- Is the economy getting better?\n  Better 26% · Worse 39% · About the same 34%\n"
        "- Are prices rising?\n  Better 26% · Worse 39% · About the same 34%\n\n"
        "Other questions from the same survey, with how U.S. voters answered:\n"
        "- Will you vote?\n  Better 26% · Worse 39% · About the same 34%\n\n"
    )
    assert prompt.user.startswith(prompt.lead)
    assert SOURCE not in prompt.user


class Recording(PollFake):
    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def reply(self, ask: str) -> dict[str, Any]:
        self.asked.append(ask)
        return super().reply(ask)


def test_only_the_estimates_read_the_anchors_and_the_report_header_lists_them(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = Recording()
    args = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET), *OPTIONS_ARG]
    assert cli.main([*args, "--anchors", str(EXAMPLE)], fake.transport) == 0
    estimates = [a for a in fake.asked if a.startswith("The people:")]
    others = [a for a in fake.asked if not a.startswith("The people:")]
    assert len(estimates) == 9
    assert any("\nRun data:\n" in a for a in others)
    assert any("\nSentences:\n" in a for a in others)
    for ask in estimates:
        assert "with how U.S. adults answered:" in ask
    for ask in others:
        assert "U.S. adults" not in ask and "absentee" not in ask
    db = open_db(home)
    (run_id,) = db.execute("SELECT id FROM runs").fetchone()
    report = (home / "reports" / f"{run_id}.md").read_text()
    fields, _ = header.load(report)
    assert [a["population"] for a in fields["anchors"]] == ["U.S. adults"] * 3
    assert fields["anchors"][0]["source"] == SOURCE
    assert "absentee" in fields["anchors"][2]["question"]


def test_a_report_header_without_anchors_has_no_anchors_field(home: Path) -> None:
    args = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET), *OPTIONS_ARG]
    assert cli.main(args, PollFake().transport) == 0
    db = open_db(home)
    (run_id,) = db.execute("SELECT id FROM runs").fetchone()
    assert "anchors" not in header.build(db, runs.load(db, run_id)).fields()


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (["--anchors", "{bad}"], "polloi: Anchor 1's percentages add up to 89, not about 100"),
        (["--anchors", "{missing}"], "polloi: [Errno 2] No such file or directory"),
        (
            ["--forecast", "--resolves", "2099-01-01", "--anchors", "{good}"],
            "polloi: --anchors are",
        ),
        (
            ["--panel", "ex", "--anchors", "{good}"],
            "polloi: --anchors are for split Estimates, and",
        ),
    ],
)
def test_polloi_poll_refuses_anchors_with_exit_2_before_any_call(
    home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    said: str,
) -> None:
    expert_panel(tmp_path)
    bad = tmp_path / "bad.txt"
    bad.write_text(BAD["a sum outside the band"], encoding="utf-8")
    paths = {"bad": bad, "missing": tmp_path / "missing.txt", "good": EXAMPLE}
    fake = PollFake()
    filled = [e.format_map(paths) for e in extra]
    args = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET), *filled]
    assert cli.main(args, fake.transport) == 2
    assert capsys.readouterr().err.startswith(said)
    assert fake.chats == 0
    assert open_db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


@pytest.fixture
def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


@pytest.fixture
def cfg(home: Path) -> config.Config:
    return config.load(home, env={})
