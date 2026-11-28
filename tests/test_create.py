import math
import sqlite3
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_anchors import ANCHOR
from test_anchors import BAD as BAD_ANCHORS

from polloi import cli, config, create, forecast, runs
from polloi.engines import ModelRef, families
from polloi.poll import load_asks
from polloi.refusal import FIELDS, Refusal
from polloi.store import open_db
from polloi.ui import start

EXAMPLES = Path(__file__).parent.parent / "examples"
SEEDS = EXAMPLES / "seeds"
LATER = date.today() + timedelta(days=30)
DRAW = ["panel", "draw", "--audience", str(EXAMPLES / "audiences" / "cycling-commuters.md")]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    assert cli.main([*DRAW, "--size", "20", "--seed", "1", "p"]) == 0
    return tmp_path


@pytest.fixture
def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


@pytest.fixture
def cfg(home: Path) -> config.Config:
    return config.load(home, env={})


def test_a_poll_with_three_faults_gets_three_refusals_in_field_order_and_no_run(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    given = create.PollInput(
        "nope", SEEDS / "main-street.md", options=("Yes",), resolves=date(2027, 1, 1)
    )
    result = create.poll(db, cfg, given)
    assert isinstance(result, create.Refused)
    assert [r.cli(cli.words) for r in result.refusals] == [
        "no Panel nope",
        "--resolves is for a Forecast (--forecast)",
        '--options needs two or more options, such as "Yes|No"',
    ]
    assert runs.all_runs(db) == []


def test_a_refusal_reads_with_flags_with_labels_and_beside_its_field(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    result = create.poll(db, cfg, create.PollInput("p", SEEDS / "main-street.md", size=-1))
    assert isinstance(result, create.Refused)
    [refusal] = result.refusals
    assert refusal.field == "size"
    assert refusal.cli(cli.words) == "--size must be at least 0"
    assert refusal.labelled(start.words) == "Voices to ask must be at least 0"
    assert refusal.beside(start.words) == "Must be at least 0"


def test_a_valid_poll_creates_one_planned_run_with_its_asks_and_seed_file(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    result = create.poll(db, cfg, create.PollInput("p", SEEDS / "main-street.md"))
    assert isinstance(result, create.Planned)
    assert [r.id for r in runs.all_runs(db)] == [result.run.id]
    assert result.run.state == runs.RunState.PLANNED
    assert result.run.params["seed_file"] == "main-street.md"
    kinds = Counter(s.ask.kind.name for s in load_asks(db, result.run.id))
    assert kinds == {"estimate": 3 * len(families(cfg.persona_models)), "voice": 20}
    assert [n.text for n in result.notes] == ["Panel p has 20 Personas, so 20 answer, not 30."]


def test_a_simulation_is_refused_for_personas_out_of_range_and_an_event_after_the_last_round(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    given = create.SimulationInput("p", SEEDS / "brookfield.md", 10, 3, 2)
    result = create.simulation(db, cfg, given)
    assert isinstance(result, create.Refused)
    assert [(r.field, r.cli(cli.words)) for r in result.refusals] == [
        ("personas", "a Simulation takes 20 to 50 Personas, not 10"),
        ("events", 'Event "Traffic study" is at round 4, after the last round'),
    ]
    assert runs.all_runs(db) == []


def test_a_valid_simulation_creates_its_cast_and_a_control_per_event_and_replicate(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    given = create.SimulationInput("p", SEEDS / "brookfield.md", 20, 4, 2)
    result = create.simulation(db, cfg, given)
    assert isinstance(result, create.Planned)
    assert result.run.params["seed_file"] == "brookfield.md"
    count = "SELECT COUNT(*) FROM {} WHERE run_id = ?"
    assert db.execute(count.format("sim_personas"), (result.run.id,)).fetchone()[0] == 20
    assert db.execute(count.format("controls"), (result.run.id,)).fetchone()[0] == 2


def test_a_draft_is_refused_for_an_existing_file_and_creates_no_run(
    db: sqlite3.Connection, cfg: config.Config, tmp_path: Path
) -> None:
    out = tmp_path / "taken.md"
    out.write_text("mine\n")
    result = create.draft(db, cfg, "Dutch e-bike owners", out)
    assert isinstance(result, create.Refused)
    assert [r.cli(cli.words) for r in result.refusals] == [f"{out} exists; pick another -o file"]
    assert out.read_text() == "mine\n"
    assert runs.all_runs(db) == []


@pytest.mark.parametrize("p", [1.5, -0.2, math.nan])
def test_a_reference_outside_0_to_1_is_refused_on_its_field_and_creates_no_run(
    db: sqlite3.Connection, cfg: config.Config, p: float
) -> None:
    given = create.PollInput(
        "p",
        SEEDS / "main-street-forecast.md",
        "forecast",
        resolves=LATER,
        reference=p,
        reference_source="Kalshi",
    )
    result = create.poll(db, cfg, given)
    assert isinstance(result, create.Refused)
    assert [r.field for r in result.refusals] == ["reference"]
    assert runs.all_runs(db) == []


def test_a_field_the_caller_refused_gets_no_second_refusal_and_other_fields_are_still_checked(
    db: sqlite3.Connection, cfg: config.Config
) -> None:
    unread = Refusal("ab", "cannot read a.md")
    given = create.PollInput("p", SEEDS / "main-street.md", "ab", size=-1)
    result = create.poll(db, cfg, given, [unread])
    assert isinstance(result, create.Refused)
    assert result.refusals[0] == unread
    assert [r.field for r in result.refusals] == ["ab", "size"]


def every_refusal(db: sqlite3.Connection, cfg: config.Config, folder: Path) -> list[Refusal]:
    """One refusal or more from every check `create` makes, on a home with the 20-Persona
    Panel `p`."""
    experts = folder / "pat"
    experts.mkdir(parents=True)
    (experts / "OPINIONS.md").write_text("Pat likes small tools.")
    (experts / "VOICE.md").write_text("Pat writes short sentences.")
    assert cli.main(["panel", "draw", "ex", "--experts", str(experts)]) == 0
    (folder / "binary.md").write_bytes(b"\xff")
    (folder / "bad.md").write_text("---\nquestion: [unclosed\n---\ntext\n")
    (folder / "taken.md").write_text("mine\n")
    one_idea, fc, sim = (
        SEEDS / "main-street.md",
        SEEDS / "main-street-forecast.md",
        SEEDS / "brookfield.md",
    )

    def planned(given: create.PollInput) -> str:
        result = create.poll(db, cfg, given)
        assert isinstance(result, create.Planned)
        return result.run.id

    reaction = planned(create.PollInput("p", one_idea))
    asked = planned(create.PollInput("p", fc, "forecast", resolves=LATER))
    resolved = planned(create.PollInput("p", fc, "forecast", resolves=LATER))
    forecast.record(db, resolved, forecast.Outcome.YES, None, date.today())
    local = (ModelRef.parse("ollama-local:llama3"),)
    polls = [
        create.PollInput("nope", one_idea),
        create.PollInput("p", one_idea, resolves=LATER, voices=True, size=-1),
        create.PollInput("p", one_idea, reference=0.4, reference_source="K", reask=asked),
        create.PollInput("p", fc, "forecast"),
        create.PollInput("p", fc, "forecast", resolves=date(2020, 1, 1), size=5),
        create.PollInput("p", one_idea, "ab", variants=("", "B")),
        create.PollInput("p", one_idea, "ab", variants=("Same", "Same")),
        create.PollInput("p", one_idea, options=("a", "A", "b", "b")),
        create.PollInput("p", one_idea, options=("Yes",)),
        create.PollInput("p", folder / "missing.md"),
        create.PollInput("p", folder / "binary.md"),
        create.PollInput("p", folder / "bad.md"),
        create.PollInput("p", sim),
        create.PollInput("p", fc, "forecast", resolves=LATER, reference=1.5, reask="nope"),
        create.PollInput("p", fc, "forecast", resolves=LATER, reference_source="K", reask=reaction),
        create.PollInput(
            "p", fc, "forecast", resolves=LATER, reference=0.4, reference_source=" ", reask=resolved
        ),
        create.PollInput("p", one_idea, "forecast", resolves=LATER, reask=asked),
        create.PollInput("p", one_idea, options=("a", "b"), ordered=True),
        create.PollInput("p", fc, "forecast", resolves=LATER, variants=("A", "B")),
        create.PollInput("p", fc, "forecast", resolves=LATER, options=tuple("abcdefghijklm")),
        create.PollInput("p", fc, "forecast", resolves=LATER, options=("Yes", " Void")),
        create.PollInput("p", fc, "forecast", resolves=LATER, options=("a", "b"), reask=asked),
        create.PollInput("p", one_idea, link="m"),
        create.PollInput("p", fc, "forecast", resolves=LATER, link="a/b/c"),
        create.PollInput("p", fc, "forecast", resolves=LATER, link="m", options=("a", "b")),
        create.PollInput("p", fc, "forecast", resolves=LATER, link="m", reask=asked),
        create.PollInput("p", fc, "forecast", link="a/b", reference=0.4, reference_source="K"),
        *(
            create.PollInput(
                "p",
                fc,
                "forecast",
                resolves=LATER,
                options=options,
                reference=p,
                reference_source="K",
            )
            for options, p in [
                (("a", "b"), 0.4),
                (None, (0.2, 0.8)),
                (("a", "b", "c"), (0.5, 0.5)),
                (("a", "b", "c"), (0.5, 0.3, 0.1)),
                (("a", "b"), (1.5, 0.5)),
            ]
        ),
        create.PollInput("ex", one_idea, models=local, size=0),
        create.PollInput("p", fc, "forecast", resolves=LATER, anchors=ANCHOR),
        create.PollInput("p", one_idea, "ab", variants=("A", "B"), anchors=ANCHOR),
        create.PollInput("ex", one_idea, anchors=ANCHOR),
        *(create.PollInput("p", one_idea, anchors=text) for text in BAD_ANCHORS.values()),
    ]
    sims = [
        create.SimulationInput("p", sim, 10, 0, 60, local),
        create.SimulationInput("p", sim, 30, 3, 2, solos=3),
        create.SimulationInput("p", fc, 20, 4, 2),
    ]
    results = [
        *(create.poll(db, cfg, given) for given in polls),
        *(create.simulation(db, cfg, given) for given in sims),
        create.draft(db, cfg, "x", folder / "taken.md"),
        create.draft(db, cfg, "x", folder / "nowhere" / "draft.md"),
    ]
    assert all(isinstance(result, create.Refused) for result in results)
    return [r for result in results if isinstance(result, create.Refused) for r in result.refusals]


def test_every_refusal_reads_on_a_form_without_flag_syntax_or_file_words_for_typed_fields(
    db: sqlite3.Connection, cfg: config.Config, tmp_path: Path
) -> None:
    refusals = every_refusal(db, cfg, tmp_path / "inputs")
    assert {r.field for r in refusals} == set(FIELDS) - {"forecast"}
    for r in refusals:
        for text in (r.labelled(start.words), r.beside(start.words)):
            assert not any(s in text for s in ("--", "|", "DATE", "{")), (r.field, text)
            assert r.field == "seed_file" or "file" not in text, (r.field, text)
