import json
import re
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_diffusion_report import BROOKFIELD, DiffusionFake
from test_next_step import held_by_another_process
from test_poll import AUDIENCE, FORECAST, MAIN_STREET, OPTIONS_ARG, POLL, PollFake, expert_panel

from polloi import cli, followup, runs
from polloi.create import Planned, Refused
from polloi.refusal import Refusal
from polloi.store import open_db
from polloi.ui import start

SIMULATE = [
    *("simulate", "--panel", "c1", "--seed-file", str(BROOKFIELD)),
    *("--replicates", "2", "--rounds", "4"),
]
INVALID_CHOICE = "Never"


class SeenFake(PollFake):
    """Records the system and last message of each call. A Voice whose profile leans right
    answers a choice no option has, so it gets no valid answer."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, str]] = []
        self.system = ""

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/show":
            messages = json.loads(request.content)["messages"]
            self.system = messages[0]["content"]
            self.seen.append((self.system, messages[-1]["content"]))
        return super().handle(request)

    def reply(self, ask: str) -> dict[str, Any]:
        answer = super().reply(ask)
        if "choice" in answer and "lean: right" in self.system:
            answer["choice"] = INVALID_CHOICE
        return answer


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def newest(home: Path) -> str:
    return db(home).execute("SELECT id FROM runs ORDER BY created_at DESC").fetchone()[0]


def ran(home: Path, args: list[str], fake: PollFake | DiffusionFake) -> str:
    assert cli.main(args, fake.transport) == 0
    return newest(home)


def column(home: Path, sql: str, *args: object) -> list[Any]:
    return [r[0] for r in db(home).execute(sql, args)]


def refusal(home: Path, run: str, persona: str | None, replicate: int | None) -> Refusal:
    found: Any
    if persona is None:
        found = followup.qualifiers(db(home), home, run, replicate)
    else:
        number = followup.parse_persona(persona)
        found = (
            number
            if isinstance(number, Refused)
            else followup.knows(db(home), home, run, number, replicate)
        )
    assert isinstance(found, Refused)
    return found.refusals[0]


def test_a_polls_voices_with_a_valid_answer_qualify_with_their_model_and_answer(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = ran(home, [*POLL, *OPTIONS_ARG], SeenFake())
    rows = db(home).execute(
        "SELECT persona, model, status FROM asks WHERE run_id = ? AND kind = 'voice'"
        " ORDER BY persona",
        (run_id,),
    )
    asked = {p: (m, s) for p, m, s in rows}
    ok = [(p, m) for p, (m, s) in asked.items() if s == "ok"]
    assert 0 < len(ok) < len(asked)

    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list)
    assert [(q.persona, str(q.model)) for q in found] == ok
    assert all(q.said and "It is how I see it." in q.said for q in found)

    capsys.readouterr()
    assert cli.main(["followup", run_id]) == 0
    listed = re.findall(r"^P(\d+) · .+ · (\S+)$", capsys.readouterr().out, re.M)
    assert [(int(p), m) for p, m in listed] == ok


def test_a_forecast_without_voices_has_nobody_to_follow_up(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    forecast = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"]
    run_id = ran(home, [*forecast, "--resolves", "2099-03-01"], PollFake())
    assert followup.qualifiers(db(home), home, run_id) == []
    capsys.readouterr()
    assert cli.main(["followup", run_id]) == 0
    assert not re.search(r"^P\d", capsys.readouterr().out, re.M)
    assert refusal(home, run_id, "P1", None).field == "persona"


def test_a_voice_knows_its_run_system_prompt_the_question_as_shown_and_its_answer(
    home: Path,
) -> None:
    fake = SeenFake()
    run_id = ran(home, [*POLL, *OPTIONS_ARG], fake)
    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list)
    for q in found:
        known = followup.knows(db(home), home, run_id, q.persona)
        assert isinstance(known, followup.Knows)
        (asked,) = [user for system, user in fake.seen if system == known.system]
        question, _, reply_format = asked.rpartition("\nReply as JSON")
        assert question in known.record and reply_format not in known.record
        assert "It is how I see it." in known.record


def test_an_ab_voice_reads_its_answer_under_the_label_it_was_shown(
    home: Path, tmp_path: Path
) -> None:
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("Close Main Street on Sundays.")
    b.write_text("Close Main Street every day.")
    run_id = ran(home, [*POLL, "--ab", str(a), str(b)], PollFake())
    (first, *_) = column(
        home, "SELECT persona FROM asks WHERE run_id = ? AND kind = 'voice'", run_id
    )
    known = followup.knows(db(home), home, run_id, first)
    assert isinstance(known, followup.Knows)
    # PollFake prefers whichever version it was shown as X.
    assert "Your answer: X" in known.record


def test_an_expert_qualifies_by_name_and_knows_its_docs_and_full_answer(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expert_panel(tmp_path)
    fake = SeenFake()
    run_id = ran(
        home, ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET), *OPTIONS_ARG], fake
    )
    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list)
    (expert,) = found
    assert expert.who == "pat"
    known = followup.knows(db(home), home, run_id, expert.persona)
    assert isinstance(known, followup.Knows)
    assert known.system == fake.seen[0][0] and "Pat likes small tools." in known.system
    assert "Ship it." in known.record and "Data." in known.record

    capsys.readouterr()
    assert cli.main(["followup", run_id, f"P{expert.persona}"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"P{expert.persona} · pat · ")
    assert "Ship it." in out and "Pat likes small tools." not in out


def simulation(home: Path) -> tuple[str, int]:
    """A two-Replicate Simulation, and a Persona whose every turn in Replicate 2 got no valid
    reply."""
    run_id = ran(home, SIMULATE, DiffusionFake())
    silent = column(
        home, "SELECT persona FROM sim_personas WHERE run_id = ? ORDER BY persona", run_id
    )[0]
    db(home).execute(
        "UPDATE turns SET status = 'missing', reply = NULL"
        " WHERE run_id = ? AND replicate = 2 AND persona = ?",
        (run_id, silent),
    )
    return run_id, silent


def test_a_simulations_participants_with_a_reply_in_the_replicate_qualify(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, silent = simulation(home)
    replied = column(
        home,
        "SELECT DISTINCT persona FROM turns WHERE run_id = ? AND replicate = 2 AND status = 'ok'"
        " ORDER BY persona",
        run_id,
    )
    found = followup.qualifiers(db(home), home, run_id, 2)
    assert isinstance(found, list)
    assert [q.persona for q in found] == replied and silent not in replied
    for q in found:
        first = column(
            home,
            "SELECT text FROM posts WHERE run_id = ? AND replicate = 2 AND persona = ?"
            " ORDER BY round, id LIMIT 1",
            run_id,
            q.persona,
        )
        assert q.said == (first[0] if first else None)

    by_default = followup.qualifiers(db(home), home, run_id)
    assert isinstance(by_default, list) and silent in [q.persona for q in by_default]

    capsys.readouterr()
    assert cli.main(["followup", run_id, "--replicate", "2"]) == 0
    listed = [int(p) for p in re.findall(r"^P(\d+) ", capsys.readouterr().out, re.M)]
    assert listed == replied


def test_a_participant_knows_its_run_system_prompt_and_only_its_own_part_of_the_replicate(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, silent = simulation(home)
    writer = column(
        home,
        "SELECT persona FROM posts WHERE run_id = ? AND replicate = 2 AND parent IS NOT NULL"
        " AND persona != ?",
        run_id,
        silent,
    )[0]
    known = followup.knows(db(home), home, run_id, writer, 2)
    assert isinstance(known, followup.Knows) and known.replicate == 2
    (prompt,) = column(
        home,
        "SELECT prompt FROM turns WHERE run_id = ? AND replicate = 2 AND persona = ? AND round = 1",
        run_id,
        writer,
    )
    assert known.system == json.loads(prompt)[0]["content"]

    rows = db(home).execute(
        "SELECT id, persona, parent, text FROM posts WHERE run_id = ? AND replicate = 2", (run_id,)
    )
    posts = {i: (p, parent, text) for i, p, parent, text in rows}
    answered = {parent for p, parent, _ in posts.values() if p == writer}
    for i, (p, _, text) in posts.items():
        assert (text in known.record) is (p == writer or i in answered)

    sections = known.record.split("\n\n")[1:]
    stances = db(home).execute(
        "SELECT round, stance FROM stances WHERE run_id = ? AND replicate = 2 AND persona = ?"
        " ORDER BY round",
        (run_id, writer),
    )
    for (round, stance), section in zip(stances, sections, strict=True):
        assert section.startswith(f"Round {round}\n") and f"{stance:g}" in section
        assert ("traffic study" in section) is (round == 4)

    capsys.readouterr()
    assert cli.main(["followup", run_id, f"P{writer}", "--replicate", "2"]) == 0
    out = capsys.readouterr().out
    assert known.record in out and known.system not in out


def test_every_refusal_is_tied_to_its_field_says_no_command_in_a_form_and_exits_2(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    done = ran(home, [*POLL, *OPTIONS_ARG], SeenFake())
    voices = dict(
        db(home)
        .execute("SELECT persona, status FROM asks WHERE run_id = ? AND kind = 'voice'", (done,))
        .fetchall()
    )
    invalid = next(p for p, s in voices.items() if s == "missing")
    unasked = next(p for p in range(1, 61) if p not in voices)
    check = runs.create(db(home), "check", runs.check_params([], 1)).id
    sim, silent = simulation(home)
    cases = [
        ("nope0000", None, None, "run"),
        (check, None, None, "run"),
        (done, None, 1, "replicate"),
        (done, f"P{unasked}", None, "persona"),
        (done, f"P{invalid}", None, "persona"),
        (done, "twelve", None, "persona"),
        (sim, None, 0, "replicate"),
        (sim, None, 3, "replicate"),
        (sim, "P61", None, "persona"),
        (sim, f"P{silent}", 2, "replicate"),
    ]
    made = column(home, "SELECT id FROM runs")
    for run, persona, replicate, field in cases:
        found = refusal(home, run, persona, replicate)
        assert found.field == field, (run, persona, replicate)
        assert not re.search(r"polloi |--|RUN|PERSONA", found.labelled(start.words))
        argv = ["followup", run, *([persona] if persona else [])]
        argv += ["--replicate", str(replicate)] if replicate is not None else []
        capsys.readouterr()
        assert cli.main(argv) == 2
        assert capsys.readouterr().err == f"polloi: {found.cli(cli.words)}\n"
    assert column(home, "SELECT id FROM runs") == made


def paused_parent(home: Path, cause: runs.StopCause = runs.StopCause.NONE) -> str:
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake(dies_after=5).transport) == cli.EXIT_PAUSED
    run_id = newest(home)
    db(home).execute("UPDATE runs SET stop_cause = ? WHERE id = ?", (cause, run_id))
    return run_id


@pytest.mark.parametrize(
    ("cause", "advice"),
    [
        (runs.StopCause.ENGINE_DOWN, "finish it with: polloi resume {run}, then follow one up"),
        (
            runs.StopCause.ALLOWANCE,
            "finish it with: polloi resume {run} --allow-over, then follow one up",
        ),
    ],
)
def test_following_up_a_run_that_has_not_finished_says_what_the_run_needs_next(
    home: Path, capsys: pytest.CaptureFixture[str], cause: runs.StopCause, advice: str
) -> None:
    run = paused_parent(home, cause)
    capsys.readouterr()
    assert cli.main(["followup", run]) == 2
    assert capsys.readouterr().err == (
        f"polloi: run {run} is paused, so its Personas cannot be followed up yet; "
        + advice.format(run=run)
        + "\n"
    )


def test_following_up_a_run_another_process_holds_says_to_wait_for_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = paused_parent(home)
    db(home).execute("UPDATE runs SET state = 'running' WHERE id = ?", (run,))
    capsys.readouterr()
    with held_by_another_process(home, run) as holder:
        assert cli.main(["followup", run]) == 2
    assert capsys.readouterr().err == (
        f"polloi: run {run} is running in process {holder.pid}, so its Personas cannot be"
        " followed up yet; wait for it to finish, then follow one up\n"
    )


def test_following_up_a_run_whose_lock_cannot_be_read_says_polloi_cannot_tell(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = paused_parent(home)
    db(home).execute("UPDATE runs SET state = 'running' WHERE id = ?", (run,))
    lock = home / "locks" / f"{run}.lock"
    lock.unlink(missing_ok=True)
    lock.mkdir(parents=True)
    capsys.readouterr()
    assert cli.main(["followup", run]) == 2
    err = capsys.readouterr().err
    assert "cannot read its lock" in err and f"polloi resume {run}" in err
    assert "Traceback" not in err


def test_a_persona_number_past_sqlites_integers_is_refused_as_one_that_did_not_take_part(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parents = [ran(home, [*POLL, *OPTIONS_ARG], PollFake()), simulation(home)[0]]
    made = column(home, "SELECT id FROM runs")
    for run in parents:
        absent = refusal(home, run, "P61", None)
        for n in (2**63, 10**23):
            found = refusal(home, run, f"P{n}", None)
            assert found == replace(absent, args={**absent.args, "n": n}), (run, n)
            assert followup.create(db(home), home, run, n) == Refused((found,))
            capsys.readouterr()
            assert cli.main(["followup", run, f"P{n}"]) == 2
            assert capsys.readouterr().err == f"polloi: {found.cli(cli.words)}\n"
    assert column(home, "SELECT id FROM runs") == made


def test_create_stores_what_the_persona_knows_on_a_planned_followup_that_discards(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, _ = simulation(home)
    report = (home / "reports" / f"{run_id}.md").read_bytes()
    calls = column(home, "SELECT COUNT(*) FROM calls")
    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list)
    persona = found[0].persona

    assert isinstance(followup.create(db(home), home, run_id, persona, 3), Refused)
    made = followup.create(db(home), home, run_id, persona)
    assert isinstance(made, Planned)
    run = runs.load(db(home), made.run.id)
    assert (run.kind, run.state) == ("followup", runs.RunState.PLANNED)
    known = followup.knows(db(home), home, run_id, persona, 1)
    assert isinstance(known, followup.Knows)
    assert run.params == {
        "parent": run_id,
        "persona": persona,
        "replicate": 1,
        "model": str(found[0].model),
        "context": known.context(),
    }
    assert column(home, "SELECT COUNT(*) FROM calls") == calls
    assert (home / "reports" / f"{run_id}.md").read_bytes() == report
    assert column(home, "SELECT COUNT(*) FROM runs WHERE kind = 'followup'") == [1]

    assert cli.main(["runs", "discard", run.id]) == 0
    assert column(home, "SELECT COUNT(*) FROM runs WHERE kind = 'followup'") == [0]


def test_followup_with_a_persona_prints_what_it_knows_and_creates_nothing(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = ran(home, [*POLL, *OPTIONS_ARG], PollFake())
    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list)
    known = followup.knows(db(home), home, run_id, found[0].persona)
    assert isinstance(known, followup.Knows)
    made = column(home, "SELECT id FROM runs")
    capsys.readouterr()
    assert cli.main(["followup", run_id, f"p{found[0].persona}"]) == 0
    out = capsys.readouterr().out
    assert known.record in out and known.framing in out
    assert column(home, "SELECT id FROM runs") == made
