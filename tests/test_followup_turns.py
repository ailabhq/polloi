import json
import signal
import sqlite3
import time
from asyncio import sleep as real_sleep
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest
from test_poll import AUDIENCE, OPTIONS_ARG, POLL, PollFake
from test_ui_guard import HOSTS, fetch

from polloi import cli, followup, runs
from polloi.create import Planned
from polloi.store import now, open_db
from polloi.ui import app

PORT = 8642
READ: dict[str, str | None] = {"host": HOSTS["own"]}
ZERO = '[allowances]\n"ollama-cloud" = 0.0\ncash = 0.0\n'


class TurnFake:
    """Replies to each Follow-up turn by quoting the start of its message, as model version
    `version`. With `invalid` its replies hold no "reply"; with `dies` the engine cannot be
    reached; `on_call` runs as each turn's call arrives."""

    def __init__(
        self,
        version: str = "v1",
        invalid: bool = False,
        dies: bool = False,
        on_call: Callable[[], None] = lambda: None,
    ) -> None:
        self.version = version
        self.invalid = invalid
        self.dies = dies
        self.on_call = on_call
        self.sent: list[list[dict[str, str]]] = []

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/show":
            return httpx2.Response(200, json={"details": {}, "modified_at": self.version})
        messages = json.loads(request.content)["messages"]
        self.sent.append(messages)
        self.on_call()
        if self.dies:
            raise httpx2.ConnectError("engine died", request=request)
        asked = messages[-1]["content"].split("\n\nReply as JSON")[0].split("\n\n")[-1]
        reply = {"nope": asked} if self.invalid else {"reply": f"You asked: {asked}"}
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 30},
            },
        )


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


@pytest.fixture
def parent(home: Path) -> tuple[str, int]:
    """A done Poll and the first Voice in it that can be followed up."""
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 0
    run_id = newest(home)
    found = followup.qualifiers(db(home), home, run_id)
    assert isinstance(found, list) and found
    return run_id, found[0].persona


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def newest(home: Path) -> str:
    return db(home).execute("SELECT id FROM runs ORDER BY created_at DESC").fetchone()[0]


def turns(home: Path, run_id: str) -> list[tuple[int, str]]:
    rows = db(home).execute(
        "SELECT turn, message FROM followup_turns WHERE run_id = ? ORDER BY turn", (run_id,)
    )
    return [(n, m) for n, m in rows]


def calls(home: Path, run_id: str) -> list[tuple[str, str]]:
    rows = db(home).execute(
        "SELECT item, status FROM calls WHERE run_id = ? ORDER BY id", (run_id,)
    )
    return [(i, s) for i, s in rows]


def start(home: Path, parent: tuple[str, int], message: str, fake: TurnFake) -> tuple[int, str]:
    code = cli.main(["followup", parent[0], f"P{parent[1]}", message], fake.transport)
    return code, newest(home)


def send(run_id: str, message: str, fake: TurnFake) -> int:
    return cli.main(["followup", run_id, message], fake.transport)


def test_two_turns_resend_the_conversation_and_runs_show_prints_it(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    parent_calls = calls(home, parent[0])
    fake = TurnFake()
    capsys.readouterr()
    code, fid = start(home, parent, "Why that answer?", fake)
    assert code == 0
    out = capsys.readouterr().out
    assert f"Follow-up {fid}" in out
    assert f"P{parent[1]}: You asked: Why that answer?" in out
    assert "1 of 20 turns · $" in out
    assert "ollama-cloud: $" in out and "left this month" in out

    assert send(fid, "And what would change it?", fake) == 0
    assert "2 of 20 turns" in capsys.readouterr().out
    assert turns(home, fid) == [(1, "Why that answer?"), (2, "And what would change it?")]
    assert calls(home, fid) == [("turn:1", "ok"), ("turn:2", "ok")]
    assert calls(home, parent[0]) == parent_calls

    context = runs.load(db(home), fid).params["context"]
    first, second = fake.sent
    assert first[0] == {"role": "system", "content": context["system"]}
    assert first[1]["content"].startswith(f"{context['record']}\n\n{context['framing']}\n\n")
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[1]["content"] == first[1]["content"].split("\n\nReply as JSON")[0]
    assert json.loads(second[2]["content"]) == {"reply": "You asked: Why that answer?"}
    assert second[3]["content"].startswith("And what would change it?")

    assert cli.main(["runs", "show", fid]) == 0
    shown = capsys.readouterr().out
    assert "You · turn 1\nWhy that answer?" in shown
    assert "You · turn 2\nAnd what would change it?" in shown
    assert f"P{parent[1]}\nYou asked: And what would change it?" in shown
    assert "2 of 20 turns · $0.0" in shown

    assert cli.main(["runs", "list"]) == 0
    listed = [line for line in capsys.readouterr().out.splitlines() if line.startswith(fid)]
    assert listed and listed[0].split()[1] == "followup"
    assert listed[0].endswith(f"↳ {parent[0]} · P{parent[1]}")

    assert cli.main(["runs", "show", parent[0]]) == 0
    assert f"\nFollow-ups\n{fid}  P{parent[1]} · 2 of 20 turns" in capsys.readouterr().out


def test_a_turn_the_gate_refuses_stores_nothing_and_leaves_a_refused_note(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text(ZERO)
    fake = TurnFake()
    code, fid = start(home, parent, "Why?", fake)
    assert code == cli.EXIT_PAUSED
    assert fake.sent == []
    run = runs.load(db(home), fid)
    assert (run.state, turns(home, fid), calls(home, fid)) == (runs.RunState.PLANNED, [], [])
    assert run.note and run.note.startswith("refused: ")
    assert run.stop_cause == runs.StopCause.ALLOWANCE
    capsys.readouterr()
    assert cli.main(["runs", "discard", fid]) == 0

    (home / "config.toml").unlink()
    code, fid = start(home, parent, "Why?", fake)
    assert code == 0
    (home / "config.toml").write_text(ZERO)
    assert send(fid, "And then?", fake) == cli.EXIT_PAUSED
    assert turns(home, fid) == [(1, "Why?")]
    run = runs.load(db(home), fid)
    assert run.state == runs.RunState.DONE and run.note and run.note.startswith("refused: ")
    assert run.stop_cause == runs.StopCause.ALLOWANCE


def test_a_turn_the_ledger_refuses_after_its_message_is_stored_is_removed(
    home: Path, parent: tuple[str, int]
) -> None:
    (home / "config.toml").write_text('[allowances]\n"ollama-cloud" = 0.01\n')

    def spent_elsewhere() -> None:
        db(home).execute(
            "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, cost,"
            " started_at, status) VALUES (?, 'x', 0, 'ollama-cloud', 'ollama-cloud:gemma4', 'v',"
            " 1.0, ?, 'pending')",
            (parent[0], now()),
        )

    fake = TurnFake()

    def show_then_spend(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/show":
            spent_elsewhere()
        return fake.handle(request)

    code = cli.main(
        ["followup", parent[0], f"P{parent[1]}", "Why?"], httpx2.MockTransport(show_then_spend)
    )
    fid = newest(home)
    assert code == cli.EXIT_PAUSED
    assert (turns(home, fid), calls(home, fid)) == ([], [])
    assert runs.load(db(home), fid).state == runs.RunState.PLANNED


def test_a_turn_whose_process_died_is_asked_again_under_the_same_number(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    code, fid = start(home, parent, "Why?", TurnFake())
    assert code == 0
    store = db(home)
    store.execute(
        "INSERT INTO followup_turns (run_id, turn, message, created_at) VALUES (?, 2, ?, ?)",
        (fid, "Lost?", now()),
    )
    store.execute(
        "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, cost,"
        " started_at, status) VALUES (?, 'turn:2', 0, 'ollama-cloud', 'ollama-cloud:gemma4',"
        " 'v1', 0.001, ?, 'pending')",
        (fid, now()),
    )
    store.execute("UPDATE runs SET state = 'running' WHERE id = ?", (fid,))
    capsys.readouterr()
    assert cli.main(["runs", "show", fid]) == 0
    assert (
        f'phase     no reply: stopped unexpectedly; send again with: polloi followup {fid} "…"'
        in capsys.readouterr().out
    )

    assert send(fid, "Lost? Say again.", TurnFake()) == 0
    assert turns(home, fid) == [(1, "Why?"), (2, "Lost? Say again.")]
    assert calls(home, fid)[1:] == [("turn:2", "pending"), ("turn:2", "ok")]
    assert runs.load(db(home), fid).state == runs.RunState.DONE


def test_a_dead_engine_ends_the_turn_without_a_pause_and_the_turn_keeps_its_number(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    states: list[str] = []
    fid = ""

    def seen() -> None:
        states.append(runs.load(db(home), fid).state)

    capsys.readouterr()
    code, fid = start(home, parent, "Why?", TurnFake(dies=True))
    assert code == cli.EXIT_PAUSED
    assert "no reply: ollama-cloud failed 3 attempts" in capsys.readouterr().out
    run = runs.load(db(home), fid)
    assert run.state == runs.RunState.DONE
    assert turns(home, fid) == [(1, "Why?")]

    assert send(fid, "Why, again?", TurnFake(on_call=seen)) == 0
    assert states == [runs.RunState.RUNNING]
    assert turns(home, fid) == [(1, "Why, again?")]
    assert calls(home, fid)[-1] == ("turn:1", "ok")
    assert runs.load(db(home), fid).state == runs.RunState.DONE


def test_ctrl_c_mid_call_ends_the_turn_done_and_resume_is_refused(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    def ctrl_c() -> None:
        raise KeyboardInterrupt

    code, fid = start(home, parent, "Why?", TurnFake(on_call=ctrl_c))
    assert code == 128 + signal.SIGINT
    run = runs.load(db(home), fid)
    assert (run.state, run.note) == (runs.RunState.DONE, "interrupted by Ctrl-C")
    assert run.stop_cause == runs.StopCause.INTERRUPTED
    assert turns(home, fid) == [(1, "Why?")]

    capsys.readouterr()
    assert cli.main(["resume", fid]) == 2
    assert f'polloi followup {fid} "…"' in capsys.readouterr().err
    assert runs.load(db(home), fid).state == runs.RunState.DONE


def test_a_turn_whose_schema_checks_all_fail_uses_up_its_number_and_not_the_cap(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    code, fid = start(home, parent, "Why?", TurnFake(invalid=True))
    assert code == 0
    out = capsys.readouterr().out
    assert "gave no valid reply" in out and "0 of 20 turns" in out
    assert send(fid, "Try again?", TurnFake()) == 0
    assert "1 of 20 turns" in capsys.readouterr().out
    assert turns(home, fid) == [(1, "Why?"), (2, "Try again?")]


def test_the_twenty_first_turn_is_refused_and_stores_nothing(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = TurnFake()
    code, fid = start(home, parent, "Turn 1", fake)
    assert code == 0
    for n in range(2, 21):
        assert send(fid, f"Turn {n}", fake) == 0
    capsys.readouterr()
    assert send(fid, "Turn 21", fake) == 2
    assert "has reached its 20 turns" in capsys.readouterr().err
    assert len(turns(home, fid)) == 20 and len(fake.sent) == 20


def test_a_changed_model_version_is_printed_and_an_unchanged_one_is_not(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    code, fid = start(home, parent, "Why?", TurnFake(version="v1"))
    assert code == 0
    assert "replied as version" not in capsys.readouterr().out
    assert send(fid, "Still?", TurnFake(version="v2")) == 0
    out = capsys.readouterr().out
    assert "replied as version" in out and "@v2; in the run it was" in out and out.count("@v1")


def test_a_second_process_on_the_same_follow_up_is_held(
    home: Path, parent: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    code, fid = start(home, parent, "Why?", TurnFake())
    assert code == 0
    capsys.readouterr()
    with runs.hold(home, fid):
        assert send(fid, "Again?", TurnFake()) == 2
    assert "is running in process" in capsys.readouterr().err
    assert turns(home, fid) == [(1, "Why?")]


def test_polloi_ui_shows_follow_ups_without_start_and_the_parent_still_renders(
    home: Path, parent: tuple[str, int]
) -> None:
    planned = followup.create(db(home), home, parent[0], parent[1])
    assert isinstance(planned, Planned)
    code, done = start(home, parent, "Why?", TurnFake())
    assert code == 0
    ui = app.create(home, PORT)
    listed = fetch(ui, "GET", "/", READ)
    assert listed.status_code == 200
    assert planned.run.id in listed.text and done in listed.text
    for fid in (planned.run.id, done):
        page = fetch(ui, "GET", f"/runs/{fid}", READ)
        assert page.status_code == 200
        assert f"polloi followup {fid}" in page.text
        assert ">Start<" not in page.text and "/start" not in page.text
        progress = fetch(ui, "GET", f"/runs/{fid}/progress?seen=done", READ)
        assert progress.status_code == 200
    assert fetch(ui, "GET", f"/runs/{parent[0]}", READ).status_code == 200


def test_a_start_posted_for_a_follow_up_spawns_no_child_and_leaves_the_run_as_it_was(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = followup.create(db(home), home, parent[0], parent[1])
    assert isinstance(planned, Planned)
    code, done = start(home, parent, "Why?", TurnFake())
    assert code == 0

    def no_child(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("polloi ui spawned a child for a Follow-up")

    monkeypatch.setattr("polloi.ui.start.subprocess.Popen", no_child)
    ui = app.create(home, PORT)
    own: dict[str, str | None] = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
    for fid in (planned.run.id, done):
        before = runs.load(db(home), fid)
        posted = fetch(ui, "POST", f"/runs/{fid}/start", own)
        assert posted.status_code == 303
        assert runs.load(db(home), fid) == before
        assert not runs.log_file(home, fid).exists()


@pytest.mark.parametrize("message", ["", "   ", "\n\t"], ids=["empty", "spaces", "whitespace"])
def test_an_empty_first_message_is_refused_before_any_follow_up_is_stored(
    home: Path, parent: tuple[str, int], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert cli.main(["followup", parent[0], f"P{parent[1]}", message]) == 2
    printed = capsys.readouterr()
    assert "MESSAGE is empty" in printed.err and "Follow-up" not in printed.out
    (made,) = db(home).execute("SELECT COUNT(*) FROM runs WHERE kind = 'followup'").fetchone()
    assert made == 0


def test_a_turns_local_overhead_with_a_fake_engine_stays_under_300_ms(
    home: Path, parent: tuple[str, int]
) -> None:
    code, fid = start(home, parent, "Why?", TurnFake())
    assert code == 0
    fake = TurnFake()
    began = time.perf_counter()
    assert send(fid, "And then?", fake) == 0
    assert time.perf_counter() - began < 0.3


@pytest.mark.parametrize(
    ("command", "lock"),
    [
        ("report", "folder"),
        ("report", "mode 0"),
        ("followup", "folder"),
        ("followup", "mode 0"),
        ("poll", "read-only locks folder"),
    ],
)
def test_a_command_that_holds_a_run_whose_lock_cannot_be_opened_says_polloi_cannot_tell(
    home: Path,
    parent: tuple[str, int],
    capsys: pytest.CaptureFixture[str],
    command: str,
    lock: str,
) -> None:
    fid = start(home, parent, "Why that answer?", TurnFake())[1]
    argv = {
        "report": ["report", parent[0]],
        "followup": ["followup", fid, "And then?"],
        "poll": [*POLL, *OPTIONS_ARG],
    }[command]
    locks = home / "locks"
    if command == "poll":
        locks.chmod(0o500)
    else:
        path = locks / f"{argv[1]}.lock"
        path.unlink(missing_ok=True)
        path.mkdir() if lock == "folder" else path.touch(mode=0)
    saved = "SELECT * FROM runs WHERE created_at <= ? ORDER BY id"
    began = db(home).execute("SELECT MAX(created_at) FROM runs").fetchone()[0]
    before = db(home).execute(saved, (began,)).fetchall()
    capsys.readouterr()
    try:
        code = cli.main(argv, PollFake().transport)
    finally:
        locks.chmod(0o700)
    err = capsys.readouterr().err
    assert code == 2
    assert "cannot tell whether a process holds run" in err and "Traceback" not in err
    assert db(home).execute(saved, (began,)).fetchall() == before
