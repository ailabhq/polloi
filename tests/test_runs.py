import asyncio
import fcntl
import itertools
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_claude import MODELS, FakeClaude
from test_diffusion_report import SIMULATE, DiffusionFake
from test_engines import FakeOllama
from test_poll import AUDIENCE, GPT, OPTIONS_ARG, POLL, PollFake

from polloi import cli, config, runner, runs
from polloi.engines import ModelRef
from polloi.report import diffusion_report
from polloi.runs import Phase, RunState
from polloi.store import now, open_db

LEGAL = {
    (RunState.PLANNED, RunState.RUNNING),
    (RunState.RUNNING, RunState.PAUSED),
    (RunState.RUNNING, RunState.WAITING_ON_BATCH),
    (RunState.RUNNING, RunState.DONE),
    (RunState.PAUSED, RunState.RUNNING),
    (RunState.WAITING_ON_BATCH, RunState.RUNNING),
}
GEMMA = ModelRef.parse("ollama-cloud:gemma4")


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path)


@pytest.mark.parametrize(("src", "dst"), list(itertools.product(RunState, RunState)))
def test_run_state_transitions(db: sqlite3.Connection, src: RunState, dst: RunState) -> None:
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    db.execute("UPDATE runs SET state = ? WHERE id = ?", (src, run.id))
    run = runs.load(db, run.id)
    if (src, dst) in LEGAL:
        assert runs.advance(db, run, dst).state == dst
    else:
        with pytest.raises(runs.IllegalTransition):
            runs.advance(db, run, dst)
        assert runs.load(db, run.id).state == src


def test_a_stale_state_is_not_advanced(db: sqlite3.Connection) -> None:
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    runs.advance(db, run, RunState.RUNNING)
    with pytest.raises(runs.IllegalTransition):
        runs.advance(db, run, RunState.RUNNING)


def test_a_process_holding_the_run_is_its_live_holder_and_not_after(tmp_path: Path) -> None:
    with runs.hold(tmp_path, "r1"):
        assert isinstance(runs.lock_holder(tmp_path, "r1"), runs.Live)
    assert not isinstance(runs.lock_holder(tmp_path, "r1"), runs.Live)


def test_probing_a_free_lock_leaves_the_last_holders_pid(tmp_path: Path) -> None:
    lock = tmp_path / "locks" / "r1.lock"
    with runs.hold(tmp_path, "r1"):
        pass
    lock.write_text("4242")
    assert not isinstance(runs.lock_holder(tmp_path, "r1"), runs.Live)
    assert lock.read_text() == "4242"


def test_the_holder_of_a_run_never_held_makes_no_lock_folder(tmp_path: Path) -> None:
    assert not isinstance(runs.lock_holder(tmp_path, "r1"), runs.Live)
    assert not (tmp_path / "locks").exists()


def test_hold_takes_a_lock_a_probe_let_go_of_moments_later(tmp_path: Path) -> None:
    with runs.hold(tmp_path, "r1"):
        pass
    probe = open(tmp_path / "locks" / "r1.lock")  # noqa: SIM115
    fcntl.flock(probe, fcntl.LOCK_SH)
    threading.Timer(0.2, probe.close).start()
    with runs.hold(tmp_path, "r1"):
        assert runs.lock_holder(tmp_path, "r1") == runs.Live(str(os.getpid()))


EXAMPLES = Path(__file__).parent.parent / "examples"
real_sleep = asyncio.sleep
FORECAST = [
    *("poll", "--panel", "c1", "--seed-file", str(EXAMPLES / "seeds" / "main-street-forecast.md")),
    *("--forecast", "--resolves", "2027-03-01"),
]
SIMULATION = [*SIMULATE[:5], "--replicates", "1", "--rounds", "6"]
SAVED = ("runs", "calls", "asks", "forecasts", "sim_personas", "controls", "solos")
"""The tables that hold a planned run's rows, each keyed by the run's id."""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def newest(home: Path) -> runs.Run:
    return runs.all_runs(open_db(home))[0]


def refused(home: Path, args: list[str]) -> str:
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.0\n")
    assert cli.main(args, PollFake().transport) == cli.EXIT_REFUSED
    (home / "config.toml").unlink()
    return newest(home).id


def saved(db: sqlite3.Connection, run_id: str) -> set[str]:
    key = {"runs": "id"}
    return {
        table
        for table in SAVED
        if db.execute(
            f"SELECT 1 FROM {table} WHERE {key.get(table, 'run_id')} = ?", (run_id,)
        ).fetchone()
    }


def test_discard_deletes_a_planned_run_with_every_row_saved_for_it(home: Path) -> None:
    poll_id = refused(home, FORECAST)
    sim_id = refused(home, SIMULATION)
    db = open_db(home)
    assert saved(db, poll_id) == {"runs", "asks", "forecasts"}
    assert saved(db, sim_id) == {"runs", "sim_personas", "controls", "solos"}

    for run_id in (poll_id, sim_id):
        runs.discard(db, home, run_id)
        assert saved(db, run_id) == set()
        assert not (home / "locks" / f"{run_id}.lock").exists()
    assert runs.all_runs(db) == []


def test_discard_refuses_a_run_that_booked_a_call_or_is_not_planned(
    db: sqlite3.Connection, tmp_path: Path
) -> None:
    booked = runs.create(db, "check", runs.check_params([GEMMA], 1))
    db.execute(
        "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, cost,"
        " started_at, status) VALUES (?, 'x', 0, 'ollama-cloud', ?, 'v1', 0.001, ?, 'pending')",
        (booked.id, str(GEMMA), now()),
    )
    done = runs.create(db, "check", runs.check_params([GEMMA], 1))
    done = runs.advance(db, runs.advance(db, done, RunState.RUNNING), RunState.DONE)

    for run, why in ((booked, "booked calls"), (done, "is done")):
        with pytest.raises(runs.Kept, match=why):
            runs.discard(db, tmp_path, run.id)
        assert saved(db, run.id) == ({"runs", "calls"} if run is booked else {"runs"})


def test_discard_refuses_a_run_a_live_process_holds(db: sqlite3.Connection, tmp_path: Path) -> None:
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    with runs.hold(tmp_path, run.id), pytest.raises(runs.Held):
        runs.discard(db, tmp_path, run.id)
    assert runs.load(db, run.id).state == RunState.PLANNED


def test_discard_refuses_a_forecast_a_later_run_reasks(home: Path) -> None:
    first = refused(home, FORECAST)
    again = refused(home, [*FORECAST, "--reask", first])
    db = open_db(home)
    with pytest.raises(runs.Kept, match=again):
        runs.discard(db, home, first)
    runs.discard(db, home, again)
    runs.discard(db, home, first)
    assert runs.all_runs(db) == []


def test_a_report_that_cannot_be_written_stays_in_the_runs_note_until_it_is(home: Path) -> None:
    (home / "reports").touch()
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 2
    run = newest(home)
    assert run.state == RunState.DONE
    assert run.note is not None and str(home / "reports" / f"{run.id}.md") in run.note
    assert run.stop_cause == runs.StopCause.REPORT_UNWRITABLE

    (home / "reports").unlink()
    assert cli.main(["report", run.id], PollFake().transport) == 0
    assert (newest(home).note, newest(home).stop_cause) == (None, runs.StopCause.NONE)


def test_a_refused_report_stays_in_the_runs_note_with_its_overrun_until_written(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def over(_db: sqlite3.Connection, _run: runs.Run) -> dict[str, float]:
        return {"ollama-cloud": 1000.0}

    with monkeypatch.context() as m:
        m.setattr(diffusion_report, "estimate", over)
        assert cli.main(SIMULATE, DiffusionFake().transport) == cli.EXIT_REFUSED
    run = newest(home)
    assert run.state == RunState.DONE
    assert run.note == "refused: ollama-cloud would pass its $5.00 allowance"
    assert run.stop_cause == runs.StopCause.REPORT_REFUSED

    assert cli.main(["report", run.id], DiffusionFake().transport) == 0
    assert (newest(home).note, newest(home).stop_cause) == (None, runs.StopCause.NONE)


def test_a_draft_with_no_valid_audience_says_so_in_its_note(home: Path, tmp_path: Path) -> None:
    garbled = FakeOllama({"deepseek-v4-pro:cloud": ["not json"] * 3})
    out = tmp_path / "draft.md"
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], garbled.transport) == 1
    run = newest(home)
    assert run.state == RunState.DONE
    assert run.note is not None and run.note.startswith("no draft")


def execute(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    fake: FakeOllama,
    allow_over: bool = False,
) -> runs.Run:
    return asyncio.run(
        runs.execute(db, cfg, run, allow_over=allow_over, transport=fake.transport, backoff=0)
    )


def test_dead_engine_pauses_and_resume_finishes_without_repeating_work(
    db: sqlite3.Connection, tmp_path: Path
) -> None:
    cfg = config.load(tmp_path, env={})
    run = runs.create(db, "check", runs.check_params([GEMMA], 4))
    run = execute(db, cfg, run, FakeOllama(dies_after=1))
    assert run.state == RunState.PAUSED
    assert run.note is not None and run.note.startswith("ollama-cloud failed 3 attempts")
    assert run.stop_cause == runs.StopCause.ENGINE_DOWN
    assert len(runs.settled(db, run.id)) == 1

    alive = FakeOllama()
    run = execute(db, cfg, run, alive)
    assert (run.state, run.note, run.stop_cause) == (RunState.DONE, None, runs.StopCause.NONE)
    assert len(alive.chats) == 3
    ok = db.execute("SELECT count(*) FROM calls WHERE run_id = ? AND status = 'ok'", (run.id,))
    assert ok.fetchone()[0] == 4
    models = {r[0] for r in db.execute("SELECT model FROM calls WHERE run_id = ?", (run.id,))}
    assert models == {"ollama-cloud:gemma4"}


def test_full_allowance_mid_run_pauses_before_a_call_that_would_pass_it(
    db: sqlite3.Connection, tmp_path: Path
) -> None:
    # Room for one call's $0.00002048 estimate, and not for four calls settled at $0.0000052
    # plus a fifth's estimate, so the gate refuses a call however the calls overlap.
    (tmp_path / "config.toml").write_text("[allowances]\nollama-cloud = 0.00003\n")
    cfg = config.load(tmp_path, env={})
    run = runs.create(db, "check", runs.check_params([GEMMA], 5))
    run = execute(db, cfg, run, FakeOllama())
    assert run.state == RunState.PAUSED
    assert run.note and run.note.startswith("ollama-cloud would pass its $0.00003 allowance")
    assert run.stop_cause == runs.StopCause.ALLOWANCE
    (booked,) = db.execute("SELECT SUM(cost) FROM calls WHERE run_id = ?", (run.id,)).fetchone()
    assert 0 < booked <= 0.00003
    assert len(runs.settled(db, run.id)) < 5

    run = execute(db, cfg, run, FakeOllama(), allow_over=True)
    assert run.state == RunState.DONE
    assert len(runs.settled(db, run.id)) == 5


def test_missing_answers_are_settled_and_not_retried_on_resume(
    db: sqlite3.Connection, tmp_path: Path
) -> None:
    cfg = config.load(tmp_path, env={})
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    run = execute(db, cfg, run, FakeOllama({"gemma4:31b-cloud": ["no"] * 3}))
    assert run.state == RunState.DONE
    (report,) = runs.check_report(db, run)
    assert (report.ok, report.items) == (0, 1)


def test_an_item_gets_three_schema_attempts_in_total_across_a_pause(
    db: sqlite3.Connection, tmp_path: Path
) -> None:
    cfg = config.load(tmp_path, env={})
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    wrong = '{"answer": 5}'
    run = execute(db, cfg, run, FakeOllama({"gemma4:31b-cloud": [wrong, wrong, 500]}))
    assert run.state == RunState.PAUSED
    assert run.note is not None
    assert "2 × reply failed the check" in run.note and "1 × HTTP 500" in run.note

    resumed = FakeOllama({"gemma4:31b-cloud": [wrong] * 3})
    run = execute(db, cfg, run, resumed)
    assert run.state == RunState.DONE
    assert len(resumed.chats) == 1
    rows = db.execute("SELECT attempt, status FROM calls WHERE run_id = ? ORDER BY id", (run.id,))
    assert [tuple(r) for r in rows] == [
        (0, "invalid"),
        (1, "invalid"),
        (2, "error"),
        (3, "missing"),
    ]


def watch(
    home: Path, run_id: str, transport: httpx2.MockTransport, tick: Callable[[int, int], None]
) -> None:
    """Run a planned run as its own process would, calling `tick` at each count it reports."""
    db = open_db(home)
    with runs.hold(home, run_id):
        asyncio.run(
            runs.execute(
                db,
                config.load(home, env={}),
                runs.load(db, run_id),
                allow_over=False,
                progress=tick,
                transport=transport,
                backoff=0,
            )
        )


def progress_of(home: Path, run_id: str) -> runs.Progress:
    db = open_db(home)
    return runs.progress(db, home, runs.load(db, run_id))


def test_a_poll_halfway_counts_its_asks_and_runs_show_prints_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = refused(home, [*POLL, *OPTIONS_ARG])
    db = open_db(home)
    (asks,) = db.execute("SELECT COUNT(*) FROM asks WHERE run_id = ?", (run_id,)).fetchone()
    capsys.readouterr()
    seen: list[tuple[runs.Progress, str]] = []

    def tick(done: int, _total: int) -> None:
        if done == asks // 2:
            assert cli.main(["runs", "show", run_id]) == 0
            seen.append((progress_of(home, run_id), capsys.readouterr().out))

    watch(home, run_id, PollFake().transport, tick)
    (halfway, shown), *_ = seen
    assert (halfway.phase, halfway.done, halfway.total) == (Phase.CALLING, asks // 2, asks)
    assert halfway.spent > 0 and halfway.last_call is not None
    (counted,) = [line for line in shown.splitlines() if line.startswith("progress")]
    assert f"{asks // 2} / {asks}" in counted
    assert "calling" in shown


def test_a_simulation_counts_its_controls_and_solo_and_names_the_track_and_round_it_is_on(
    home: Path,
) -> None:
    run_id = refused(home, SIMULATION)
    seen: dict[int, runs.Progress] = {}
    totals: set[int] = set()

    def tick(done: int, total: int) -> None:
        totals.add(total)
        seen[done] = progress_of(home, run_id)

    watch(home, run_id, DiffusionFake().transport, tick)
    # 20 Personas play 6 rounds of the Replicate, then 3 of the Control forked at round 4, then
    # 6 of the Solo.
    total = (6 + 3 + 6) * 20
    assert totals == {total}
    for done, snap in seen.items():
        assert (snap.done, snap.total) == (done, total)
        assert snap.phase == (Phase.CALLING if done < total else Phase.WRITING_REPORT)
    replicate, control, solo = seen[50].at, seen[150].at, seen[250].at
    assert replicate is not None and (replicate.track, replicate.round) == ("Replicate 1", 3)
    assert control is not None and control.track.startswith("Control of Replicate 1")
    assert (control.round, control.rounds) == (5, 6)
    assert solo is not None and (solo.track, solo.round) == ("Solo of Replicate 1", 4)

    finished = progress_of(home, run_id)
    assert (finished.phase, finished.done, finished.at) == (None, total, None)


def test_a_run_waits_on_its_batch_from_the_send_with_no_reply_until_collected(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    seen: list[runs.Progress] = []

    def look() -> None:
        seen.append(progress_of(home, newest(home).id))

    fake = FakeClaude(on_submit=look, on_check=look)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    (claude_asks,) = (
        open_db(home).execute("SELECT COUNT(*) FROM asks WHERE model LIKE 'claude:%'").fetchone()
    )
    sending, *checks = seen
    assert checks
    for snap in seen:
        assert snap.phase == Phase.WAITING_ON_BATCH
        assert snap.batch is not None and snap.batch.items == claude_asks
        assert snap.done < snap.total
    assert sending.batch is not None and sending.batch.sending
    assert not any(snap.batch and snap.batch.sending for snap in checks)
    assert progress_of(home, newest(home).id).batch is None


def test_a_done_simulation_writing_its_report_still_reads_as_writing_it(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[RunState, runs.Progress]] = []
    write = runner.REPORTS["simulation"]

    def writing(db: sqlite3.Connection, run: runs.Run, at: Path) -> Path:
        seen.append((runs.load(db, run.id).state, progress_of(home, run.id)))
        return write(db, run, at)

    monkeypatch.setitem(runner.REPORTS, "simulation", writing)
    assert cli.main(SIMULATION, DiffusionFake().transport) == 0
    ((state, snap),) = seen
    assert state == RunState.DONE
    assert (snap.phase, snap.done, snap.total) == (Phase.WRITING_REPORT, 300, 300)


def test_a_check_counts_models_times_repeats_and_a_draft_counts_one(
    home: Path, tmp_path: Path
) -> None:
    db = open_db(home)
    cfg = config.load(home, env={})
    run = runs.create(db, "check", runs.check_params([GEMMA, GPT], 3))
    with runs.hold(home, run.id):
        assert runs.progress(db, home, run).phase == Phase.STARTING
    assert (runs.progress(db, home, run).done, runs.progress(db, home, run).total) == (0, 6)
    run = execute(db, cfg, run, FakeOllama())
    assert run.state == RunState.DONE
    check = runs.progress(db, home, run)
    assert (check.phase, check.done, check.total) == (None, 6, 6)

    garbled = FakeOllama({"deepseek-v4-pro:cloud": ["not json"] * 3})
    out = tmp_path / "draft.md"
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], garbled.transport) == 1
    draft = progress_of(home, newest(home).id)
    assert (draft.phase, draft.done, draft.total) == (None, 1, 1)


KILLED_AT_2 = """
import os, signal, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from test_engines import FakeOllama
from test_runs import watch


def tick(done, _total):
    if done == 2:
        os.kill(os.getpid(), signal.SIGKILL)


watch(Path(sys.argv[2]), sys.argv[3], FakeOllama().transport, tick)
"""


def kill_mid_run(home: Path, run_id: str) -> None:
    """Leave the run `running` with its lock free: run it in its own process and `kill -9`
    that process once 2 items are settled. An exception raised mid-run is no stand-in, since
    the calls already queued on the event loop finish before the TaskGroup cancels them, and
    a call to the mock transport may finish without ever yielding."""
    died = subprocess.run(
        [sys.executable, "-c", KILLED_AT_2, str(Path(__file__).parent), str(home), run_id],
        check=False,
    )
    assert died.returncode == -signal.SIGKILL


def test_a_running_run_whose_process_died_keeps_its_count(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = open_db(home)
    run = runs.create(db, "check", runs.check_params([GEMMA], 20))
    kill_mid_run(home, run.id)
    dead = progress_of(home, run.id)
    assert runs.load(db, run.id).state == RunState.RUNNING
    assert dead.phase == Phase.STOPPED
    assert not dead.alive and 2 <= dead.done < dead.total == 20
    assert cli.main(["runs", "show", run.id]) == 0
    assert "stopped unexpectedly" in capsys.readouterr().out


def test_runs_show_never_calls_stopped_a_run_that_finished_after_show_read_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db = open_db(home)
    run = runs.create(db, "check", runs.check_params([GEMMA], 4))
    kill_mid_run(home, run.id)
    pending = runs.interrupted

    def finish_then_read(*args: Any, **kwargs: Any) -> dict[str, float]:
        """`runs show` asks this after it read the run, so the run ends in between."""
        monkeypatch.setattr(runs, "interrupted", pending)
        assert cli.main(["resume", run.id], FakeOllama().transport) == 0
        return pending(*args, **kwargs)

    monkeypatch.setattr(runs, "interrupted", finish_then_read)
    capsys.readouterr()
    assert cli.main(["runs", "show", run.id]) == 0
    assert runs.load(db, run.id).state == RunState.DONE
    assert "stopped unexpectedly" not in capsys.readouterr().out


def test_progress_of_a_run_read_before_it_finished_reads_as_finished(home: Path) -> None:
    db = open_db(home)
    run = runs.create(db, "check", runs.check_params([GEMMA], 4))
    read: list[runs.Run] = []

    def tick(done: int, _total: int) -> None:
        if done == 1:
            read.append(runs.load(db, run.id))

    watch(home, run.id, FakeOllama().transport, tick)
    (running,) = read
    assert running.state == RunState.RUNNING
    late = runs.progress(db, home, running)
    assert (late.phase, late.state, late.alive) == (None, RunState.DONE, False)


@pytest.mark.parametrize("lock", ["unreadable", "folder"])
def test_a_lock_that_cannot_be_read_leaves_the_phase_unknown_and_runs_show_working(
    home: Path, capsys: pytest.CaptureFixture[str], lock: str
) -> None:
    db = open_db(home)
    run = runs.advance(
        db, runs.create(db, "check", runs.check_params([GEMMA], 2)), RunState.RUNNING
    )
    path = home / "locks" / f"{run.id}.lock"
    path.parent.mkdir()
    if lock == "folder":
        path.mkdir()
    else:
        path.touch(mode=0)
    capsys.readouterr()
    assert cli.main(["runs", "show", run.id]) == 0
    out = capsys.readouterr().out
    assert f"run {run.id}" in out.splitlines()[-1]
    assert "stopped unexpectedly" not in out
    unknown = runs.progress(db, home, run)
    assert (unknown.phase, unknown.alive) == (Phase.UNKNOWN, False)


def test_a_lock_holder_is_live_none_or_unreadable_and_never_raises(tmp_path: Path) -> None:
    assert runs.lock_holder(tmp_path, "r1") == runs.NoHolder()
    with runs.hold(tmp_path, "r1"):
        assert runs.lock_holder(tmp_path, "r1") == runs.Live(str(os.getpid()))
    assert runs.lock_holder(tmp_path, "r1") == runs.NoHolder()

    (tmp_path / "locks" / "folder.lock").mkdir()
    (tmp_path / "locks" / "closed.lock").touch(mode=0)
    for run_id in ("folder", "closed"):
        unreadable = runs.lock_holder(tmp_path, run_id)
        assert isinstance(unreadable, runs.Unreadable)
        assert unreadable.path == tmp_path / "locks" / f"{run_id}.lock"

    locks = tmp_path / "other"
    locks.mkdir()
    (locks / "locks").write_text("a file where the locks folder goes")
    assert isinstance(runs.lock_holder(locks, "r1"), runs.Unreadable)


@pytest.mark.parametrize("lock", ["unreadable", "folder"])
@pytest.mark.parametrize("command", ["resume", "pause", "show"])
def test_a_lock_that_cannot_be_read_is_named_by_resume_pause_and_runs_show(
    home: Path, capsys: pytest.CaptureFixture[str], lock: str, command: str
) -> None:
    db = open_db(home)
    run = runs.advance(
        db, runs.create(db, "check", runs.check_params([GEMMA], 2)), RunState.RUNNING
    )
    path = home / "locks" / f"{run.id}.lock"
    path.parent.mkdir()
    if lock == "folder":
        path.mkdir()
    else:
        path.touch(mode=0)
    capsys.readouterr()

    argv = ["runs", "show", run.id] if command == "show" else [command, run.id]
    assert cli.main(argv) == (0 if command == "show" else 2)
    said = capsys.readouterr()
    text = said.out if command == "show" else said.err
    assert f"cannot tell whether a process holds run {run.id}" in text
    assert f"cannot read its lock {path}" in text
    assert f"if none does, fix that, then finish it with: polloi resume {run.id}" in text
    assert "Traceback" not in said.err
