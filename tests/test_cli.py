import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from typing import IO, Any

import httpx2
import pytest
from test_claude import FakeClaude
from test_engines import GEMMA, OK, FakeCloud, FakeOllama, completion
from test_poll import OPTIONS_ARG, POLL, PollFake

from polloi import cli, runner, runs
from polloi.store import open_db

CHECK = ["models", "check", "--models", "ollama-cloud:gemma4"]
POLLOI = [sys.executable, "-c", "import sys; from polloi.cli import main; sys.exit(main())"]
EXAMPLES = Path(__file__).parent.parent / "examples"
AUDIENCE = EXAMPLES / "audiences" / "cycling-commuters.md"
DRAW = ["panel", "draw", "--audience", str(AUDIENCE), "--size", "20", "--seed", "1"]
VARIANT = str(EXAMPLES / "variants" / "a.md")
AB_TWICE = ["poll", "--panel", "p", "--seed-file", str(EXAMPLES / "seeds" / "main-street.md")]
real_sleep = asyncio.sleep


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    return tmp_path


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def test_a_reply_that_is_not_a_completion_pauses_the_run_with_a_row_per_attempt(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    html = [httpx2.Response(200, text="<html>sign in</html>") for _ in range(3)]
    code = cli.main(CHECK, FakeOllama({"gemma4:31b-cloud": html}).transport)
    assert code == cli.EXIT_PAUSED
    assert "not a chat completion" in capsys.readouterr().out
    (state,) = db(home).execute("SELECT state FROM runs").fetchone()
    assert state == "paused"
    assert [r[0] for r in db(home).execute("SELECT status FROM calls")] == ["error"] * 3


def test_a_reply_with_unknown_token_counts_finishes_the_check(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = completion({"role": "assistant", "content": OK}, None)
    assert cli.main(CHECK, FakeOllama({"gemma4:31b-cloud": [reply]}).transport) == 0
    assert "1 of 1 models ok" in capsys.readouterr().out


def test_a_check_where_no_model_gives_a_valid_answer_exits_4_and_one_valid_model_exits_0(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    garbled = FakeOllama({"gemma4:31b-cloud": ["not json"] * 3, "gpt-oss:20b-cloud": ["{}"] * 3})
    two = ["models", "check", "--models", "ollama-cloud:gemma4", "ollama-cloud:gpt-oss:20b"]
    assert cli.main(two, garbled.transport) == cli.EXIT_PAUSED
    assert "0 of 2 models ok" in capsys.readouterr().out
    assert [tuple(r) for r in db(home).execute("SELECT state, note FROM runs")] == [
        ("done", "no model gave a valid answer")
    ]

    one_ok = FakeOllama({"gemma4:31b-cloud": ["not json"] * 3})
    assert cli.main(two, one_ok.transport) == 0
    assert "1 of 2 models ok" in capsys.readouterr().out
    newest = "SELECT note FROM runs ORDER BY created_at DESC LIMIT 1"
    assert db(home).execute(newest).fetchone()[0] is None


def test_a_models_value_without_an_engine_says_what_one_looks_like(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["models", "check", "--models", "gemma4"])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "engine:model" in err and "ollama-cloud" in err


def test_runs_show_lists_every_model_version_with_its_call_count(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = FakeOllama(dies_after=1, modified_at="v1")
    assert cli.main([*CHECK, "--repeat", "2"], first.transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    assert cli.main(["resume", run_id], FakeOllama(modified_at="v2").transport) == 0
    capsys.readouterr()

    assert cli.main(["runs", "show", run_id]) == 0
    out = capsys.readouterr().out
    assert "gemma4:31b-cloud@v1" in out and "4 calls" in out
    assert "gemma4:31b-cloud@v2" in out and "1 call" in out


def test_runs_list_keeps_its_columns_aligned_for_every_kind(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for kind in ("simulation", "poll", "check"):
        runs.create(db(home), kind, {})
    assert cli.main(["runs", "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert len({line.index(" planned ") for line in lines}) == 1, lines


def unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


def key_refused(request: httpx2.Request) -> httpx2.Response:
    if request.url.host != "ollama.com":
        return unreachable(request)
    return httpx2.Response(401, json={"error": "unauthorized"})


@pytest.mark.parametrize(
    ("key", "transport", "why"),
    [
        (None, httpx2.MockTransport(unreachable), "is unreachable at http://localhost:11434/v1"),
        ("bad-key", httpx2.MockTransport(key_refused), "answered HTTP 401 to /api/show"),
        (None, FakeOllama({"gemma4:31b-cloud": [401]}).transport, "refused the call (HTTP 401"),
    ],
    ids=["no app", "key refused", "app not signed in"],
)
def test_a_first_run_that_cannot_reach_ollama_cloud_says_how_to_connect_before_resume(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    transport: httpx2.AsyncBaseTransport,
    key: str | None,
    why: str,
) -> None:
    if key:
        monkeypatch.setenv("OLLAMA_API_KEY", key)
    else:
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    assert cli.main(CHECK, transport) == cli.EXIT_PAUSED
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith(f"paused: ollama-cloud {why}")
    assert last.endswith(
        "; start the Ollama app or run `ollama signin`, or export OLLAMA_API_KEY"
        f" · resume with: polloi resume {only_run(home).id}"
    )


def test_a_keyless_cloud_api_config_refuses_only_the_runs_that_call_it(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    (home / "config.toml").write_text(
        '[engines.ollama-cloud]\nbase_url = "https://ollama.com/v1"\n'
    )
    assert cli.main([*DRAW, "p"]) == 0
    assert cli.main(["runs", "list"]) == 0
    capsys.readouterr()

    fake = FakeOllama()
    assert cli.main(CHECK, fake.transport) == cli.EXIT_PAUSED
    assert "ollama-cloud needs OLLAMA_API_KEY in the environment" in capsys.readouterr().out
    assert fake.headers == []


def test_a_run_held_by_a_live_process_is_refused_and_taken_over_once_it_is_gone(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = runs.create(db(home), "check", runs.check_params([GEMMA], 1))
    runs.advance(db(home), run, runs.RunState.RUNNING)
    with runs.hold(home, run.id):
        assert cli.main(["resume", run.id], FakeOllama().transport) == 2
        assert f"running in process {os.getpid()}" in capsys.readouterr().err
    assert runs.load(db(home), run.id).state == runs.RunState.RUNNING

    assert cli.main(["resume", run.id], FakeOllama().transport) == 0
    assert runs.load(db(home), run.id).state == runs.RunState.DONE


class SlowOllama(BaseHTTPRequestHandler):
    """Answers /api/show, then holds every chat until the test lets go."""

    chatting = threading.Event()
    release = threading.Event()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        if self.path == "/api/show":
            body = {"details": {"parent_model": ""}, "modified_at": "v1"}
        else:
            self.chatting.set()
            self.release.wait(30)
            body = {"choices": [{"message": {"content": OK}}]}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def slow_engine(home: Path) -> Iterator[None]:
    SlowOllama.chatting.clear()
    SlowOllama.release.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowOllama)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (home / "config.toml").write_text(
        f'[engines.ollama-cloud]\nbase_url = "http://127.0.0.1:{server.server_port}/v1"\n'
    )
    yield
    SlowOllama.release.set()
    server.shutdown()


@pytest.mark.usefixtures("slow_engine")
@pytest.mark.parametrize(
    ("sig", "code", "state"),
    [
        (signal.SIGKILL, -signal.SIGKILL, "running"),
        (signal.SIGHUP, 128 + signal.SIGHUP, "paused"),
        (signal.SIGTERM, 128 + signal.SIGTERM, "paused"),
    ],
    ids=["SIGKILL", "SIGHUP", "SIGTERM"],
)
def test_a_run_killed_mid_call_resumes_to_done(
    home: Path, sig: signal.Signals, code: int, state: str
) -> None:
    child = subprocess.Popen(
        [*POLLOI, *CHECK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    assert SlowOllama.chatting.wait(30), "the run never reached its first call"
    child.send_signal(sig)
    assert child.wait(30) == code
    (run_id, stored) = db(home).execute("SELECT id, state FROM runs").fetchone()
    assert stored == state

    assert cli.main(["resume", run_id], FakeOllama().transport) == 0
    assert runs.load(db(home), run_id).state == runs.RunState.DONE


@pytest.mark.usefixtures("slow_engine")
def test_a_run_whose_terminal_closes_pauses_and_exits_129(home: Path) -> None:
    terminal, tty = os.openpty()
    child = subprocess.Popen([*POLLOI, *CHECK], stdout=tty, stderr=subprocess.PIPE, text=True)
    os.close(tty)
    assert SlowOllama.chatting.wait(30), "the run never reached its first call"
    os.close(terminal)
    child.send_signal(signal.SIGHUP)
    _, err = child.communicate(timeout=30)
    assert "Traceback" not in err
    assert child.returncode == 128 + signal.SIGHUP
    (stored,) = db(home).execute("SELECT state FROM runs").fetchone()
    assert stored == "paused"


@pytest.mark.usefixtures("slow_engine")
def test_pause_sends_sigterm_to_the_runs_process_which_pauses_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    child = subprocess.Popen([*POLLOI, *CHECK], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert SlowOllama.chatting.wait(30), "the run never reached its first call"
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()

    assert cli.main(["pause", run_id]) == 0
    assert f"pausing {run_id} (pid {child.pid})" in capsys.readouterr().out
    _, err = child.communicate(timeout=30)
    assert b"Traceback" not in err
    assert child.returncode == 128 + signal.SIGTERM
    run = runs.load(db(home), run_id)
    assert (run.state, run.note) == (runs.RunState.PAUSED, "interrupted by SIGTERM")

    assert cli.main(["pause", run_id]) == 2
    assert cli.main(["pause", "nosuchrun"]) == 2
    assert [line[:8] for line in capsys.readouterr().err.splitlines()] == ["polloi: "] * 2


def ignore_ctrl_c() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


@pytest.mark.usefixtures("slow_engine")
def test_pause_stops_a_run_started_with_ctrl_c_ignored_which_still_ignores_ctrl_c(
    home: Path,
) -> None:
    child = subprocess.Popen(
        [*POLLOI, *CHECK],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        preexec_fn=ignore_ctrl_c,
    )
    assert SlowOllama.chatting.wait(30), "the run never reached its first call"
    child.send_signal(signal.SIGINT)
    with pytest.raises(subprocess.TimeoutExpired):
        child.wait(0.5)
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()

    assert cli.main(["pause", run_id]) == 0
    _, err = child.communicate(timeout=30)
    assert b"Traceback" not in err
    assert child.returncode == 128 + signal.SIGTERM
    run = runs.load(db(home), run_id)
    assert (run.state, run.note) == (runs.RunState.PAUSED, "interrupted by SIGTERM")


@pytest.fixture
def stray_sigterm_fails() -> Iterator[None]:
    """A SIGTERM that lands where polloi does not catch it fails the test, not pytest."""

    def stray(_signum: int, _frame: object) -> None:
        raise AssertionError("SIGTERM landed where polloi does not catch it")

    previous = signal.signal(signal.SIGTERM, stray)
    yield
    signal.signal(signal.SIGTERM, previous)


def sigterm_self() -> None:
    os.kill(os.getpid(), signal.SIGTERM)


def only_run(home: Path) -> runs.Run:
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    return runs.load(db(home), run_id)


class TermOnCount(FakeClaude):
    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/messages/count_tokens":
            sigterm_self()
        return super().handle(request)


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_sigterm_during_the_token_count_leaves_the_run_planned_with_a_note(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert cli.main([*DRAW, "c1"]) == 0
    fake = TermOnCount()
    code = cli.main([*POLL, *OPTIONS_ARG, "--models", "claude:haiku"], fake.transport)
    assert code == 128 + signal.SIGTERM
    run = only_run(home)
    assert (run.state, run.note) == (runs.RunState.PLANNED, "interrupted by SIGTERM")
    assert run.stop_cause == runs.StopCause.INTERRUPTED
    assert fake.batches == [] and fake.live == []


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_sigterm_during_the_estimate_leaves_a_paused_run_paused_with_a_note(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main([*CHECK, "--repeat", "2"], FakeOllama(dies_after=1).transport) == 4
    run_id = only_run(home).id
    check = runs.RESUMERS["check"]

    def estimate(conn: sqlite3.Connection, run: runs.Run) -> dict[str, float]:
        sigterm_self()
        return check.estimate(conn, run)

    fake = FakeOllama()
    with monkeypatch.context() as m:
        m.setitem(runs.RESUMERS, "check", replace(check, estimate=estimate))
        assert cli.main(["resume", run_id], fake.transport) == 128 + signal.SIGTERM
    run = runs.load(db(home), run_id)
    assert (run.state, run.note) == (runs.RunState.PAUSED, "interrupted by SIGTERM")
    assert run.stop_cause == runs.StopCause.INTERRUPTED
    assert fake.chats == []

    assert cli.main(["resume", run_id], fake.transport) == 0


def signal_in_summary(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    shown = cli.REPORTERS[kind]

    def signalled(conn: sqlite3.Connection, run: runs.Run, every_version: bool) -> None:
        sigterm_self()
        shown(conn, run, every_version)

    monkeypatch.setitem(cli.REPORTERS, kind, signalled)


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_sigterm_before_the_report_is_written_leaves_the_run_done_owing_its_report(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main([*DRAW, "c1"]) == 0
    with monkeypatch.context() as m:
        signal_in_summary(m, "poll")
        assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 128 + signal.SIGTERM
    run = only_run(home)
    assert (run.state, run.note) == (runs.RunState.DONE, "Report stopped by SIGTERM")
    assert run.stop_cause == runs.StopCause.REPORT_INTERRUPTED
    report = home / "reports" / f"{run.id}.md"
    assert not report.exists()

    assert cli.main(["report", run.id], PollFake().transport) == 0
    assert report.exists()
    assert runs.load(db(home), run.id).note is None


@pytest.mark.usefixtures("stray_sigterm_fails")
@pytest.mark.parametrize("whole", [False, True], ids=["as-it-starts", "once-it-is-whole"])
def test_sigterm_while_the_report_is_written_lets_it_finish(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], whole: bool
) -> None:
    assert cli.main([*DRAW, "c1"]) == 0
    write = runner.REPORTS["poll"]

    def signalled(conn: sqlite3.Connection, run: runs.Run, at: Path) -> Path:
        if not whole:
            sigterm_self()
        written = write(conn, run, at)
        if whole:
            sigterm_self()
        return written

    capsys.readouterr()
    with monkeypatch.context() as m:
        m.setitem(runner.REPORTS, "poll", signalled)
        assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 0
    run = only_run(home)
    assert (run.state, run.note) == (runs.RunState.DONE, None)
    report = home / "reports" / f"{run.id}.md"
    assert f"Report written to {report}" in capsys.readouterr().out
    assert report.read_text(encoding="utf-8").startswith("---")


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_sigterm_during_the_summary_of_a_run_done_short_keeps_its_exit_code(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_in_summary(monkeypatch, "check")
    signal_in_summary(monkeypatch, "draft")
    garbled = FakeOllama({"gemma4:31b-cloud": ["not json"] * 3})
    assert cli.main(CHECK, garbled.transport) == cli.EXIT_PAUSED
    no_audience = FakeOllama({"deepseek-v4-pro:cloud": ["not json"] * 3})
    out = home / "draft.md"
    assert cli.main(["audience", "draft", "bikers", "-o", str(out)], no_audience.transport) == 1

    rows = sorted(tuple(r) for r in db(home).execute("SELECT kind, state, note FROM runs"))
    assert [row[:2] for row in rows] == [("check", "done"), ("draft", "done")]
    assert rows[0][2] == "no model gave a valid answer"
    assert rows[1][2].startswith("no draft")


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_sigterm_during_the_summary_of_a_paused_run_keeps_why_it_paused(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_in_summary(monkeypatch, "check")
    assert cli.main([*CHECK, "--repeat", "2"], FakeOllama(dies_after=1).transport) == 4
    run = only_run(home)
    assert run.state == runs.RunState.PAUSED
    assert run.note is not None and run.note.startswith("ollama-cloud failed")


@pytest.mark.usefixtures("stray_sigterm_fails")
def test_a_sigterm_at_any_line_once_a_check_has_its_outcome_keeps_how_it_ended(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGTERM at each line polloi.runner runs after the summary, for as long as polloi catches it."""
    stray = signal.getsignal(signal.SIGTERM)
    shown = cli.REPORTERS["check"]
    summarized = False

    def summary(conn: sqlite3.Connection, run: runs.Run, every_version: bool) -> None:
        nonlocal summarized
        shown(conn, run, every_version)
        summarized = True

    monkeypatch.setitem(cli.REPORTERS, "check", summary)

    def check_with_sigterm_at(line: int) -> int:
        """Runs a check no model passes, and counts the lines a SIGTERM could land on."""
        nonlocal summarized
        summarized, ran = False, 0

        def each_line(_frame: FrameType, event: str, _arg: object) -> Any:
            nonlocal ran
            if event == "line" and summarized and signal.getsignal(signal.SIGTERM) is not stray:
                if ran == line:
                    sigterm_self()
                ran += 1
            return each_line

        def runner_frames(frame: FrameType, _event: str, _arg: object) -> Any:
            return each_line if frame.f_code.co_filename == runner.__file__ else None

        garbled = FakeOllama({"gemma4:31b-cloud": ["not json"] * 3})
        sys.settrace(runner_frames)
        try:
            code = cli.main(CHECK, garbled.transport)
        except KeyboardInterrupt:
            pytest.fail(f"SIGTERM at line {line} escaped polloi")
        finally:
            sys.settrace(None)
        assert code == cli.EXIT_PAUSED, f"SIGTERM at line {line}"
        newest = "SELECT state, note FROM runs ORDER BY rowid DESC LIMIT 1"
        stored = tuple(db(home).execute(newest).fetchone())
        assert stored == ("done", "no model gave a valid answer"), f"SIGTERM at line {line}"
        return ran

    lines = check_with_sigterm_at(-1)
    assert lines > 0
    for line in range(lines):
        check_with_sigterm_at(line)


def test_a_crash_after_the_calls_keeps_the_run_done_with_the_error_and_its_log(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main([*DRAW, "c1"]) == 0

    def broken(_conn: sqlite3.Connection, _run: runs.Run, _at: Path) -> Path:
        raise RuntimeError("boom")

    monkeypatch.setitem(runner.REPORTS, "poll", broken)
    with pytest.raises(RuntimeError):
        cli.main([*POLL, *OPTIONS_ARG], PollFake().transport)
    run = only_run(home)
    assert (run.state, run.note) == (runs.RunState.DONE, "crashed: RuntimeError: boom")
    assert run.stop_cause == runs.StopCause.CRASHED

    log = runs.log_file(home, run.id)
    log.parent.mkdir()
    log.touch()
    with pytest.raises(RuntimeError):
        cli.main(["report", run.id], PollFake().transport)
    note = runs.load(db(home), run.id).note
    assert note is not None and note.startswith("crashed: RuntimeError: boom")
    assert str(log) in note


def test_resume_of_a_run_discarded_while_it_waited_says_there_is_no_run(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = runs.create(db(home), "check", runs.check_params([GEMMA], 1))
    writer = db(home)
    writer.execute("BEGIN IMMEDIATE")
    discarding = threading.Thread(target=lambda: runs.discard(db(home), home, run.id))
    discarding.start()
    while not isinstance(runs.lock_holder(home, run.id), runs.Live):
        time.sleep(0.01)
    codes: list[int] = []
    resuming = threading.Thread(target=lambda: codes.append(cli.main(["resume", run.id])))
    resuming.start()
    time.sleep(0.3)  # resume has read the run and waits for its lock
    writer.execute("COMMIT")
    discarding.join()
    resuming.join()

    assert codes == [2]
    assert capsys.readouterr().err == f"polloi: no run {run.id}\n"


def test_discard_in_a_home_whose_locks_are_read_only_refuses_in_one_line(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    done = runs.create(db(home), "check", runs.check_params([GEMMA], 1))
    runs.advance(db(home), runs.advance(db(home), done, runs.RunState.RUNNING), runs.RunState.DONE)
    planned = runs.create(db(home), "check", runs.check_params([GEMMA], 1))
    locks = home / "locks"
    locks.mkdir()
    locks.chmod(0o500)
    try:
        assert cli.main(["runs", "discard", done.id]) == 2
        assert cli.main(["runs", "discard", planned.id]) == 2
    finally:
        locks.chmod(0o700)
    err = capsys.readouterr().err.splitlines()
    assert [line[:8] for line in err] == ["polloi: "] * 2
    assert "done" in err[0]
    assert runs.load(db(home), planned.id).state == runs.RunState.PLANNED


def reader_gone(_home: Path) -> IO[bytes]:
    read, write = os.pipe()
    os.close(read)
    return os.fdopen(write, "wb")


def read_only(home: Path) -> IO[bytes]:
    (home / "polloi.db").chmod(0o444)
    home.chmod(0o555)
    return open(os.devnull, "wb")


def home_is_a_file(home: Path) -> IO[bytes]:
    shutil.rmtree(home)
    home.touch()
    return open(os.devnull, "wb")


def not_a_database(home: Path) -> IO[bytes]:
    (home / "polloi.db").write_text("not a database\n")
    return open(os.devnull, "wb")


@pytest.mark.parametrize(
    ("breaks", "command", "code"),
    [
        (reader_gone, ["runs", "list"], 128 + signal.SIGPIPE),
        (reader_gone, [*DRAW, "q"], 128 + signal.SIGPIPE),
        (reader_gone, ["panel", "show", "p", "--cards"], 128 + signal.SIGPIPE),
        (reader_gone, ["panel", "draw", "--audience", str(AUDIENCE), "--size", "2001", "q"], 2),
        (reader_gone, [*AB_TWICE, "--ab", VARIANT, VARIANT], 2),
        (read_only, ["runs", "list"], 2),
        (read_only, [*DRAW, "q"], 2),
        (read_only, ["scorecard"], 2),
        (read_only, [*AB_TWICE, "--ab", VARIANT, VARIANT], 2),
        (home_is_a_file, ["runs", "list"], 2),
        (not_a_database, ["runs", "list"], 2),
    ],
)
def test_a_command_ends_with_its_documented_code_and_no_traceback(
    home: Path, breaks: Callable[[Path], IO[bytes]], command: list[str], code: int
) -> None:
    assert cli.main([*DRAW, "p"]) == 0
    with breaks(home) as stdout:
        done = subprocess.run(
            [*POLLOI, *command], stdout=stdout, stderr=subprocess.PIPE, text=True, timeout=60
        )
    assert [line for line in done.stderr.splitlines() if not line.startswith("polloi: ")] == []
    assert done.returncode == code


@pytest.mark.parametrize(
    ("lines", "engine", "state", "note"),
    [
        (0, FakeOllama(), "planned", None),
        (1, FakeOllama(), "done", None),
        (1, FakeOllama(pulled=False), "paused", "ollama-cloud has no model"),
    ],
    ids=["before-any-output", "after-the-estimate", "paused"],
)
def test_a_run_whose_reader_goes_keeps_how_it_ended_and_exits_141(
    home: Path, lines: int, engine: FakeOllama, state: str, note: str | None
) -> None:
    """As `polloi models check | head -1`: the reader takes `lines` lines of output and goes."""
    server = FakeCloud()
    server.fake = engine
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (home / "config.toml").write_text(f'[engines.ollama-cloud]\nbase_url = "{server.url}"\n')
    child = subprocess.Popen(
        [*POLLOI, *CHECK],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert child.stdout is not None
    for _ in range(lines):
        child.stdout.readline()
    child.stdout.close()
    _, err = child.communicate(timeout=60)
    server.shutdown()
    assert err == b""
    assert child.returncode == 128 + signal.SIGPIPE
    stored_state, stored_note = db(home).execute("SELECT state, note FROM runs").fetchone()
    assert stored_state == state
    assert stored_note is None if note is None else stored_note.startswith(note)


@pytest.mark.parametrize(
    "faults",
    [
        ["--options", "Yes", "--resolves", "2027-01-01", "--size", "-1"],
        ["--ab", "missing.md", VARIANT, "--resolves", "2027-01-01"],
    ],
)
def test_a_poll_with_several_faults_prints_only_the_first_and_creates_no_run(
    home: Path, capsys: pytest.CaptureFixture[str], faults: list[str]
) -> None:
    assert cli.main([*DRAW, "p"]) == 0
    capsys.readouterr()
    assert cli.main([*AB_TWICE, *faults]) == 2
    assert capsys.readouterr() == ("", "polloi: --resolves is for a Forecast (--forecast)\n")
    assert runs.all_runs(db(home)) == []
