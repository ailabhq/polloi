"""A run's page starts its work as a detached polloi that outlives the UI, shows the estimate and
the allowance it would pass first, and watches the run while a process holds it."""

import asyncio
import html
import os
import re
import signal
import sys
import time
from asyncio import sleep as real_sleep
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx2
import pytest
from starlette.types import ASGIApp
from test_next_step import held_by_another_process
from test_poll import AUDIENCE, OPTIONS_ARG, POLL, PollFake
from test_poll_report import ONE_IDEA
from test_ui_guard import HOSTS, OWN, fetch

from polloi import cli, followup, ledger, runs, store
from polloi.engines import ModelRef
from polloi.store import open_db
from polloi.ui import app, start

PORT = 8642
READ: dict[str, str | None] = {"host": HOSTS["own"]}
WRITE: dict[str, str | None] = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
STUB = """
import os, signal, sqlite3, sys, time
from pathlib import Path

home, run = Path(os.environ["POLLOI_HOME"]), sys.argv[2]
time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
match os.environ["STUB"]:
    case "hold":
        from polloi import runs, store

        try:
            with runs.hold(home, run):
                db = store.connect(home)
                taken = runs.pause_if_running(
                    db, run, "its process ended without saving", runs.StopCause.PROCESS_ENDED
                )
                running = runs.advance(db, taken, runs.RunState.RUNNING)

                def pause(_signum, _frame):
                    runs.stop(db, running, "interrupted by SIGTERM", runs.StopCause.INTERRUPTED)
                    sys.exit(143)

                signal.signal(signal.SIGTERM, pause)
                print("holding", *sys.argv[3:], flush=True)
                time.sleep(30)
        except runs.Held as e:
            print(f"polloi: {e}", flush=True)
            sys.exit(2)
    case "refuse":
        db = sqlite3.connect(home / "polloi.db")
        db.execute(
            "UPDATE runs SET note = ?, stop_cause = ?,"
            " updated_at = strftime('%Y-%m-%dT%H:%M:%f', 'now') WHERE id = ?",
            (
                os.environ.get("STUB_NOTE", "refused: ollama-cloud would pass its $0.0001 allowance"),
                os.environ.get("STUB_CAUSE", "allowance"),
                run,
            ),
        )
        db.commit()
        time.sleep(float(os.environ.get("STUB_LINGER", "0")))
        sys.exit(3)
    case "exit":
        print("polloi: something broke before the run", file=sys.stderr)
        sys.exit(1)
    case "finish":
        print(*sys.argv[1:])
        print(f"Report written to {home / 'reports' / run}.md")
    case "die":
        from polloi import runs, store

        with runs.hold(home, run):
            db = store.connect(home)
            db.execute(
                "INSERT INTO followup_turns (run_id, turn, message, created_at) VALUES (?, 1, ?, ?)",
                (run, sys.argv[-1], store.now()),
            )
            db.execute(
                "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, cost,"
                " started_at, status) VALUES (?, 'turn:1', 0, 'ollama-cloud',"
                " 'ollama-cloud:gemma4', 'v1', 0.0001, ?, 'pending')",
                (run, store.now()),
            )
            runs.advance(db, runs.load(db, run), runs.RunState.RUNNING)
            os._exit(1)
"""
"""Stands in for polloi, after STUB_SLEEP seconds: `hold` holds the run and runs it as `polloi
resume` does until SIGTERM pauses it, `refuse` stores a refusal as the budget gate does, with
the note and Stop cause STUB_NOTE and STUB_CAUSE give, and lingers STUB_LINGER seconds on its
way out, `exit` fails without touching the run, `finish` says its arguments and succeeds
without touching the run, as `polloi report` does when it only rewrites the file, and `die` stores
a Follow-up's first turn and dies mid-call."""
REFUSED = "refused: ollama-cloud would pass its $0.0000 allowance"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("POLLOI_HOME", str(home))
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(start, "POLLOI", (sys.executable, str(stub)))
    # The child's own outcome decides these tests; a loaded machine may take seconds to start it.
    monkeypatch.setattr(start, "GRACE", 60.0)
    return home


@pytest.fixture
def run_id(home: Path) -> str:
    db = open_db(home)
    run = runs.create(db, "check", runs.check_params([ModelRef.parse("ollama-cloud:gemma4")], 1))
    db.close()
    return run.id


def stub(monkeypatch: pytest.MonkeyPatch, behavior: str, sleep: float = 0) -> None:
    monkeypatch.setenv("STUB", behavior)
    monkeypatch.setenv("STUB_SLEEP", str(sleep))


def until(done: Callable[[], bool], seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def stopped(home: Path, run_id: str, note: str, cause: runs.StopCause) -> None:
    """The run as a process that stopped it for `cause` leaves it."""
    with closing(open_db(home)) as db:
        run = runs.advance(db, runs.load(db, run_id), runs.RunState.RUNNING)
        runs.stop(db, run, note, cause)


def clicked(ui: ASGIApp, run_id: str) -> httpx2.Response:
    """The page's button pressed with what its form carries, as a browser posts it."""
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    form = re.search(rf'<form method="post" action="/runs/{run_id}/start">(.*?)</form>', page, re.S)
    assert form
    return post(ui, f"/runs/{run_id}/start", hidden(form[1]))


def alive(home: Path, run_id: str) -> bool:
    return isinstance(runs.lock_holder(home, run_id), runs.Live)


def running_now(home: Path, run_id: str) -> bool:
    with closing(store.read_only(home)) as db:
        return runs.load(db, run_id).state == runs.RunState.RUNNING


def test_a_child_that_holds_the_run_is_calling_and_outlives_the_wait(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "hold")
    assert start.spawn(home, ["resume", run_id]) == start.Calling()
    assert alive(home, run_id)
    until(lambda: running_now(home, run_id))
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))
    assert "holding" in runs.log_file(home, run_id).read_text()


@pytest.mark.parametrize(
    ("allowance", "over"), [("0.0", True), ("60.0", False)], ids=["price over", "price fits"]
)
def test_resume_of_a_run_an_allowance_stopped_goes_over_only_while_the_price_does(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch, allowance: str, over: bool
) -> None:
    stopped(home, run_id, "ollama-cloud reached its $0.0010 allowance", runs.StopCause.ALLOWANCE)
    (home / "config.toml").write_text(f'[allowances]\n"ollama-cloud" = {allowance}\n')
    ui = app.create(home, PORT)
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert (">Resume anyway, going over Ollama Cloud by" in page) is over
    assert (">Resume<" in page) is not over
    assert f"polloi resume {run_id}{' --allow-over' if over else ''}<" in page
    stub(monkeypatch, "hold")
    assert clicked(ui, run_id).status_code == 303
    until(lambda: running_now(home, run_id))
    holding = [line for line in runs.log_file(home, run_id).read_text().splitlines() if line]
    assert holding == ["holding --allow-over" if over else "holding"]
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))


@pytest.mark.parametrize(
    ("note", "cause", "refused"),
    [
        ("refused: ollama-cloud would pass its $0.0001 allowance", "allowance", True),
        ("ollama-cloud reached its $0.0010 allowance", "allowance", True),
        ("ollama-cloud reached its $0.0010 allowance", "report_refused", True),
        ("refused: stored by a child that was interrupted", "interrupted", False),
        ("interrupted by SIGTERM", "interrupted", False),
    ],
)
def test_a_child_is_refused_by_the_stop_cause_it_stores_and_not_by_its_note(
    home: Path,
    run_id: str,
    monkeypatch: pytest.MonkeyPatch,
    note: str,
    cause: str,
    refused: bool,
) -> None:
    monkeypatch.setenv("STUB_NOTE", note)
    monkeypatch.setenv("STUB_CAUSE", cause)
    stub(monkeypatch, "refuse")
    started = start.spawn(home, ["resume", run_id])
    if refused:
        assert started == start.Refused(note)
    else:
        assert isinstance(started, start.Ended)


def test_a_child_that_ends_without_starting_did_not_start_and_shows_only_its_own_output(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = runs.log_file(home, run_id)
    log.parent.mkdir()
    log.write_text("output of an earlier attempt\n")
    stub(monkeypatch, "exit")
    started = start.spawn(home, ["resume", run_id])
    assert isinstance(started, start.DidNotStart)
    assert "something broke before the run" in started.tail
    assert "earlier attempt" not in started.tail
    assert started.log == log


def test_an_old_refusal_does_not_make_a_child_that_ends_untouched_refused(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(open_db(home)) as db:
        runs.set_stop(db, runs.load(db, run_id), REFUSED, runs.StopCause.ALLOWANCE)
    stub(monkeypatch, "exit")
    assert isinstance(start.spawn(home, ["resume", run_id]), start.DidNotStart)


def test_a_child_slower_than_the_grace_is_followed_as_starting_until_it_takes_the_run(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(start, "GRACE", 0.2)
    stub(monkeypatch, "hold", sleep=3)
    ui = app.create(home, PORT)
    response = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE)
    assert response.status_code == 303
    to = response.headers["location"]
    assert "starting=" in to
    page = fetch(ui, "GET", to, READ).text
    assert "<h2>Starting</h2>" in page
    assert ">Start<" not in page
    follow = f"/runs/{run_id}/progress?seen=planned&{to.split('?', 1)[1]}"
    while not alive(home, run_id):
        followed = fetch(ui, "GET", follow, READ)
        assert "hx-refresh" not in followed.headers or alive(home, run_id)
        time.sleep(0.1)
    until(lambda: running_now(home, run_id))
    assert fetch(ui, "GET", follow, READ).headers["hx-refresh"] == "true"
    assert "<h2>Calling</h2>" in fetch(ui, "GET", to, READ).text
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))


def test_a_child_that_ends_after_the_grace_shows_only_its_own_output(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = runs.log_file(home, run_id)
    log.parent.mkdir()
    log.write_text("output of an earlier attempt\n")
    monkeypatch.setattr(start, "GRACE", 0.2)
    stub(monkeypatch, "exit", sleep=1)
    ui = app.create(home, PORT)
    to = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).headers["location"]
    pid = int(re.findall(r"starting=(\d+)", to)[0])
    until(lambda: not start.running(pid))
    page = fetch(ui, "GET", to, READ).text
    assert "something broke before the run" in page
    assert "earlier attempt" not in page
    assert ">Start<" in page


def test_a_followed_child_that_ends_untouched_did_not_start_even_on_a_done_run(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _ = parent
    with closing(open_db(home)) as db:
        runs.set_stop(db, runs.load(db, run_id), REFUSED, runs.StopCause.REPORT_REFUSED)
    monkeypatch.setattr(start, "GRACE", 0.2)
    stub(monkeypatch, "exit", sleep=1)
    ui = app.create(home, PORT)
    to = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).headers["location"]
    pid = int(re.findall(r"starting=(\d+)", to)[0])
    until(lambda: not start.running(pid))
    page = fetch(ui, "GET", to, READ).text
    assert "ended with exit code 1 without changing the run" in page
    assert "something broke before the run" in page


def test_a_child_that_refused_and_lingers_is_shown_by_its_refusal_not_as_starting(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(start, "GRACE", 0.2)
    monkeypatch.setenv("STUB_LINGER", "30")
    stub(monkeypatch, "refuse", sleep=1)
    ui = app.create(home, PORT)
    to = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).headers["location"]
    pid = int(re.findall(r"starting=(\d+)", to)[0])

    def refused() -> bool:
        with closing(store.read_only(home)) as db:
            return runs.load(db, run_id).stop_cause is runs.StopCause.ALLOWANCE

    until(refused)
    assert start.running(pid)
    page = fetch(ui, "GET", to, READ).text
    assert "getting going" not in page
    assert "refused: ollama-cloud would pass" in page
    assert ">Start<" in page
    follow = f"/runs/{run_id}/progress?seen=planned&starting={pid}"
    assert fetch(ui, "GET", follow, READ).headers["hx-refresh"] == "true"
    os.kill(pid, signal.SIGKILL)


def test_a_child_that_finishes_without_changing_the_run_says_what_it_did(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub(monkeypatch, "finish")
    page = fetch(app.create(home, PORT), "POST", f"/runs/{run_id}/start", WRITE).text
    assert "finished, with nothing to change in the run" in page
    assert f"Report written to {home / 'reports' / run_id}.md" in page
    assert "did not start" not in capsys.readouterr().out


def test_a_second_start_while_the_first_is_starting_follows_the_first(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(start, "GRACE", 0.2)
    stub(monkeypatch, "hold", sleep=3)
    ui = app.create(home, PORT)
    first = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).headers["location"]
    second = fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).headers["location"]
    assert second == first
    page = fetch(ui, "GET", second, READ).text
    assert "This run is already starting" in page
    assert ">Start<" not in page
    until(lambda: running_now(home, run_id))
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))


@pytest.mark.parametrize("pid", ["self", "0", "-1", "99999", "1"])
def test_a_starting_pid_that_no_start_here_made_follows_nothing(
    home: Path, run_id: str, pid: str
) -> None:
    pid = str(os.getpid()) if pid == "self" else pid
    log = runs.log_file(home, run_id)
    log.parent.mkdir()
    log.write_text("output of an earlier attempt\n")
    ui = app.create(home, PORT)
    for start_from in ("99999999999999999999999", "-1", "0"):
        page = fetch(ui, "GET", f"/runs/{run_id}?starting={pid}&from={start_from}", READ)
        assert page.status_code == 200
        assert "<h2>Starting</h2>" not in page.text
        assert "earlier attempt" not in page.text
        assert ">Start<" in page.text
    follow = f"/runs/{run_id}/progress?seen=planned&starting={pid}"
    assert fetch(ui, "GET", follow, READ).headers["hx-refresh"] == "true"


def test_a_double_post_to_start_spawns_one_child_and_says_the_run_is_already_going(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)

    async def twice() -> list[httpx2.Response]:
        transport = httpx2.ASGITransport(app=ui)
        own = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            post = client.post(f"/runs/{run_id}/start", headers=own)
            return list(
                await asyncio.gather(post, client.post(f"/runs/{run_id}/start", headers=own))
            )

    assert [r.status_code for r in asyncio.run(twice())] == [303, 303]
    printed = capsys.readouterr().out
    assert printed.count(f"started {run_id}") == 1
    assert f"{run_id} is already running" in printed
    until(lambda: running_now(home, run_id))
    text = runs.log_file(home, run_id).read_text()
    assert text.count("holding") == 1
    assert "is running in process" not in text
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))


def test_a_live_run_is_watched_until_pause_ends_it_and_the_page_reloads(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)
    assert fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).status_code == 303
    until(lambda: running_now(home, run_id))
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert f'hx-get="/runs/{run_id}/progress?seen=running"' in page
    assert 'hx-trigger="every 2s"' in fetch(ui, "GET", "/", READ).text
    watched = fetch(ui, "GET", f"/runs/{run_id}/progress?seen=running", READ)
    assert "hx-refresh" not in watched.headers
    assert "0 / 1 ask" in watched.text
    holder = runs.lock_holder(home, run_id)
    assert isinstance(holder, runs.Live)
    pid = int(holder.pid)

    assert fetch(ui, "POST", f"/runs/{run_id}/pause", WRITE).status_code == 303
    assert not alive(home, run_id)
    ended = fetch(ui, "GET", f"/runs/{run_id}/progress?seen=running", READ)
    assert ended.headers["hx-refresh"] == "true"
    assert "every 2s" not in fetch(ui, "GET", "/", READ).text
    paused = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert "every 2s" not in paused
    assert ">Resume<" in paused
    until(lambda: not start.running(pid), seconds=10)


def test_the_header_agrees_with_the_progress_box_while_the_run_calls(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)
    assert fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).status_code == 303
    until(lambda: running_now(home, run_id))
    with closing(open_db(home)) as db:
        for cost, status in ((0.0001, "ok"), (0.0002, "pending")):
            db.execute(
                "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, cost,"
                " started_at, ended_at, status) VALUES (?, ?, 0, 'ollama-cloud',"
                " 'ollama-cloud:gemma4', 'v1', ?, ?, ?, ?)",
                (
                    run_id,
                    status,
                    cost,
                    store.now(),
                    store.now() if status == "ok" else None,
                    status,
                ),
            )
        db.commit()
    calls = '<dt>calls</dt><dd class="num">2</dd>'
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert calls in page
    assert '<dt>cost</dt><dd class="num">$0.0003</dd>' in page
    assert "spent $0.0001 so far · $0.0003 with the estimate for 1 call in flight" in page

    with closing(open_db(home)) as db:
        (pending,) = db.execute("SELECT id FROM calls WHERE status = 'pending'").fetchone()
        ledger.settle(db, pending, "v1", "ok", cost=0.0004)
        db.commit()
    box = fetch(ui, "GET", f"/runs/{run_id}/progress?seen=running", READ).text
    assert "spent $0.0005 so far</p>" in box
    assert calls in box
    assert (
        '<div id="strip-cost" hx-swap-oob="true"><dt>cost</dt><dd class="num">$0.0005</dd>' in box
    )
    runs.pause(home, run_id)
    until(lambda: not alive(home, run_id))


def test_pause_never_signals_the_ui_while_it_holds_the_run_to_discard_it(
    home: Path, run_id: str
) -> None:
    ui = app.create(home, PORT)
    with runs.hold(home, run_id):
        assert fetch(ui, "POST", f"/runs/{run_id}/pause", WRITE).status_code == 303
    assert start.running(os.getpid())


def test_pause_of_an_unknown_run_is_not_found(home: Path, run_id: str) -> None:
    ui = app.create(home, PORT)
    assert fetch(ui, "POST", "/runs/nosuch/pause", WRITE).status_code == 404
    assert fetch(ui, "POST", "/runs/x%00y/pause", WRITE).status_code == 404


@pytest.mark.parametrize("logs_kind", ["file", "read-only folder"])
def test_start_names_a_log_folder_it_cannot_write_instead_of_failing(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch, logs_kind: str
) -> None:
    logs = home / "logs"
    if logs_kind == "file":
        logs.write_text("a file where the logs folder goes")
    else:
        logs.mkdir(mode=0o555)
    stub(monkeypatch, "hold")
    response = fetch(app.create(home, PORT), "POST", f"/runs/{run_id}/start", WRITE)
    assert response.status_code == 200
    assert str(logs) in response.text
    assert not alive(home, run_id)


def test_did_not_start_with_a_log_it_cannot_read_says_so(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = runs.log_file(home, run_id)
    log.parent.mkdir()
    log.touch(mode=0o200)
    stub(monkeypatch, "exit")
    response = fetch(app.create(home, PORT), "POST", f"/runs/{run_id}/start", WRITE)
    assert response.status_code == 200
    assert f"cannot read {log}" in response.text


@pytest.mark.parametrize("lock_kind", ["unreadable file", "folder"])
def test_pause_on_a_lock_it_cannot_read_says_it_cannot_tell_whether_a_process_holds_the_run(
    home: Path, run_id: str, lock_kind: str
) -> None:
    lock = home / "locks" / f"{run_id}.lock"
    lock.parent.mkdir(exist_ok=True)
    if lock_kind == "folder":
        lock.mkdir()
    else:
        lock.touch(mode=0o000)
    response = fetch(app.create(home, PORT), "POST", f"/runs/{run_id}/pause", WRITE)
    assert response.status_code == 200
    assert str(lock) in response.text
    assert "cannot pause" in response.text
    assert "cannot tell whether a process holds it" in response.text


@pytest.fixture
def refused_poll(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[str, str]:
    """A one-idea Poll the gate refused with nothing spent, so it would go over by its whole
    estimate; returns its id and that estimate as the CLI printed it."""

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    (home / "config.toml").write_text('[allowances]\n"ollama-cloud" = 0.0\n')
    capsys.readouterr()
    assert cli.main(ONE_IDEA, transport=PollFake().transport) == cli.EXIT_REFUSED
    printed = capsys.readouterr().out
    estimate = re.search(r"^estimate\s+ollama-cloud\s+(\$[\d.]+)", printed, re.M)
    run = re.search(r"run (\w+) is saved", printed)
    assert estimate and run
    return run[1], estimate[1]


def test_start_anyway_is_offered_only_while_an_engine_would_go_over(
    home: Path, refused_poll: tuple[str, str]
) -> None:
    run_id, estimate = refused_poll
    ui = app.create(home, PORT)
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert f"over Ollama Cloud by {estimate}" in page
    assert f"Start anyway, going over Ollama Cloud by {estimate}" in page
    assert f"polloi resume {run_id} --allow-over" in page
    assert ">Discard<" in page

    (home / "config.toml").write_text('[allowances]\n"ollama-cloud" = 60.0\n')
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert "Start anyway" not in page
    assert ">Start<" in page
    assert f"polloi resume {run_id}<" in page


def test_discard_removes_a_planned_run_from_the_list(
    home: Path, refused_poll: tuple[str, str]
) -> None:
    run_id, _ = refused_poll
    ui = app.create(home, PORT)
    response = fetch(ui, "POST", f"/runs/{run_id}/discard", WRITE)
    assert (response.status_code, response.headers["location"]) == (303, "/")
    assert run_id not in fetch(ui, "GET", "/", READ).text
    assert fetch(ui, "GET", f"/runs/{run_id}", READ).status_code == 404


def test_a_repeated_refusal_is_stored_afresh(home: Path, refused_poll: tuple[str, str]) -> None:
    run_id, _ = refused_poll

    def updated() -> str:
        with closing(store.read_only(home)) as db:
            return runs.load(db, run_id).updated_at

    before = updated()
    assert cli.main(["resume", run_id], transport=PollFake().transport) == cli.EXIT_REFUSED
    assert updated() > before


def no_child(monkeypatch: pytest.MonkeyPatch) -> None:
    def spawned(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("polloi ui spawned a child the Next step does not allow")

    monkeypatch.setattr("polloi.ui.start.subprocess.Popen", spawned)


def lock_of(home: Path, run_id: str, kind: str) -> Path:
    lock = home / "locks" / f"{run_id}.lock"
    lock.parent.mkdir(exist_ok=True)
    if kind == "folder":
        lock.mkdir()
    else:
        lock.touch(mode=0o000)
    return lock


def test_a_start_posted_for_a_run_with_nothing_to_start_spawns_no_child(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(open_db(home)) as db:
        run = runs.advance(db, runs.load(db, run_id), runs.RunState.RUNNING)
        runs.advance(db, run, runs.RunState.DONE)
    no_child(monkeypatch)
    ui = app.create(home, PORT)
    assert fetch(ui, "POST", f"/runs/{run_id}/start", WRITE).status_code == 303
    assert ">Start<" not in fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert not runs.log_file(home, run_id).exists()


@pytest.mark.parametrize("kind", ["unreadable file", "folder"])
def test_a_run_whose_lock_cannot_be_read_says_it_cannot_tell_and_every_route_answers(
    home: Path, run_id: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    lock = lock_of(home, run_id, kind)
    no_child(monkeypatch)
    ui = app.create(home, PORT)
    page = fetch(ui, "GET", f"/runs/{run_id}", READ)
    assert page.status_code == 200
    assert str(lock) in page.text
    assert "cannot tell whether a process still runs it" in page.text
    assert (
        f'If none does, finish it with <code class="select">polloi resume {run_id}</code>'
        in page.text
    )
    assert ">Start<" not in page.text and ">Resume<" not in page.text
    for method, path in [
        ("GET", "/"),
        ("GET", f"/runs/{run_id}/progress"),
        ("POST", f"/runs/{run_id}/start"),
        ("POST", f"/runs/{run_id}/pause"),
    ]:
        assert fetch(ui, method, path, WRITE if method == "POST" else READ).status_code < 500
    assert not runs.log_file(home, run_id).exists()


@pytest.fixture
def parent(home: Path) -> tuple[str, int]:
    """A done Poll and the first Voice in it that can be followed up."""
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 0
    with closing(store.read_only(home)) as db:
        (run_id,) = db.execute("SELECT id FROM runs ORDER BY created_at DESC").fetchone()
        found = followup.qualifiers(db, home, run_id)
    assert isinstance(found, list) and found
    return run_id, found[0].persona


def post(ui: ASGIApp, path: str, form: dict[str, str]) -> httpx2.Response:
    async def go() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=ui)
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            own = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
            return await client.post(path, headers=own, data=form)

    return asyncio.run(go())


def follow_up(ui: ASGIApp, parent: tuple[str, int], message: str) -> str:
    """Send `message` from the start page of the parent's Persona; the new Follow-up's id."""
    run_id, persona = parent
    response = post(ui, f"/runs/{run_id}/followup", {"persona": f"P{persona}", "message": message})
    assert response.status_code == 303
    return response.headers["location"].split("?")[0].removeprefix("/runs/")


def stored_turns(home: Path, run_id: str) -> list[tuple[int, str]]:
    with closing(store.read_only(home)) as db:
        rows = db.execute(
            "SELECT turn, message FROM followup_turns WHERE run_id = ? ORDER BY turn", (run_id,)
        )
        return [(n, m) for n, m in rows]


@pytest.mark.parametrize(
    ("cause", "over"),
    [
        (runs.StopCause.REPORT_REFUSED, True),
        (runs.StopCause.REPORT_INTERRUPTED, False),
        (runs.StopCause.REPORT_UNWRITABLE, False),
        (runs.StopCause.NO_REPORT_MODEL, None),
        (runs.StopCause.NONE, None),
    ],
)
def test_a_done_poll_whose_report_failed_offers_write_report(
    home: Path,
    parent: tuple[str, int],
    monkeypatch: pytest.MonkeyPatch,
    cause: runs.StopCause,
    over: bool | None,
) -> None:
    run_id, _ = parent
    with closing(store.connect(home)) as db:
        runs.set_stop(db, runs.load(db, run_id), "the Report did not finish", cause)
    ui = app.create(home, PORT)
    page = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert (">Write Report<" in page) is (over is not None)
    if over is None:
        return
    assert (f"polloi report {run_id} --allow-over" in page) is over
    assert ("An allowance refused this Report, so this goes over it." in page) is over
    stub(monkeypatch, "finish")
    assert clicked(ui, run_id).status_code == 200
    said = runs.log_file(home, run_id).read_text().splitlines()[0]
    assert said == f"report {run_id}{' --allow-over' if over else ''}"


@pytest.mark.parametrize(
    ("cause", "writes"),
    [
        (runs.StopCause.REPORT_REFUSED, "polloi report {} --allow-over"),
        (runs.StopCause.REPORT_UNWRITABLE, "polloi report {}"),
    ],
)
def test_the_report_file_line_gives_the_command_the_next_step_gives(
    home: Path, parent: tuple[str, int], cause: runs.StopCause, writes: str
) -> None:
    run_id, _ = parent
    (home / "reports" / f"{run_id}.md").unlink()
    with closing(store.connect(home)) as db:
        runs.set_stop(db, runs.load(db, run_id), "the Report did not finish", cause)
    page = fetch(app.create(home, PORT), "GET", f"/runs/{run_id}", READ).text
    assert f'<code class="select">{writes.format(run_id)}</code> writes it' in page


def test_a_report_attribution_opens_the_start_page_and_send_shows_the_persona_replying(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, persona = parent
    ui = app.create(home, PORT)
    report = fetch(ui, "GET", f"/runs/{run_id}", READ).text
    assert f'<a href="/runs/{run_id}/followup?persona=P{persona}">P{persona}</a> · ' in report
    picked = fetch(ui, "GET", f"/runs/{run_id}/followup?persona=P{persona}", READ)
    assert picked.status_code == 200
    assert f'name="persona" value="P{persona}"' in picked.text

    stub(monkeypatch, "hold")
    fid = follow_up(ui, parent, "Why <b>so</b>?")
    page = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert f"P{persona} is replying…" in page
    assert 'hx-trigger="every 2s"' in page
    assert "holding -- Why <b>so</b>?" in runs.log_file(home, fid).read_text()

    runs.pause(home, fid)
    until(lambda: not alive(home, fid))
    stopped = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert "every 2s" not in stopped
    assert ">Why &lt;b&gt;so&lt;/b&gt;?</textarea>" in stopped
    assert f'↳ <a href="/runs/{run_id}">' in fetch(ui, "GET", "/", READ).text


def test_a_send_the_gate_refuses_puts_the_text_back_in_the_box_with_the_note(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "refuse")
    ui = app.create(home, PORT)
    fid = follow_up(ui, parent, "What would change your mind?")
    page = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert "refused: ollama-cloud would pass" in page
    assert ">What would change your mind?</textarea>" in page
    assert ">Discard<" in page
    assert stored_turns(home, fid) == []

    discarded = fetch(ui, "POST", f"/runs/{fid}/discard", WRITE)
    assert discarded.headers["location"] == f"/runs/{parent[0]}"
    assert fid not in fetch(ui, "GET", f"/runs/{parent[0]}", READ).text
    assert fid not in fetch(ui, "GET", "/", READ).text


def test_a_turn_whose_child_died_mid_call_offers_send_again_with_the_same_message(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "die")
    ui = app.create(home, PORT)
    fid = follow_up(ui, parent, "Who told you?")
    until(lambda: not alive(home, fid))
    page = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert "no reply: stopped unexpectedly" in page
    assert '<input type="hidden" name="message" value="Who told you?">' in page
    assert ">Send again<" in page

    stub(monkeypatch, "hold")
    assert post(ui, f"/runs/{fid}/send", {"message": "Who told you?"}).status_code == 303
    assert "holding -- Who told you?" in runs.log_file(home, fid).read_text()
    runs.pause(home, fid)
    until(lambda: not alive(home, fid))


@pytest.mark.parametrize(
    ("state", "stands", "how"),
    [
        ("paused", "is paused", "resume it"),
        ("waiting_on_batch", "is waiting on its Batch", "resume it"),
        ("running", "stopped when its process ended without saving", "resume it"),
    ],
)
def test_the_pick_page_for_a_run_that_has_not_finished_says_in_words_what_it_needs_next(
    home: Path, parent: tuple[str, int], state: str, stands: str, how: str
) -> None:
    run_id, _ = parent
    with closing(store.connect(home)) as db:
        db.execute("UPDATE runs SET state = ? WHERE id = ?", (state, run_id))
    page = fetch(app.create(home, PORT), "GET", f"/runs/{run_id}/followup", READ)
    assert page.status_code == 400
    shown = html.unescape(page.text)
    assert f"Run {run_id} {stands}, so its Personas cannot be followed up yet; {how}, then" in shown
    assert "polloi resume" not in shown and "waiting_on_batch" not in shown


def test_the_pick_page_for_a_run_another_process_holds_says_to_wait_for_it(
    home: Path, parent: tuple[str, int]
) -> None:
    run_id, _ = parent
    with closing(store.connect(home)) as db:
        db.execute("UPDATE runs SET state = 'running' WHERE id = ?", (run_id,))
    with held_by_another_process(home, run_id) as holder:
        page = fetch(app.create(home, PORT), "GET", f"/runs/{run_id}/followup", READ)
    assert (
        f"Run {run_id} is running in process {holder.pid}, so its Personas cannot be followed"
        " up yet; wait for it to finish, then follow one up"
    ) in html.unescape(page.text)


@pytest.mark.parametrize(
    ("note", "cause", "lost"),
    [
        ("refused: ollama-cloud would pass its $0.0001 allowance", "engine_down", True),
        ("ollama-cloud reached its $0.0010 allowance", "allowance", True),
        ("", "engine_down", True),
        ("refused: ollama-cloud would pass its $0.0001 allowance", "none", False),
    ],
    ids=["note says refused", "no refused prefix", "no note", "no stop cause"],
)
def test_a_first_message_is_put_back_in_the_box_by_the_stop_cause_and_not_by_the_note(
    home: Path,
    parent: tuple[str, int],
    monkeypatch: pytest.MonkeyPatch,
    note: str,
    cause: str,
    lost: bool,
) -> None:
    stub(monkeypatch, "refuse")
    monkeypatch.setenv("STUB_NOTE", note)
    monkeypatch.setenv("STUB_CAUSE", cause)
    ui = app.create(home, PORT)
    fid = follow_up(ui, parent, "What would change your mind?")
    page = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert (">What would change your mind?</textarea>" in page) is lost
    assert not note or note in page


@pytest.mark.parametrize(
    ("cause", "said"),
    [
        ("engine_down", "no reply: refused: ollama-cloud would pass"),
        ("none", "no reply: stopped unexpectedly"),
    ],
)
def test_a_turn_with_no_reply_gives_the_note_as_its_reason_only_when_a_stop_cause_says_it_stopped(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch, cause: str, said: str
) -> None:
    stub(monkeypatch, "die")
    ui = app.create(home, PORT)
    fid = follow_up(ui, parent, "Who told you?")
    until(lambda: not alive(home, fid))
    with closing(store.connect(home)) as db:
        db.execute(
            "UPDATE runs SET note = ?, stop_cause = ? WHERE id = ?",
            ("refused: ollama-cloud would pass its $0.0001 allowance", cause, fid),
        )
    page = fetch(ui, "GET", f"/runs/{fid}", READ).text
    assert said in page
    assert ">Send again<" in page


@pytest.mark.parametrize(
    ("persona", "why"),
    [("P99999", "P99999 did not take part"), ("12", "a Persona number such as P12")],
    ids=["absent", "unnumbered"],
)
def test_a_persona_that_does_not_qualify_is_refused_and_stores_no_follow_up(
    home: Path, parent: tuple[str, int], persona: str, why: str
) -> None:
    ui = app.create(home, PORT)
    response = post(ui, f"/runs/{parent[0]}/followup", {"persona": persona, "message": "Why?"})
    assert response.status_code == 400
    assert why in response.text
    with closing(store.read_only(home)) as db:
        assert not db.execute("SELECT 1 FROM runs WHERE kind = 'followup'").fetchone()


@pytest.mark.parametrize("message", ["", "  \n", "a\x00b"], ids=["empty", "blank", "nul"])
def test_a_message_that_cannot_be_sent_is_refused_before_any_child(
    home: Path, parent: tuple[str, int], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_child(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("polloi ui spawned a child for a message it refuses")

    monkeypatch.setattr("polloi.ui.start.subprocess.Popen", no_child)
    ui = app.create(home, PORT)
    form = {"persona": f"P{parent[1]}", "message": message}
    response = post(ui, f"/runs/{parent[0]}/followup", form)
    assert response.status_code == 400
    with closing(store.read_only(home)) as db:
        assert not db.execute("SELECT 1 FROM runs WHERE kind = 'followup'").fetchone()


def test_a_follow_up_whose_parent_lost_its_panel_still_shows_the_conversation_and_the_meter(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub(monkeypatch, "die")
    ui = app.create(home, PORT)
    fid = follow_up(ui, parent, "Who told you?")
    until(lambda: not alive(home, fid))
    with closing(store.connect(home)) as db:
        db.execute(
            "UPDATE runs SET params = json_set(params, '$.panel', 'ghost') WHERE id = ?",
            (parent[0],),
        )
        db.commit()
    page = fetch(ui, "GET", f"/runs/{fid}", READ)
    assert page.status_code == 200
    assert ">Who told you?</pre>" in page.text
    assert "0 of 20 turns" in page.text
    assert f"What P{parent[1]} knows" in page.text
    assert f"can no longer say who P{parent[1]} is" in page.text


def hidden(form: str) -> dict[str, str]:
    """The fields a browser would submit with the form without anyone typing in them."""
    return dict(re.findall(r'<input type="hidden" name="(\w+)" value="([^"]*)">', form))


def test_two_posts_of_one_first_message_form_make_one_follow_up_and_one_child(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, persona = parent
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)
    form = fetch(ui, "GET", f"/runs/{run_id}/followup?persona=P{persona}", READ).text
    sent = {**hidden(form), "message": "Why?"}

    async def twice() -> list[httpx2.Response]:
        transport = httpx2.ASGITransport(app=ui)
        own = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            posts = (client.post(f"/runs/{run_id}/followup", headers=own, data=sent) for _ in "ab")
            return list(await asyncio.gather(*posts))

    first, second = asyncio.run(twice())
    assert first.status_code == second.status_code == 303
    assert first.headers["location"].split("?")[0] == second.headers["location"].split("?")[0]
    with closing(store.read_only(home)) as db:
        made = [r.id for r in followup.made_from(db, run_id)]
    assert len(made) == 1
    assert runs.log_file(home, made[0]).read_text().count("holding") == 1
    runs.pause(home, made[0])
    until(lambda: not alive(home, made[0]))


def test_each_rendering_of_the_first_message_form_is_its_own_send(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, persona = parent
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)
    made: list[str] = []
    for _ in range(2):
        form = fetch(ui, "GET", f"/runs/{run_id}/followup?persona=P{persona}", READ).text
        response = post(ui, f"/runs/{run_id}/followup", {**hidden(form), "message": "Why?"})
        assert response.status_code == 303
        made.append(response.headers["location"].split("?")[0].removeprefix("/runs/"))
    assert len(set(made)) == 2
    for fid in made:
        runs.pause(home, fid)
        until(lambda fid=fid: not alive(home, fid))


def test_a_token_posted_for_another_persona_is_its_own_send(
    home: Path, parent: tuple[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, persona = parent
    with closing(store.read_only(home)) as db:
        found = followup.qualifiers(db, home, run_id)
    assert isinstance(found, list)
    other = next(q.persona for q in found if q.persona != persona)
    stub(monkeypatch, "hold")
    ui = app.create(home, PORT)
    form = fetch(ui, "GET", f"/runs/{run_id}/followup?persona=P{persona}", READ).text
    token = hidden(form)
    made: list[str] = []
    for who in (persona, other):
        sent = {**token, "persona": f"P{who}", "message": f"Why P{who}?"}
        response = post(ui, f"/runs/{run_id}/followup", sent)
        assert response.status_code == 303
        made.append(response.headers["location"].split("?")[0].removeprefix("/runs/"))
    assert len(set(made)) == 2
    with closing(store.read_only(home)) as db:
        assert [runs.load(db, m).params["persona"] for m in made] == [persona, other]
    for fid in made:
        runs.pause(home, fid)
        until(lambda fid=fid: not alive(home, fid))
