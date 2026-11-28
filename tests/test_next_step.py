import os
import subprocess
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest

from polloi import followup_turns, next_step, runs
from polloi.next_step import (
    CannotTell,
    HeldBy,
    InState,
    LockUnread,
    Nothing,
    Orphaned,
    Resume,
    SendAgain,
    Standing,
    Stands,
    Start,
    Step,
    Wait,
    WriteReport,
    _decide,
)
from polloi.runs import RunState as S
from polloi.runs import StopCause as C
from polloi.store import open_db

LOCK = Path("/home/locks/r1.lock")
BROKEN = IsADirectoryError(21, "Is a directory", str(LOCK))
LIVE = runs.Live("7")
FREE = runs.NoHolder()
UNREADABLE = runs.Unreadable(LOCK, BROKEN)


def run(kind: str, state: S, cause: C = C.NONE, *, model: bool = True) -> runs.Run:
    return runs.Run(
        id="r1",
        kind=kind,
        state=state,
        params={"report_model": "ollama-cloud:gemma4"} if model else {},
        note=None,
        stop_cause=cause,
        over_allowance=None,
        created_at="",
        updated_at="",
    )


def turns(*replies: str | None) -> list[followup_turns.Turn]:
    return [followup_turns.Turn(n, "say", reply, None) for n, reply in enumerate(replies, 1)]


def decide(
    given: runs.Run,
    holder: runs.Holder = FREE,
    *,
    owed: bool = False,
    said: Sequence[followup_turns.Turn] = (),
) -> Step:
    return _decide(given, holder, lambda: owed, lambda: list(said))


CAP = ["reply"] * followup_turns.MAX_TURNS

RULES: list[tuple[runs.Run, runs.Holder, bool, list[followup_turns.Turn], Step]] = [
    # A live holder beats every kind, state and cause.
    (run("poll", S.RUNNING), LIVE, False, [], Wait("7")),
    (run("simulation", S.DONE, C.REPORT_REFUSED), LIVE, True, [], Wait("7")),
    (run("followup", S.RUNNING), LIVE, False, turns(None), Wait("7")),
    (run("check", S.PAUSED, C.ALLOWANCE), LIVE, False, [], Wait("7")),
    # A lock that cannot be read carries what the rules give with no holder.
    (
        run("poll", S.PAUSED, C.ALLOWANCE),
        UNREADABLE,
        False,
        [],
        CannotTell(LOCK, BROKEN, Resume(True)),
    ),
    (run("poll", S.RUNNING), UNREADABLE, False, [], CannotTell(LOCK, BROKEN, Resume(False))),
    (run("simulation", S.DONE), UNREADABLE, True, [], CannotTell(LOCK, BROKEN, WriteReport(False))),
    (run("check", S.DONE), UNREADABLE, False, [], CannotTell(LOCK, BROKEN, Nothing("done"))),
    (
        run("followup", S.DONE),
        UNREADABLE,
        False,
        turns(None),
        CannotTell(LOCK, BROKEN, SendAgain()),
    ),
    # A planned run starts, over the allowance only after an allowance stop.
    (run("poll", S.PLANNED), FREE, False, [], Start(False)),
    (run("simulation", S.PLANNED, C.ALLOWANCE), FREE, False, [], Start(True)),
    (run("check", S.PLANNED, C.ENGINE_DOWN), FREE, False, [], Start(False)),
    (run("draft", S.PLANNED, C.INTERRUPTED), FREE, False, [], Start(False)),
    # A run stopped part way resumes, over the allowance only after an allowance stop.
    (run("poll", S.PAUSED, C.ALLOWANCE), FREE, False, [], Resume(True)),
    (run("simulation", S.WAITING_ON_BATCH, C.ALLOWANCE), FREE, False, [], Resume(True)),
    (run("check", S.PAUSED, C.ENGINE_DOWN), FREE, False, [], Resume(False)),
    (run("draft", S.PAUSED, C.INTERRUPTED), FREE, False, [], Resume(False)),
    (run("poll", S.PAUSED, C.CRASHED), FREE, False, [], Resume(False)),
    (run("poll", S.WAITING_ON_BATCH, C.INTERRUPTED), FREE, False, [], Resume(False)),
    (run("simulation", S.PAUSED, C.REPORT_REFUSED), FREE, False, [], Resume(False)),
    (run("check", S.RUNNING), FREE, False, [], Resume(False)),
    (run("simulation", S.RUNNING, C.PROCESS_ENDED), FREE, False, [], Resume(False)),
    # A done Poll or Simulation owes its Report after a Report stop.
    (run("poll", S.DONE, C.REPORT_REFUSED), FREE, False, [], WriteReport(True)),
    (run("simulation", S.DONE, C.REPORT_REFUSED), FREE, False, [], WriteReport(True)),
    (run("poll", S.DONE, C.REPORT_INTERRUPTED), FREE, False, [], WriteReport(False)),
    (run("simulation", S.DONE, C.REPORT_INTERRUPTED), FREE, False, [], WriteReport(False)),
    (run("poll", S.DONE, C.REPORT_UNWRITABLE), FREE, False, [], WriteReport(False)),
    (run("simulation", S.DONE, C.REPORT_UNWRITABLE), FREE, False, [], WriteReport(False)),
    # A Poll that finished before polloi wrote Reports has nothing to write one from.
    (run("poll", S.DONE, C.NO_REPORT_MODEL, model=False), FREE, False, [], Nothing("done")),
    (run("poll", S.DONE, model=False), FREE, True, [], Nothing("done")),
    # Only a done Simulation owes a Report from what it stores.
    (run("simulation", S.DONE, model=False), FREE, False, [], WriteReport(False)),
    (run("simulation", S.DONE), FREE, True, [], WriteReport(False)),
    (run("simulation", S.DONE), FREE, False, [], Nothing("done")),
    (run("poll", S.DONE), FREE, True, [], Nothing("done")),
    # Every other done run, and every stop a Report does not follow, owes nothing.
    (run("check", S.DONE), FREE, True, [], Nothing("done")),
    (run("draft", S.DONE, C.REPORT_REFUSED, model=False), FREE, True, [], Nothing("done")),
    (run("poll", S.DONE, C.CRASHED), FREE, False, [], Nothing("done")),
    (run("simulation", S.DONE, C.INTERRUPTED), FREE, False, [], Nothing("done")),
    # A Follow-up is sent to, never started, resumed or reported.
    (run("followup", S.DONE), FREE, False, turns("a", None), SendAgain()),
    (run("followup", S.RUNNING, C.PROCESS_ENDED), FREE, False, turns(None), SendAgain()),
    (run("followup", S.DONE, C.ENGINE_DOWN), FREE, False, turns("a", None), SendAgain()),
    (run("followup", S.DONE), FREE, False, turns("a", "b"), Nothing("done")),
    (run("followup", S.PLANNED, C.ALLOWANCE), FREE, False, [], SendAgain()),
    (run("followup", S.DONE, C.ENGINE_DOWN), FREE, False, [], SendAgain()),
    (run("followup", S.DONE), FREE, False, turns(*CAP), Nothing("turn cap")),
    (run("followup", S.DONE), FREE, False, turns(*CAP[:-1]), Nothing("done")),
    (run("followup", S.DONE), FREE, False, turns(*CAP, None), SendAgain()),
]


@pytest.mark.parametrize(("given", "holder", "owed", "said", "expected"), RULES)
def test_the_rules_give_each_run_its_next_step(
    given: runs.Run,
    holder: runs.Holder,
    owed: bool,
    said: list[followup_turns.Turn],
    expected: Step,
) -> None:
    assert decide(given, holder, owed=owed, said=said) == expected


@pytest.mark.parametrize("state", list(S))
@pytest.mark.parametrize("kind", ["check", "draft", "poll", "simulation", "followup"])
def test_a_live_holder_decides_before_anything_is_read(kind: str, state: S) -> None:
    def unread() -> bool:
        raise AssertionError("a Wait asked for what the run still owes")

    def unsaid() -> list[followup_turns.Turn]:
        raise AssertionError("a Wait asked for the Follow-up's turns")

    assert _decide(run(kind, state, C.REPORT_REFUSED), LIVE, unread, unsaid) == Wait("7")


@pytest.mark.parametrize("cause", list(C))
@pytest.mark.parametrize("holder", [FREE, UNREADABLE])
@pytest.mark.parametrize("state", list(S))
@pytest.mark.parametrize("kind", ["check", "draft", "poll", "simulation", "followup"])
def test_only_a_poll_or_simulation_is_reported_and_only_a_follow_up_sent_to(
    kind: str, state: S, holder: runs.Holder, cause: C
) -> None:
    step = decide(run(kind, state, cause), holder, owed=True, said=turns("a", None))
    base = step.otherwise if isinstance(step, CannotTell) else step
    assert isinstance(step, CannotTell) == isinstance(holder, runs.Unreadable)
    assert isinstance(base, WriteReport) <= (kind in ("poll", "simulation"))
    assert isinstance(base, SendAgain) <= (kind == "followup")
    assert isinstance(base, Start | Resume | WriteReport) <= (kind != "followup")


STANDINGS: list[tuple[runs.Run, Step, Standing]] = [
    (run("poll", S.PAUSED), Wait("7"), HeldBy("7")),
    (run("poll", S.RUNNING), Wait("7"), HeldBy("7")),
    (run("poll", S.RUNNING), Resume(False), Orphaned(Resume(False))),
    (run("poll", S.PAUSED), Resume(True), InState(S.PAUSED, Resume(True))),
    (run("poll", S.PLANNED), Start(False), InState(S.PLANNED, Start(False))),
    (
        run("poll", S.RUNNING),
        CannotTell(LOCK, BROKEN, Resume(False)),
        LockUnread(LOCK, BROKEN, Resume(False)),
    ),
    (
        run("poll", S.WAITING_ON_BATCH),
        CannotTell(LOCK, BROKEN, Resume(False)),
        InState(S.WAITING_ON_BATCH, Resume(False)),
    ),
]


@pytest.mark.parametrize(("given", "step", "expected"), STANDINGS)
def test_a_run_that_is_not_done_stands_held_orphaned_unread_or_in_its_state(
    given: runs.Run, step: Step, expected: Standing
) -> None:
    assert Stands(given, step).standing == expected


def make(home: Path, kind: str, state: S, cause: C = C.NONE, **params: object) -> runs.Run:
    db = open_db(home)
    made = runs.create(db, kind, params)
    db.execute("UPDATE runs SET state = ? WHERE id = ?", (state, made.id))
    runs.set_stop(db, runs.load(db, made.id), None, cause)
    return runs.load(db, made.id)


HOLD = """
import sys
from pathlib import Path
from polloi import runs
with runs.hold(Path(sys.argv[1]), sys.argv[2]):
    print("holding", flush=True)
    sys.stdin.read()
"""


@contextmanager
def held_by_another_process(home: Path, run_id: str) -> Generator[subprocess.Popen[str]]:
    proc = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(home), run_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "holding"
        yield proc
    finally:
        proc.kill()
        proc.wait()


def test_a_run_another_process_holds_says_to_wait_for_it(tmp_path: Path) -> None:
    held = make(tmp_path, "poll", S.RUNNING)
    with held_by_another_process(tmp_path, held.id) as holder:
        assert next_step.of(open_db(tmp_path), tmp_path, held) == Wait(str(holder.pid))
    assert next_step.of(open_db(tmp_path), tmp_path, held) == Resume(False)


def test_the_callers_own_hold_is_not_a_holder(tmp_path: Path) -> None:
    paused = make(tmp_path, "poll", S.PAUSED, C.ALLOWANCE)
    with runs.hold(tmp_path, paused.id):
        assert next_step.of(open_db(tmp_path), tmp_path, paused) == Resume(True)


TAKE = """
import fcntl
import sys
with open(sys.argv[1], "a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("holding", flush=True)
    sys.stdin.read()
"""


def test_a_stale_pid_in_the_lock_file_is_not_the_callers_own_hold(tmp_path: Path) -> None:
    """Another process has taken the lock but not yet rewritten the pid text, which still
    names this process."""
    running = make(tmp_path, "poll", S.RUNNING)
    lock = tmp_path / "locks" / f"{running.id}.lock"
    lock.parent.mkdir()
    lock.write_text(str(os.getpid()))
    taker = subprocess.Popen(
        [sys.executable, "-c", TAKE, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert taker.stdout is not None
        assert taker.stdout.readline().strip() == "holding"
        assert next_step.of(open_db(tmp_path), tmp_path, running) == Wait(str(os.getpid()))
    finally:
        taker.kill()
        taker.wait()


@pytest.mark.parametrize("lock", ["folder", "unreadable file"])
def test_a_lock_that_cannot_be_read_is_an_answer_not_a_crash(tmp_path: Path, lock: str) -> None:
    paused = make(tmp_path, "poll", S.PAUSED, C.ALLOWANCE)
    path = tmp_path / "locks" / f"{paused.id}.lock"
    path.parent.mkdir()
    if lock == "folder":
        path.mkdir()
    else:
        path.touch(mode=0)
    step = next_step.of(open_db(tmp_path), tmp_path, paused)
    assert isinstance(step, CannotTell)
    assert step.lock == path and isinstance(step.error, OSError)
    assert step.otherwise == Resume(True)


def test_a_run_that_finished_after_it_was_read_is_decided_by_how_it_finished(
    tmp_path: Path,
) -> None:
    stale = make(tmp_path, "check", S.RUNNING)
    db = open_db(tmp_path)
    runs.advance(db, stale, S.DONE)
    assert runs.lock_holder(tmp_path, stale.id) == runs.NoHolder()
    assert next_step.of(db, tmp_path, stale) == Nothing("done")


def test_a_done_simulation_with_no_report_model_owes_its_report(tmp_path: Path) -> None:
    sim = make(tmp_path, "simulation", S.DONE)
    assert next_step.of(open_db(tmp_path), tmp_path, sim) == WriteReport(False)


def test_a_done_poll_whose_report_an_allowance_refused_is_written_over_it(tmp_path: Path) -> None:
    poll = make(tmp_path, "poll", S.DONE, C.REPORT_REFUSED, report_model="ollama-cloud:gemma4")
    assert next_step.of(open_db(tmp_path), tmp_path, poll) == WriteReport(True)


def test_a_follow_up_whose_last_turn_has_no_reply_is_sent_again(tmp_path: Path) -> None:
    talk = make(tmp_path, "followup", S.DONE, C.ENGINE_DOWN)
    db = open_db(tmp_path)
    db.execute(
        "INSERT INTO followup_turns (run_id, turn, message, created_at) VALUES (?, 1, 'hi', '')",
        (talk.id,),
    )
    assert next_step.of(db, tmp_path, talk) == SendAgain()


def test_a_run_discarded_since_it_was_read_is_decided_as_it_was_read(tmp_path: Path) -> None:
    gone = make(tmp_path, "check", S.PLANNED, C.ALLOWANCE)
    db = open_db(tmp_path)
    db.execute("DELETE FROM runs WHERE id = ?", (gone.id,))
    assert next_step.of(db, tmp_path, gone) == Start(True)
