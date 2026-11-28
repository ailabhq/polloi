import asyncio
import fcntl
import json
import os
import secrets
import signal
import sqlite3
import statistics
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx2
from openai.types.chat import ChatCompletionMessageParam

from polloi import budget, followup_turns, ledger, poll
from polloi.config import Config
from polloi.engines import Caller, EngineDown, ModelRef
from polloi.panels.audience import draft_estimate, draft_verdict, draft_work
from polloi.report import poll_report
from polloi.sim import replicates, simulate
from polloi.store import now


class RunState(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING_ON_BATCH = "waiting_on_batch"
    DONE = "done"


class StopCause(StrEnum):
    """Why a run stopped, written beside its note and read in the note's place."""

    NONE = "none"
    ALLOWANCE = "allowance"
    """An allowance refused the run's estimate or filled while its calls went out."""
    ENGINE_DOWN = "engine_down"
    INTERRUPTED = "interrupted"
    """Ctrl-C, a closed terminal, or a plain `kill`, such as `polloi pause`."""
    PROCESS_ENDED = "process_ended"
    """The run was `running` with no process holding it."""
    CRASHED = "crashed"
    REPORT_REFUSED = "report_refused"
    REPORT_INTERRUPTED = "report_interrupted"
    """Ctrl-C, or an engine down or an allowance filled, while the Report's calls went out."""
    REPORT_UNWRITABLE = "report_unwritable"
    NO_REPORT_MODEL = "no_report_model"
    """The run finished before polloi wrote Reports, so its Report has no Report model to write from."""


TRANSITIONS: Mapping[RunState, frozenset[RunState]] = {
    RunState.PLANNED: frozenset({RunState.RUNNING}),
    RunState.RUNNING: frozenset({RunState.PAUSED, RunState.WAITING_ON_BATCH, RunState.DONE}),
    RunState.PAUSED: frozenset({RunState.RUNNING}),
    RunState.WAITING_ON_BATCH: frozenset({RunState.RUNNING}),
    RunState.DONE: frozenset(),
}

FOLLOWUP_TRANSITIONS: Mapping[RunState, frozenset[RunState]] = {
    RunState.PLANNED: frozenset({RunState.RUNNING}),
    RunState.RUNNING: frozenset({RunState.DONE, RunState.PLANNED}),
    RunState.PAUSED: frozenset(),
    RunState.WAITING_ON_BATCH: frozenset(),
    RunState.DONE: frozenset({RunState.RUNNING}),
}
"""A Follow-up goes `running` for each turn and `done` once it ends, and is never paused. It goes
back to `planned` when its first turn ends before any call went out."""


def transitions(kind: str) -> Mapping[RunState, frozenset[RunState]]:
    return FOLLOWUP_TRANSITIONS if kind == followup_turns.KIND else TRANSITIONS


class IllegalTransition(Exception):
    pass


@dataclass(frozen=True)
class Run:
    id: str
    kind: str
    state: RunState
    params: dict[str, Any]
    note: str | None
    stop_cause: StopCause
    over_allowance: str | None
    created_at: str
    updated_at: str


def _row(row: sqlite3.Row) -> Run:
    return Run(
        id=row["id"],
        kind=row["kind"],
        state=RunState(row["state"]),
        params=json.loads(row["params"]),
        note=row["note"],
        stop_cause=StopCause(row["stop_cause"]),
        over_allowance=row["over_allowance"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def create(db: sqlite3.Connection, kind: str, params: dict[str, Any]) -> Run:
    run_id, stamp = secrets.token_hex(4), now()
    db.execute(
        "INSERT INTO runs (id, kind, state, params, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, kind, RunState.PLANNED, json.dumps(params), stamp, stamp),
    )
    return load(db, run_id)


def load(db: sqlite3.Connection, run_id: str) -> Run:
    row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    return _row(row)


def all_runs(db: sqlite3.Connection) -> list[Run]:
    return [_row(r) for r in db.execute("SELECT * FROM runs ORDER BY created_at DESC")]


def costs(db: sqlite3.Connection) -> dict[str, float]:
    """Each run's stored cost, by run id; a run with no calls is absent."""
    return dict(db.execute("SELECT run_id, SUM(cost) FROM calls GROUP BY run_id").fetchall())


def advance(
    db: sqlite3.Connection,
    run: Run,
    to: RunState,
    note: str | None = None,
    stop_cause: StopCause = StopCause.NONE,
) -> Run:
    """Compare-and-set, so two commands cannot both resume one run."""
    if to not in transitions(run.kind)[run.state]:
        raise IllegalTransition(f"run {run.id} cannot go from {run.state} to {to}")
    changed = db.execute(
        "UPDATE runs SET state = ?, note = ?, stop_cause = ?, updated_at = ?"
        " WHERE id = ? AND state = ?",
        (to, note, stop_cause, now(), run.id, run.state),
    ).rowcount
    if not changed:
        raise IllegalTransition(f"run {run.id} changed state while this command held it")
    return load(db, run.id)


def set_stop(db: sqlite3.Connection, run: Run, note: str | None, stop_cause: StopCause) -> None:
    db.execute(
        "UPDATE runs SET note = ?, stop_cause = ?, updated_at = ? WHERE id = ?",
        (note, stop_cause, now(), run.id),
    )


def set_params(db: sqlite3.Connection, run: Run, params: dict[str, Any]) -> Run:
    db.execute(
        "UPDATE runs SET params = ?, updated_at = ? WHERE id = ?",
        (json.dumps(params), now(), run.id),
    )
    return load(db, run.id)


def mark_over(db: sqlite3.Connection, run: Run, allowances: list[str]) -> None:
    db.execute(
        "UPDATE runs SET over_allowance = ? WHERE id = ?", (", ".join(sorted(allowances)), run.id)
    )


OnProgress = Callable[[int, int], None]


@dataclass(frozen=True)
class At:
    """The track a Simulation is playing, by name, and the round it has open or plays next."""

    track: str
    round: int
    rounds: int


Tally = tuple[int, int, At | None]
"""Items settled, items in all, and for a Simulation, where it is."""


@dataclass(frozen=True)
class Resumer:
    estimate: Callable[[sqlite3.Connection, Run], dict[str, float]]
    """Cost per engine of the work `run` has left."""
    work: Callable[[Caller, Run, OnProgress], Awaitable[None]]
    """Do the work `run` has left; safe to call again after any interruption."""
    tally: Callable[[sqlite3.Connection, Run], Tally]
    """How far `run` got, read from its rows."""
    unit: str
    """What `tally` counts, as a singular noun."""
    count: Callable[[Caller, Run], Awaitable[None]] | None = None
    """Store the token counts `estimate` reads; None where it reads none."""
    verdict: Callable[[sqlite3.Connection, Run], str | None] | None = None
    """For a kind with no Report, the note of a run that is done but did not get what it ran
    for; None when it did."""


async def count(
    db: sqlite3.Connection,
    config: Config,
    run: Run,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> None:
    """Raises EngineDown when an engine cannot count."""
    counter = RESUMERS[run.kind].count
    if counter is not None:
        async with Caller(db, config.endpoints, home=config.home, transport=transport) as caller:
            await counter(caller, run)


async def execute(
    db: sqlite3.Connection,
    config: Config,
    run: Run,
    *,
    allow_over: bool,
    progress: OnProgress = lambda _done, _total: None,
    say: Callable[[str], None] = lambda _text: None,
    transport: httpx2.AsyncBaseTransport | None = None,
    backoff: float = 2.0,
) -> Run:
    """Ctrl-C is the caller's to catch, because asyncio.run raises it outside this coroutine."""
    run = advance(db, run, RunState.RUNNING)
    stopped: tuple[str, StopCause] | None = None
    book = budget.gate(db, config.allowances, allow_over)
    async with Caller(
        db,
        config.endpoints,
        home=config.home,
        book=book,
        say=say,
        transport=transport,
        backoff=backoff,
    ) as caller:
        try:
            await RESUMERS[run.kind].work(caller, run, progress)
        except* (EngineDown, budget.AllowanceFull) as group:
            why = group.exceptions[0]
            full = isinstance(why, budget.AllowanceFull)
            stopped = (str(why), StopCause.ALLOWANCE if full else StopCause.ENGINE_DOWN)
    if stopped is not None:
        return stop(db, run, *stopped)
    return advance(db, run, RunState.DONE)


def stop(db: sqlite3.Connection, run: Run, note: str, stop_cause: StopCause) -> Run:
    """A run that stops with a Batch out, or a Batch create with no reply, waits on it; any
    other stop is a pause. A Follow-up's turn ends instead, without the message when no call of
    it went out."""
    if run.kind == followup_turns.KIND:
        kept = followup_turns.drop_unsent(db, run.id)
        return advance(db, run, RunState.DONE if kept else RunState.PLANNED, note, stop_cause)
    waiting = ledger.carried(db, run.id).waits
    state = RunState.WAITING_ON_BATCH if waiting else RunState.PAUSED
    return advance(db, run, state, note, stop_cause)


def pause_if_running(db: sqlite3.Connection, run_id: str, note: str, stop_cause: StopCause) -> Run:
    run = load(db, run_id)
    return stop(db, run, note, stop_cause) if run.state == RunState.RUNNING else run


class Held(Exception):
    def __init__(self, run_id: str, pid: str) -> None:
        super().__init__(f"run {run_id} is running in process {pid}")


class Unlockable(Exception):
    """The run's lock file cannot be opened for writing or created, such as a folder in its
    place or no write permission."""

    def __init__(self, run_id: str, lock: Path, error: OSError) -> None:
        super().__init__(f"cannot lock run {run_id}: {error.strerror}: {lock}")
        self.run_id = run_id
        self.lock = lock
        self.error = error


_HELD: set[tuple[int, Path, str]] = set()
"""The runs this process holds, by (pid, home, run id). The pid keeps a forked child from
inheriting its parent's holds. The lock file's pid text cannot say, since another process
may take the lock before it rewrites the text."""


def held_here(home: Path, run_id: str) -> bool:
    return (os.getpid(), home, run_id) in _HELD


@contextmanager
def hold(home: Path, run_id: str) -> Generator[None]:
    """Make this process the run's holder, or raise Held naming the live one, or Unlockable
    when its lock file cannot be opened.

    The holder is an flock on a file holding its pid. The OS drops the lock however the
    process ends, SIGKILL included, so a free lock on a running run means its holder died.
    A probe's shared lock lasts an instant, so a busy lock gets a second of retries first.
    """
    path = home / "locks" / f"{run_id}.lock"
    try:
        path.parent.mkdir(exist_ok=True)
        lock = open(path, "a+")  # noqa: SIM115
    except OSError as e:
        raise Unlockable(run_id, path, e) from e
    with lock:
        deadline = time.monotonic() + 1
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    lock.seek(0)
                    raise Held(run_id, lock.read().strip() or "unknown") from None
                time.sleep(0.05)
        lock.truncate(0)
        lock.write(str(os.getpid()))
        lock.flush()
        key = (os.getpid(), home, run_id)
        _HELD.add(key)
        try:
            yield
        finally:
            _HELD.discard(key)


@dataclass(frozen=True)
class Live:
    """A live process holds the run. `pid` is "unknown" when its lock file is empty."""

    pid: str


@dataclass(frozen=True)
class NoHolder:
    """No process holds the run: it never was held, or its holder ended."""


@dataclass(frozen=True)
class Unreadable:
    """The run's lock cannot be read, such as a folder in its place or no read permission."""

    path: Path
    error: OSError


Holder = Live | NoHolder | Unreadable


def lock_holder(home: Path, run_id: str) -> Holder:
    """Who holds the run. It only reads: no folder, no file, and a shared lock held for an
    instant. It never raises."""
    path = home / "locks" / f"{run_id}.lock"
    try:
        with open(path) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return Live(lock.read().strip() or "unknown")
    except FileNotFoundError:
        pass
    except OSError as e:
        return Unreadable(path, e)
    return NoHolder()


STATE_WORDS: Mapping[RunState, str] = {RunState.WAITING_ON_BATCH: "waiting on its Batch"}


def pause(home: Path, run_id: str) -> int | None:
    """Send SIGTERM to the process holding the run, which pauses it as Ctrl-C would. Returns
    the pid signalled, or None when no live process is known to hold the run: a lock that
    cannot be read is for the caller to report, as the Next step's Cannot tell."""
    match lock_holder(home, run_id):
        case Live(pid=pid) if pid.isdigit() and int(pid) != os.getpid():
            # This process may hold the run itself, as `polloi ui` does while it discards one.
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                return None
            return int(pid)
        case _:
            return None


class Kept(Exception):
    """`discard` refused the run, and why."""


def discard(db: sqlite3.Connection, home: Path, run_id: str) -> None:
    """Delete a `planned` run that booked no call, with every row that names it. It holds the
    run while it does, so a process starting the run cannot lose it mid-way, and refuses a
    run that must stay before it takes the lock."""
    _keep(db, run_id)
    with hold(home, run_id):
        db.execute("BEGIN IMMEDIATE")
        try:
            _keep(db, run_id)
            naming = db.execute(
                'SELECT m.name, f."from" FROM sqlite_master m, pragma_foreign_key_list(m.name) f'
                " WHERE m.type = 'table' AND f.\"table\" = 'runs'"
            ).fetchall()
            for table, column in naming:
                db.execute(f'DELETE FROM "{table}" WHERE "{column}" = ?', (run_id,))
            db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        (home / "locks" / f"{run_id}.lock").unlink()


def _keep(db: sqlite3.Connection, run_id: str) -> None:
    """Raises Kept when the run must stay, and KeyError when there is none."""
    run = load(db, run_id)
    if run.state != RunState.PLANNED:
        raise Kept(f"run {run_id} is {run.state}, so it cannot be discarded")
    if db.execute("SELECT 1 FROM calls WHERE run_id = ?", (run_id,)).fetchone():
        raise Kept(f"run {run_id} has booked calls, so it cannot be discarded")
    reasks = db.execute(
        "SELECT run_id FROM forecasts WHERE question = ? AND run_id != ?", (run_id, run_id)
    ).fetchone()
    if reasks:
        raise Kept(f"run {reasks[0]} re-asks run {run_id}, so it cannot be discarded")


def log_file(home: Path, run_id: str) -> Path:
    """Where a run started in the background writes its output, tracebacks included."""
    return home / "logs" / f"{run_id}.log"


def interrupted(
    db: sqlite3.Connection, home: Path, *, run_id: str | None = None, moment: datetime | None = None
) -> dict[str, float]:
    """Each engine's cost in calls left pending by a process that ended before their reply,
    for one run or for the month holding `moment`. They stay booked at their estimate, since
    the engine may have billed the request. A live process's pending calls are in flight, and
    a Batch's wait on the Batch, so neither counts here."""
    start, end = budget.month_of(moment) if moment else (None, None)
    rows = ledger.stranded(db, run_id=run_id, start=start, end=end)
    live: dict[str, bool] = {}
    totals: dict[str, float] = {}
    for run, state, engine, cost in rows:
        if run not in live:
            live[run] = state == RunState.RUNNING and isinstance(lock_holder(home, run), Live)
        if not live[run]:
            totals[engine] = totals.get(engine, 0.0) + cost
    return totals


class Phase(StrEnum):
    """What a run's process is doing, as far as the run's lock and stored state tell."""

    STARTING = "starting"
    """Counting tokens and passing the budget gate, before the run goes `running`."""
    CALLING = "calling"
    WAITING_ON_BATCH = "waiting_on_batch"
    WRITING_REPORT = "writing_report"
    """Every item is settled: the Report calls and file, which a Simulation makes once `done`."""
    STOPPED = "stopped"
    """The run is `running`, but no process holds it: its process ended without saving."""
    UNKNOWN = "unknown"
    """The run's lock cannot be read, such as one with no read permission or a folder, so
    whether a process holds the run is unknown."""


@dataclass(frozen=True)
class OpenBatch:
    sent_at: str
    items: int
    sending: bool
    """The create has no stored reply yet, so the run does not know the Batch's id."""


@dataclass(frozen=True)
class Progress:
    phase: Phase | None
    """None while no process holds the run and the run is not `running`."""
    state: RunState
    """Read after the lock, so a run whose process ended moments ago reads as it ended."""
    done: int
    total: int
    unit: str
    """What `done` and `total` count, as a singular noun."""
    at: At | None
    batch: OpenBatch | None
    spent: float
    """The settled calls' cost; a pending call's estimate is not spent yet."""
    last_call: str | None
    """When the last settled call ended."""
    calls: int
    """Every call the run made, settled or in flight, as its page's header counts them."""
    in_flight: int
    """Calls sent without a reply yet; their estimate is booked but not spent."""
    cost: float
    """`spent` plus the estimate booked for the calls in flight."""

    @property
    def alive(self) -> bool:
        return self.phase not in (None, Phase.STOPPED, Phase.UNKNOWN)


def progress(db: sqlite3.Connection, home: Path, run: Run) -> Progress:
    """How far `run` got and what its process is doing, from the rows it writes. It only
    reads, so a page can ask every few seconds while the run writes."""
    resumer = RESUMERS[run.kind]
    done, total, at = resumer.tally(db, run)
    batch: OpenBatch | None = None
    if send := ledger.open_send(db, run.id):
        batch = OpenBatch(send.sent_at, len(send.items), sending=True)
    elif sent := ledger.open_batch(db, run.id):
        batch = OpenBatch(sent.submitted_at, len(ledger.waiting(db, sent.id)), sending=False)
    calls, in_flight, cost, spent, last_call = db.execute(
        "SELECT COUNT(*), COALESCE(SUM(status = 'pending'), 0), COALESCE(SUM(cost), 0),"
        " COALESCE(SUM(CASE WHEN status != 'pending' THEN cost END), 0),"
        " MAX(CASE WHEN status != 'pending' THEN ended_at END)"
        " FROM calls WHERE run_id = ?",
        (run.id,),
    ).fetchone()
    held = lock_holder(home, run.id)
    # A process commits the run's last state before it lets go of the lock, so the state read
    # after a free lock is final. `run` may predate that commit.
    row = db.execute("SELECT state FROM runs WHERE id = ?", (run.id,)).fetchone()
    state = RunState(row[0]) if row else run.state
    match held, state:
        case Unreadable(), _:
            phase = Phase.UNKNOWN
        case NoHolder(), RunState.RUNNING:
            phase = Phase.STOPPED
        case NoHolder(), _:
            phase = None
        case _, RunState.RUNNING if batch:
            phase = Phase.WAITING_ON_BATCH
        case _, RunState.RUNNING if done < total:
            phase = Phase.CALLING
        # A Follow-up held while `done` is passing the gate for its next turn.
        case _, RunState.RUNNING | RunState.DONE if run.kind != followup_turns.KIND:
            phase = Phase.WRITING_REPORT
        case _:
            phase = Phase.STARTING
    return Progress(
        phase, state, done, total, resumer.unit, at, batch, spent, last_call, calls, in_flight, cost
    )


CHECK_MESSAGES: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "Reply with JSON only."},
    {
        "role": "user",
        "content": 'What is 2 + 2? Reply as a JSON object with one key, "answer", holding a number.',
    },
]
"""A real question: deepseek with thinking off garbles a bare 'reply with this JSON' prompt."""
CHECK_TOKENS = (120, 40)
"""Estimated tokens in and out per check call; gpt-oss spends its extra on reasoning."""


def parse_check(reply: Any) -> int:
    if reply != {"answer": 4}:
        raise ValueError(f'expected {{"answer": 4}}, got {reply!r}')
    return 4


def check_params(models: list[ModelRef], repeat: int) -> dict[str, Any]:
    return {"models": list(dict.fromkeys(str(m) for m in models)), "repeat": repeat}


def _check_items(run: Run) -> list[tuple[str, ModelRef]]:
    models = [ModelRef.parse(m) for m in run.params["models"]]
    return [(f"{m}#{i}", m) for m in models for i in range(run.params["repeat"])]


def settled(db: sqlite3.Connection, run_id: str) -> set[str]:
    """Items with a final answer. An item whose last attempt hit a dead engine is not settled."""
    rows = db.execute(
        "SELECT DISTINCT item FROM calls WHERE run_id = ? AND status IN ('ok', 'missing')",
        (run_id,),
    )
    return {item for (item,) in rows}


def _check_estimate(db: sqlite3.Connection, run: Run) -> dict[str, float]:
    done = settled(db, run.id)
    estimate: dict[str, float] = {}
    for item, ref in _check_items(run):
        if item not in done:
            estimate[ref.engine] = estimate.get(ref.engine, 0.0) + ref.model.cost(*CHECK_TOKENS)
    return estimate


async def _check_work(caller: Caller, run: Run, progress: OnProgress) -> None:
    items = _check_items(run)
    done = settled(caller.db, run.id)
    left = [(item, ref) for item, ref in items if item not in done]
    finished = len(items) - len(left)
    progress(finished, len(items))
    await caller.resolve(ref for _, ref in left)

    async def one(item: str, ref: ModelRef) -> None:
        nonlocal finished
        await caller.call_json(
            run.id, item, ref, CHECK_MESSAGES, parse_check, tokens_out=CHECK_TOKENS[1]
        )
        finished += 1
        progress(finished, len(items))

    async with asyncio.TaskGroup() as group:
        for item, ref in left:
            group.create_task(one(item, ref))


def _check_verdict(db: sqlite3.Connection, run: Run) -> str | None:
    return "no model gave a valid answer" if no_model_ok(check_report(db, run)) else None


def _check_tally(db: sqlite3.Connection, run: Run) -> Tally:
    return len(settled(db, run.id)), len(_check_items(run)), None


def _draft_tally(db: sqlite3.Connection, run: Run) -> Tally:
    return len(settled(db, run.id)), 1, None


def _poll_tally(db: sqlite3.Connection, run: Run) -> Tally:
    total, done = db.execute(
        "SELECT COUNT(*), COALESCE(SUM(status != 'planned'), 0) FROM asks WHERE run_id = ?",
        (run.id,),
    ).fetchone()
    return done, total, None


def _simulation_tally(db: sqlite3.Connection, run: Run) -> Tally:
    """Tracks play one after another and rounds in order, so a finished round holds every
    Persona's answered turn, and the only round open is the first unfinished one. Counting turns
    there alone keeps a large run's count from reading every turn's stored prompt."""
    sim = simulate.Simulation.from_params(run.params)
    (personas,) = db.execute(
        "SELECT COUNT(*) FROM sim_personas WHERE run_id = ?", (run.id,)
    ).fetchone()
    finished: dict[int, set[int]] = {}
    for replicate, round in db.execute(
        "SELECT replicate, round FROM rounds WHERE run_id = ?", (run.id,)
    ):
        finished.setdefault(replicate, set()).add(round)
    done = total = 0
    at: At | None = None
    for track in replicates.tracks(db, run.id, sim):
        played = range(track.start, sim.rounds + 1)
        rounds = finished.get(track.number, set())
        total += len(played) * personas
        done += len(rounds.intersection(played)) * personas
        left = [r for r in played if r not in rounds]
        if at is None and left:
            at = At(simulate.track_name(sim, track), left[0], sim.rounds)
            (answered,) = db.execute(
                "SELECT COUNT(*) FROM turns WHERE run_id = ? AND replicate = ? AND round = ?"
                " AND status != 'planned'",
                (run.id, track.number, left[0]),
            ).fetchone()
            done += answered
    return done, total, at


RESUMERS: Mapping[str, Resumer] = {
    "check": Resumer(_check_estimate, _check_work, _check_tally, "ask", verdict=_check_verdict),
    "draft": Resumer(draft_estimate, draft_work, _draft_tally, "ask", verdict=draft_verdict),
    "poll": Resumer(poll_report.estimate, poll_report.work, _poll_tally, "ask", poll.count),
    "simulation": Resumer(
        replicates.estimate, replicates.run_readout, _simulation_tally, "Persona turn"
    ),
    followup_turns.KIND: Resumer(
        followup_turns.estimate,
        followup_turns.work,
        followup_turns.tally,
        "turn",
        verdict=followup_turns.verdict,
    ),
}


@dataclass(frozen=True)
class ModelReport:
    model: str
    versions: dict[str, int]
    """Calls per exact model version, in order of first use; the provider can change it."""
    items: int
    ok: int
    p50: float | None
    tokens_in: int
    tokens_out: int
    tokens_unknown: bool
    """Some call's engine reported no token count; the sums hold only the known counts."""
    cost: float


def check_report(db: sqlite3.Connection, run: Run) -> list[ModelReport]:
    reports: list[ModelReport] = []
    for model in run.params["models"]:
        rows = db.execute(
            "SELECT * FROM calls WHERE run_id = ? AND model = ? ORDER BY id", (run.id, model)
        ).fetchall()
        ok = [r for r in rows if r["status"] == "ok"]
        latencies = [
            (
                datetime.fromisoformat(r["ended_at"]) - datetime.fromisoformat(r["started_at"])
            ).total_seconds()
            for r in ok
        ]
        reports.append(
            ModelReport(
                model=model,
                versions=dict(Counter(r["model_version"] for r in rows)),
                items=run.params["repeat"],
                ok=len(ok),
                p50=statistics.median(latencies) if latencies else None,
                tokens_in=sum(r["tokens_in"] or 0 for r in rows),
                tokens_out=sum(r["tokens_out"] or 0 for r in rows),
                tokens_unknown=any(None in (r["tokens_in"], r["tokens_out"]) for r in rows),
                cost=sum(r["cost"] for r in rows),
            )
        )
    return reports


def no_model_ok(reports: list[ModelReport]) -> bool:
    return bool(reports) and not any(r.ok for r in reports)
