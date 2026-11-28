"""A run from its estimate to its outcome: the counts and the estimate, the allowance check,
the calls, and then, for a kind that ends in a Report, the Report's calls and file. It never
prints; the Terminal it is given says what the user sees while it runs, and the Outcome says
how the run ended. The run's row keeps the Outcome too, as its state and note."""

import asyncio
import contextlib
import signal
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

import httpx2

from polloi import budget, config, followup_turns, runs
from polloi.engines import Caller, EngineDown, missing_key
from polloi.report import diffusion_report, poll_report, prose
from polloi.sim import replicates
from polloi.sim.replicates import Part

Phase = Literal["start", "run", "report", "done"]


@dataclass(frozen=True)
class Stopped:
    """An engine went down, or an allowance filled, before or while the run made its calls."""

    run: runs.Run
    phase: Literal["start", "run", "report"]
    reason: str
    stop_cause: runs.StopCause


@dataclass(frozen=True)
class Refused:
    """The estimate would pass an allowance, and the run was not allowed over."""

    run: runs.Run
    phase: Literal["run", "report"]
    over: tuple[budget.Overrun, ...]


@dataclass(frozen=True)
class Interrupted:
    """Ctrl-C, a closed terminal, or a plain `kill`, such as `polloi pause`, stopped the run
    before its Report was written, or the program reading polloi's output went away mid-call."""

    run: runs.Run
    phase: Literal["run", "report"]
    signal: signal.Signals
    why: str


@dataclass(frozen=True)
class Unreported:
    """The run is done, but its Report cannot be written."""

    run: runs.Run
    reason: str
    stop_cause: runs.StopCause
    phase: Phase = "report"


@dataclass(frozen=True)
class Done:
    """`report` is the Report written."""

    run: runs.Run
    report: Path | None = None
    phase: Phase = "done"


Outcome = Stopped | Refused | Interrupted | Unreported | Done


class Terminal(Protocol):
    """What the user sees while a run goes."""

    def estimate(
        self, phase: Literal["run", "report"], estimate: Mapping[str, float], plan: Sequence[Part]
    ) -> None: ...

    def progress(self, done: int, total: int) -> None: ...

    def say(self, text: str) -> None: ...

    def summary(self, run: runs.Run) -> None: ...

    def interruptible(self) -> AbstractContextManager[Callable[[], signal.Signals]]:
        """While held, the signals that stop the calls arrive as KeyboardInterrupt; the value
        names the signal that came."""
        ...


class _Quiet:
    def estimate(
        self, phase: Literal["run", "report"], estimate: Mapping[str, float], plan: Sequence[Part]
    ) -> None:
        pass

    def progress(self, done: int, total: int) -> None:
        pass

    def say(self, text: str) -> None:
        pass

    def summary(self, run: runs.Run) -> None:
        pass

    def interruptible(self) -> AbstractContextManager[Callable[[], signal.Signals]]:
        return contextlib.nullcontext(lambda: signal.SIGINT)


QUIET: Terminal = _Quiet()

REPORTS: Mapping[str, Callable[[sqlite3.Connection, runs.Run, Path], Path]] = {
    "poll": poll_report.write,
    "simulation": diffusion_report.write,
}
"""Run kinds that end in a Report file, and how each writes it."""


def go(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    *,
    allow_over: bool = False,
    transport: httpx2.AsyncBaseTransport | None = None,
    terminal: Terminal = QUIET,
) -> Outcome:
    return _guarded(
        db, cfg, run.id, terminal, lambda: _go(db, cfg, run, allow_over, transport, terminal)
    )


def report(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    *,
    allow_over: bool = False,
    transport: httpx2.AsyncBaseTransport | None = None,
    terminal: Terminal = QUIET,
) -> Outcome:
    """The Report of a run that is done, with any Report calls it has still to make."""
    return _guarded(
        db, cfg, run.id, terminal, lambda: _report(db, cfg, run, allow_over, transport, terminal)
    )


def _guarded(
    db: sqlite3.Connection,
    cfg: config.Config,
    run_id: str,
    terminal: Terminal,
    body: Callable[[], Outcome],
) -> Outcome:
    """Runs `body` with the stopping signals caught wherever they land, and stores the outcome
    in the run's row, so a reader of polloi.db learns how the run ended without its terminal.
    Once there is an outcome, a signal stops nothing, so it cannot unsay a Report written or
    the reason a run paused."""
    ctrl_c = signal.getsignal(signal.SIGINT)
    try:
        with terminal.interruptible() as stopped_by:
            outcome: Outcome | None = None
            try:
                outcome = body()
                _hold_signals()
            except KeyboardInterrupt:
                _hold_signals()
                if outcome is None:
                    outcome = _interrupted(db, run_id, stopped_by())
            except BrokenPipeError:
                _hold_signals()
                _cut_off(db, run_id)
                raise
            except BaseException as e:
                _hold_signals()
                _crashed(db, cfg.home, run_id, e)
                raise
            return _record(db, outcome)
    finally:
        signal.signal(signal.SIGINT, ctrl_c)


def _hold_signals() -> None:
    """From here a stopping signal stops nothing: Ctrl-C, and the SIGINT the terminal turns
    SIGTERM and SIGHUP into, reach a handler that does nothing until `_guarded` ends."""
    while True:
        # Not contextlib.suppress: its __exit__ is a call, where a second signal could land.
        try:
            signal.signal(signal.SIGINT, _stop_nothing)
            return
        except KeyboardInterrupt:
            # A signal that came just before the hold, handled as it began, stops nothing too.
            continue


def _stop_nothing(_signum: int, _frame: object) -> None:
    """Ctrl-C once the run has its outcome."""


def _go(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
    terminal: Terminal,
) -> Outcome:
    if run.kind in REPORTS and "report_model" not in run.params:
        # A run paused or refused before polloi wrote its kind of Report takes today's model.
        run = runs.set_params(db, run, {**run.params, "report_model": str(cfg.report_model)})
    try:
        estimate, plan = priced(db, cfg, run, transport)
    except EngineDown as e:
        return Stopped(run, "start", str(e), runs.StopCause.ENGINE_DOWN)
    terminal.estimate("run", estimate, plan)
    refused = _allow(db, cfg, run, "run", estimate, allow_over)
    if refused:
        return refused
    ended: list[runs.Run] = []

    async def calls() -> None:
        # Kept as the calls end, so a signal in asyncio's teardown still knows they ended.
        ended.append(
            await runs.execute(
                db,
                cfg,
                run,
                allow_over=allow_over,
                progress=terminal.progress,
                say=terminal.say,
                transport=transport,
            )
        )

    try:
        asyncio.run(calls())
        terminal.summary(ended[0])
    except KeyboardInterrupt:
        # Once the calls have ended, the row holds how, and a signal stops only the summary,
        # unless a Report is still to be written.
        if not ended or (ended[0].state == runs.RunState.DONE and ended[0].kind in REPORTS):
            raise
    (run,) = ended
    if run.state in (runs.RunState.PAUSED, runs.RunState.WAITING_ON_BATCH):
        return Stopped(run, "run", run.note or "", run.stop_cause)
    if run.kind not in REPORTS:
        return Done(run)
    return _report(db, cfg, run, allow_over, transport, terminal)


def with_report_model(cfg: config.Config, run: runs.Run) -> runs.Run:
    """The run as it would go now: one paused or refused before polloi wrote its kind of Report
    takes today's Report model. Only in memory; a run that goes stores it."""
    if run.kind in REPORTS and "report_model" not in run.params:
        return replace(run, params={**run.params, "report_model": str(cfg.report_model)})
    return run


def priced(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> tuple[dict[str, float], list[Part]]:
    """What the work `run` has left would cost per engine, with its tokens counted first, and a
    Simulation's plan, its Report calls included. It writes token counts, never the run's row.
    Raises EngineDown when an engine cannot count, or has no key for the calls."""
    run = with_report_model(cfg, run)
    asyncio.run(runs.count(db, cfg, run, transport))
    estimate = runs.RESUMERS[run.kind].estimate(db, run)
    plan: list[Part] = []
    if run.kind == "simulation":
        report = diffusion_report.upfront(run)
        plan = [*replicates.parts(db, run), report]
        for engine, cost in report.cost.items():
            estimate[engine] = estimate.get(engine, 0.0) + cost
    need_keys(cfg, estimate)
    return estimate, plan


def _interrupted(db: sqlite3.Connection, run_id: str, sig: signal.Signals) -> Outcome:
    """How a signal ended the run, read from where its row had got to."""
    why = "Ctrl-C" if sig == signal.SIGINT else sig.name
    run = runs.load(db, run_id)
    if run.state != runs.RunState.DONE:
        return Interrupted(run, "run", sig, why)
    if run.kind in REPORTS:
        return Interrupted(run, "report", sig, why)
    # Every call had ended, so the signal stopped nothing.
    return Done(run)


def _cut_off(db: sqlite3.Connection, run_id: str) -> None:
    """The program reading polloi's output, such as `head`, went away, and polloi stops quietly as
    on SIGPIPE. The run keeps how it ended; one cut off mid-call pauses, and one that is done
    keeps its verdict or says it owes its Report."""
    outcome = _interrupted(db, run_id, signal.SIGPIPE)
    if outcome.phase != "run" or outcome.run.state == runs.RunState.RUNNING:
        _record(db, outcome)


def _record(db: sqlite3.Connection, outcome: Outcome) -> Outcome:
    """Stores the outcome as the run's note and Stop cause, pausing a run the signal stopped
    mid-call. A run that is done stays done, and its note says what it still owes, or nothing."""
    run = runs.load(db, outcome.run.id)
    match outcome:
        case Stopped(reason=reason, stop_cause=cause) | Unreported(reason=reason, stop_cause=cause):
            note = reason
        case Refused(phase=phase, over=over):
            note = f"{budget.REFUSED}{'; '.join(str(o) for o in over)}"
            cause = runs.StopCause.ALLOWANCE if phase == "run" else runs.StopCause.REPORT_REFUSED
        case Interrupted(phase="run", why=why):
            note, cause = f"interrupted by {why}", runs.StopCause.INTERRUPTED
            if run.state == runs.RunState.RUNNING:
                return replace(outcome, run=runs.stop(db, run, note, cause))
        case Interrupted(why=why):
            note, cause = f"Report stopped by {why}", runs.StopCause.REPORT_INTERRUPTED
        case Done():
            verdict = runs.RESUMERS[run.kind].verdict
            note = verdict(db, run) if verdict else None
            # A Follow-up's verdict is the stop of the turn that has no reply, so it keeps its cause.
            kept = note and run.kind == followup_turns.KIND
            cause = run.stop_cause if kept else runs.StopCause.NONE
    # A refusal is stored even when it repeats the last one, so its time says it is fresh.
    if note != run.note or cause != run.stop_cause or isinstance(outcome, Refused):
        runs.set_stop(db, run, note, cause)
        run = runs.load(db, run.id)
    return replace(outcome, run=run)


def _crashed(db: sqlite3.Connection, home: Path, run_id: str, error: BaseException) -> None:
    """A run that crashed mid-call pauses; one that crashed before or after its calls keeps its
    state, with the error and the log holding its traceback, when there is one."""
    run = runs.load(db, run_id)
    if run.state == runs.RunState.RUNNING:
        runs.stop(db, run, f"stopped by {type(error).__name__}: {error}", runs.StopCause.CRASHED)
        return
    note = f"crashed: {type(error).__name__}: {error}"
    if (log := runs.log_file(home, run_id)).exists():
        note += f" · traceback in {log}"
    runs.set_stop(db, run, note, runs.StopCause.CRASHED)


def _report(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
    terminal: Terminal,
) -> Outcome:
    if "report_model" not in run.params:
        # A run before polloi wrote its kind of Report takes today's Report model.
        run = runs.set_params(db, run, {**run.params, "report_model": str(cfg.report_model)})
    if run.kind == "simulation":
        stopped = _report_calls(db, cfg, run, allow_over, transport, terminal)
        if stopped:
            return stopped
    # The file and its outcome are one step, so a signal cannot cut the file short or land
    # between it and the note that says it is written.
    _hold_signals()
    try:
        return Done(run, report=REPORTS[run.kind](db, run, cfg.home))
    except prose.Unwritable as e:
        return Unreported(run, str(e), runs.StopCause.REPORT_UNWRITABLE)
    except prose.NoReport as e:
        return Unreported(run, str(e), runs.StopCause.NO_REPORT_MODEL)


def _report_calls(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
    terminal: Terminal,
) -> Outcome | None:
    """A Simulation's Report-model and judge calls, after its readout. A run that has their
    final answers makes none, so its Report rebuilds from what is stored."""
    estimate = diffusion_report.estimate(db, run)
    if not estimate:
        return None
    terminal.estimate("report", estimate, [])
    refused = _allow(db, cfg, run, "report", estimate, allow_over)
    if refused:
        return refused

    async def calls() -> None:
        book = budget.gate(db, cfg.allowances, allow_over)
        async with Caller(
            db, cfg.endpoints, home=cfg.home, book=book, transport=transport
        ) as caller:
            await diffusion_report.work(caller, run)

    try:
        asyncio.run(calls())
    except (EngineDown, budget.AllowanceFull) as e:
        full = isinstance(e, budget.AllowanceFull)
        cause = runs.StopCause.REPORT_REFUSED if full else runs.StopCause.REPORT_INTERRUPTED
        return Stopped(run, "report", str(e), cause)
    return None


def _allow(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    phase: Literal["run", "report"],
    estimate: Mapping[str, float],
    allow_over: bool,
) -> Refused | None:
    """Refuses an estimate that would pass an allowance unless the run may go over. Going over
    before the run's calls marks the run; a run that is done keeps its mark as it is."""
    over = budget.overruns(db, cfg.allowances, estimate)
    if over and not allow_over:
        return Refused(run, phase, tuple(over))
    if over and phase == "run":
        runs.mark_over(db, run, [o.allowance for o in over])
    return None


def need_keys(cfg: config.Config, estimate: Mapping[str, float]) -> None:
    """Raises EngineDown when an engine the estimate calls has no API key to call with."""
    for engine in estimate:
        if key := missing_key(engine, cfg.endpoints[engine]):
            raise EngineDown(engine, f"needs {key} in the environment")
