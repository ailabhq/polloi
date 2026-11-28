"""What a run needs next, worked out in one place from its state, kind, lock holder and Stop
cause. A Step is data. The CLI and `polloi ui` each put it into words and commands."""

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from polloi import followup_turns, runner, runs
from polloi.report import diffusion_report


@dataclass(frozen=True)
class Start:
    """A planned run is started. `over` is set when an allowance refused it before."""

    over: bool


@dataclass(frozen=True)
class Resume:
    """A run stopped part way is resumed. `over` is set when an allowance stopped it."""

    over: bool


@dataclass(frozen=True)
class WriteReport:
    """A done run owes its Report. `over` is set when an allowance refused the Report."""

    over: bool


@dataclass(frozen=True)
class SendAgain:
    """A Follow-up's last message got no reply."""


@dataclass(frozen=True)
class Wait:
    """Another process holds the run, and finishes it. `pid` is "unknown" for an empty lock."""

    pid: str


@dataclass(frozen=True)
class Nothing:
    why: Literal["done", "turn cap"]


@dataclass(frozen=True)
class CannotTell:
    """The run's lock cannot be read, so whether a process holds the run is unknown."""

    lock: Path
    error: OSError
    otherwise: "Start | Resume | WriteReport | SendAgain | Nothing"
    """The step if no process holds the run."""


Step = Start | Resume | WriteReport | SendAgain | Wait | CannotTell | Nothing


@dataclass(frozen=True)
class HeldBy:
    """A live process holds the run, which finishes on its own."""

    pid: str


@dataclass(frozen=True)
class LockUnread:
    """The run is `running` and its lock cannot be read, so it may be held or stopped."""

    lock: Path
    error: OSError
    then: Step
    """The step if no process holds it."""


@dataclass(frozen=True)
class Orphaned:
    """The run is `running` and no process holds it: its process ended without saving."""

    then: Step


@dataclass(frozen=True)
class InState:
    """The run is stopped, or planned, in `state`."""

    state: runs.RunState
    then: Step


Standing = HeldBy | LockUnread | Orphaned | InState


@dataclass(frozen=True)
class Stands:
    """A run that is not `done` and its Next step: what a front end words an unfinished run
    from, as the status it stands in and how it gets on."""

    run: runs.Run
    step: Step

    @property
    def standing(self) -> Standing:
        """How the run stands, which both front ends word. A lock that cannot be read says nothing
        of a run that is not `running`, since no process holds that one either way."""
        running = self.run.state == runs.RunState.RUNNING
        match self.step:
            case Wait(pid=pid):
                return HeldBy(pid)
            case CannotTell(lock=lock, error=error, otherwise=then) if running:
                return LockUnread(lock, error, then)
            case CannotTell(otherwise=then):
                return Stands(self.run, then).standing
            case step if running:
                return Orphaned(step)
            case step:
                return InState(self.run.state, step)


def of(db: sqlite3.Connection, home: Path, run: runs.Run) -> Step:
    """The run's Next step. It only reads, and never raises for its lock. A run discarded since
    `run` was read is decided as given. A hold by this process is no holder, so a command can
    ask while it holds the run."""
    holder = runs.lock_holder(home, run.id)
    if isinstance(holder, runs.Live) and runs.held_here(home, run.id):
        holder = runs.NoHolder()
    # A process commits the run's last state before it lets go of the lock, so a row read after
    # a free lock is final. `run` may predate that commit.
    try:
        now = runs.load(db, run.id)
    except KeyError:
        now = run
    return _decide(
        now,
        holder,
        lambda: bool(diffusion_report.estimate(db, now)),
        lambda: followup_turns.load(db, now.id),
    )


def _decide(
    run: runs.Run,
    holder: runs.Holder,
    calls_left: Callable[[], bool],
    turns: Callable[[], Sequence[followup_turns.Turn]],
) -> Step:
    """The rules, first match first. `calls_left` is whether a Simulation has Report calls to
    make, and `turns` a Follow-up's turns; neither is read unless a rule needs it."""
    if isinstance(holder, runs.Live):
        return Wait(holder.pid)
    unheld = _unheld(run, calls_left, turns)
    if isinstance(holder, runs.Unreadable):
        return CannotTell(holder.path, holder.error, unheld)
    return unheld


def _unheld(
    run: runs.Run,
    calls_left: Callable[[], bool],
    turns: Callable[[], Sequence[followup_turns.Turn]],
) -> Start | Resume | WriteReport | SendAgain | Nothing:
    if run.kind == followup_turns.KIND:
        said = turns()
        if not said or said[-1].reply is None:
            return SendAgain()
        if followup_turns.replied(said) >= followup_turns.MAX_TURNS:
            return Nothing("turn cap")
        return Nothing("done")
    over = run.stop_cause is runs.StopCause.ALLOWANCE
    match run.state:
        case runs.RunState.PLANNED:
            return Start(over)
        case runs.RunState.RUNNING | runs.RunState.PAUSED | runs.RunState.WAITING_ON_BATCH:
            return Resume(over)
        case runs.RunState.DONE:
            pass
    if run.kind in runner.REPORTS:
        if run.stop_cause is runs.StopCause.REPORT_REFUSED:
            return WriteReport(True)
        if run.stop_cause in (runs.StopCause.REPORT_INTERRUPTED, runs.StopCause.REPORT_UNWRITABLE):
            return WriteReport(False)
    if run.kind == "simulation" and ("report_model" not in run.params or calls_left()):
        return WriteReport(False)
    return Nothing("done")
