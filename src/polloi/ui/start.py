"""Starting and watching a run from its page. A run the UI starts is a
detached `polloi resume` or `polloi report`, and a Follow-up's turn a detached `polloi followup`,
that outlives the UI, and the UI learns how it went from polloi.db, never from the process."""

import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from polloi import budget, cli, config, next_step, runner, runs, store
from polloi.budget import money
from polloi.engines import EngineDown
from polloi.refusal import Advice
from polloi.report import diffusion_report
from polloi.runs import Phase, Run
from polloi.sim import replicates
from polloi.words import clock, plural

POLLOI: Sequence[str] = (sys.executable, "-m", "polloi")
"""How the UI runs polloi: the interpreter serving it, so a child runs the same install."""
GRACE = 1.0
"""How long a Start waits for the child to take the run or end before the page follows it."""
WAIT = 5.0
"""How long a Pause waits for the run's process to let go of it."""
TAIL = 20
"""Log lines shown for a child that did not start."""
ALLOWANCES = {"ollama-cloud": "Ollama Cloud", "claude_credit": "Claude credit"}
"""How the page names an allowance whose config key is not a word; others go by their key."""

Button = Literal["start", "resume", "report"]
LABELS: dict[Button, str] = {"start": "Start", "resume": "Resume", "report": "Write Report"}
VERBS: dict[Button, str] = {"start": "started", "resume": "resumed", "report": "writing Report for"}


@dataclass(frozen=True)
class Offer:
    """The button a run's page gives its Next step."""

    button: Button
    over: bool
    """The Step says an allowance stopped the run, so its button goes over the allowance."""


def offer(step: next_step.Step) -> Offer | None:
    """The page's one renderer from a Step to its button. A run a process holds, a run polloi ui
    cannot tell about, a Follow-up, and a run with nothing left to do get none."""
    match step:
        case next_step.Start(over=over):
            return Offer("start", over)
        case next_step.Resume(over=over):
            return Offer("resume", over)
        case next_step.WriteReport(over=over):
            return Offer("report", over)
        case _:
            return None


def unreadable(step: next_step.CannotTell) -> str:
    """Why polloi ui can do nothing with a run whose lock it cannot read, as words after the run's
    id."""
    return f"has a lock polloi ui cannot read ({step.lock}), so it cannot tell whether a process holds it"


def declined(step: next_step.Step) -> str:
    """Why a Start posted for a run whose Step has no button does nothing, as words after the
    run's id."""
    match step:
        case next_step.Wait(pid=pid):
            return f"is already running in process {pid}"
        case next_step.CannotTell():
            return unreadable(step)
        case next_step.SendAgain():
            return "is a Follow-up, which polloi ui never starts; send it a message from its page"
        case next_step.Nothing():
            return "has nothing to start"
        case next_step.Start() | next_step.Resume() | next_step.WriteReport():
            raise AssertionError(f"{step} has a button")


def _how(step: next_step.Step) -> str:
    """How a step gets a run on, as words after a clause such as `so it has no Forecast yet;`.
    A form has no command syntax; the run's page has the button."""
    match step:
        case next_step.Start() | next_step.Resume():
            return "resume it"
        case next_step.WriteReport():
            return "write its Report"
        case next_step.SendAgain():
            return "send it again"
        case next_step.Wait():
            return "wait for it to finish"
        case next_step.CannotTell(otherwise=otherwise):
            return _how(otherwise)
        case next_step.Nothing():
            return "nothing is left to do"


def words(advice: Advice) -> dict[str, str]:
    """Advice in the web page's words: for a run that is not `done`, how it stands and how it
    gets on. The commands a page's lines name are the CLI's."""
    if not isinstance(advice, next_step.Stands):
        return cli.words(advice)
    state = runs.STATE_WORDS.get(advice.run.state, advice.run.state)
    match advice.standing:
        case next_step.HeldBy(pid=pid):
            status, how = f"is running in process {pid}", _how(advice.step)
        case next_step.LockUnread(lock=lock, error=error, then=then):
            status = (
                f"is running, or stopped; polloi ui cannot read its lock {lock} ({error.strerror})"
            )
            how = f"if no process holds it, fix that, then {_how(then)}"
        case next_step.Orphaned(then=then):
            status, how = "stopped when its process ended without saving", _how(then)
        case next_step.InState(then=then):
            status, how = f"is {state}", _how(then)
    return {"status": status, "how": how, "state": state}


def command(button: Button, run_id: str, *, allow_over: bool) -> list[str]:
    """The polloi arguments that do `button`, as the page shows them and a Start runs them."""
    verb = "report" if button == "report" else "resume"
    return [verb, run_id, *(["--allow-over"] if allow_over else [])]


def syntax(run_id: str, then: Offer) -> str:
    """The `polloi` command line that does what `then` offers."""
    return " ".join(["polloi", *command(then.button, run_id, allow_over=then.over)])


@dataclass(frozen=True)
class Cost:
    engine: str
    estimate: float
    spent: float
    """This engine's booked cost this month, pending calls included."""
    pending: float
    """The part of `spent` left by calls interrupted before their reply."""
    allowance: str | None
    """The allowance it books to, by the name the page gives it; None for a free engine."""
    limit: float | None
    """That allowance's monthly dollars, when config sets them."""


@dataclass(frozen=True)
class Over:
    allowance: str
    by: float

    def __str__(self) -> str:
        return f"over {self.allowance} by {money(self.by)}"


@dataclass(frozen=True)
class Panel:
    """What starting the run's work now would cost, as its page offers it."""

    run_id: str
    then: Offer
    plan: tuple[str, ...]
    costs: tuple[Cost, ...]
    over: tuple[Over, ...]
    blocked: str | None
    """Why the run would stop before any call, such as a missing API key; Start is off."""
    priced: bool = True
    """Whether the page has a price to go by; a Poll's Report has no calls, so it has none."""

    @property
    def allow_over(self) -> bool:
        """Whether its button goes over an allowance: the price now would pass one, as its label
        says. With no price, the Step's word stands."""
        return bool(self.over) if self.priced else self.then.over

    @property
    def says_over(self) -> bool:
        """The button goes over an allowance on the Step's word alone, so the page says so."""
        return not self.priced and self.then.over

    @property
    def argv(self) -> list[str]:
        return command(self.then.button, self.run_id, allow_over=self.allow_over)

    @property
    def button(self) -> str:
        label = LABELS[self.then.button]
        if not self.over:
            return label
        return f"{label} anyway, going {' and '.join(str(o) for o in self.over)}"


def panel(db: sqlite3.Connection, cfg: config.Config, home: Path, run: Run, then: Offer) -> Panel:
    """The Start panel for `then`, priced now. It counts the prompts' tokens first, which is
    free, so `db` must take writes; it never writes the run's row."""
    plan: list[replicates.Part] = []
    # A Poll's Report has no calls to make; only a Simulation's are priced.
    priced = then.button != "report" or run.kind == "simulation"
    try:
        if then.button == "report":
            estimate = (
                diffusion_report.estimate(db, runner.with_report_model(cfg, run)) if priced else {}
            )
            runner.need_keys(cfg, estimate)
        else:
            estimate, plan = runner.priced(db, cfg, run)
    except EngineDown as e:
        return Panel(run.id, then, (), (), (), str(e), priced)
    moment = datetime.now(UTC)
    spent = budget.month_spend(db, moment)
    pending = runs.interrupted(db, home, moment=moment)
    costs: list[Cost] = []
    for engine, cost in sorted(estimate.items()):
        allowance = budget.allowance_of(engine, cfg.allowances)
        costs.append(
            Cost(
                engine,
                cost,
                spent.get(engine, 0.0),
                pending.get(engine, 0.0),
                named(allowance) if allowance else None,
                cfg.allowances.get(allowance) if allowance else None,
            )
        )
    over = tuple(
        Over(named(o.allowance), o.by) for o in budget.overruns(db, cfg.allowances, estimate)
    )
    return Panel(run.id, then, tuple(replicates.plan_lines(plan)), tuple(costs), over, None, priced)


def named(allowance: str) -> str:
    return ALLOWANCES.get(allowance, allowance)


@dataclass(frozen=True)
class Calling:
    """The child holds the run; its page shows the phase, Starting until it passes the gate."""


@dataclass(frozen=True)
class Starting:
    """The child is alive but has not taken the run yet, such as one still importing on a
    loaded machine; the page follows it until it does or ends."""

    run_id: str
    before: Run | None
    """The run's row before the child began, so its end can tell whether it touched the run."""
    log_from: int
    """Where this attempt's output starts in the run's log."""
    child: subprocess.Popen[bytes] = field(compare=False, repr=False)

    @property
    def pid(self) -> int:
        return self.child.pid

    def going(self) -> bool:
        """Whether the child is still alive; its pid alone could name a later process."""
        return self.child.poll() is None

    def still_starting(self, now: Run) -> bool:
        """Whether its page shows it as Starting: alive, with the run's row as it found it. A
        child that has stored a refusal and lingers on its way out is past starting."""
        return self.going() and now == self.before

    def ended(self, home: Path) -> "Ended | Refused | DidNotStart | None":
        """How the child left the run once it has ended, or None while it runs."""
        code = self.child.poll()
        if code is None:
            return None
        return ended_as(home, self.run_id, self.before, self.log_from, code)


@dataclass(frozen=True)
class Held:
    """Another process already holds the run, or a child an earlier Start made is still
    starting, so this Start did nothing."""

    pid: int
    starting: bool


@dataclass(frozen=True)
class Ended:
    """The child ran and ended before polloi ui looked; the run's row says how."""

    run: Run


@dataclass(frozen=True)
class Refused:
    """The child stored an allowance stop, before its first call or while its calls went out."""

    note: str


@dataclass(frozen=True)
class DidNotStart:
    """The child exited without taking the run or writing to it."""

    log: Path
    tail: str
    """This attempt's output only."""
    code: int
    """The child's exit code. 0 is an polloi that finished with nothing to change in the run,
    such as `polloi report` rewriting a Report file from calls already stored."""


Started = Calling | Starting | Held | Ended | Refused | DidNotStart


def spawn(home: Path, argv: Sequence[str]) -> Started:
    """Start `polloi *argv` for the run `argv[1]` in its own session, so neither Ctrl-C on polloi ui
    nor closing its terminal reaches it, with its output appended to the run's log. Waits up to
    GRACE seconds for the child to pass the budget gate, store a refusal, or end; a child still
    getting going then is Starting. Raises OSError when the log cannot be opened."""
    run_id = argv[1]
    before = _stored(home, run_id)
    log = runs.log_file(home, run_id)
    log.parent.mkdir(exist_ok=True)
    with open(log, "ab") as out:
        log_from = out.tell()
        child = subprocess.Popen(
            [*POLLOI, *argv],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        return _outcome(home, run_id, before, child, log_from)
    finally:
        if child.poll() is None:
            # Reaps the child once it ends, so a finished run leaves no zombie under polloi ui.
            threading.Thread(target=child.wait, daemon=True).start()


def _outcome(
    home: Path, run_id: str, before: Run | None, child: subprocess.Popen[bytes], log_from: int
) -> Started:
    deadline = time.monotonic() + GRACE
    while True:
        code = child.poll()
        holder = _holder(home, run_id)
        if holder == str(child.pid):
            return Calling()
        # A lock just taken holds the last holder's pid for an instant, and that one has ended.
        if holder and holder.isdigit() and running(int(holder)):
            return Held(int(holder), starting=False)
        if code is not None:
            return ended_as(home, run_id, before, log_from, code)
        if time.monotonic() >= deadline:
            return Starting(run_id, before, log_from, child)
        time.sleep(0.05)


def ended_as(
    home: Path, run_id: str, before: Run | None, log_from: int, code: int
) -> Ended | Refused | DidNotStart:
    """How a Start's child that has ended with `code` left the run: untouched is DidNotStart,
    whatever state the run is in, with this attempt's output from `log_from` on; stopped by an
    allowance is Refused."""
    now = _stored(home, run_id)
    if now is None or now == before:
        log = runs.log_file(home, run_id)
        return DidNotStart(log, tail(log, log_from), code)
    if now.stop_cause in (runs.StopCause.ALLOWANCE, runs.StopCause.REPORT_REFUSED):
        return Refused(now.note or "")
    return Ended(now)


def _stored(home: Path, run_id: str) -> Run | None:
    with closing(store.read_only(home)) as db:
        try:
            return runs.load(db, run_id)
        except KeyError:
            return None


def _holder(home: Path, run_id: str) -> str | None:
    """The pid text of the live process holding the run; None when none does, or polloi ui cannot
    read the lock."""
    match runs.lock_holder(home, run_id):
        case runs.Live(pid=pid):
            return pid
        case _:
            return None


def tail(log: Path, start: int) -> str:
    """The last TAIL lines `log` gained from byte `start` on, or why polloi ui cannot read them."""
    try:
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode(errors="replace")
    except OSError as e:
        return f"polloi ui cannot read {log}: {e.strerror}"
    return "\n".join(text.splitlines()[-TAIL:])


def running(pid: int) -> bool:
    """Whether a process with this pid is alive; a reaped child is gone. Pid 0 and below name
    process groups to `kill`, never one process."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, OverflowError):
        return False
    return True


class Starter:
    """Starts runs and sends Follow-up turns for one polloi ui, one at a time, so a Start or Send on
    a run that a process holds, or that an earlier child is still getting to, spawns nothing."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self._one = threading.Lock()
        self._attempts: dict[str, Starting] = {}
        """The child the last Start or Send left starting, by run, kept after it ends so its page
        can still say how it ended."""

    def send(self, run_id: str, message: str) -> Started:
        """Ask the Follow-up `message` as a detached `polloi followup`: its next turn, or its last
        turn again when that has no reply."""
        return self.start(run_id, ["followup", run_id, "--", message])

    def start(self, run_id: str, argv: Sequence[str]) -> Started:
        with self._one:
            holder = _holder(self.home, run_id)
            if holder and holder.isdigit() and running(int(holder)):
                return Held(int(holder), starting=False)
            earlier = self._attempts.get(run_id)
            if earlier and earlier.going():
                return Held(earlier.pid, starting=True)
            started = spawn(self.home, argv)
            if isinstance(started, Starting):
                self._attempts[run_id] = started
            else:
                self._attempts.pop(run_id, None)
            return started

    def attempt(self, run_id: str, pid: int) -> Starting | None:
        """The Start this polloi ui made on the run, when `pid` is its child's; a page asks with
        the pid from its URL, so any other pid follows nothing."""
        attempt = self._attempts.get(run_id)
        return attempt if attempt and attempt.pid == pid else None


def paused(home: Path, run_id: str) -> int | None:
    """Pause the run's process as `polloi pause` does, and wait up to WAIT seconds for it to let
    go of the run, so the page that follows shows it paused. The pid signalled, or None when
    no process holds the run."""
    pid = runs.pause(home, run_id)
    deadline = time.monotonic() + WAIT
    while pid is not None and _holder(home, run_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    return pid


PHASES: dict[Phase, str] = {
    Phase.STARTING: "Starting",
    Phase.CALLING: "Calling",
    Phase.WAITING_ON_BATCH: "Waiting on Claude Batch",
    Phase.WRITING_REPORT: "Writing Report",
}


def batch_line(batch: runs.OpenBatch) -> str:
    sent, calls = datetime.fromisoformat(batch.sent_at), plural(batch.items, "call")
    if batch.sending:
        return f"sending Batch · {calls} since {clock(sent)}, with no reply yet"
    return f"sent {clock(sent)} · {calls} · Claude ends it by {clock(sent + timedelta(days=1))}"
