import argparse
import contextlib
import os
import shlex
import signal
import sqlite3
import sys
import textwrap
import time
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Literal, TextIO

import httpx2

from polloi import (
    budget,
    config,
    create,
    followup,
    followup_turns,
    forecast,
    next_step,
    panels,
    poll,
    runner,
    runs,
)
from polloi.budget import money
from polloi.engines import ATTEMPTS, Missing, ModelRef
from polloi.panels import spreads
from polloi.panels.audience import draft_result, draft_verdict, drafted_file
from polloi.panels.cards import (
    Attr,
    ExpertDocs,
    Material,
    Panel,
    PersonaCard,
    Provenance,
    Transcript,
    label,
)
from polloi.panels.datasets import DATASETS, cache_file, fetch, import_files
from polloi.panels.draw import DrawInput, Imputed, Rescaled, Short, Weighted, preview, save
from polloi.refusal import Advice, Asks, NewFollowup, Pick, Refusal, Retry
from polloi.report import comparison
from polloi.report.prose import Unwritable
from polloi.sim import readout, replicates
from polloi.store import StoreError, open_db
from polloi.words import ago, clock, plural

EXIT_REFUSED = 3
EXIT_PAUSED = 4
BATCHED = " (batched)"
MARKS: Mapping[Provenance, str] = {"observed": "", "derived": "+", "imputed": "*"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polloi", description="Put ideas and questions to a simulated Panel of Personas."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    models = commands.add_parser("models", help="check the engines and models").add_subparsers(
        dest="action", required=True
    )
    check = models.add_parser("check", help="send a tiny JSON call to each model")
    check.add_argument("--models", nargs="+", metavar="ENGINE:MODEL", type=_model)
    check.add_argument("--repeat", type=int, default=1, metavar="N")
    check.add_argument("--allow-over", action="store_true", help="run past an engine allowance")

    run_cmds = commands.add_parser("runs", help="list and inspect runs").add_subparsers(
        dest="action", required=True
    )
    run_cmds.add_parser("list", help="list runs, newest first")
    show = run_cmds.add_parser("show", help="show one run")
    show.add_argument("run")
    discard = run_cmds.add_parser("discard", help="delete a planned run that made no call")
    discard.add_argument("run")

    resume = commands.add_parser("resume", help="continue a paused or refused run")
    resume.add_argument("run")
    resume.add_argument("--allow-over", action="store_true", help="run past an engine allowance")
    pause = commands.add_parser("pause", help="pause a run another process is running")
    pause.add_argument("run")

    panel = commands.add_parser("panel", help="draw, list, and show Panels").add_subparsers(
        dest="action", required=True
    )
    draw = panel.add_parser("draw", help="draw a new Panel from one source")
    draw.add_argument("name")
    draw.add_argument("--audience", type=Path, metavar="FILE", help="an Audience file")
    draw.add_argument("--records", type=Path, metavar="PATH", help="a CSV, or transcripts")
    draw.add_argument(
        "--experts", type=Path, nargs="+", metavar="DIR", help="distilled skill folders"
    )
    draw.add_argument("--size", type=int, metavar="N", help="Personas to draw")
    draw.add_argument("--seed", type=int, metavar="S", help="random seed (default: a new one)")
    panel.add_parser("list", help="list Panels, newest first")
    show_panel = panel.add_parser("show", help="show one Panel's spreads")
    show_panel.add_argument("name")
    show_panel.add_argument("--cards", action="store_true", help="also list every Persona card")

    audience = commands.add_parser("audience", help="draft Audience files").add_subparsers(
        dest="action", required=True
    )
    draft = audience.add_parser("draft", help="draft an Audience file from one sentence")
    draft.add_argument("sentence")
    draft.add_argument("-o", "--out", type=Path, required=True, metavar="FILE")
    draft.add_argument("--allow-over", action="store_true", help="run past an engine allowance")

    data = commands.add_parser("data", help="get public survey microdata").add_subparsers(
        dest="action", required=True
    )
    get = data.add_parser("fetch", help="download a dataset that needs no account")
    get.add_argument("dataset", choices=[key for key, d in DATASETS.items() if d.fetch])
    load = data.add_parser(
        "import",
        help="import a dataset file you downloaded",
        description="scf2025 takes two files, each as downloaded or unzipped: the full public"
        " data set in Stata (scf2025s.zip), then the summary extract in CSV (scfp2025excel.zip).",
    )
    load.add_argument("dataset", choices=[key for key, d in DATASETS.items() if not d.fetch])
    load.add_argument("files", type=Path, nargs="+", metavar="file")

    ask = commands.add_parser("poll", help="put a question to a Panel through Estimates")
    ask.add_argument("--panel", required=True, metavar="NAME")
    ask.add_argument("--seed-file", type=Path, required=True, metavar="FILE")
    question = ask.add_mutually_exclusive_group()
    question.add_argument("--options", metavar='"A|B|C"', help="the response options")
    question.add_argument(
        "--ab", type=Path, nargs=2, metavar=("A", "B"), help="two variant files to compare"
    )
    ask.add_argument(
        "--forecast",
        action="store_true",
        help="ask a Forecast: yes/no, or which one of --options happens",
    )
    ask.add_argument(
        "--ordered", action="store_true", help="a Forecast's --options are ranges, lowest first"
    )
    ask.add_argument(
        "--anchors", type=Path, metavar="FILE", help="real splits of same-survey questions"
    )
    ask.add_argument("--resolves", type=_date, metavar="DATE", help="when a Forecast resolves")
    ask.add_argument("--voices", action="store_true", help="add Voices to a Forecast")
    ask.add_argument(
        "--reference",
        type=_reference,
        metavar="P",
        help="an outside Forecast, such as 0.42, or a share per option, such as 0.2|0.5|0.3",
    )
    ask.add_argument("--reference-source", metavar="TEXT", help="where the Reference came from")
    ask.add_argument("--reask", metavar="RUN", help="ask an earlier Forecast's question again")
    ask.add_argument(
        "--link",
        metavar="URL",
        help="a Forecast's Resolution source: a Manifold market's URL or slug, whose prices are"
        " the Reference and whose answers, if any, are the options",
    )
    ask.add_argument("--size", type=int, metavar="N", help="Personas to ask for Voices")
    ask.add_argument("--models", nargs="+", metavar="ENGINE:MODEL", type=_model)
    ask.add_argument("--allow-over", action="store_true", help="run past an engine allowance")
    ask.add_argument("--live", action="store_true", help="send Claude calls live, not as a Batch")

    sim = commands.add_parser("simulate", help="run a Simulation: Personas on a forum over rounds")
    sim.add_argument("--panel", required=True, metavar="NAME")
    sim.add_argument("--seed-file", type=Path, required=True, metavar="FILE")
    sim.add_argument("--personas", type=int, default=20, metavar="N", help="20 to 50")
    sim.add_argument("--rounds", type=int, default=10, metavar="N", help="at most 10")
    sim.add_argument("--replicates", type=int, default=10, metavar="N", help="1 to 50")
    sim.add_argument("--solos", type=int, metavar="N", help="0 to --replicates, the default")
    sim.add_argument("--models", nargs="+", metavar="ENGINE:MODEL", type=_model)
    sim.add_argument("--allow-over", action="store_true", help="run past an engine allowance")

    again = commands.add_parser("readout", help="print a Simulation's verdict lines again")
    again.add_argument("run")

    compare = commands.add_parser(
        "compare",
        help="set an Experts Panel's Poll beside an Audience Panel's Poll of the same Seed and"
        " options",
    )
    compare.add_argument("runs", nargs=2, metavar="RUN")

    about = (
        "write a finished Poll's or Simulation's Report again from the stored run; a Simulation"
        " with no stored Report-model and judge answers first makes those calls"
    )
    report = commands.add_parser("report", help=about, description=about)
    report.add_argument("run")
    report.add_argument("--allow-over", action="store_true", help="run past an engine allowance")

    follow = commands.add_parser(
        "followup",
        help="question one Persona of a finished run, or list who can be followed up",
        description=(
            "With a Poll or Simulation: list who can be followed up, show what PERSONA knows, or"
            " start a Follow-up of PERSONA with MESSAGE. With a Follow-up: send it MESSAGE."
        ),
    )
    follow.add_argument("run", help="a Poll or Simulation, or a Follow-up to continue")
    follow.add_argument("persona", nargs="?", metavar="PERSONA", help="a Persona, such as P12")
    follow.add_argument("message", nargs="?", metavar="MESSAGE", help="what to ask the Persona")
    follow.add_argument(
        "--replicate", type=int, metavar="N", help="a Simulation's Replicate (default: 1)"
    )

    resolve = commands.add_parser(
        "resolve",
        help="record a Forecast's outcome, or record linked ones from Manifold and list overdue"
        " Forecasts",
    )
    resolve.add_argument("run", nargs="?")
    resolve.add_argument(
        "outcome", nargs="?", help="yes, no, or void, or one of the Forecast's options"
    )
    resolve.add_argument("--note", metavar="TEXT", help="how the outcome was settled")
    commands.add_parser("scorecard", help="score resolved Forecasts and write scorecard.md")
    ui = commands.add_parser("ui", help="serve the local web UI on 127.0.0.1")
    ui.add_argument("--port", type=int, default=8642, metavar="N")
    ui.add_argument("--no-browser", action="store_true", help="print the URL without opening it")
    return parser


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date such as 2027-03-01") from None


def _probability(text: str) -> float:
    try:
        p = float(text)
    except ValueError:
        p = -1.0
    if not 0 <= p <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a probability from 0 to 1, such as 0.42")
    return p


def _reference(text: str) -> float | tuple[float, ...]:
    if "|" not in text:
        return _probability(text)
    try:
        return tuple(_probability(share) for share in text.split("|"))
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a share from 0 to 1 per option, such as 0.2|0.5|0.3"
        ) from None


def _model(text: str) -> ModelRef:
    """argparse shows the reason a value is refused only from an ArgumentTypeError."""
    try:
        return ModelRef.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main(
    argv: Sequence[str] | None = None, transport: httpx2.AsyncBaseTransport | None = None
) -> int:
    try:
        code = _command(argv, transport)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader, such as `head`, has gone. Silencing the streams keeps Python's flush at exit
        # from raising again, and 141 is the code a shell shows for a command ended by SIGPIPE.
        _silence([sys.stdout, sys.stderr])
        return 128 + signal.SIGPIPE
    return code


def _silence(streams: Iterable[TextIO]) -> None:
    devnull = os.open(os.devnull, os.O_WRONLY)
    for stream in streams:
        os.dup2(devnull, stream.fileno())
    os.close(devnull)


def _command(argv: Sequence[str] | None, transport: httpx2.AsyncBaseTransport | None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "ui":
        from polloi.ui import launch  # Starlette and uvicorn load only for the UI.

        return launch.serve(config.home(), args.port, open_browser=not args.no_browser)
    try:
        cfg = config.load(config.home())
        db = open_db(cfg.home)
    except (config.ConfigError, StoreError) as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2
    try:
        match args.command, getattr(args, "action", None):
            case "models", "check":
                if args.repeat < 1:
                    print("polloi: --repeat must be at least 1", file=sys.stderr)
                    return 2
                models = args.models or list(cfg.persona_models)
                run = runs.create(db, "check", runs.check_params(models, args.repeat))
                with runs.hold(cfg.home, run.id):
                    return _go(db, cfg, run, args.allow_over, transport)
            case "runs", "list":
                return _list(db)
            case "runs", "show":
                return _show(db, cfg.home, args.run)
            case "runs", "discard":
                return _discard(db, cfg.home, args.run)
            case "resume", None:
                return _resume(db, cfg, args.run, args.allow_over, transport)
            case "pause", None:
                return _pause(db, cfg.home, args.run)
            case "poll", None:
                return _poll(db, cfg, args, transport)
            case "simulate", None:
                return _simulate(db, cfg, args, transport)
            case "readout", None:
                return _readout(db, cfg.home, args.run)
            case "compare", None:
                return _compare(db, cfg.home, args.runs)
            case "followup", None:
                return _followup(db, cfg, args, transport)
            case "report", None:
                return _report(db, cfg, args.run, args.allow_over, transport)
            case "resolve", None:
                return _resolve(db, cfg.home, args, transport)
            case "scorecard", None:
                return _scorecard(db, cfg.home)
            case "panel", "draw":
                return _draw(db, cfg.home, args)
            case "panel", "list":
                return _list_panels(db)
            case "panel", "show":
                return _show_panel(db, args.name, args.cards)
            case "audience", "draft":
                run = _created(create.draft(db, cfg, args.sentence, args.out))
                if run is None:
                    return 2
                with runs.hold(cfg.home, run.id):
                    return _go(db, cfg, run, args.allow_over, transport)
            case "data", _:
                return _get_data(db, cfg.home, args)
            case _:
                raise AssertionError(args)
    except runs.Unlockable as e:
        return _unlockable(db, cfg.home, e)
    finally:
        db.close()


def _print_estimate(
    db: sqlite3.Connection, cfg: config.Config, label: str, estimate: Mapping[str, float]
) -> None:
    """Each engine's line, with its month spend, the part of it still pending from interrupted
    calls, and the allowance it books to when that is not its own."""
    moment = datetime.now(UTC)
    spent, cut = budget.month_spend(db, moment), runs.interrupted(db, cfg.home, moment=moment)
    for engine, cost in sorted(estimate.items()):
        allowance = budget.allowance_of(engine, cfg.allowances)
        books = f" · books to {allowance}" if allowance not in (engine, None) else ""
        pending = cut.get(engine, 0.0)
        held = f", {money(pending)} of it pending from interrupted calls" if pending else ""
        print(
            f"{label:<9} {engine:<14} {money(cost)}"
            f"  (spent {money(spent.get(engine, 0.0))} this month{held}{books})"
        )


def _go(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    terminal = _Terminal(db, cfg)
    outcome = runner.go(db, cfg, run, allow_over=allow_over, transport=transport, terminal=terminal)
    code = _end(db, cfg.home, outcome)
    if run.kind == "simulation" and outcome.phase in ("report", "done"):
        _simulation_calls(db, outcome.run, False)
    return code


@dataclass(frozen=True)
class _Terminal:
    db: sqlite3.Connection
    cfg: config.Config

    def estimate(
        self,
        phase: Literal["run", "report"],
        estimate: Mapping[str, float],
        plan: Sequence[replicates.Part],
    ) -> None:
        for line in replicates.plan_lines(plan):
            print(line)
        _print_estimate(self.db, self.cfg, "estimate" if phase == "run" else "report", estimate)

    def progress(self, done: int, total: int) -> None:
        if sys.stderr.isatty():
            print(f"\r{done}/{total} calls", end="", file=sys.stderr, flush=True)

    def say(self, text: str) -> None:
        if sys.stderr.isatty():
            print(file=sys.stderr)
        print(text, flush=True)

    def summary(self, run: runs.Run) -> None:
        if sys.stderr.isatty():
            print(file=sys.stderr)
        REPORTERS[run.kind](self.db, run, False)

    @contextlib.contextmanager
    def interruptible(self) -> Generator[Callable[[], signal.Signals]]:
        terminal = [stream for stream in (sys.stdout, sys.stderr) if stream.isatty()]
        stopped_by = signal.SIGINT
        ctrl_c_ignored = signal.getsignal(signal.SIGINT) == signal.SIG_IGN

        def like_ctrl_c(signum: int, _frame: object) -> None:
            nonlocal stopped_by
            stopped_by = signal.Signals(signum)
            if stopped_by == signal.SIGHUP:
                # The terminal has closed, and a write to it would end polloi in a traceback.
                _silence(terminal)
            # A Ctrl-C held back is SIGINT enough; a second would make asyncio stop abruptly.
            if signal.SIGINT not in signal.sigpending():
                signal.raise_signal(signal.SIGINT)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT,))

        # A closed terminal (SIGHUP) or a plain `kill` (SIGTERM) would otherwise end the
        # process without pausing; SIGINT lets asyncio cancel the calls cleanly first.
        previous = {sig: signal.signal(sig, like_ctrl_c) for sig in (signal.SIGHUP, signal.SIGTERM)}
        if ctrl_c_ignored:
            # A process started with Ctrl-C ignored, as a script's background job is, still
            # needs Python's SIGINT handler for asyncio to cancel with. Blocking SIGINT keeps
            # Ctrl-C ignored until SIGTERM or SIGHUP sends one.
            signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT,))
            signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            yield lambda: stopped_by
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if ctrl_c_ignored:
                # Ignoring SIGINT first drops a Ctrl-C that was held back.
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT,))


def _syntax(run_id: str, step: next_step.Step) -> str:
    """The `polloi` command that does a step. A Wait or Nothing has none."""
    match step:
        case next_step.Start(over=over) | next_step.Resume(over=over):
            return f"polloi resume {run_id}{' --allow-over' if over else ''}"
        case next_step.WriteReport(over=over):
            return f"polloi report {run_id}{' --allow-over' if over else ''}"
        case next_step.SendAgain():
            return f'polloi followup {run_id} "…"'
        case next_step.CannotTell(otherwise=otherwise):
            return _syntax(run_id, otherwise)
        case next_step.Wait() | next_step.Nothing():
            raise AssertionError(f"no command for {step}")


def _how(run_id: str, step: next_step.Step) -> str:
    """How a step gets the run on, as words after a clause such as `so it has no Report yet;`."""
    match step:
        case next_step.Start() | next_step.Resume():
            return f"finish it with: {_syntax(run_id, step)}"
        case next_step.WriteReport():
            return f"write the Report with: {_syntax(run_id, step)}"
        case next_step.SendAgain():
            return f"send it again with: {_syntax(run_id, step)}"
        case next_step.Wait():
            return "wait for it to finish"
        case next_step.CannotTell(otherwise=otherwise):
            return _how(run_id, otherwise)
        case next_step.Nothing():
            return "nothing is left to do"


def _cannot_tell(run_id: str, step: next_step.CannotTell) -> str:
    said = (
        f"cannot tell whether a process holds run {run_id}, as polloi cannot read its lock"
        f" {step.lock} ({step.error.strerror})"
    )
    if isinstance(step.otherwise, next_step.Nothing):
        return said
    return f"{said}; if none does, fix that, then {_how(run_id, step.otherwise)}"


def _unlockable(db: sqlite3.Connection, home: Path, unlockable: runs.Unlockable) -> int:
    """A command that could not take the run's lock says as `polloi resume` does that it cannot
    tell whether a process holds it."""
    run = runs.load(db, unlockable.run_id)
    match step := next_step.of(db, home, run):
        case next_step.Wait():
            status, _ = _stands(next_step.Stands(run, step))
            print(f"polloi: run {run.id} {status}", file=sys.stderr)
        case _:
            then = step.otherwise if isinstance(step, next_step.CannotTell) else step
            unknown = next_step.CannotTell(unlockable.lock, unlockable.error, then)
            print(f"polloi: {_cannot_tell(run.id, unknown)}", file=sys.stderr)
    return 2


def _state(run: runs.Run) -> str:
    return runs.STATE_WORDS.get(run.state, run.state)


def _stands(
    stands: next_step.Stands, orphaned: str = "stopped when its process ended without saving"
) -> tuple[str, str]:
    """How a run that is not `done` stands, as words after `run ID`, and how it gets to `done`.
    `orphaned` words a run whose process ended without saving."""
    run = stands.run
    match stands.standing:
        case next_step.HeldBy(pid=pid):
            return f"is running in process {pid}", "wait for it to finish"
        case next_step.LockUnread(lock=lock, error=error, then=then):
            return (
                f"is running, or stopped; polloi cannot read its lock {lock} ({error.strerror})",
                f"if no process holds it, fix that, then {_how(run.id, then)}",
            )
        case next_step.Orphaned(then=then):
            return orphaned, _how(run.id, then)
        case next_step.InState(state=state, then=then):
            return f"is {state}", _how(run.id, then)


def words(advice: Advice) -> dict[str, str]:
    """Advice in the CLI's words: the placeholders of a Refusal or a Line, which print `polloi`
    commands."""
    match advice:
        case next_step.Stands():
            status, how = _stands(advice)
            return {"status": status, "how": how, "state": _state(advice.run)}
        case Pick(run=run, choices=choices):
            return {"resolve": f"polloi resolve {run} {'|'.join(map(shlex.quote, choices))}"}
        case Retry(run=run, outcome=outcome, note=note):
            again = ["polloi", "resolve", run, outcome, *(["--note", note] if note else [])]
            return {
                "again": shlex.join(again),
                "rerun": f"write the Report again with: polloi report {run}",
            }
        case Asks():
            return {"asks": "polloi resolve"}
        case NewFollowup(parent=parent, persona=persona, replicate=replicate):
            flag = "" if replicate is None else f" --replicate {replicate}"
            return {"again": f'polloi followup {parent} P{persona}{flag} "…"'}


def unfinished_run(db: sqlite3.Connection, home: Path, asked: forecast.Asked) -> str:
    """How a Forecast's run that is not `done` stands and gets on, for the scorecard and the
    overdue list. A run `polloi` stopped says its state, as these lists always have."""
    run = runs.load(db, asked.run)
    stands = next_step.Stands(run, next_step.of(db, home, run))
    status, how = _stands(stands, orphaned=f"is {run.state}")
    return f"run {run.id} {status}; {how}"


def _next(db: sqlite3.Connection, home: Path, run: runs.Run) -> str:
    """The command that is the run's Next step, for a run this process holds."""
    return _syntax(run.id, next_step.of(db, home, run))


def _end(db: sqlite3.Connection, home: Path, outcome: runner.Outcome) -> int:
    """What the user is told of how a run ended, and the exit code."""
    run = outcome.run
    match outcome:
        case runner.Stopped(phase="start", reason=reason):
            then = _next(db, home, run)
            print(f"stopped before any call: {reason} · resume with: {then}")
            return EXIT_PAUSED
        case runner.Stopped(phase="run"):
            then = _next(db, home, run)
            print(f"{_state(run)}: {run.note} · resume with: {then}")
            return EXIT_PAUSED
        case runner.Stopped(reason=reason):
            then = _next(db, home, run)
            print(f"polloi: {reason}; write the Report later with: {then}", file=sys.stderr)
            return EXIT_PAUSED
        case runner.Refused(phase="run", over=over):
            then = _next(db, home, run)
            print(f"refused: {'; '.join(str(o) for o in over)} (use --allow-over)")
            print(f"run {run.id} is saved; start it with: {then}")
            return EXIT_REFUSED
        case runner.Refused(over=over):
            then = _next(db, home, run)
            print(f"refused: {'; '.join(str(o) for o in over)}; write the Report with: {then}")
            return EXIT_REFUSED
        case runner.Interrupted(phase="run", signal=stopped_by, why=why):
            then = _next(db, home, run)
            print(f"\n{_state(run)}: interrupted by {why} · resume with: {then}")
            return 128 + stopped_by
        case runner.Interrupted(signal=stopped_by, why=why):
            then = _next(db, home, run)
            print(f"\nReport stopped by {why}; write it with: {then}")
            return 128 + stopped_by
        case runner.Unreported(reason=reason):
            print(f"polloi: {reason}", file=sys.stderr)
            return 2
        case runner.Done(report=report):
            if report is not None:
                print(f"Report written to {report}")
            return _done_exit(db, run)


def _done_exit(db: sqlite3.Connection, run: runs.Run) -> int:
    """The exit code of a run that is done, from what it stored."""
    match run.kind:
        case "check":
            return EXIT_PAUSED if runs.no_model_ok(runs.check_report(db, run)) else 0
        case "draft":
            if isinstance(draft_result(db, run), Missing):
                return 1
            return 2 if draft_verdict(db, run) else 0
        case _:
            return 0


def _resume(
    db: sqlite3.Connection,
    cfg: config.Config,
    run_id: str,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    try:
        run = runs.load(db, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    if run.kind == followup_turns.KIND:
        print(
            f"polloi: run {run.id} is a Follow-up, which is never resumed;"
            f" send it a message with: {_send(run.id)}",
            file=sys.stderr,
        )
        return 2
    if isinstance(unknown := next_step.of(db, cfg.home, run), next_step.CannotTell):
        print(f"polloi: {_cannot_tell(run.id, unknown)}", file=sys.stderr)
        return 2
    try:
        with runs.hold(cfg.home, run.id):
            try:
                run = runs.pause_if_running(
                    db, run.id, "its process ended without saving", runs.StopCause.PROCESS_ENDED
                )
            except KeyError:
                # `polloi runs discard` deleted it while this command waited for its lock.
                print(f"polloi: no run {run_id}", file=sys.stderr)
                return 2
            match next_step.of(db, cfg.home, run):
                case next_step.Start() | next_step.Resume():
                    return _go(db, cfg, run, allow_over, transport)
                case _:
                    print(
                        f"polloi: run {run.id} is {run.state}, so there is nothing to resume",
                        file=sys.stderr,
                    )
                    return 2
    except runs.Held as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2


def _pause(db: sqlite3.Connection, home: Path, run_id: str) -> int:
    try:
        run = runs.load(db, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    if isinstance(unknown := next_step.of(db, home, run), next_step.CannotTell):
        print(f"polloi: {_cannot_tell(run.id, unknown)}", file=sys.stderr)
        return 2
    pid = runs.pause(home, run.id)
    if pid is None:
        print(f"polloi: run {run.id} is not running", file=sys.stderr)
        return 2
    print(f"pausing {run.id} (pid {pid})")
    return 0


def _discard(db: sqlite3.Connection, home: Path, run_id: str) -> int:
    try:
        runs.discard(db, home, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    except (runs.Held, runs.Kept) as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2
    except (runs.Unlockable, OSError) as e:
        error = e.error if isinstance(e, runs.Unlockable) else e
        print(
            f"polloi: cannot lock run {run_id}: {error.strerror}: {error.filename}", file=sys.stderr
        )
        return 2
    print(f"discarded {run_id}")
    return 0


def _poll(
    db: sqlite3.Connection,
    cfg: config.Config,
    args: argparse.Namespace,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    unread: list[Refusal] = []
    variants = None
    if args.ab:
        try:
            a, b = (path.read_text(encoding="utf-8") for path in args.ab)
            variants = (a, b)
        except (OSError, ValueError) as e:
            unread.append(Refusal("ab", "{error}", {"error": e}))
    anchors = None
    if args.anchors:
        try:
            anchors = args.anchors.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:
            unread.append(Refusal("anchors", "{error}", {"error": e}))
    given = create.PollInput(
        args.panel,
        args.seed_file,
        "forecast" if args.forecast else "ab" if args.ab else "one-idea",
        options=None if args.options is None else tuple(args.options.split("|")),
        ordered=args.ordered,
        variants=variants,
        anchors=anchors,
        resolves=args.resolves,
        reference=args.reference,
        reference_source=args.reference_source,
        reask=args.reask,
        link=args.link,
        voices=args.voices,
        size=args.size,
        models=tuple(args.models or ()),
        live=args.live,
    )
    run = _created(create.poll(db, cfg, given, unread, transport))
    if run is None:
        return 2
    with runs.hold(cfg.home, run.id):
        return _go(db, cfg, run, args.allow_over, transport)


def _created(result: create.Planned | create.Refused) -> runs.Run | None:
    """The new run, once its notes are printed; or None once the first refusal is, as `polloi`
    stops at its first."""
    for note in result.notes:
        print(note.text)
    if isinstance(result, create.Refused):
        print(f"polloi: {result.refusals[0].cli(words)}", file=sys.stderr)
        return None
    return result.run


def _simulate(
    db: sqlite3.Connection,
    cfg: config.Config,
    args: argparse.Namespace,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    given = create.SimulationInput(
        args.panel,
        args.seed_file,
        args.personas,
        args.rounds,
        args.replicates,
        tuple(args.models or ()),
        args.solos,
    )
    run = _created(create.simulation(db, cfg, given))
    if run is None:
        return 2
    with runs.hold(cfg.home, run.id):
        return _go(db, cfg, run, args.allow_over, transport)


def _print_poll(db: sqlite3.Connection, run: runs.Run, every_version: bool) -> None:
    spec = poll.Poll.from_params(run.params)
    panel, stored = panels.load(db, spec.panel), poll.load_asks(db, run.id)
    for line in poll.lines(spec, panel, stored, forecast.reference(db, run.id)):
        print(line)
    rows = db.execute(
        "SELECT model, model_version, cost, batch_id FROM calls WHERE run_id = ? ORDER BY id",
        (run.id,),
    ).fetchall()
    calls = plural(len(rows), "call")
    batched = sum(r["batch_id"] is not None for r in rows)
    via = f" · {batched} batched" if batched else ""
    print(f"\n{calls}{via} · {money(sum(r['cost'] for r in rows))} · run {run.id}")
    versions: dict[str, Counter[str]] = {}
    for r in rows:
        label = r["model_version"] + (BATCHED if r["batch_id"] else "")
        versions.setdefault(r["model"], Counter())[label] += 1
    _print_versions(
        [
            (m, v)
            for m, v in versions.items()
            if every_version or len({k.removesuffix(BATCHED) for k in v}) > 1
        ]
    )


def _print_simulation(db: sqlite3.Connection, run: runs.Run, show: bool) -> None:
    """`show` is set by `polloi runs show`. A running Simulation says each Replicate's and
    Control's line as it finishes, so the summary after a run leaves them out. A run that is
    done makes its Report calls next, so its calls line waits for them."""
    if show:
        for line in replicates.track_lines(db, run):
            print(line)
    if run.state == runs.RunState.DONE:
        verdict = readout.load(db, run) if show else readout.recompute(db, run)
        for line in readout.lines(verdict):
            print(line)
    if show or run.state != runs.RunState.DONE:
        _simulation_calls(db, run, show)
    else:
        print()


def _simulation_calls(db: sqlite3.Connection, run: runs.Run, show: bool) -> None:
    rows = db.execute(
        "SELECT model, model_version, tokens_in, cost FROM calls WHERE run_id = ? ORDER BY id",
        (run.id,),
    ).fetchall()
    calls = plural(len(rows), "call")
    peak = max((r["tokens_in"] or 0 for r in rows), default=0)
    print(
        f"\n{calls} · {money(sum(r['cost'] for r in rows))}"
        f" · peak {peak:,} input tokens per call · run {run.id}"
    )
    versions: dict[str, Counter[str]] = {}
    for r in rows:
        versions.setdefault(r["model"], Counter())[r["model_version"]] += 1
    _print_versions([(m, v) for m, v in versions.items() if show or len(v) > 1])


def _print_check(db: sqlite3.Connection, run: runs.Run, every_version: bool) -> None:
    reports = runs.check_report(db, run)
    print(f"{'model':<34} {'version':<44} {'ok':>7} {'p50':>7} {'tokens':>11} {'cost':>9}")
    for r in reports:
        match list(r.versions):
            case []:
                version = "-"
            case [only]:
                version = only
            case several:
                version = f"changed mid-run ({len(several)} versions)"
        p50 = f"{r.p50:.2f}s" if r.p50 is not None else "-"
        tokens = f"{r.tokens_in}/{r.tokens_out}{'+?' if r.tokens_unknown else ''}"
        print(
            f"{r.model:<34} {version:<44} {f'{r.ok}/{r.items}':>7} {p50:>7} {tokens:>11}"
            f" {money(r.cost):>9}"
        )
    healthy = sum(r.ok == r.items for r in reports)
    total = sum(r.cost for r in reports)
    print(f"{healthy} of {len(reports)} models ok · {money(total)} · run {run.id}")
    _print_versions(
        [(r.model, r.versions) for r in reports if every_version or len(r.versions) > 1]
    )


def _print_versions(models: Sequence[tuple[str, Mapping[str, int]]]) -> None:
    listed = [(model, versions) for model, versions in models if versions]
    if listed:
        print("\nversions")
    for model, versions in listed:
        for i, (version, calls) in enumerate(versions.items()):
            name = model if i == 0 else ""
            print(f"{name:<34} {version:<44} {plural(calls, 'call'):>10}")


def _print_draft(db: sqlite3.Connection, run: runs.Run, every_version: bool) -> None:
    result = draft_result(db, run)
    if result is None:
        return
    rows = db.execute(
        "SELECT model_version, cost FROM calls WHERE run_id = ? ORDER BY id", (run.id,)
    ).fetchall()
    cost = sum(r["cost"] for r in rows)
    spent = f"{plural(len(rows), 'call')} · {money(cost)} · run {run.id}"
    if isinstance(result, str):
        out = run.params["out"]
        written = drafted_file(run, result) or Path(out)
        if str(written) != out:
            print(f"polloi: {out} appeared after the draft began and is untouched", file=sys.stderr)
        print(f"Wrote Audience draft {written} · {spent}")
        print(f"Edit it, then: polloi panel draw <name> --audience {written} --size N")
    else:
        print(f"no draft: the Report model gave no valid Audience in {ATTEMPTS} tries · {spent}")
    versions = Counter(r["model_version"] for r in rows)
    if every_version or len(versions) > 1:
        _print_versions([(run.params["model"], versions)])


def _print_followup(db: sqlite3.Connection, run: runs.Run, _every_version: bool) -> None:
    """The Follow-up's conversation, turn by turn."""
    replicate = run.params["replicate"]
    parent = run.params["parent"] + ("" if replicate is None else f", Replicate {replicate}")
    persona = f"P{run.params['persona']}"
    print(f"↳ run {parent} · {persona} · {run.params['model']}")
    turns = followup_turns.load(db, run.id)
    for turn in turns:
        print(f"\nYou · turn {turn.number}\n{turn.message}\n")
        match turn.reply:
            case str(reply):
                print(f"{persona}\n{reply}")
            case None if run.state == runs.RunState.RUNNING:
                print(f"{persona}: no reply yet")
            case None:
                print(f"{persona}: no reply; send it again with: {_send(run.id)}")
            case _:
                print(f"{persona} gave no valid reply: all {ATTEMPTS} replies failed the check")
        if notice := _version_notice(db, run, turn):
            print(notice)
    print(f"\n{_turns_so_far(db, run, turns)} · run {run.id}")


REPORTERS: dict[str, Callable[[sqlite3.Connection, runs.Run, bool], None]] = {
    "check": _print_check,
    "draft": _print_draft,
    "poll": _print_poll,
    "simulation": _print_simulation,
    followup_turns.KIND: _print_followup,
}


def _report(
    db: sqlite3.Connection,
    cfg: config.Config,
    run_id: str,
    allow_over: bool,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    try:
        run = runs.load(db, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    if run.kind not in runner.REPORTS:
        print(
            f"polloi: run {run.id} is a {run.kind} run, and only Polls and Simulations have Reports",
            file=sys.stderr,
        )
        return 2
    if run.state != runs.RunState.DONE:
        status, how = _stands(next_step.Stands(run, next_step.of(db, cfg.home, run)))
        print(f"polloi: run {run.id} {status}, so it has no Report yet; {how}", file=sys.stderr)
        return 2
    try:
        with runs.hold(cfg.home, run.id):
            outcome = runner.report(
                db,
                cfg,
                run,
                allow_over=allow_over,
                transport=transport,
                terminal=_Terminal(db, cfg),
            )
            return _end(db, cfg.home, outcome)
    except runs.Held as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2


def _readout(db: sqlite3.Connection, home: Path, run_id: str) -> int:
    try:
        run = runs.load(db, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    if run.kind != "simulation":
        print(
            f"polloi: run {run.id} is a {run.kind} run; only Simulations have a readout",
            file=sys.stderr,
        )
        return 2
    if run.state != runs.RunState.DONE:
        status, how = _stands(next_step.Stands(run, next_step.of(db, home, run)))
        print(f"polloi: run {run.id} {status}, so it has no readout yet; {how}", file=sys.stderr)
        return 2
    for line in readout.lines(readout.recompute(db, run)):
        print(line)
    return 0


def _compare(db: sqlite3.Connection, home: Path, run_ids: Sequence[str]) -> int:
    loaded: list[runs.Run] = []
    for run_id in run_ids:
        try:
            run = runs.load(db, run_id)
        except KeyError:
            print(f"polloi: no run {run_id}", file=sys.stderr)
            return 2
        if run.kind != "poll":
            print(
                f"polloi: run {run.id} is a {run.kind} run; only Polls are compared",
                file=sys.stderr,
            )
            return 2
        if run.state != runs.RunState.DONE:
            status, how = _stands(next_step.Stands(run, next_step.of(db, home, run)))
            print(
                f"polloi: run {run.id} {status}, so it cannot be compared yet; {how}",
                file=sys.stderr,
            )
            return 2
        loaded.append(run)
    try:
        print(comparison.write(db, loaded[0], loaded[1], home))
    except (comparison.Unpaired, Unwritable) as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2
    return 0


def _followup(
    db: sqlite3.Connection,
    cfg: config.Config,
    args: argparse.Namespace,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    home = cfg.home
    try:
        run: runs.Run | None = runs.load(db, args.run)
    except KeyError:
        run = None
    if run is not None and run.kind == followup_turns.KIND:
        return _continue(db, cfg, run, args, transport)
    if args.persona is None:
        found = followup.qualifiers(db, home, args.run, args.replicate)
        if isinstance(found, create.Refused):
            print(f"polloi: {found.refusals[0].cli(words)}", file=sys.stderr)
            return 2
        if not found:
            print(f"nobody in run {args.run} can be followed up")
        for q in found:
            print(" · ".join(filter(None, [f"P{q.persona}", q.who, str(q.model)])))
            said = "no posts" if q.said is None else textwrap.shorten(q.said, 96, placeholder=" …")
            print(f"  {said}")
        return 0
    persona = followup.parse_persona(args.persona)
    if args.message is not None:
        made = (
            persona
            if isinstance(persona, create.Refused)
            else followup.unsaid(args.message, persona)
            or followup.create(db, home, args.run, persona, args.replicate)
        )
        if isinstance(made, create.Refused):
            print(f"polloi: {made.refusals[0].cli(words)}", file=sys.stderr)
            return 2
        run = made.run
        print(f"Follow-up {run.id} · P{run.params['persona']} · {run.params['model']}")
        return _turn(db, cfg, run, args.message, transport)
    known = (
        persona
        if isinstance(persona, create.Refused)
        else followup.knows(db, home, args.run, persona, args.replicate)
    )
    if isinstance(known, create.Refused):
        print(f"polloi: {known.refusals[0].cli(words)}", file=sys.stderr)
        return 2
    who = known.of
    replicate = None if known.replicate is None else f"Replicate {known.replicate}"
    print(" · ".join(filter(None, [f"P{who.persona}", who.who, str(who.model), replicate])))
    print(f"\n{known.record}\n\n{known.framing}")
    return 0


def _send(run_id: str) -> str:
    return _syntax(run_id, next_step.SendAgain())


def _continue(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    args: argparse.Namespace,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    """`polloi followup ID MESSAGE`: the Follow-up's own id takes the message where a Poll or
    Simulation takes the Persona."""
    message = args.persona
    if message is None or args.message is not None or args.replicate is not None:
        print(
            f"polloi: run {run.id} is a Follow-up, which takes one MESSAGE and nothing else;"
            f" send it with: {_send(run.id)}",
            file=sys.stderr,
        )
        return 2
    return _turn(db, cfg, run, message, transport)


class _Turn(_Terminal):
    """A Follow-up's turn shows no estimate, count or summary; `_turned` says how it ended."""

    def estimate(
        self,
        phase: Literal["run", "report"],
        estimate: Mapping[str, float],
        plan: Sequence[replicates.Part],
    ) -> None:
        pass

    def progress(self, done: int, total: int) -> None:
        pass

    def summary(self, run: runs.Run) -> None:
        pass


def _turn(
    db: sqlite3.Connection,
    cfg: config.Config,
    run: runs.Run,
    message: str,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    """One turn of the Follow-up: the message passes the cap and the budget gate before it is
    stored, then the call. A turn left with no reply by a process that died is asked again."""
    try:
        with runs.hold(cfg.home, run.id):
            try:
                run = runs.pause_if_running(
                    db, run.id, "its process ended without saving", runs.StopCause.PROCESS_ENDED
                )
            except KeyError:
                print(f"polloi: no run {run.id}", file=sys.stderr)
                return 2
            match followup.store(db, cfg, run, message):
                case create.Refused(refusals=refusals):
                    print(f"polloi: {refusals[0].cli(words)}", file=sys.stderr)
                    return 2
                case followup.Stopped(reason=reason):
                    print(f"{reason} · nothing was sent; send it again with: {_send(run.id)}")
                    return EXIT_PAUSED
                case _:
                    pass
            outcome = runner.go(db, cfg, run, transport=transport, terminal=_Turn(db, cfg))
            return _turned(db, cfg, outcome)
    except runs.Held as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2


def _turned(db: sqlite3.Connection, cfg: config.Config, outcome: runner.Outcome) -> int:
    run = outcome.run
    match outcome:
        case runner.Refused(over=over):
            followup_turns.drop_unsent(db, run.id)
            reasons = "; ".join(str(o) for o in over)
            print(f"refused: {reasons} · nothing was sent; send it again with: {_send(run.id)}")
            return EXIT_PAUSED
        case runner.Stopped(reason=reason):
            followup_turns.drop_unsent(db, run.id)
            print(f"{reason} · nothing was sent; send it again with: {_send(run.id)}")
            return EXIT_PAUSED
        case runner.Interrupted(signal=stopped_by, why=why):
            print(f"\nno reply: interrupted by {why} · send it again with: {_send(run.id)}")
            return 128 + stopped_by
        case _:
            pass
    turns = followup_turns.load(db, run.id)
    last, persona = (turns[-1] if turns else None), f"P{run.params['persona']}"
    if last is None or last.reply is None:
        # A dead engine or a full allowance ended the turn, and its note says which.
        print(f"no reply: {run.note} · send it again with: {_send(run.id)}")
        return EXIT_PAUSED
    if isinstance(last.reply, str):
        print(f"{persona}: {last.reply}")
    else:
        print(f"{persona} gave no valid reply: all {ATTEMPTS} replies failed the check")
    if notice := _version_notice(db, run, last):
        print(notice)
    meter = _turns_so_far(db, run, turns)
    engine = ModelRef.parse(run.params["model"]).engine
    if room := budget.left(db, cfg.allowances, engine):
        meter += f" · {room.allowance}: {money(room.left)} of {money(room.limit)} left this month"
    print(f"\n{meter}")
    return 0


def _version_notice(db: sqlite3.Connection, run: runs.Run, turn: followup_turns.Turn) -> str | None:
    was = followup.parent_version(db, run)
    if turn.version is None or was is None or turn.version == was:
        return None
    family = ModelRef.parse(run.params["model"]).family
    return f"{family} replied as version {turn.version}; in the run it was {was}"


def _turns_so_far(
    db: sqlite3.Connection, run: runs.Run, turns: Sequence[followup_turns.Turn]
) -> str:
    (cost,) = db.execute(
        "SELECT COALESCE(SUM(cost), 0) FROM calls WHERE run_id = ?", (run.id,)
    ).fetchone()
    replied = followup_turns.replied(turns)
    return f"{replied} of {followup_turns.MAX_TURNS} turns · {money(cost)} so far"


def _print_followups(db: sqlite3.Connection, run: runs.Run) -> None:
    """The Follow-ups made from a run, under its own summary."""
    made = followup.made_from(db, run.id)
    if not made:
        return
    print("\nFollow-ups")
    for f in made:
        so_far = _turns_so_far(db, f, followup_turns.load(db, f.id))
        replicate = "" if f.params["replicate"] is None else f" · Replicate {f.params['replicate']}"
        print(f"{f.id}  P{f.params['persona']}{replicate} · {so_far} · {f.state}")


def _resolve(
    db: sqlite3.Connection,
    home: Path,
    args: argparse.Namespace,
    transport: httpx2.AsyncBaseTransport | None,
) -> int:
    if args.run is None:
        if args.note is not None:
            print("polloi: --note goes with a run and its outcome", file=sys.stderr)
            return 2
        fetched = forecast.fetch_linked(db, home, date.today(), transport)
        _print_resolved(fetched.lines)
        _overdue(db, home)
        return 2 if any(line.level == "error" for line in fetched.lines) else 0
    result = forecast.resolve(db, home, args.run, args.outcome, args.note, date.today())
    if isinstance(result, forecast.Refused):
        print(f"polloi: {result.refusals[0].cli(words)}", file=sys.stderr)
        return 2
    _print_resolved(result.lines)
    return 2 if result.failed else 0


def _print_resolved(lines: Iterable[forecast.Line]) -> None:
    for line in lines:
        text = line.cli(words)
        match line.level:
            case "result":
                print(text)
            case "warning":
                print(f"polloi: warning: {text}", file=sys.stderr)
            case "error":
                print(f"polloi: {text}", file=sys.stderr)


def _overdue(db: sqlite3.Connection, home: Path) -> None:
    today = date.today()
    overdue = [q for q in forecast.questions(db) if q.overdue(today)]
    if not overdue:
        print("No overdue Forecasts.")
        return
    print("Overdue Forecasts, past their resolves date with no outcome:")
    for q in overdue:
        a = q.first
        print(
            f"{a.run}  resolves {a.resolves}  {a.text}"
            + (f"  ({unfinished_run(db, home, a)})" if a.state != "done" else "")
        )
    print("Record one with: polloi resolve RUN yes|no|void")
    if any(q.first.options for q in overdue):
        print("A Forecast with options takes one: polloi resolve RUN OPTION|void")


def _scorecard(db: sqlite3.Connection, home: Path) -> int:
    text = forecast.render(
        forecast.scorecard(db, date.today()), lambda a: unfinished_run(db, home, a)
    )
    path = home / "scorecard.md"
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as e:
        print(text)
        print(
            f"polloi: cannot write the scorecard to {path} ({e.strerror}); fix that, then run:"
            " polloi scorecard",
            file=sys.stderr,
        )
        return 2
    print(text + f"\nScorecard written to {path}")
    return 0


def _list(db: sqlite3.Connection) -> int:
    all_runs = runs.all_runs(db)
    if not all_runs:
        print("no runs")
        return 0
    costs = runs.costs(db)
    kind = max(map(len, REPORTERS))
    for run in all_runs:
        tail = run.note
        if run.kind == followup_turns.KIND:
            made_from = f"↳ {run.params['parent']} · P{run.params['persona']}"
            tail = " · ".join(filter(None, [made_from, run.note]))
        line = (
            f"{run.id}  {run.kind:<{kind}} {run.state:<16} {run.created_at[:19]}"
            f"  {money(costs.get(run.id, 0.0)):>9}  {tail or ''}"
        )
        print(line.rstrip())
    return 0


def _show(db: sqlite3.Connection, home: Path, run_id: str) -> int:
    try:
        run = runs.load(db, run_id)
    except KeyError:
        print(f"polloi: no run {run_id}", file=sys.stderr)
        return 2
    print(f"run       {run.id}")
    print(f"kind      {run.kind}")
    print(f"state     {run.state}")
    print(f"created   {run.created_at}")
    if run.note:
        print(f"note      {run.note}")
    if run.over_allowance:
        print(f"over      ran past the {run.over_allowance} allowance (--allow-over)")
    if cut := sum(runs.interrupted(db, home, run_id=run.id).values()):
        print(f"pending   {money(cut)} from interrupted calls, booked at their estimate")
    progress = runs.progress(db, home, run)
    stuck = progress.phase in (runs.Phase.STOPPED, runs.Phase.UNKNOWN)
    step = next_step.of(db, home, run) if stuck else None
    for line in _progress_lines(run, progress, step):
        print(line)
    print()
    REPORTERS[run.kind](db, run, True)
    _print_followups(db, run)
    return 0


PHASES: Mapping[runs.Phase, str] = {
    runs.Phase.STARTING: "starting",
    runs.Phase.CALLING: "calling",
    runs.Phase.WAITING_ON_BATCH: "waiting on Claude Batch",
    runs.Phase.WRITING_REPORT: "writing Report",
}


def _phase(run: runs.Run, phase: runs.Phase, step: next_step.Step | None) -> str | None:
    """The words for a run's phase. None for a run that stopped or became unreadable but has
    changed since `step` was asked."""
    match phase, step:
        case runs.Phase.STOPPED, _ if run.kind == followup_turns.KIND:
            return f"no reply: stopped unexpectedly; send again with: {_send(run.id)}"
        case runs.Phase.STOPPED, next_step.Resume():
            return f"stopped unexpectedly; resume it with: {_syntax(run.id, step)}"
        case runs.Phase.UNKNOWN, next_step.CannotTell():
            return f"unknown; {_cannot_tell(run.id, step)}"
        case runs.Phase.STOPPED | runs.Phase.UNKNOWN, _:
            return None
        case _:
            return PHASES[phase]


def _progress_lines(
    run: runs.Run, progress: runs.Progress, step: next_step.Step | None
) -> list[str]:
    lines: list[str] = []
    if progress.phase is not None and (phase := _phase(run, progress.phase, step)):
        lines.append(f"phase     {phase}")
    so_far = " so far" if progress.alive or progress.state != runs.RunState.DONE else ""
    last = f" · last call {ago(progress.last_call)}" if progress.last_call else ""
    unit = progress.unit if progress.total == 1 else f"{progress.unit}s"
    lines.append(
        f"progress  {progress.done:,} / {progress.total:,} {unit} · {money(progress.spent)}"
        f"{so_far}{last}"
    )
    if at := progress.at:
        lines.append(f"track     {at.track} · now in round {at.round} of {at.rounds}")
    if batch := progress.batch:
        sent, calls = datetime.fromisoformat(batch.sent_at), plural(batch.items, "call")
        if batch.sending:
            lines.append(f"batch     sending {calls} since {clock(sent)}, with no reply yet")
        else:
            ends = clock(sent + timedelta(days=1))
            lines.append(f"batch     sent {clock(sent)} · {calls} · Claude ends it by {ends}")
    return lines


def _draw(db: sqlite3.Connection, home: Path, args: argparse.Namespace) -> int:
    given = DrawInput(
        args.name, args.audience, args.records, tuple(args.experts or ()), args.size, args.seed
    )
    drawn = preview(db, home, given)
    if isinstance(drawn, tuple):
        print(f"polloi: {drawn[0].cli(words)}", file=sys.stderr)
        return 2
    if refusal := save(db, drawn):
        print(f"polloi: {refusal.cli(words)}", file=sys.stderr)
        return 2
    panel = drawn.panel
    print(f"Saved {panels.headline(panel)}")
    _print_sample(panel)
    for notice in drawn.notices:
        match notice:
            case Weighted(why):
                print(f"weight   {why}")
            case Imputed(names):
                print(f"Imputed, as the Audience file does not list them: {', '.join(names)}")
            case Rescaled(sums):
                rescaled = ", ".join(f"{n} (sum {t:g})" for n, t in sums)
                print(f"Shares rescaled to 100%, as they do not sum to 100: {rescaled}")
            case Short(unit, have, asked):
                noun = "records" if unit == "records" else "Expert folders"
                print(
                    f"{have} {noun}, so the Panel has {len(panel.cards)} Personas, not {asked}."
                    " No Personas were made up."
                )
    print()
    _print_spreads(panel)
    return 0


def _print_spreads(panel: Panel) -> None:
    match spreads.of(panel):
        case spreads.Experts(experts):
            print(f"{'expert':<24} {'skill version':<22} {'core attributes':<16} folder")
            for e in experts:
                core = "set" if e.core else "blank"
                print(f"{e.name:<24} {e.version:<22} {core:<16} {e.folder}")
        case spreads.Spreads(attributes, transcripts, longest):
            print(f"{'attribute':<16} {'value':<24} {'count':>6} {'share':>7} {'listed':>7}")
            for a in attributes:
                for i, v in enumerate(a.values):
                    name = _cell(a.name, 16) if i == 0 else ""
                    value = _cell(v.value, 24)
                    share = f"{v.share:.1f}%"
                    want = "" if v.listed is None else f"{v.listed:.1f}%"
                    print(f"{name:<16} {value:<24} {v.count:>6} {share:>7} {want:>7}")
                if a.others:
                    print(f"{'':<16} {f'({a.others} other values)':<24} {a.others_count:>6}")
            if transcripts:
                print(f"\n{transcripts} transcripts · longest {longest:,} characters after cutting")


def _cell(text: str, width: int) -> str:
    """`text` on one line, cut to `width` characters with … where it was cut."""
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def _card_line(card: PersonaCard[Material], core: Sequence[str]) -> str:
    def show(name: str, attr: Attr | None) -> str:
        if attr is None:
            return f"{name} -"
        mark = MARKS[attr.provenance]
        raw = f" ({attr.raw})" if attr.raw != attr.value else ""
        return f"{name} {attr.value}{mark}{raw}"

    parts: list[str] = []
    match card.material:
        case ExpertDocs(name=name, version=version):
            parts.append(f"{name} · version {version}")
        case Transcript(file=file, text=text):
            parts.append(f"transcript {file} ({len(text):,} characters)")
        case None:
            pass
    if card.core:
        parts += [show(name, card.core.get(name)) for name in core]
    else:
        parts.append("core blank")
    parts.append(show("activity", card.activity))
    parts += [show(name, attr) for name, attr in card.extra.items()]
    return f"#{card.persona:<4} " + " · ".join(parts)


def _show_panel(db: sqlite3.Connection, name: str, cards: bool) -> int:
    try:
        panel = panels.load(db, name)
    except KeyError:
        print(f"polloi: no Panel {name}", file=sys.stderr)
        return 2
    print(panels.headline(panel))
    _print_sample(panel)
    print()
    _print_spreads(panel)
    if cards:
        print()
        core = spreads.carried(panel)
        for card in panel.cards:
            print(_card_line(card, core))
        print("* imputed · + derived · unmarked values are observed")
    return 0


def _print_sample(panel: Panel) -> None:
    block = spreads.sample(panel)
    if block is None:
        return
    sample, size = block.sample, block.size
    doi = f"doi:{sample.doi}" if sample.doi else "no DOI"
    print(f"{sample.title} ({doi}) · weight {sample.weight} · {size} of {sample.rows:,} rows")
    print(
        f"version {sample.version} · country {', '.join(sample.countries)}"
        f" · filters {'; '.join(sample.filters) or 'none'} · file {sample.file}"
    )
    print("imputed  " + ", ".join(f"{name} {k} of {size}" for name, k in block.imputed))
    if block.blank:
        print(
            "blank    "
            + ", ".join(f"{name} {k} of {size}" for name, k in block.blank)
            + " · refused, not answered, or not asked"
        )
    if block.oversized:
        print(
            f"warning: {size} Personas is {100 * size / sample.rows:.1f}% of the rows that match;"
            " above about 25%, the Panel stands for this survey sample more than for the"
            " population"
        )


def _get_data(db: sqlite3.Connection, home: Path, args: argparse.Namespace) -> int:
    data = DATASETS[args.dataset]
    started = time.monotonic()
    try:
        if args.action == "fetch":
            print(f"Downloading {data.title} from {data.get}", flush=True)
            rows = fetch(db, home, data)
        else:
            rows = import_files(db, home, data, args.files)
    except (OSError, ValueError, HTTPException) as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"\npolloi: stopped by Ctrl-C; the cached {data.title} is unchanged", file=sys.stderr)
        return 128 + signal.SIGINT
    cached = cache_file(home, data)
    print(
        f"Cached {data.title} · {rows:,} rows · {cached.stat().st_size / 1e6:.1f} MB trimmed"
        f" · {time.monotonic() - started:.1f}s · {cached}"
    )
    if data.rows is not None and rows != data.rows:
        print(
            f"warning: {' + '.join(f.name for f in args.files)} has {rows:,} rows, but"
            f" {data.title} {data.version}"
            f" has {data.rows:,}; check that the file is whole and of this version",
            file=sys.stderr,
        )
    print(f"Licence {data.licence}. Cite: {data.citation}")
    return 0


def _list_panels(db: sqlite3.Connection) -> int:
    listings = panels.all_panels(db)
    if not listings:
        print("no Panels")
        return 0
    for p in listings:
        print(
            f"{p.name:<20} {plural(p.size, 'Persona'):>14}  {label(p.source):<40} seed {p.seed:<11}"
            f" {p.created_at[:19]}"
        )
    return 0
