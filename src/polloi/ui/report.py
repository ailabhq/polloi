"""A run's page: its Report rebuilt from the store and rendered from Markdown, with each chart
in the place its data names, the Seed the run used, and a
Follow-up's conversation."""

import re
import sqlite3
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML
from markdown_it.rules_core import StateCore
from markdown_it.token import Token
from markdown_it.utils import EnvType, OptionsDict
from markupsafe import Markup

from polloi import followup, followup_turns, next_step, runs
from polloi.budget import money
from polloi.create import Refused
from polloi.engines import ATTEMPTS, ModelRef
from polloi.panels.audience import draft_result, drafted_file
from polloi.report import diffusion_report, header, poll_report
from polloi.report.charts import Chart, Follows, Replaces, Top
from polloi.report.prose import NoReport
from polloi.runs import Run, RunState, StopCause
from polloi.seed import Seed, parse_seed
from polloi.sim import readout
from polloi.sim.simulate import Simulation
from polloi.ui import files
from polloi.ui.start import Offer, offer, syntax


def _aligned(
    renderer: RendererHTML,
    tokens: Sequence[Token],
    idx: int,
    options: OptionsDict,
    env: EnvType,
) -> str:
    """A right-aligned table cell, such as the scorecard's numbers, with the stylesheet's `num`
    class in place of the inline style markdown-it gives it, which the CSP blocks."""
    token = tokens[idx]
    if token.attrs.pop("style", None) == "text-align:right":
        token.attrSet("class", "num")
    return renderer.renderToken(tokens, idx, options, env)


PERSONA = re.compile(r"P(\d+)(?= · |$)")
"""A Persona number as an attribution or an Expert's heading opens with it."""
REPLICATE = re.compile(r" · Replicate (\d+)$")
"""Where a Diffusion quote's attribution names the Replicate it was said in."""


def follow_up(run_id: str, persona: int, replicate: int | None = None) -> str:
    """The page that starts a Follow-up of the Persona."""
    where = "" if replicate is None else f"&replicate={replicate}"
    return f"/runs/{run_id}/followup?persona=P{persona}{where}"


def _personas(state: StateCore) -> None:
    """Link the Persona number that opens each attribution, a paragraph that is all emphasis,
    and each Expert's heading, to following that Persona up; the words stay as they were. The
    Report escapes a Persona's own text, so none of it can open either."""
    run_id = state.env.get("followed")
    if run_id is None:
        return
    for opener, inline in zip(state.tokens, state.tokens[1:], strict=False):
        kids = inline.children or []
        kinds = [k.type for k in kids]
        if opener.type == "paragraph_open":
            if kinds.count("em_open") != 1 or kinds[0] != "em_open" or kinds[-1] != "em_close":
                continue
            at = 1
        elif opener.type == "heading_open" and opener.tag == "h2" and kids:
            at = 0
        else:
            continue
        first = kids[at]
        number = PERSONA.match(first.content) if first.type == "text" else None
        if number is None:
            continue
        said = "".join(" " if k.type == "softbreak" else k.content for k in kids)
        replicate = REPLICATE.search(said)
        href = follow_up(run_id, int(number[1]), int(replicate[1]) if replicate else None)
        kids[at : at + 1] = [
            Token("link_open", "a", 1, attrs={"href": href}),
            Token("text", "", 0, content=number[0]),
            Token("link_close", "a", -1),
            Token("text", "", 0, content=first.content[number.end() :]),
        ]


MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")
for cell in ("th_open", "td_open"):
    MARKDOWN.add_render_rule(cell, _aligned)
MARKDOWN.core.ruler.push("personas", _personas)

REPORTS = {
    "poll": (poll_report.render, poll_report.charts),
    "simulation": (diffusion_report.render, diffusion_report.charts),
}


@dataclass(frozen=True)
class Unreadable:
    """A file or folder polloi ui cannot read, so the page says so instead of guessing."""

    error: OSError

    def __str__(self) -> str:
        return f"polloi ui cannot read {self.error.filename}: {self.error.strerror}"


@dataclass(frozen=True)
class Figure:
    """A chart in the Report's flow. `text` is the Report's own lines it stands for, folded
    under "as text"; a top chart's lines stay folded where they were, with no chart there."""

    chart: Chart | None
    text: Markup | None


Block = Markup | Figure


@dataclass(frozen=True)
class Reported:
    top: tuple[Chart, ...]
    blocks: tuple[Block, ...]
    kind: ClassVar[str] = "reported"


@dataclass(frozen=True)
class Unreported:
    why: str
    top: tuple[Chart, ...]
    readout: tuple[str, ...]
    """A Simulation's verdict lines, which need no Report."""
    kind: ClassVar[str] = "unreported"


@dataclass(frozen=True)
class Unfinished:
    live: bool | Unreadable
    """Whether a process still holds the run, or why polloi ui cannot tell."""
    finish: str | None
    """The command that finishes the run, or None while a process holds it."""
    kind: ClassVar[str] = "unfinished"


@dataclass(frozen=True)
class Checked:
    rows: tuple[tuple[str, ...], ...]
    """As `polloi runs show` prints them: model, version, ok, p50, tokens, cost."""
    summary: str
    kind: ClassVar[str] = "check"


@dataclass(frozen=True)
class Drafted:
    sentence: str
    file: Path | None
    text: str | None
    """None when the model gave no valid Audience."""
    kind: ClassVar[str] = "draft"
    attempts: ClassVar[int] = ATTEMPTS


@dataclass(frozen=True)
class Conversation:
    """A Follow-up: whom it questions in which run, what that Persona knows, and its turns."""

    parent: str
    persona: int
    replicate: int | None
    model: ModelRef
    who: str | None
    """The Persona's who line in the parent run; None when that run cannot say it, as when its
    Panel is gone."""
    record: str
    framing: str
    turns: tuple[followup_turns.Turn, ...]
    was: str | None
    """The model version the Persona answered with in the parent run."""
    kind: ClassVar[str] = "followup"
    cap: ClassVar[int] = followup_turns.MAX_TURNS
    attempts: ClassVar[int] = ATTEMPTS

    @property
    def replied(self) -> int:
        return followup_turns.replied(self.turns)

    def changed(self, turn: followup_turns.Turn) -> str | None:
        """The notice on a turn whose model version differs from the parent run's."""
        if turn.version is None or self.was is None or turn.version == self.was:
            return None
        return (
            f"{self.model.family} replied as version {turn.version}; in the run it was {self.was}"
        )


Body = Reported | Unreported | Unfinished | Checked | Drafted | Conversation


@dataclass(frozen=True)
class Replying:
    """A turn's polloi holds the Follow-up, or is still getting to it."""

    kind: ClassVar[str] = "replying"


@dataclass(frozen=True)
class Unanswered:
    """The last turn has no reply and nothing is asking it; Send again asks it again."""

    turn: followup_turns.Turn
    why: str
    kind: ClassVar[str] = "unanswered"


@dataclass(frozen=True)
class Capped:
    kind: ClassVar[str] = "capped"


@dataclass(frozen=True)
class Composing:
    text: str
    """What the box holds: the message the last Send could not store, or nothing."""
    kind: ClassVar[str] = "composing"


Box = Replying | Unanswered | Capped | Composing
"""What a Follow-up's page offers below its turns."""


def box(
    talk: Conversation, run: Run, step: next_step.Step, starting: bool, back: str | None
) -> Box:
    """The box a Follow-up's Next step gives its page. `back` is the message the last Send did
    not get stored, which the box holds again."""
    if starting or isinstance(step, next_step.Wait):
        return Replying()
    if isinstance(step, next_step.CannotTell):
        step = step.otherwise
    match step:
        case next_step.SendAgain() if talk.turns:
            # The Stop cause says the turn ended with a reason; the note only words it.
            why = run.note if run.stop_cause is not StopCause.NONE and run.note else None
            return Unanswered(talk.turns[-1], why or "stopped unexpectedly")
        case next_step.Nothing(why="turn cap"):
            return Capped()
        case _:
            return Composing(back or "")


@dataclass(frozen=True)
class ReportFile:
    path: Path
    written: bool | Unreadable
    """Whether the file is there, or why polloi ui cannot tell."""
    writes: str | None
    """The command that writes it, when `polloi report` would."""


@dataclass(frozen=True)
class SeedAsRun:
    seed: Seed
    """The Seed as the run stored it, which no later edit changes."""
    file: Path | None
    """Its file in $POLLOI_HOME/seeds/, while that file exists or polloi ui cannot tell."""
    edited: bool | Unreadable
    """Whether the file no longer says what the run used, or why polloi ui cannot tell."""

    @property
    def href(self) -> str | None:
        """The file's page in polloi ui, when its name is one that page opens."""
        if self.file is None or not files.named(self.file.name):
            return None
        return files.FOLDERS["seeds"].href(self.file.name)


@dataclass(frozen=True)
class FollowedUp:
    """A Follow-up made from the run, as the run's page lists it."""

    run: Run
    replied: int
    cost: float
    last: str | None
    """Its last message."""
    cap: ClassVar[int] = followup_turns.MAX_TURNS


@dataclass(frozen=True)
class Page:
    run: Run
    report_file: ReportFile | None
    seed: SeedAsRun | None
    body: Body
    followups: tuple[FollowedUp, ...]
    followable: bool
    """Someone in the run can be followed up."""


def page(db: sqlite3.Connection, home: Path, run: Run, step: next_step.Step) -> Page:
    body = _body(db, home, run, step)
    report_file = None
    followups: tuple[FollowedUp, ...] = ()
    followable = False
    if run.kind in REPORTS:
        path = home / "reports" / f"{run.id}.md"
        report_file = ReportFile(path, _is_file(path), _writes(run, step, body))
        followups = _followups(db, run)
        found = followup.qualifiers(db, home, run.id) if run.state == RunState.DONE else []
        followable = isinstance(found, list) and bool(found)
    return Page(run, report_file, _seed(home, run), body, followups, followable)


def _followups(db: sqlite3.Connection, run: Run) -> tuple[FollowedUp, ...]:
    made = followup.made_from(db, run.id)
    costs = runs.costs(db) if made else {}
    rows: list[FollowedUp] = []
    for f in made:
        turns = followup_turns.load(db, f.id)
        last = turns[-1].message if turns else None
        rows.append(FollowedUp(f, followup_turns.replied(turns), costs.get(f.id, 0.0), last))
    return tuple(rows)


def _regular(path: Path) -> bool:
    """Whether `path` is a file, raising OSError when a folder on the way cannot be read:
    from Python 3.14, `Path.is_file` answers False there instead."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _is_file(path: Path) -> bool | Unreadable:
    try:
        return _regular(path)
    except OSError as e:
        return Unreadable(e)


def _unfinished(run: Run, step: next_step.Step) -> Unfinished:
    live: bool | Unreadable = isinstance(step, next_step.Wait)
    if isinstance(step, next_step.CannotTell):
        live, step = Unreadable(step.error), step.otherwise
    then = offer(step)
    return Unfinished(live, syntax(run.id, then) if then else None)


def _owed(run: Run, step: next_step.Step) -> str | None:
    """The command that writes the Report `run` owes, when its Next step is to write it."""
    if isinstance(step, next_step.CannotTell):
        step = step.otherwise
    then = offer(step)
    return syntax(run.id, then) if then and then.button == "report" else None


def _writes(run: Run, step: next_step.Step, body: Body) -> str | None:
    """The command that writes the run's Report file: the one its Next step gives, or else the
    plain one for a Report that renders from what is stored and only lacks its file."""
    if owed := _owed(run, step):
        return owed
    return syntax(run.id, Offer("report", False)) if isinstance(body, Reported) else None


def _body(db: sqlite3.Connection, home: Path, run: Run, step: next_step.Step) -> Body:
    if run.kind == followup_turns.KIND:
        return _conversation(db, home, run)
    if run.state != RunState.DONE:
        return _unfinished(run, step)
    if run.kind == "check":
        return _checked(db, run)
    if run.kind == "draft":
        return _drafted(db, run)
    render, charts = REPORTS[run.kind]
    drawn = charts(db, run)
    top = tuple(c for c in drawn if isinstance(c.attach, Top))
    try:
        text = render(db, run)
    except NoReport as e:
        if run.kind != "simulation":
            return Unreported(str(e), top, ())
        # A Simulation's Report fails only for want of a Report model, which polloi report supplies.
        why = f"run {run.id} ran before polloi wrote Diffusion Reports"
        if writes := _owed(run, step):
            why += f"; {writes} writes one with today's Report model"
        return Unreported(why, top, tuple(readout.lines(readout.load(db, run))))
    _, body = header.load(text)
    return Reported(top, _placed(body.split("\n"), drawn, run.id))


def _placed(
    lines: Sequence[str], charts: Sequence[Chart], run_id: str | None = None
) -> tuple[Block, ...]:
    """The Report body as Markdown blocks with each chart where its data puts it: in place of
    the lines it replaces, after the lines it follows, and a top chart's lines folded where
    they stood. A chart whose lines the body lacks is left out, and its text stays. With
    `run_id`, each Persona number in an attribution links to following it up in that run."""
    spans = sorted(
        ((span, c) for c in charts if (span := _span(lines, c)) is not None),
        key=lambda found: found[0],
    )
    blocks: list[Block] = []
    at = 0
    for (start, end), chart in spans:
        if isinstance(chart.attach, Follows):
            blocks += [_markdown(lines[at:end], run_id), Figure(chart, None)]
            at = max(at, end)
        elif start >= at:
            drawn = None if isinstance(chart.attach, Top) else chart
            shown = _markdown(lines[start:end], run_id)
            blocks += [_markdown(lines[at:start], run_id), Figure(drawn, shown)]
            at = end
    blocks.append(_markdown(lines[at:], run_id))
    return tuple(b for b in blocks if b)


def _span(lines: Sequence[str], chart: Chart) -> tuple[int, int] | None:
    """Where the chart's lines sit, by the rule in `charts.Replaces`: the first run of them
    after the one line equal to `under`, or after the body's start."""
    want = list(chart.attach.lines)
    if not want:
        return None
    first = 0
    if isinstance(chart.attach, Replaces) and chart.attach.under:
        if chart.attach.under not in lines:
            return None
        first = lines.index(chart.attach.under)
    n = len(want)
    return next(
        ((i, i + n) for i in range(first, len(lines) - n + 1) if list(lines[i : i + n]) == want),
        None,
    )


def _markdown(lines: Sequence[str], run_id: str | None = None) -> Markup:
    text = "\n".join(lines)
    env = {} if run_id is None else {"followed": run_id}
    return Markup(MARKDOWN.render(text, env)) if text.strip() else Markup()


def _conversation(db: sqlite3.Connection, home: Path, run: Run) -> Conversation:
    """What the Persona knows comes from the Follow-up's own params, fixed when it was made."""
    params, context = run.params, run.params["context"]
    try:
        known = followup.knows(db, home, params["parent"], params["persona"], params["replicate"])
    except KeyError:
        known = None
    return Conversation(
        params["parent"],
        params["persona"],
        params["replicate"],
        ModelRef.parse(params["model"]),
        None if known is None or isinstance(known, Refused) else known.of.who,
        context["record"],
        context["framing"],
        tuple(followup_turns.load(db, run.id)),
        followup.parent_version(db, run),
    )


def _checked(db: sqlite3.Connection, run: Run) -> Checked:
    reports = runs.check_report(db, run)
    rows: list[tuple[str, ...]] = []
    for r in reports:
        match list(r.versions):
            case []:
                version = "-"
            case [only]:
                version = only
            case several:
                version = f"changed mid-run ({len(several)} versions)"
        rows.append(
            (
                r.model,
                version,
                f"{r.ok}/{r.items}",
                f"{r.p50:.2f}s" if r.p50 is not None else "-",
                f"{r.tokens_in}/{r.tokens_out}{'+?' if r.tokens_unknown else ''}",
                money(r.cost),
            )
        )
    healthy = sum(r.ok == r.items for r in reports)
    total = sum(r.cost for r in reports)
    return Checked(tuple(rows), f"{healthy} of {len(reports)} models ok · {money(total)}")


def _drafted(db: sqlite3.Connection, run: Run) -> Drafted:
    result = draft_result(db, run)
    if not isinstance(result, str):
        return Drafted(run.params["sentence"], None, None)
    written = drafted_file(run, result) or Path(run.params["out"])
    return Drafted(run.params["sentence"], written, result)


def _seed(home: Path, run: Run) -> SeedAsRun | None:
    """The Seed as the run stored it, and whether its file in $POLLOI_HOME/seeds/ still says the
    same in the parts the run used."""
    match run.kind:
        case "poll":
            used = Seed(run.params["text"], run.params["situation"])
        case "simulation":
            sim = Simulation.from_params(run.params)
            used = Seed(None, sim.situation, sim.stance_question, sim.events)
        case _:
            return None
    name = run.params.get("seed_file")
    path = home / "seeds" / name if isinstance(name, str) and Path(name).name == name else None
    try:
        if path is None or not _regular(path):
            return SeedAsRun(used, None, False)
        now = parse_seed(path.read_text(encoding="utf-8"), str(path))
    except OSError as e:
        return SeedAsRun(used, path, Unreadable(e))
    except ValueError:
        return SeedAsRun(used, path, True)
    if run.kind == "poll":
        now = Seed(now.question, now.text)
    else:
        now = Seed(None, now.text, now.stance_question, now.events)
    return SeedAsRun(used, path, now != used)
