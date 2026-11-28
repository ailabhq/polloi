"""An Experts Panel's Poll beside an Audience Panel's Poll of the same Seed and options: one
Report that code writes alone, from the two stored runs, with no model call."""

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polloi import panels, poll
from polloi.panels.cards import ExpertsPanel, Panel, RecordsPanel
from polloi.report import header
from polloi.report.guard import PanelInput
from polloi.report.markdown import inline, quote
from polloi.report.poll_report import (
    callout,
    expert_docs,
    expert_lines,
    found,
    gaps,
    panel_gaps,
    report_input,
    stance_lines,
    write_report,
)

if TYPE_CHECKING:
    from polloi.runs import Run

KIND = "experts-vs-public"
NOTE = (
    "Experts and Voices are quoted for their reasons. They are not a sample, so they are never"
    " counted."
)
NONE_PICKED = "_No Expert picked this._"


@dataclass(frozen=True)
class Side:
    run: "Run"
    spec: poll.Poll
    panel: Panel
    stored: tuple[poll.Stored, ...]


class Unpaired(Exception):
    """Why two Polls cannot be compared; the CLI prints it and exits 2."""


def _side(db: sqlite3.Connection, run: "Run") -> Side:
    spec = poll.Poll.from_params(run.params)
    return Side(run, spec, panels.load(db, spec.panel), tuple(poll.load_asks(db, run.id)))


def _quoted(options: Sequence[str]) -> str:
    return ", ".join(f'"{o}"' for o in options)


def _options(side: Side) -> tuple[str, ...]:
    assert isinstance(side.spec.question, poll.OneIdea)
    return side.spec.question.options


def pair(db: sqlite3.Connection, first: "Run", second: "Run") -> tuple[Side, Side]:
    """(experts, public) in that order whatever order the runs were given; raises Unpaired."""
    a, b = _side(db, first), _side(db, second)
    on_experts = [s for s in (a, b) if isinstance(s.panel, ExpertsPanel)]
    if len(on_experts) == 2:
        raise Unpaired(
            f"runs {a.run.id} and {b.run.id} are both on Experts Panels; compare sets one"
            " Experts Panel's Poll beside one Audience Panel's Poll"
        )
    if not on_experts:
        raise Unpaired(
            f"neither run {a.run.id} nor run {b.run.id} is on an Experts Panel; compare sets one"
            " Experts Panel's Poll beside one Audience Panel's Poll"
        )
    experts = on_experts[0]
    public = b if experts is a else a
    if isinstance(public.panel, RecordsPanel):
        raise Unpaired(
            f"run {public.run.id} is on a Records Panel; Experts are compared only with an"
            " Audience Panel's Poll"
        )
    for side in (experts, public):
        if not isinstance(side.spec.question, poll.OneIdea):
            raise Unpaired(
                f"run {side.run.id} is not a Reaction test; only Reaction tests are compared"
            )
    if experts.spec.text != public.spec.text:
        raise Unpaired(
            f"runs {experts.run.id} and {public.run.id} ask different questions:"
            f' "{experts.spec.text}" and "{public.spec.text}"'
        )
    if experts.spec.situation != public.spec.situation:
        raise Unpaired(
            f"runs {experts.run.id} and {public.run.id} have different Seed texts; compare needs"
            " the same Seed"
        )
    ours, theirs = _options(experts), _options(public)
    if set(ours) != set(theirs):
        only = [
            f"only run {side.run.id} has {_quoted([o for o in has if o not in lacks])}"
            for side, has, lacks in ((experts, ours, theirs), (public, theirs, ours))
            if set(has) - set(lacks)
        ]
        raise Unpaired(
            f"runs {experts.run.id} and {public.run.id} have different options: {'; '.join(only)}"
        )
    for side in (experts, public):
        if "report_model" not in side.run.params:
            raise Unpaired(
                f"run {side.run.id} finished before polloi wrote Reports, so it cannot be compared"
            )
    options = set(_options(public))
    for s in experts.stored:
        answer = poll._valid(s.answer)
        if answer is not None and answer["stance"] not in options:
            raise Unpaired(
                f"in run {experts.run.id}, {expert_docs(experts.panel, s).name} picked"
                f' "{answer["stance"]}", which is not one of the options: the run is from before'
                " Experts picked an option, so poll the Experts again"
            )
    return experts, public


def _cell(text: str) -> str:
    return inline(text).replace("|", "\\|")


def _picks(experts: Side) -> dict[str, list[poll.Stored]]:
    picked: dict[str, list[poll.Stored]] = {}
    for s in experts.stored:
        answer = poll._valid(s.answer)
        if answer is not None:
            picked.setdefault(answer["stance"], []).append(s)
    return picked


def _table(
    options: Sequence[str],
    result: poll.SplitResult,
    experts: Side,
    picks: Mapping[str, Sequence[poll.Stored]],
) -> list[str]:
    rows = ["| Option | The public | Experts |", "| --- | --- | --- |"]
    for option in options:
        share = "no valid Estimate" if result.split is None else poll._percent(result.split[option])
        names = [expert_docs(experts.panel, s).name for s in picks.get(option, [])]
        rows.append(f"| {_cell(option)} | {share} | {_cell(', '.join(names)) if names else '—'} |")
    return [*rows, ""]


def render(
    experts: Side,
    public: Side,
    experts_header: Mapping[str, Any],
    public_header: Mapping[str, Any],
) -> str:
    """The comparison Report from the two stored runs alone, so a rebuild writes the same file.
    Each option leads, in the public question's order: its share, its Experts, its Voices."""
    options = _options(public)
    result = poll.result(public.spec, public.stored)
    assert isinstance(result, poll.SplitResult)
    given = report_input(public.spec, public.panel, public.stored)
    assert isinstance(given, PanelInput)
    picks = _picks(experts)
    out = [f"# {inline(public.spec.text)}", ""]
    out += _table(options, result, experts, picks)
    worked_out = poll._counted("mean", result.families)
    out += [f"_{inline(f"The public's shares are the {worked_out}. {NOTE}")}_", ""]
    flag = callout(result)
    if flag:
        out += [*quote(flag), ""]
    for option in options:
        out += [f"## {inline(option)}", "", "### Experts", ""]
        for s in picks.get(option, []):
            docs = expert_docs(experts.panel, s)
            heading = f"#### P{s.ask.persona} · {inline(docs.name)} (simulated)"
            answer = poll._valid(s.answer)
            assert answer is not None
            out += expert_lines(heading, docs, s, answer)
        if option not in picks:
            out += [NONE_PICKED, ""]
        out += [
            "### The public's Voices",
            "",
            *stance_lines(option, given, None, found(public.spec, public.stored, given, option)),
        ]
    missing = [
        f"{expert_docs(experts.panel, s).name} gave no valid answer."
        for s in experts.stored
        if poll._valid(s.answer) is None
    ]
    body = out + gaps([*missing, *panel_gaps(result, public.stored)])
    fields = {
        "kind": KIND,
        "question": public.spec.text,
        "options": list(options),
        "experts": dict(experts_header),
        "public": dict(public_header),
    }
    return header.dump(fields, "\n" + "\n".join(body).rstrip("\n") + "\n")


def write(db: sqlite3.Connection, first: "Run", second: "Run", home: Path) -> Path:
    """The comparison Report at $POLLOI_HOME/reports/<experts id>-vs-<public id>.md; raises
    Unpaired, or Unwritable when the file cannot be written."""
    experts, public = pair(db, first, second)
    text = render(
        experts,
        public,
        header.build(db, experts.run).fields(),
        header.build(db, public.run).fields(),
    )
    path = home / "reports" / f"{experts.run.id}-vs-{public.run.id}.md"
    return write_report(path, text, f"polloi compare {experts.run.id} {public.run.id}")
