import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import yaml

from polloi import forecast, panels, poll
from polloi.anchors import Anchor
from polloi.panels.cards import ExpertsPanel, label
from polloi.panels.persona import card_of
from polloi.report import judge
from polloi.seed import Event
from polloi.sim.persona_turn import WINDOW

if TYPE_CHECKING:
    from polloi.runs import Run
    from polloi.sim.readout import Readout

FRONT = re.compile(r"\A---\n(.*?\n)---\n", re.DOTALL)
FLAG = "families_disagree"
DIFFUSION_FLAG = "family_disagreement"
FALLBACK_FLAG = "feed_fallbacks"
STANCE_SCALE = "0 = strongly against, 10 = strongly for"


@dataclass(frozen=True)
class Spend:
    """Every attempt a run made, paid or failed, as the `calls` table holds it."""

    calls: int
    tokens_in: int
    tokens_out: int
    cost: float
    model_versions: tuple[str, ...]
    """The exact model versions called, in order of first use."""

    @classmethod
    def of(cls, db: sqlite3.Connection, run_id: str) -> "Spend":
        rows = db.execute(
            "SELECT model_version, tokens_in, tokens_out, cost FROM calls WHERE run_id = ?"
            " ORDER BY id",
            (run_id,),
        ).fetchall()
        return cls(
            len(rows),
            sum(r["tokens_in"] or 0 for r in rows),
            sum(r["tokens_out"] or 0 for r in rows),
            round(sum(r["cost"] for r in rows), 6),
            tuple(dict.fromkeys(r["model_version"] for r in rows)),
        )


@dataclass(frozen=True)
class ForecastFields:
    question_date: str
    resolves: str
    options: tuple[str, ...]
    """Empty for a yes/no Forecast."""
    ordered: bool
    reference: forecast.Reference | forecast.SharesReference | None
    source: forecast.ResolutionSource | None
    resolution: forecast.Resolution | None
    brier: float | None
    """The Panel's view's score, never the Reference's, written as `brier`, or `rps` for ranges;
    None until resolved, when void, or with no valid Estimate."""

    def fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"question_date": self.question_date, "resolves": self.resolves}
        if self.options:
            fields |= {"options": list(self.options), "ordered": self.ordered}
        match self.reference:
            case forecast.Reference(p=p, source=source):
                fields |= {"reference": p, "reference_source": source}
            case forecast.SharesReference(shares=shares, source=source):
                fields |= {"reference": [round(s, 4) for s in shares], "reference_source": source}
            case None:
                pass
        if self.resolution is None:
            return fields | {"outcome": None}
        score = "rps" if self.ordered else "brier"
        return fields | {
            "outcome": str(self.resolution.outcome),
            "resolved_on": self.resolution.recorded_on,
            "outcome_note": self.resolution.note,
            score: None if self.brier is None else round(self.brier, 4),
        }


@dataclass(frozen=True)
class PollFields:
    question: str
    experts: Mapping[str, str] | None
    """Each asked Expert's skill version, for an Experts Panel only."""
    anchors: tuple[Anchor, ...]
    estimates_ok: str | None
    voices_ok: str | None
    """Voices answered, or Experts for an Experts Panel; None when none were asked."""
    forecast: ForecastFields | None


@dataclass(frozen=True)
class DiffusionFields:
    stance_question: str
    personas: int
    rounds: int
    replicates: int
    events: tuple[Event, ...]
    controls: int
    solos: int
    stances_ok: str


@dataclass(frozen=True)
class Header:
    run: str
    kind: str
    panel: str
    source: str
    random_seed: int
    persona_models: tuple[str, ...]
    report_model: str
    judge: tuple[str, str] | None
    """The judge's model and exact version, from its last call; None when no judge was called."""
    spend: Spend
    flag: str | list[str] | None
    """A Poll's flag, or each check a Diffusion Report failed; None when none did."""
    of: PollFields | DiffusionFields

    def fields(self) -> dict[str, Any]:
        match self.of:
            case PollFields():
                asked: dict[str, Any] = {"question": self.of.question}
                if self.of.forecast and (source := self.of.forecast.source):
                    asked |= {"resolution_source": source.url, "market_title": source.title}
                counted: dict[str, Any] = {
                    "estimates_ok": self.of.estimates_ok,
                    "voices_ok": self.of.voices_ok,
                }
            case DiffusionFields():
                asked = {"stance_question": self.of.stance_question, "stance_scale": STANCE_SCALE}
                counted = {
                    "personas": self.of.personas,
                    "rounds": self.of.rounds,
                    "replicates": self.of.replicates,
                    "events": [
                        {"label": e.label, "round": e.round, "source": e.source}
                        for e in self.of.events
                    ],
                    "controls": self.of.controls,
                    **({"solos": self.of.solos} if self.of.solos else {}),
                    "memory_window": WINDOW,
                    "stances_ok": self.of.stances_ok,
                }
        fields: dict[str, Any] = {
            "run": self.run,
            "kind": self.kind,
            **asked,
            "panel": self.panel,
            "source": self.source,
        }
        if isinstance(self.of, PollFields) and self.of.anchors:
            fields["anchors"] = [
                {"question": a.question, "source": a.source, "population": a.population}
                for a in self.of.anchors
            ]
        if isinstance(self.of, PollFields) and self.of.experts is not None:
            fields["experts"] = dict(self.of.experts)
        fields |= {
            "random_seed": self.random_seed,
            "persona_models": list(self.persona_models),
            "model_versions": list(self.spend.model_versions),
            "report_model": self.report_model,
            "judge_model": self.judge[0] if self.judge else None,
            "judge_model_version": self.judge[1] if self.judge else None,
            "calls": self.spend.calls,
            "tokens_in": self.spend.tokens_in,
            "tokens_out": self.spend.tokens_out,
            "cost_usd": self.spend.cost,
            **counted,
            "flag": self.flag,
        }
        if isinstance(self.of, PollFields) and self.of.forecast:
            fields |= self.of.forecast.fields()
        return fields


def answered(stored: Sequence[poll.Stored]) -> str | None:
    if not stored:
        return None
    ok = sum(poll._valid(s.answer) is not None for s in stored)
    return f"{ok} of {len(stored)}"


def _judge(db: sqlite3.Connection, run_id: str) -> tuple[str, str] | None:
    row = db.execute(
        "SELECT model, model_version FROM calls WHERE run_id = ? AND item IN (?, ?)"
        " ORDER BY id DESC LIMIT 1",
        (run_id, judge.ITEM, judge.AGAIN),
    ).fetchone()
    return (row["model"], row["model_version"]) if row else None


def build(db: sqlite3.Connection, run: "Run") -> Header:
    spec = poll.Poll.from_params(run.params)
    panel = panels.load(db, spec.panel)
    stored = poll.load_asks(db, run.id)
    estimates = [s for s in stored if s.ask.kind is poll.ESTIMATE]
    others = [s for s in stored if s.ask.kind is not poll.ESTIMATE]
    experts: dict[str, str] | None = None
    if isinstance(panel, ExpertsPanel):
        experts = {}
        for s in others:
            docs = card_of(panel, s.ask.persona).material
            experts[docs.name] = docs.version
    result = poll.result(spec, stored) if estimates else None
    question = spec.question
    return Header(
        run=run.id,
        kind=poll.question_json(question)["kind"],
        panel=panel.name,
        source=label(panel.source),
        random_seed=spec.seed,
        persona_models=tuple(str(m) for m in spec.models if any(s.ask.model == m for s in stored)),
        report_model=run.params["report_model"],
        judge=_judge(db, run.id),
        spend=Spend.of(db, run.id),
        flag=FLAG if result and result.gap and result.gap.flagged else None,
        of=PollFields(
            question=spec.text,
            experts=experts,
            anchors=spec.anchors,
            estimates_ok=answered(estimates),
            voices_ok=answered(others),
            forecast=(
                _forecast(db, run.id, question, result)
                if isinstance(question, poll.Forecast)
                else None
            ),
        ),
    )


def build_diffusion(
    db: sqlite3.Connection, run: "Run", readout: "Readout", flags: Sequence[str]
) -> Header:
    """A Diffusion Report's header: the Poll Report's run fields, the readout's shape, and
    `stances_ok`, with each failed check's flag, `family_disagreement` or `feed_fallbacks`."""
    sim = readout.sim
    ok, asked = readout.stances_ok
    return Header(
        run=run.id,
        kind="diffusion",
        panel=sim.panel,
        source=label(panels.load(db, sim.panel).source),
        random_seed=sim.seed,
        persona_models=tuple(str(m) for m in sim.models),
        report_model=run.params["report_model"],
        judge=_judge(db, run.id),
        spend=Spend.of(db, run.id),
        flag=list(flags) or None,
        of=DiffusionFields(
            stance_question=sim.stance_question,
            personas=readout.personas,
            rounds=sim.rounds,
            replicates=sim.replicates,
            events=sim.events,
            controls=sum(t.dropped is not None for t in readout.tracks),
            solos=sum(t.solo_of is not None for t in readout.tracks),
            stances_ok=f"{ok} of {asked}",
        ),
    )


def _forecast(
    db: sqlite3.Connection, run_id: str, question: poll.Forecast, result: poll.Result | None
) -> ForecastFields:
    resolution = forecast.resolution(db, run_id)
    if question.options:
        shares = result.shares if isinstance(result, poll.SharesResult) else None
        reference = forecast.shares_reference(db, run_id)
        scored = forecast.shares_score(shares, question.ordered, resolution)
    else:
        p = result.probability if isinstance(result, poll.ProbabilityResult) else None
        reference = forecast.reference(db, run_id)
        scored = forecast.score(p, resolution)
    return ForecastFields(
        str(question.asked),
        str(question.resolves),
        question.options,
        question.ordered,
        reference,
        forecast.resolution_source(db, run_id),
        resolution,
        scored,
    )


def dump(fields: Mapping[str, Any], body: str) -> str:
    """The Report text: `fields` as YAML front matter, then `body` byte for byte."""
    yaml_text = yaml.safe_dump(dict(fields), sort_keys=False, allow_unicode=True, width=10_000)
    return f"---\n{yaml_text}---\n{body}"


def load(text: str) -> tuple[dict[str, Any], str]:
    match = FRONT.match(text)
    if match is None:
        raise ValueError("a Report starts with YAML front matter between --- lines")
    try:
        loaded: Any = yaml.safe_load(match[1])
    except yaml.YAMLError:
        raise ValueError("a Report's front matter is not valid YAML") from None
    if not isinstance(loaded, dict):
        raise ValueError("a Report's front matter must be a YAML mapping")
    return cast(dict[str, Any], loaded), text[match.end() :]


def rewrite(text: str, changes: Mapping[str, Any]) -> str:
    """Set header fields in place, such as a Forecast's `outcome`, leaving the body untouched."""
    fields, body = load(text)
    return dump({**fields, **changes}, body)
