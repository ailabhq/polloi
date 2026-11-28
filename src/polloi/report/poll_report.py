import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from polloi import forecast, panels, poll
from polloi.engines import Caller, Missing
from polloi.panels.cards import (
    AudienceSource,
    ExpertDocs,
    ExpertsPanel,
    Material,
    Panel,
    PersonaCard,
)
from polloi.panels.persona import card_of
from polloi.report import guard, header, judge, prose
from polloi.report.charts import Chart, Point, Replaces, Rule, Series, Top, drawn
from polloi.report.guard import ExpertAnswer, ExpertsInput, PanelInput, Quote, View
from polloi.report.markdown import block, code, inline, quote
from polloi.report.prose import (
    UNJUDGED,
    Again,
    Kept,
    Messages,
    NoProse,
    NoReport,
    Outcome,
    Request,
    Tokens,
    Unasked,
    Unjudged,
    Unwritable,
    outcome,
)
from polloi.report.report_model import (
    POINTS,
    QUOTES_PER_THEME,
    VOICES_PER_STANCE,
    ExpertsProse,
    PanelProse,
    Prose,
    ReportModelInput,
    again,
    messages,
    read,
    read_summary,
    sentences_in,
    spread,
    without,
)
from polloi.words import casefolded, plural

if TYPE_CHECKING:
    from polloi.runs import OnProgress, Run

TOKENS = Tokens(into=4000, out=1000)
"""Estimated tokens in and out of a Report-model call, for the cost estimate."""
JUDGE_TOKENS = Tokens(into=judge.TOKENS[0], out=judge.TOKENS[1])
WHO = ("age", "gender", "region", "lean")
VOICE_NOTE = (
    "Voices are quoted for their reasons. They are not a sample, so they are never counted."
)
AB_NOTE = "Stated preference, not field behaviour, and not a count."
TRAIT_FILTERED = (
    "This Panel's Audience is filtered by a Trait: {traits}. On held-out SCF 2025 items,"
    " Estimates on Audiences filtered by a Trait showed no measured gain, pushed risk tolerance"
    " gaps too far, and flattened financial literacy gaps."
)
LABEL = re.compile(r"(?<![\w/.-])([XY])(?:['’]s)?(?![\w/]|-\w)")
"""An A/B call's name for a variant it showed, as its prompt wrote it in "Version X" and "X",
standing alone or as "Y's"."""
_WORD_BEFORE = re.compile(r"\b([A-Z]\w*) +$")
_NOT_A_NAME = frozenset(
    ("version", "versions", "prefer", "choose", "but", "and", "or", "so", "yet", "both", "only")
    + ("than", "because", "while", "if", "although", "though", "still", "plus", "also")
    + ("overall", "honestly", "personally", "clearly", "definitely", "maybe", "perhaps")
)
"""Capitalised words a label may follow. After any other, as in "Gen Y", the letter is part of
a name."""
QUOTED = "In their own words"
"""The heading over Voices that code quotes for an option the Report model gave no theme."""
NO_PROSE = (
    "The Report model gave no valid answer, so this Report has no summary, themes,"
    ' or "What would change minds".'
)
NO_EXPERTS_PROSE = (
    "The Report model gave no valid answer, so this Report does not say where they agree or split."
)
SUMMARY_GONE = (
    "The summary is left out because the judge passed none of it, on the Report model's first"
    " or second try."
)
SUMMARY_CUT = (
    "Part of the summary is left out because the judge did not pass it, on the Report model's"
    " first or second try."
)
EXPERTS_CUT = "Every point where the Experts agree or split is left out, as the judge passed none."
ALONE = "A single Expert has no one to agree or split with."
ONLY_ONE = "Only one Expert gave a valid answer, so there is no one to agree or split with."


def who(card: PersonaCard[Material]) -> str:
    """The quoted Persona's age, gender, region, and lean; a blank attribute is left out."""
    parts: list[str] = []
    for name in WHO:
        attr = card.core.get(name)
        value = (attr.value or "").strip() if attr else ""
        if value:
            parts.append(f"lean {value}" if name == "lean" and "lean" not in value else value)
    return ", ".join(parts)


def _views(question: poll.Question, answer: poll.Answer) -> list[tuple[str, str | None]]:
    """Each view an Estimate wrote, with the stance code can tell it argues for: a yes/no
    Forecast Estimate's case for each side, or else the side the Estimate picked."""
    if "case_for_yes" in answer:
        cases = ((answer["case_for_yes"], "yes"), (answer["case_for_no"], "no"))
        return [(text, side) for text, side in cases if text]
    side = _picked(question, answer)
    texts = [*answer.get("minority_views", []), *filter(None, [answer.get("reasoning")])]
    return [(text, side) for text in texts]


def _picked(question: poll.Question, answer: poll.Answer) -> str | None:
    """An A/B or yes/no Forecast Estimate's own pick, or the option a multi-outcome or numeric
    Forecast Estimate gave the most, alone. A one-idea Estimate picks none."""
    match question:
        case poll.OneIdea():
            return None
        case poll.AB():
            return answer["winner"]
        case poll.Forecast(options=options) if options:
            shares = answer["shares"]
            top = [o for o in options if shares[o] == max(shares.values())]
            return top[0] if len(top) == 1 else None
        case poll.Forecast():
            yes = answer["probability"]
            return None if yes == 0.5 else "yes" if yes > 0.5 else "no"


def _said(question: poll.Question, shown: Sequence[str], text: str) -> str:
    """`text` word for word, with each X and Y an A/B call showed replaced by the variant it
    was, in brackets, as in "Version [B]"."""
    if not isinstance(question, poll.AB):
        return text
    variant = dict(zip(poll.LABELS, shown, strict=True))

    def note(label: re.Match[str]) -> str:
        before = _WORD_BEFORE.search(text, 0, label.start())
        if before and before[1].casefold() not in _NOT_A_NAME:
            return label[0]
        return f"[{variant[label[1]]}]{label[0][1:]}"

    return LABEL.sub(note, text)


def _estimate_views(
    spec: poll.Poll, stored: Sequence[poll.Stored]
) -> list[tuple[View, str | None]]:
    """Each Estimate's minority views and reasoning, or its cases for yes and no, whole, with
    the stance code can tell each argues for."""
    estimates = [s for s in stored if s.ask.kind is poll.ESTIMATE]
    return [
        (View(f"m{i}_{j}", _said(spec.question, s.ask.shown, text)), side)
        for i, s in enumerate(estimates, 1)
        if (answer := poll._valid(s.answer)) is not None
        for j, (text, side) in enumerate(_views(spec.question, answer), 1)
    ]


def _speaks_for(question: poll.Question, view: View, side: str | None, stance: str) -> bool:
    """Whether code can tell that an Estimate's view is about `stance`: a one-idea view names
    the option, and any other view argues for `stance`."""
    if isinstance(question, poll.OneIdea):
        option = re.escape(stance.casefold())
        return re.search(rf"(?<!\w){option}(?!\w)", view.text.casefold()) is not None
    return side == stance


def report_input(spec: poll.Poll, panel: Panel, stored: Sequence[poll.Stored]) -> ReportModelInput:
    if isinstance(panel, ExpertsPanel):
        answers: list[ExpertAnswer] = []
        for s in stored:
            answer = poll._valid(s.answer)
            docs = card_of(panel, s.ask.persona).material
            if answer is not None:
                answers.append(ExpertAnswer(docs.name, answer["answer"], answer["would_change"]))
        return ExpertsInput(spec.text, spec.situation, tuple(answers))
    variants = (
        dict(zip(poll.VARIANTS, spec.question.variants, strict=True))
        if isinstance(spec.question, poll.AB)
        else {}
    )
    voices = [
        Quote(
            f"v{s.ask.persona}",
            answer["stance"],
            _said(spec.question, s.ask.shown, answer["text"]),
            who(card_of(panel, s.ask.persona)),
            s.ask.model.family,
        )
        for s in stored
        if s.ask.kind is poll.VOICE and (answer := poll._valid(s.answer)) is not None
    ]
    stances = spec.question.voice_choices
    labels = sorted(
        {a.value for c in panel.cards for a in c.attrs.values() if re.search(r"\d", a.value)}
    )
    draft = PanelInput(
        spec.text,
        spec.situation,
        variants,
        stances,
        tuple(view for view, _ in _estimate_views(spec, stored)),
        tuple(
            q
            for stance in stances
            for q in spread((v for v in voices if v.stance == stance), VOICES_PER_STANCE)
        ),
        tuple(labels),
    )
    return guard.scrubbed(draft)


def _compared(given: ReportModelInput, stored: Sequence[poll.Stored]) -> bool:
    """Whether the Report model has anything to write: always for Personas, and for Experts
    when two or more answered or have still to answer."""
    return (
        isinstance(given, PanelInput) or sum(not isinstance(s.answer, Missing) for s in stored) > 1
    )


def _summary_gone(kept: Prose) -> bool:
    return isinstance(kept, PanelProse) and not kept.summary


def _again(given: PanelInput, prose: Prose, flagged: judge.Verdicts) -> Messages:
    assert isinstance(prose, PanelProse)
    return again(given, prose.summary, flagged)


def _request(given: ReportModelInput, stored: Sequence[poll.Stored]) -> Request[Prose] | None:
    """The Report model's call and the judge's: an Experts Panel's judge knows each Expert's
    name, and a Persona Panel's summary that the judge passes none of is asked for again."""
    if not _compared(given, stored):
        return None
    match given:
        case ExpertsInput():
            ask = partial(judge.messages, experts=[a.name for a in given.answers])
            return Request(
                messages(given),
                partial(read, given),
                sentences_in,
                without,
                TOKENS,
                JUDGE_TOKENS,
                ask,
            )
        case PanelInput():
            second = Again(_summary_gone, partial(_again, given), partial(read_summary, given))
            return Request(
                messages(given),
                partial(read, given),
                sentences_in,
                without,
                TOKENS,
                JUDGE_TOKENS,
                again=second,
            )


def _stored_request(db: sqlite3.Connection, run: "Run") -> Request[Prose] | None:
    spec = poll.Poll.from_params(run.params)
    stored = poll.load_asks(db, run.id)
    return _request(report_input(spec, panels.load(db, spec.panel), stored), stored)


def estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    """The Poll's calls still to make, its next Report-model or judge call, and the judge call
    that follows a Report-model call."""
    return prose.estimate(db, run, _stored_request(db, run), poll.cost_estimate(db, run))


async def work(caller: Caller, run: "Run", progress: "OnProgress") -> None:
    """The Poll's calls, then, once every call has its final answer, the Report model's call
    and the judge's, and when the judge passes none of the summary, one more of each."""
    asked = 0

    def counted(done: int, total: int) -> None:
        nonlocal asked
        asked = total
        progress(done, total + 1)

    await poll.work(caller, run, counted)
    await prose.work(caller, run, _stored_request(caller.db, run))
    progress(asked + 1, asked + 1)


def _quote(voice: Quote) -> list[str]:
    """`voice` with its attribution: the Persona number its id `v<n>` holds, then who it is."""
    attribution = " · ".join(t for t in (f"P{voice.id[1:]}", voice.who, voice.family) if t)
    return [*quote(*block(voice.text), "", f"_{inline(attribution)}_"), ""]


def stance_lines(
    stance: str, given: PanelInput, prose: PanelProse | None, found: Sequence[str]
) -> list[str]:
    """The Report model's themes for `stance`, or else code's pick of its Voices, or else the
    Estimate views it picked or, failing those, `found`: the views code can tell are about it."""
    voices = {q.id: q for q in given.voices}
    themes = [t for t in prose.themes if t.stance == stance] if prose else []
    if themes:
        out: list[str] = []
        for theme in themes:
            out += [f"**{inline(theme.title)}**", ""]
            for i in theme.quotes:
                out += _quote(voices[i])
        return out
    voiced = [q for q in given.voices if q.stance == stance]
    if voiced:
        out = [f"**{QUOTED}**", ""]
        for quote in spread(voiced, QUOTES_PER_THEME):
            out += _quote(quote)
        return out
    texts = {v.id: v.text for v in given.views}
    picked = [texts[i] for i in prose.views.get(stance, ())] if prose else []
    picked = picked or list(dict.fromkeys(found))[:POINTS]
    if not picked:
        return ["_No Voice chose this, and no Estimate view speaks for it._", ""]
    return [
        "_No Voice chose this. These views come from the Estimates, not from Personas:_",
        "",
        *(f"- {inline(t)}" for t in picked),
        "",
    ]


def _voice_section(question: poll.Question) -> tuple[str, str, Callable[[str], str]]:
    match question:
        case poll.OneIdea():
            return "What Personas say", VOICE_NOTE, lambda s: s
        case poll.AB():
            return "What Personas say they prefer", AB_NOTE, lambda s: f"Prefer {s}"
        case poll.Forecast():
            return "What Personas expect", VOICE_NOTE, lambda s: f"Expects {s}"


def _family_pick(result: poll.FieldResult, family: str) -> str:
    votes = result.picks[family]
    pick, n = poll.winner(votes), sum(votes.values())
    if pick is None:
        return f"A and B equally in {n} Estimates"
    return f"{pick} in {votes[pick]} of {n} Estimates"


def _ranked(split: Mapping[str, float]) -> str:
    return " · ".join(
        f"{o} {poll._percent(split[o])}" for o in sorted(split, key=lambda o: -split[o])
    )


def callout(result: poll.Result) -> str | None:
    """What the two furthest-apart families say, when they pass the disagreement limit."""
    gap = result.gap
    if gap is None or not gap.flagged:
        return None
    a, b = gap.between
    match result:
        case poll.SplitResult():
            splits = result.family_splits
            says = f"{a} says {_ranked(splits[a])}; {b} says {_ranked(splits[b])}"
        case poll.ProbabilityResult():
            says = (
                f"{a} puts yes at {poll._percent(result.medians[a])};"
                f" {b} puts it at {poll._percent(result.medians[b])}"
            )
        case poll.FieldResult():
            says = f"{a} picks {_family_pick(result, a)}; {b} picks {_family_pick(result, b)}"
        case poll.SharesResult():
            shares = result.family_shares
            says = f"{a} says {result.said(shares[a])}; {b} says {result.said(shares[b])}"
    return (
        f"**Families disagree.** {inline(says)}"
        f" ({gap.measure} {gap.value:.2f}, above {gap.limit:g})."
    )


def _missing(stored: Sequence[poll.Stored]) -> Counter[str]:
    return Counter(s.ask.model.family for s in stored if isinstance(s.answer, Missing))


def gaps(lines: Sequence[str]) -> list[str]:
    return ["## Gaps", "", *(f"- {inline(line)}" for line in lines), ""] if lines else []


def _bullets(title: str, points: Sequence[str]) -> list[str]:
    return [f"## {title}", "", *(f"- {inline(p)}" for p in points), ""] if points else []


def judged(given: ReportModelInput, got: Outcome[Prose]) -> tuple[Prose | None, list[str]]:
    """The Report-model prose the judge passed, and the Gaps lines that say what is left out.
    Prose no judge passed is never shown."""
    match got:
        case Unasked():
            return None, []
        case NoProse():
            return None, [NO_PROSE if isinstance(given, PanelInput) else NO_EXPERTS_PROSE]
        case Unjudged():
            return None, [UNJUDGED]
        case Kept():
            kept, retry = got.kept, got.again
    if isinstance(kept, ExpertsProse):
        return kept, [] if kept.agree or kept.split else [EXPERTS_CUT]
    if kept.summary:
        return kept, []
    summary = ""
    if retry is not None:
        summary = without(replace(kept, summary=retry.summary), retry.flagged).summary
        if summary == " ".join(judge.sentences(retry.summary)):
            return replace(kept, summary=summary), []
    return replace(kept, summary=summary), [SUMMARY_CUT if summary else SUMMARY_GONE]


def trait_filtered(spec: poll.Poll, panel: Panel) -> str | None:
    """The measured warning for Estimates on an Audience filtered by a Trait, when the
    Estimates were told about its people."""
    source = panel.source
    if not isinstance(source, AudienceSource) or source.sample is None:
        return None
    traits = source.sample.traits
    if not traits or not poll.reads_people(spec.question):
        return None
    return TRAIT_FILTERED.format(traits=" and ".join(traits))


def panel_body(
    spec: poll.Poll,
    stored: Sequence[poll.Stored],
    given: PanelInput,
    prose: Prose | None,
    notes: Sequence[str],
    reference: forecast.Reference | None,
    warning: str | None,
) -> list[str]:
    assert not isinstance(prose, ExpertsProse)
    result = poll.result(spec, stored, reference)
    out = [f"# {inline(spec.text)}", ""]
    if given.variants:
        out += [
            *(
                f"- **{name}:** " + "\n  ".join(block(text))
                for name, text in given.variants.items()
            ),
            "",
        ]
    out += [f"**{inline(result.headline)}**", "", f"_{inline(result.note)}_", ""]
    if warning:
        out += [*quote(warning), ""]
    if prose and prose.summary:
        out += [*block(prose.summary), ""]
    flag = callout(result)
    if flag:
        out += [*quote(flag), ""]
    voices = [s for s in stored if s.ask.kind is poll.VOICE]
    if voices:
        title, note, heading = _voice_section(spec.question)
        out += [f"## {title}", "", f"_{note}_", ""]
        for stance in given.stances:
            out += [
                f"### {inline(heading(stance))}",
                "",
                *stance_lines(stance, given, prose, found(spec, stored, given, stance)),
            ]
    if prose:
        out += _bullets("What would change minds", prose.would_change)
    out += ["## By model family", "", *_by_family(result), ""]
    return out + gaps([*panel_gaps(result, stored), *notes])


def found(
    spec: poll.Poll, stored: Sequence[poll.Stored], given: PanelInput, stance: str
) -> list[str]:
    """The Estimate views code can tell are about `stance`."""
    sides = {v.id: side for v, side in _estimate_views(spec, stored)}
    return [v.text for v in given.views if _speaks_for(spec.question, v, sides[v.id], stance)]


def panel_gaps(result: poll.Result, stored: Sequence[poll.Stored]) -> list[str]:
    """The Gaps lines for each family's Estimates and Voices that gave no valid answer."""
    lines = [
        f"{plural(f.asked - len(f.answers), f.name + ' Estimate')} gave no valid answer."
        for f in result.families
        if f.asked > len(f.answers)
    ]
    voices = [s for s in stored if s.ask.kind is poll.VOICE]
    return lines + [
        f"{plural(n, family + ' Voice')} gave no valid answer."
        for family, n in _missing(voices).items()
    ]


def expert_docs(panel: Panel, stored: poll.Stored) -> ExpertDocs:
    docs = card_of(panel, stored.ask.persona).material
    assert isinstance(docs, ExpertDocs)
    return docs


def _signed(docs: ExpertDocs, stored: poll.Stored) -> str:
    """The small line under an Expert's answer: its skill version and model."""
    return f"_{inline(docs.name)} skill version {inline(docs.version)} · {stored.ask.model}_"


def expert_lines(
    heading: str, docs: ExpertDocs, stored: poll.Stored, answer: poll.Answer
) -> list[str]:
    """An Expert's section: `heading`, the answer word for word, what would change their mind
    unless the answer already says it, and the small line."""
    out = [heading, "", *block(answer["answer"]), ""]
    change = answer["would_change"]
    if change and casefolded([change]) not in casefolded([answer["answer"]]):
        first, *rest = block(change)
        out += [f"**Would change:** {first}", *rest, ""]
    return [*out, _signed(docs, stored), ""]


def experts_body(
    spec: poll.Poll,
    panel: Panel,
    stored: Sequence[poll.Stored],
    prose: Prose | None,
    notes: Sequence[str],
) -> list[str]:
    assert not isinstance(prose, PanelProse)
    out = [f"# {inline(spec.text)}", ""]
    valid = sum(poll._valid(s.answer) is not None for s in stored)
    if len(stored) == 1:
        out += [ALONE, ""]
    elif valid == 1:
        out += [ONLY_ONE, ""]
    if prose:
        out += _bullets("Where they agree", prose.agree) + _bullets("Where they split", prose.split)
    missing: list[str] = []
    for s in stored:
        docs = expert_docs(panel, s)
        heading = f"## P{s.ask.persona} · {inline(docs.name)} (simulated)"
        answer = poll._valid(s.answer)
        if answer is None:
            out += [f"{heading} · no valid answer", "", _signed(docs, s), ""]
            missing.append(f"{docs.name} gave no valid answer.")
            continue
        out += expert_lines(f"{heading} · {answer['stance']}", docs, s, answer)
    return out + gaps([*missing, *notes])


def render(db: sqlite3.Connection, run: "Run") -> str:
    """The Report as a function of the stored run alone, so a rebuild writes the same file."""
    if "report_model" not in run.params:
        raise NoReport(
            f"run {run.id} finished before polloi wrote Reports, so it has no Report-model answer"
            " to write one from"
        )
    spec = poll.Poll.from_params(run.params)
    panel = panels.load(db, spec.panel)
    stored = poll.load_asks(db, run.id)
    given = report_input(spec, panel, stored)
    prose, notes = judged(given, outcome(db, run, _request(given, stored)))
    match given:
        case ExpertsInput():
            body = experts_body(spec, panel, stored, prose, notes)
        case PanelInput():
            reference = forecast.reference(db, run.id)
            warning = trait_filtered(spec, panel)
            body = panel_body(spec, stored, given, prose, notes, reference, warning)
    return header.dump(header.build(db, run).fields(), "\n" + "\n".join(body).rstrip("\n") + "\n")


def _by_family(result: poll.Result) -> list[str]:
    return code(result.table(), "text")


def _chance(x: str, p: float) -> Point:
    return Point(x, round(100 * p), poll._percent(p))


def _shares(name: str, split: Mapping[str, float], options: Sequence[str]) -> Series:
    return Series(name, tuple(_chance(o, split[o]) for o in options))


def charts(db: sqlite3.Connection, run: "Run") -> list[Chart]:
    """The Poll's charts from its Estimates, with or without a Report: the split on top, and
    each family's split, A/B picks and lifts, or chances of yes in place of "By model family"; a
    multi-outcome or numeric Forecast's headline, family and Reference shares there too. An
    Experts Poll has no Estimate, so no chart."""
    spec = poll.Poll.from_params(run.params)
    result = poll.result(spec, poll.load_asks(db, run.id))
    by_family = Replaces(tuple(_by_family(result)))
    match result:
        case poll.SplitResult(split=split, options=options):
            top = drawn("split", [_shares("split", split, options)] if split else [], Top())
            families = [_shares(f, s, options) for f, s in result.family_splits.items()]
            return top + drawn("family-split", families, by_family)
        case poll.FieldResult():
            picks = [
                Series(v, tuple(Point(f, n[v], result.pick(f)) for f, n in result.picks.items()))
                for v in poll.VARIANTS
            ]
            lifts = [
                Series(
                    f"{v} lift",
                    tuple(
                        Point(f.name, round(a["lift_pct"], 1), poll.lift_text(a))
                        for f in result.families
                        for a in f.answers
                        if a["winner"] == v
                    ),
                )
                for v in poll.VARIANTS
            ]
            return drawn("picks", [*picks, *lifts], by_family)
        case poll.ProbabilityResult():
            each = [_chance(f.name, a["probability"]) for f in result.families for a in f.answers]
            medians = [_chance(f, p) for f, p in result.medians.items()]
            rules: list[Rule] = []
            if result.probability is not None:
                view = f"Panel's view {poll._percent(result.probability)}"
                rules.append(Rule("Panel's view", round(100 * result.probability), view))
            if ref := forecast.reference(db, run.id):
                label = f"Reference {poll._percent(ref.p)} ({ref.source})"
                rules.append(Rule("Reference", round(100 * ref.p), label))
            return drawn(
                "forecast",
                [Series("each", tuple(each)), Series("median", tuple(medians))],
                by_family,
                rules,
            )
        case poll.SharesResult(options=options, shares=shares):
            if shares is None:
                return []
            series = [_shares("headline", shares, options)]
            series += [_shares(f, s, options) for f, s in result.family_shares.items()]
            if ref := forecast.shares_reference(db, run.id):
                chances = zip(options, ref.shares, strict=True)
                series.append(Series("Reference", tuple(_chance(o, s) for o, s in chances)))
            return drawn("shares", series, by_family)


def write(db: sqlite3.Connection, run: "Run", home: Path) -> Path:
    return write_report(
        home / "reports" / f"{run.id}.md", render(db, run), f"polloi report {run.id}"
    )


def write_report(path: Path, text: str, again: str) -> Path:
    """`text` at `path`; raises Unwritable naming `again`, the command that writes it again."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as e:
        why = f"{e.strerror}: {e.filename}" if e.filename else str(e)
        raise Unwritable(
            f"cannot write the Report to {path} ({why}); fix that, then run: {again}"
        ) from e
    return path
