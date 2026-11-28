"""The Diffusion Report: code writes the headline, every number, the curve, and Gaps from the
readout; the Report model only labels arguments and picks quotes from code-picked posts, and a
judge drops any of its lines that states or implies movement, change, an effect's size, or a
measure of the Personas such as a share."""

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from polloi import panels
from polloi.engines import Caller, prompt_tokens, tokens
from polloi.panels.cards import AudienceSource, Material, Panel, PersonaCard
from polloi.panels.datasets import TRAITS
from polloi.report import header, judge, prose
from polloi.report.charts import Chart, Follows, Point, Replaces, Rule, Series, Top, drawn
from polloi.report.guard import DiffusionInput, EventText, ForumPost, Quote, Speaker
from polloi.report.markdown import block, code, inline, quote
from polloi.report.post_picker import Item, Picked, load, pick_posts
from polloi.report.prose import (
    UNJUDGED,
    Kept,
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
    QUOTES_PER_THEME,
    SIDES,
    DiffusionProse,
    Theme,
    diffusion_messages,
    diffusion_sentences,
    read_diffusion,
    unflagged,
)
from polloi.seed import Event
from polloi.sim import forum_checks
from polloi.sim import readout as R
from polloi.sim.replicates import Part
from polloi.sim.simulate import SimPersona, Simulation, load_cast
from polloi.words import plural

if TYPE_CHECKING:
    from polloi.runs import Run

CAP = 15_000
"""The most input tokens the Report-model call may take."""
TOKENS = Tokens(out=1500)
JUDGE_TOKENS = Tokens(out=600)
JUDGE = partial(judge.messages, rule=judge.DIFFUSION_RULE)
STEPS = (0.05, 0.1, 0.25, 0.5, 1.0)
"""Stance points per dot-plot column, finest first; the first that fits WIDTH columns wins. The
table prints tenths, so at 0.05 or 0.1 a band spans exactly the columns its printed ends give."""
WIDTH = 41
MARKS = ("○", "◇", "△", "□", "▽", "☆")
"""Each Event's Control marker on the dot plot, in Seed order."""
SOLO = "×"
"""The Solos' marker on the dot plot."""
NO_FORUM = (
    "The change also appears without the forum, so it may come from asking again rather than"
    " from the forum."
)
"""Follows the headline when direction is clear and the forum effect is not."""
LIMIT = f"{100 / forum_checks.FALLBACK_LIMIT:g}%"
FELL_BACK = (
    f"**Feed fallbacks above {LIMIT}.** From round {forum_checks.FALLBACK_FROM} on, {{share}} of"
    " newest and random feed slots found no post their rule asks for and showed a random post"
    " instead. Feeds then mostly repeat threads already shown, so this forum is not the one its"
    " feed rules describe. No verdict above changes. See Forum checks."
)
CHECKS_NOTE = (
    "Each line counts the Replicates' posts and feed slots, never Personas, and no check changes a"
    " verdict above. Exposure herding never raises a callout, because the hot rule shows the top"
    " two posts to everyone by design."
)
SIDE_NOTE = (
    "Arguments are quoted for their reasons, with their side judged from their words; how many"
    " quotes sit under a side means nothing."
)
NO_PROSE = (
    "The Report model gave no valid answer, so this Report has no argument themes, reactions,"
    " or conditions from it."
)
NO_POSTS = (
    "The forum has no posts, so the Report model was not called and this Report has no"
    " argument themes, reactions, or conditions."
)
NO_ROOM = (
    f"The Report model's input cap of about {CAP:,} tokens left no room for a post, so it was"
    " not called and this Report has no argument themes, reactions, or conditions."
)
DROPPED = (
    "The judge dropped {lines} for stating or implying that views or the discussion moved or"
    " changed, an Event's effect, a count or share of Personas, how often a reason came up,"
    " which reason or side leads, or how opinion divides: {where}."
)
NONE_PICKED = "The Report model picked no argument on this side."
ALL_DROPPED = "The judge dropped every argument the Report model gave this side; Gaps counts them."


def who(card: PersonaCard[Material], top: str | None) -> str:
    """Age, gender, the Audience's top attribute, and political lean; blanks are left out."""
    names = ["age", "gender", *([top] if top and top not in ("age", "gender", "lean") else [])]
    parts: list[str] = []
    for name in [*names, "lean"]:
        attr = card.attrs.get(name)
        value = attr.value.strip() if attr else ""
        if value and name in TRAITS:
            parts.append(f"{name} {value}")
        elif value:
            parts.append(f"lean {value}" if name == "lean" and "lean" not in value else value)
    return ", ".join(parts)


def titles(events: Sequence[Event]) -> list[str]:
    """Each Event's name in headings, the headline, and lines: its label and round, and its
    place in the Seed too when another Event's heading would print the same. Labels that differ
    only in spacing or a backslash escape pass the Seed parser and print the same heading."""
    base = [f"{e.label} (round {e.round})" for e in events]
    printed = [inline(b) for b in base]
    return [
        f"{e.label} (round {e.round}, Event {i})" if printed.count(p) > 1 else b
        for i, (e, b, p) in enumerate(zip(events, base, printed, strict=True), 1)
    ]


def marks(events: Sequence[Event]) -> list[str]:
    """Each Event's name at its round on the dot plot: its label, or its full title when
    another Event shares the label."""
    labels = [e.label for e in events]
    return [
        e.label if labels.count(e.label) == 1 else t
        for e, t in zip(events, titles(events), strict=True)
    ]


@dataclass(frozen=True)
class Given:
    """The Report model's input, and what code knows about each post it holds."""

    input: DiffusionInput
    picked: Picked
    items: Mapping[str, Item]
    cast: Mapping[int, SimPersona]
    top: str | None


def _post_id(replicate: int, item: int) -> str:
    return f"R{replicate}-{item}"


def report_input(db: sqlite3.Connection, run_id: str, sim: Simulation, panel: Panel) -> Given:
    cast = {p.card.persona: p for p in load_cast(db, run_id, panel)}
    top = panel.source.top if isinstance(panel.source, AudienceSource) else None
    items, votes = load(db, run_id, sim.replicates)

    def post(i: Item) -> ForumPost:
        to = None if i.parent is None else _post_id(i.replicate, i.parent)
        return ForumPost(_post_id(i.replicate, i.id), i.round, cast[i.persona].handle, to, i.text)

    def cost(i: Item) -> int:
        return tokens(json.dumps(asdict(post(i)), ensure_ascii=False, separators=(",", ":"))) + 1

    writers = sorted({i.persona for i in items})
    bare = DiffusionInput(
        sim.stance_question,
        sim.situation,
        tuple(
            EventText(f"E{n}", e.label, e.round, e.source, e.text)
            for n, e in enumerate(sim.events, 1)
        ),
        {cast[p].handle: Speaker(who(cast[p].card, top), cast[p].model.family) for p in writers},
        (),
        tuple(
            sorted(
                {
                    a.value
                    for p in cast.values()
                    for a in p.card.attrs.values()
                    if re.search(r"\d", a.value)
                }
            )
        ),
    )
    budget = CAP - prompt_tokens(diffusion_messages(bare))
    picked = pick_posts(items, votes, sim.events, sim.rounds, budget, cost)
    return Given(
        replace(bare, posts=tuple(post(i) for i in picked.items)),
        picked,
        {_post_id(i.replicate, i.id): i for i in picked.items},
        cast,
        top,
    )


def _request(given: DiffusionInput) -> Request[DiffusionProse] | None:
    """The Report model's call and the judge's under the Diffusion rule. With no post to read,
    the Report model is never asked."""
    if not given.posts:
        return None
    return Request(
        diffusion_messages(given),
        partial(read_diffusion, given),
        diffusion_sentences,
        unflagged,
        TOKENS,
        JUDGE_TOKENS,
        JUDGE,
    )


def _given(db: sqlite3.Connection, run: "Run") -> Given:
    sim = Simulation.from_params(run.params)
    return report_input(db, run.id, sim, panels.load(db, sim.panel))


def upfront(run: "Run") -> Part:
    """The Report-model and judge calls a Simulation makes once its forum is done, with the
    Report model's input at the cap, so the gate before the forum covers them."""
    return Part("Diffusion Report", 2, prose.ahead(run, TOKENS, JUDGE_TOKENS, CAP, JUDGE))


def estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    """The Report-model and judge calls the run has still to make, priced."""
    return prose.estimate(db, run, _request(_given(db, run).input))


async def work(caller: Caller, run: "Run") -> None:
    """The Report model's call, then the judge's, each only if the run has no final answer."""
    await prose.work(caller, run, _request(_given(caller.db, run).input))


def judged(
    got: Outcome[DiffusionProse], names: Sequence[str]
) -> tuple[DiffusionProse | None, list[str], frozenset[str]]:
    """The Report-model lines the judge passed, the Gaps lines that say what is left out, and
    the sides and Events that lost a theme to the judge. Prose no judge passed is never shown."""
    match got:
        case Unasked():
            return None, [], frozenset()
        case NoProse():
            return None, [NO_PROSE], frozenset()
        case Unjudged():
            return None, [UNJUDGED], frozenset()
        case Kept():
            written, kept = got.prose, got.kept
    lost = [t.stance for t in written.themes if t not in kept.themes] + [
        t.stance for t in written.reactions if t not in kept.reactions
    ]
    event = {f"E{n}": t for n, t in enumerate(names, 1)}
    where = Counter(
        [("theme", f"Arguments {s}") if s in SIDES else ("reaction theme", event[s]) for s in lost]
        + [("point", "What would change minds")]
        * (len(written.would_change) - len(kept.would_change))
    )
    if not where:
        return kept, [], frozenset()
    lines = plural(sum(where.values()), "Report-model line")
    listed = "; ".join(f"{plural(n, noun)} under {place}" for (noun, place), n in where.items())
    return kept, [DROPPED.format(lines=lines, where=listed)], frozenset(lost)


@dataclass(frozen=True)
class Row:
    """One round of the curve over the Replicates, each value with its t·SE band."""

    round: int
    direction: R.Banded | None
    churn: R.Banded | None
    spread: R.Banded | None
    controls: tuple[R.Banded | None, ...]
    """Each Event's Controls' mean direction, from the Event's round on; None before it."""
    gaps: tuple[R.Banded | None, ...]
    """Each Event's per-Replicate gap, Replicate minus its Control, from the Event's round."""
    solo: R.Banded | None
    """The Solos' mean direction; None in a run without Solos."""


def curve(readout: R.Readout) -> list[Row]:
    sim = readout.sim

    def at(number: int, round: int) -> R.Values | None:
        return readout.values.get((number, ""), {}).get(round)

    def banded(values: Sequence[float | None]) -> R.Banded | None:
        return R.banded([v for v in values if v is not None])

    replicates = range(1, sim.replicates + 1)
    solos = [t.number for t in readout.tracks if t.solo_of is not None]
    rows: list[Row] = []
    for r in range(1, sim.rounds + 1):
        mine = [v for n in replicates if (v := at(n, r))]
        alone = [v.direction for n in solos if (v := at(n, r))]
        controls: list[R.Banded | None] = []
        gaps: list[R.Banded | None] = []
        for i, event in enumerate(sim.events):
            tracks = [t for t in readout.tracks if t.dropped == i]
            if r < event.round or not tracks:
                controls.append(None)
                gaps.append(None)
                continue
            without = [(at(t.replicate, r), at(t.number, r)) for t in tracks]
            controls.append(banded([c.direction for _, c in without if c]))
            gaps.append(
                banded(
                    [
                        d - c
                        for w, v in without
                        if w and v and (d := w.direction) is not None
                        if (c := v.direction) is not None
                    ]
                )
            )
        rows.append(
            Row(
                r,
                banded([v.direction for v in mine]),
                banded([v.churn for v in mine]),
                banded([v.spread for v in mine]),
                tuple(controls),
                tuple(gaps),
                banded(alone),
            )
        )
    return rows


def _cell(b: R.Banded | None, places: int = 1, signed: bool = True) -> str:
    if b is None:
        return "–"
    value = R._signed(b.mean, places) if signed else f"{b.mean:.{places}f}"
    return value if b.band is None else f"{value} ± {b.band:.{places}f}"


def _verdict(b: R.Banded, word: str) -> str:
    """The value and band at the places that keep the verdict word, then the word."""
    places = R._places(b, {"moved": R.effect_word}.get(word, R.direction_word), 1)
    return f"{_cell(b, places)} {word}"


def _printed(value: float, places: int = 1) -> float:
    return float(f"{value:.{places}f}")


def dot_plot(rows: Sequence[Row], events: Sequence[Event]) -> list[str]:
    """One row per round from the table's printed values: `●` the mean direction, `─` its
    band, a marker for each Event's Controls from its round and for the Solos, `┆` no change."""
    names, tags = titles(events), marks(events)
    points: list[float] = [0.0]
    for row in rows:
        if row.direction:
            m, b = _printed(row.direction.mean), _printed(row.direction.band or 0.0)
            points += [m - b, m + b]
        points += [_printed(c.mean) for c in (*row.controls, row.solo) if c]
    lo, hi = math.floor(min(points) * 2) / 2, math.ceil(max(points) * 2) / 2
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    step = next((s for s in STEPS if (hi - lo) / s < WIDTH), STEPS[-1])
    width = round((hi - lo) / step) + 1

    def col(x: float) -> int:
        return math.floor((x - lo) / step + 0.5)

    left, right = f"{lo:+.1f}", f"{hi:+.1f}"
    out = [f"round  {left}{right:>{width - len(left)}}"]
    for row in rows:
        line = [" "] * width
        if row.direction:
            m, b = _printed(row.direction.mean), _printed(row.direction.band or 0.0)
            for c in range(col(m - b), col(m + b) + 1):
                line[c] = "─"
        line[col(0)] = "┆"
        for mark, c in zip(MARKS * len(events), row.controls, strict=False):
            if c:
                line[col(_printed(c.mean))] = mark
        if row.solo:
            line[col(_printed(row.solo.mean))] = SOLO
        if row.direction:
            line[col(_printed(row.direction.mean))] = "●"
        here = [t for e, t in zip(events, tags, strict=True) if e.round == row.round]
        tag = f" ◀ {' · '.join(here)}" if here else ""
        out.append(f"{row.round:>5}  {''.join(line)}{tag}".rstrip())
    with_events = {0: "", 1: " with the Event"}.get(len(events), " with the Events")
    legend = [f"● mean Shift{with_events}"]
    if any(r.direction and r.direction.band is not None for r in rows):
        legend.append("─ its band")
    controlled = [i for i in range(len(events)) if any(r.controls[i] for r in rows)]
    if len(events) == 1 and controlled:
        legend.append("○ its Controls, without the Event")
    if any(r.solo for r in rows):
        legend.append(f"{SOLO} its Solos, without the forum")
    legend.append("┆ no change")
    if events:
        legend.append("◀ the Event's round" if len(events) == 1 else "◀ an Event's round")
    out += ["", " · ".join(legend)]
    if len(events) > 1:
        out += [f"{MARKS[i % len(MARKS)]} Controls without {names[i]}" for i in controlled]
    return out


def _controls(rows: Sequence[Row], events: Sequence[Event]) -> dict[int, str]:
    """Each Event with Controls, by its index, under the round table's heading for them."""
    names = titles(events)
    controlled = [i for i in range(len(events)) if any(r.controls[i] for r in rows)]
    if len(events) == 1 and controlled:
        return {0: "Control"}
    return {i: f"Without {names[i]}" for i in controlled}


def table(rows: Sequence[Row], events: Sequence[Event]) -> list[str]:
    controlled = _controls(rows, events)
    solo = any(r.solo for r in rows)
    heads = [*controlled.values(), *(["Solo"] if solo else [])]
    out = [
        "| "
        + " | ".join(["round", "direction", *map(_table_text, heads), "churn", "spread ratio"])
        + " |",
        "|" + "---|" * (4 + len(heads)),
    ]
    for row in rows:
        controls = [_cell(row.controls[i]) if row.controls[i] else "same" for i in controlled]
        solos = [_cell(row.solo)] if solo else []
        cells = [str(row.round), _cell(row.direction), *controls, *solos]
        cells += [_cell(row.churn, signed=False), _cell(row.spread, 2, signed=False)]
        out.append("| " + " | ".join(cells) + " |")
    return out


def _table_text(text: str) -> str:
    return inline(text).replace("|", "\\|")


def _bold(line: str, word: str) -> str:
    return line.replace(f": {word}", f": **{word}**", 1)


def effect_line(readout: R.Readout, i: int, b: R.Banded | None, name: str) -> str:
    """The readout's line for Event `i`, as `polloi readout` prints it, under `name`."""
    event = readout.sim.events[i]
    controlled = any(t.dropped == i for t in readout.tracks)
    line = R._effect(event, b, controlled)
    line = name + line.removeprefix(f"{event.label} (round {event.round})")
    return _bold(line, R.effect_word(b)) if b and controlled else line


def _forum_line(c: R.Contrast | None) -> str:
    """The readout's Forum effect line, as `polloi readout` prints it."""
    return _bold(R._forum(c), R.forum_word(c)) if c else R._forum(None)


def headline(readout: R.Readout) -> str:
    """The code's only conclusion, from the verdict words `polloi readout` prints."""
    sim = readout.sim
    question = f"“{inline(sim.stance_question)}”"
    d, s = readout.overall.direction, readout.overall.spread
    if d is None:
        lead = f"**No reading** of direction on {question}, as no Persona has a round-1 Stance"
    elif R.direction_word(d) == "no clear change":
        lead = f"**No clear change** in direction on {question}"
    else:
        lead = f"Opinion moved **{R.direction_word(d)}** on {question}"
    if s is None:
        spread = "no spread ratio, as every round-1 Stance was the same"
    elif R.spread_word(s) == "held":
        spread = "spread **held**"
    else:
        spread = f"views **{R.spread_word(s)}**"
    clauses = [lead, *_forum_clause(readout), spread]
    for i, (name, b) in enumerate(zip(titles(sim.events), readout.overall.effects, strict=True)):
        if not any(t.dropped == i for t in readout.tracks):
            clauses.append(f"the {inline(name)} has no Control to measure it against")
        elif b is None:
            clauses.append(f"the {inline(name)} has no effect reading")
        elif R.effect_word(b) == "moved":
            clauses.append(f"the {inline(name)} **moved** it {'for' if b.mean > 0 else 'against'}")
        else:
            clauses.append(f"the {inline(name)} had **no clear effect**")
    text = "; ".join(clauses) + "."
    f = readout.overall.forum
    unclear = f is not None and R.forum_word(f) == "no clear effect"
    if d is not None and R.direction_word(d) != "no clear change" and unclear:
        return f"{text} {NO_FORUM}"
    return text


def _forum_clause(readout: R.Readout) -> list[str]:
    """The forum effect beside the direction verdict, in a run with Solos."""
    if not any(t.solo_of is not None for t in readout.tracks):
        return []
    f = readout.overall.forum
    if f is None:
        return ["the forum effect has no reading"]
    if R.forum_word(f) == "no clear effect":
        return ["the forum had **no clear effect**"]
    return [f"the forum **moved** it toward {'for' if f.mean > 0 else 'against'}"]


def note(readout: R.Readout) -> str:
    return (
        f"{readout.personas} Personas × {plural(readout.sim.replicates, 'Replicate')} · change"
        " from each Persona's round-1 Stance, in simulated stance points, not human-sized · no"
        " share of people and no opinion level: run a Poll for that"
    )


def _value(group: R.Group, measure: R.Measure) -> str:
    """A family's direction or spread ratio and its band, at the places that keep its word."""
    b = group.direction if measure == "direction" else group.spread
    assert b is not None
    if measure == "direction":
        return _cell(b, R._places(b, R.direction_word, 1))
    return _cell(b, R._places(b, R.spread_word, 2), signed=False)


def callouts(readout: R.Readout) -> list[str]:
    """One per failed check: families that disagree on direction, then on spread, then feed
    fallbacks past their limit. None changes a verdict word."""
    out: list[str] = []
    for measure, sides in R.disagreements(readout).items():
        said = [", ".join(f"{f} {_value(readout.families[f], measure)}" for f in s) for s in sides]
        words = R.SIDES[measure]
        out.append(
            f"**Families disagree on {measure}.** {said[0]} {words[0]}; {said[1]} {words[1]};"
            f" each beyond its own band. The overall {measure} averages over this split, so read"
            " each family under By family."
        )
    if readout.checks and forum_checks.over_limit(readout.checks):
        out.append(FELL_BACK.format(share=_fell_back(readout.checks)))
    return out


def _fell_back(checks: forum_checks.ForumChecks) -> str:
    return forum_checks.percent(*forum_checks.fallbacks(checks))


def flags(readout: R.Readout) -> list[str]:
    """The header's flag for each check that failed."""
    out = [header.DIFFUSION_FLAG] if R.disagreements(readout) else []
    if readout.checks and forum_checks.over_limit(readout.checks):
        out.append(header.FALLBACK_FLAG)
    return out


def check_gaps(readout: R.Readout) -> list[str]:
    """A Gaps line for each check that failed, and for fallbacks a run did not record."""
    out = [
        f"Families disagree on {m}, so the overall {m} averages over a split. See By family."
        for m in R.disagreements(readout)
    ]
    checks = readout.checks
    if checks and not checks.fallbacks_recorded:
        out.append(f"{forum_checks.NOT_RECORDED}.")
    elif checks and forum_checks.over_limit(checks):
        out.append(
            f"From round {forum_checks.FALLBACK_FROM} on, {_fell_back(checks)} of newest and"
            f" random feed slots fell back to a random post, more than {LIMIT}. See Forum checks."
        )
    return out


@dataclass(frozen=True)
class Allotted:
    theme: Theme
    quotes: list[Quote]
    elsewhere: list[str]
    """With no quote of its own, the titles of the themes that quote its speakers."""


def allot(given: Given, themes: Sequence[Theme]) -> list[Allotted]:
    """Each theme's quotes, quoting each Persona once across all Replicates. First as many
    themes as can get a speaker of their own get one, by augmenting paths over the picks in
    their order. Then each theme, in Report order, takes more unquoted speakers, from other
    model families where the picks allow."""
    first: dict[int, tuple[int, str]] = {}

    def seat(t: int, seen: set[int]) -> bool:
        for post in themes[t].quotes:
            persona = given.items[post].persona
            if persona in seen:
                continue
            seen.add(persona)
            if persona not in first or seat(first[persona][0], seen):
                first[persona] = (t, post)
                return True
        return False

    for t in range(len(themes)):
        seat(t, set())
    picks: list[list[str]] = [[] for _ in themes]
    for t, post in first.values():
        picks[t].append(post)
    quoted_in = {persona: t for persona, (t, _) in first.items()}
    for t, (theme, posts) in enumerate(zip(themes, picks, strict=True)):
        while len(posts) < QUOTES_PER_THEME:
            fresh = [i for i in theme.quotes if given.items[i].persona not in quoted_in]
            if not fresh:
                break
            families = {_family(given, i) for i in posts}
            pick = ([i for i in fresh if _family(given, i) not in families] or fresh)[0]
            quoted_in[given.items[pick].persona] = t
            posts.append(pick)
    out: list[Allotted] = []
    for theme, posts in zip(themes, picks, strict=True):
        speakers = {quoted_in[given.items[i].persona] for i in theme.quotes} if not posts else ()
        out.append(
            Allotted(
                theme,
                [_quote(given, theme, i) for i in posts],
                [themes[t].title for t in sorted(speakers)],
            )
        )
    return out


def _family(given: Given, post: str) -> str:
    return given.cast[given.items[post].persona].model.family


def _quote(given: Given, theme: Theme, post: str) -> Quote:
    p = given.cast[given.items[post].persona]
    return Quote(post, theme.stance, given.items[post].text, who(p.card, given.top), p.model.family)


def theme_lines(given: Given, allotted: Sequence[Allotted]) -> list[str]:
    out: list[str] = []
    for a in allotted:
        out += [f"**{inline(a.theme.title)}**", ""]
        if a.elsewhere:
            under = " and ".join(f"“{inline(t)}”" for t in a.elsewhere)
            out += [
                f"_Each Persona is quoted once, and those who said this are under {under}._",
                "",
            ]
        for q in a.quotes:
            item = given.items[q.id]
            where = f"round {item.round} · Replicate {item.replicate}"
            said = " · ".join(t for t in (f"P{item.persona}", q.who, q.family, where) if t)
            out += [*quote(*block(q.text), "", f"_{inline(said)}_"), ""]
    return out


def stance_gaps(
    db: sqlite3.Connection, run_id: str, readout: R.Readout, cast: Mapping[int, SimPersona]
) -> list[str]:
    """Missing round-1 and later Stances, by family and by Replicate, Control, or Solo."""
    have = {
        tuple(r)
        for r in db.execute(
            "SELECT replicate, round, persona FROM stances WHERE run_id = ?", (run_id,)
        )
    }
    names = titles(readout.sim.events)
    out: list[str] = []
    for track in readout.tracks:
        # A Control's round 1 is its Replicate's, so only a Replicate or a Solo can lose one.
        left_out: str | None = None
        if track.solo_of is not None:
            name, left_out = f"Solo of Replicate {track.solo_of}", "that Solo"
        elif track.dropped is None:
            name, left_out = f"Replicate {track.number}", "that Replicate and its Controls"
        else:
            name = f"Control of Replicate {track.replicate} without {names[track.dropped]}"
        first = {p for p in cast if (track.replicate, 1, p) in have}
        families = list(dict.fromkeys(p.model.family for p in cast.values()))
        for family in families:
            members = [p for p, s in cast.items() if s.model.family == family]
            if left_out:
                lost = sum(p not in first for p in members)
                if lost:
                    out.append(
                        f"{name} · {family}: no round-1 Stance from {plural(lost, 'Persona')},"
                        f" left out of {left_out}."
                    )
            later = sorted(
                (r, p)
                for r in range(max(2, track.start), readout.sim.rounds + 1)
                for p in members
                if p in first and (track.number, r, p) not in have
            )
            if later:
                rounds = ", ".join(str(r) for r in dict.fromkeys(r for r, _ in later))
                out.append(
                    f"{name} · {family}: {plural(len(later), 'later Stance')} missing, in round"
                    f"{'s' if ',' in rounds else ''} {rounds}; each Persona is left out of that"
                    " round only."
                )
    return out


def _gaps(lines: Sequence[str]) -> list[str]:
    return ["## Gaps", "", *(f"- {inline(line)}" for line in lines), ""] if lines else []


def body(
    db: sqlite3.Connection,
    run_id: str,
    readout: R.Readout,
    given: Given,
    prose: DiffusionProse | None,
    notes: Sequence[str],
    dropped: Container[str],
) -> list[str]:
    sim = readout.sim
    names = titles(sim.events)
    rows = curve(readout)
    out = [f"# {inline(sim.stance_question)}", "", headline(readout), "", f"_{note(readout)}_", ""]
    for text in callouts(readout):
        out += [*quote(text), ""]
    overall = readout.overall
    solos = sum(t.solo_of is not None for t in readout.tracks)
    verdicts = [
        _bold(R._direction(overall.direction), R.direction_word(overall.direction))
        if overall.direction
        else R._direction(None),
        _bold(R._spread(overall.spread), R.spread_word(overall.spread))
        if overall.spread
        else R._spread(None),
        R._churn(overall.churn),
        *(
            effect_line(readout, i, b, inline(n))
            for i, (b, n) in enumerate(zip(overall.effects, names, strict=True))
        ),
        *([_forum_line(overall.forum)] if solos else []),
    ]
    out += ["## How it moved", "", *(f"- {v}" for v in verdicts), ""]
    out += [*_plot(rows, sim.events), ""]
    out += [*table(rows, sim.events), ""]
    bands = (
        f"± is t·SE over {plural(sim.replicates, 'Replicate')}"
        if sim.replicates > 1
        else "1 Replicate gives no band"
    )
    if solos and solos != sim.replicates:
        bands += (
            f", and over {plural(solos, 'Solo')} in the Solo column"
            if solos > 1
            else ", and 1 Solo gives the Solo column none"
        )
    out += [
        f"_Direction and churn are in {R.UNIT} from each Persona's round-1 Stance; spread ratio is"
        f" the Stance SD over round 1's; {bands}._",
        "",
    ]
    keys = [f"E{i + 1}" for i in range(len(sim.events))] + list(SIDES)
    allotted = (
        allot(given, [t for k in keys for t in (*prose.reactions, *prose.themes) if t.stance == k])
        if prose
        else []
    )
    for i, (event, name) in enumerate(zip(sim.events, names, strict=True)):
        out += [
            _heading(name),
            "",
            *quote(*block(event.text), "", f"_{inline(event.source)}_"),
            "",
        ]
        out += [f"- {effect_line(readout, i, overall.effects[i], inline(name))}", ""]
        gap_plot = _event_control(rows, i)
        if gap_plot:
            out += [*gap_plot, ""]
        reactions = theme_lines(given, [a for a in allotted if a.theme.stance == f"E{i + 1}"])
        if reactions:
            out += ["### How the forum responded", "", *reactions]
    if prose:
        out += ["## What people argued", "", f"_{SIDE_NOTE}_", ""]
        for side in SIDES:
            argued = theme_lines(given, [a for a in allotted if a.theme.stance == side])
            out += [
                f"### Arguments {side}",
                "",
                *(argued or [f"_{ALL_DROPPED if side in dropped else NONE_PICKED}_", ""]),
            ]
        if prose.would_change:
            out += [
                "## What would change minds",
                "",
                *(f"- {inline(w)}" for w in prose.would_change),
                "",
            ]
    out += ["## By family", "", *family_table(readout, names), ""]
    if readout.checks:
        checks = forum_checks.lines(readout.checks)
        out += ["## Forum checks", "", f"_{CHECKS_NOTE}_", "", *(f"- {c}" for c in checks), ""]
    gaps_lines = stance_gaps(db, run_id, readout, given.cast)
    picked = given.picked
    if not given.input.posts:
        gaps_lines.append(NO_POSTS if picked.forum == 0 else NO_ROOM)
    if picked.unread:
        gaps_lines.append(
            f"The Report model read {picked.reacting - picked.unread} of the {picked.reacting}"
            " posts written in an Event's round or the round after, to keep its input under"
            f" about {CAP:,} tokens."
        )
    return out + _gaps([*gaps_lines, *check_gaps(readout), *notes])


def family_table(readout: R.Readout, names: Sequence[str]) -> list[str]:
    heads = ["family", "direction", "spread", "churn", *(_table_text(n) for n in names)]
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for family, group in readout.families.items():
        d, s = group.direction, group.spread
        cells = [
            family,
            _verdict(d, R.direction_word(d)) if d else "–",
            f"{_value(group, 'spread')} {R.spread_word(s)}" if s else "–",
            _cell(group.churn, signed=False),
        ]
        for i, b in enumerate(group.effects):
            if not any(t.dropped == i for t in readout.tracks) or b is None:
                cells.append("–")
            else:
                cells.append(_verdict(b, R.effect_word(b)))
        out.append("| " + " | ".join(cells) + " |")
    return out


def _plot(rows: Sequence[Row], events: Sequence[Event]) -> list[str]:
    return code(dot_plot(rows, events), "text")


def _heading(title: str) -> str:
    """An Event's section heading, which `titles` makes unique in the Report."""
    return f"## {inline(title)}"


def _event_control(rows: Sequence[Row], i: int) -> list[str]:
    """Event `i`'s gap to its Controls by round, as text, from the Event's round on."""
    gaps = [(str(r.round), _cell(r.gaps[i])) for r in rows if r.gaps[i]]
    if not gaps:
        return []
    widths = [max(len(r), len(g)) for r, g in gaps]
    rounds = "  ".join(f"{r:>{w}}" for (r, _), w in zip(gaps, widths, strict=True))
    values = "  ".join(f"{g:>{w}}" for (_, g), w in zip(gaps, widths, strict=True))
    return code([f"{'round':<15}  {rounds}", f"Event − Control  {values}"], "text")


def _points(
    rows: Sequence[Row],
    value: Callable[[Row], R.Banded | None],
    places: int = 1,
    signed: bool = True,
) -> tuple[Point, ...]:
    """Each round's value and band as the round table prints them, from rounds that have one."""
    out: list[Point] = []
    for row in rows:
        b = value(row)
        if b is None:
            continue
        mean, text = _printed(b.mean, places), _cell(b, places, signed)
        if b.band is None:
            out.append(Point(row.round, mean, text))
        else:
            band = _printed(b.band, places)
            low, high = round(mean - band, places), round(mean + band, places)
            out.append(Point(row.round, mean, text, low, high))
    return tuple(out)


def charts(db: sqlite3.Connection, run: "Run") -> list[Chart]:
    """The Simulation's charts from its readout, with or without a Report: the curve on top as
    the run's track, each Event's Controls', and the Solos', with a rule at each Event's round;
    each Event's gap to its Controls in place of its text; churn and spread ratio after the
    round table."""
    readout = R.load(db, run)
    events = readout.sim.events
    rows = curve(readout)
    tracks = [
        Series("direction", _points(rows, lambda r: r.direction)),
        *(
            Series(head, _points(rows, lambda r, i=i: r.controls[i]))
            for i, head in _controls(rows, events).items()
        ),
        Series("Solo", _points(rows, lambda r: r.solo)),
    ]
    rules = [Rule("Event", e.round, mark) for e, mark in zip(events, marks(events), strict=True)]
    out = drawn("curve", tracks, Top(tuple(_plot(rows, events))), rules)
    for i, name in enumerate(titles(events)):
        gaps = Series(name, _points(rows, lambda r, i=i: r.gaps[i]))
        place = Replaces(tuple(_event_control(rows, i)), _heading(name))
        out += drawn("event-control", [gaps], place)
    after = Follows(tuple(table(rows, events)))
    out += drawn("churn", [Series("churn", _points(rows, lambda r: r.churn, signed=False))], after)
    spread = Series("spread ratio", _points(rows, lambda r: r.spread, 2, signed=False))
    return out + drawn("spread", [spread], after)


def render(db: sqlite3.Connection, run: "Run") -> str:
    """The Report as a function of the stored run alone, so a rebuild writes the same file."""
    if "report_model" not in run.params:
        raise NoReport(f"run {run.id} has no Report model to write its Report with")
    readout = R.load(db, run)
    given = _given(db, run)
    got = outcome(db, run, _request(given.input))
    prose, notes, dropped = judged(got, titles(readout.sim.events))
    lines = body(db, run.id, readout, given, prose, notes, dropped)
    fields = header.build_diffusion(db, run, readout, flags(readout)).fields()
    return header.dump(fields, "\n" + "\n".join(lines).rstrip("\n") + "\n")


def write(db: sqlite3.Connection, run: "Run", home: Path) -> Path:
    text = render(db, run)
    path = home / "reports" / f"{run.id}.md"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as e:
        why = f"{e.strerror}: {e.filename}" if e.filename else str(e)
        raise Unwritable(
            f"cannot write the Report to {path} ({why}); fix that, then run: polloi report {run.id}"
        ) from e
    return path
