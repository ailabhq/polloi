import json
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, cast

from openai.types.chat import ChatCompletionMessageParam

from polloi.engines import ModelRef
from polloi.report import guard, judge
from polloi.report.guard import DiffusionInput, ExpertsInput, ForumPost, PanelInput, Quote

if TYPE_CHECKING:
    from polloi.runs import Run

THEMES_PER_STANCE = 3
QUOTES_PER_THEME = 2
PICKS = 4
"""Post ids a Diffusion theme keeps, so code can still quote two once it has skipped each
Persona the Report already quotes."""
VOICES_PER_STANCE = 5
"""The most Voices of one stance the Report model reads, so it cannot count a stance's Voices."""
POINTS = 3
"""The most bullets in a list the Report model writes."""


def model(run: "Run") -> ModelRef:
    """The Report model a run writes its prose with."""
    return ModelRef.parse(run.params["report_model"])


RULES = (
    "You write the prose parts of a Report on how a simulated Panel answered a question. Code"
    " has computed every number in the Report, and you are not shown them. Write no number,"
    " number word, fraction, percentage, share, or count. A figure from the run data may"
    ' appear only with the word it goes with there, such as "six months", and never next to'
    " Personas, Voices, people, or any other word for people, even when the run data has it."
    " Never say or imply which stance is larger, leads, or wins, how the Personas' opinion"
    " divides, how many Personas, Voices, or Experts hold a view, how often a reason came up,"
    " or which reason comes first for any group. Code reports the numbers; you give the reasons."
    " Name each group by its view or its traits, never as some or others, rank no group above"
    " another, and never name or make up a person."
    " Estimate views are often a minority's views by design, so their number says nothing."
    " Voices are a few Personas' own answers that code picked, quoted for their reasons; they"
    " are not a sample. Reply with JSON only."
)


ReportModelInput = PanelInput | ExpertsInput


@dataclass(frozen=True)
class Theme:
    stance: str
    title: str
    quotes: tuple[str, ...]
    """Voice ids, from different model families where the picks allow."""


@dataclass(frozen=True)
class PanelProse:
    summary: str
    themes: tuple[Theme, ...]
    views: Mapping[str, tuple[str, ...]]
    """View ids that speak for each stance no Voice holds."""
    would_change: tuple[str, ...]


@dataclass(frozen=True)
class ExpertsProse:
    agree: tuple[str, ...]
    split: tuple[str, ...]


Prose = PanelProse | ExpertsProse


def _panel_ask(given: PanelInput) -> str:
    if not given.voices:
        themes = ""
    else:
        themes = (
            ' "themes": [{"stance": "<one of the stances>", "theme": "<at most 12 words>",'
            ' "quote_ids": ["<1 to 3 ids of Voices with that stance whose own words carry the'
            ' theme, from different model families where you can>"]}],'
            ' "estimate_views": [{"stance": "<a stance that no Voice holds>", "view_ids":'
            ' ["<ids of Estimate views that speak for it>"]}],'
        )
    return (
        'Return this JSON: {"summary": "<2 or 3 sentences: the reasons behind each stance, as'
        ' the Estimate views and Voices give them>",'
        + themes
        + ' "would_change": ["<1 or 2 things the views or Voices suggest would change minds>"]}'
        + (
            "\nGive up to 3 themes for each stance that has Voices, each for a distinct reason."
            if given.voices
            else ""
        )
    )


def _experts_ask(given: ExpertsInput) -> str:
    return (
        'Return this JSON: {"agree": ["<1 to 3 points where the Experts agree, naming them>"],'
        ' "split": ["<1 to 3 points where they split, naming who holds each side>"]}\nName no'
        " one but these"
        f" Experts: {', '.join(a.name for a in given.answers)}. Never speak for other experts"
        " or anyone else."
    )


def messages(given: ReportModelInput) -> list[ChatCompletionMessageParam]:
    ask = _panel_ask(given) if isinstance(given, PanelInput) else _experts_ask(given)
    return [
        {"role": "system", "content": RULES},
        {"role": "user", "content": f"{ask}\n\nRun data:\n{guard.sent(given)}"},
    ]


def again(
    given: PanelInput, summary: str, flagged: Mapping[str, str]
) -> list[ChatCompletionMessageParam]:
    """The Report model's messages again, with its summary and why the judge flagged each
    sentence of it, asking for a new summary."""
    why = "\n".join(f'- "{s}": {reason}' for s, reason in flagged.items())
    return [
        *messages(given),
        {"role": "assistant", "content": json.dumps({"summary": summary}, ensure_ascii=False)},
        {
            "role": "user",
            "content": "A judge found that every sentence of that summary says or implies how"
            " many hold a view, how often a reason came up, how opinion divides, or what leads,"
            f" or names a person:\n{why}\nWrite the summary again: 2 or 3 sentences on the"
            " reasons behind each stance, with none of that. Return this JSON:"
            ' {"summary": "<the new summary>"}',
        },
    ]


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object, got {value!r}")
    return cast(dict[str, Any], value)


def _list(value: Any, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list, got {value!r}")
    return cast(list[Any], value)


def _texts(value: Any, name: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in _list(value, name) if isinstance(t, str) and t.strip())[:POINTS]


def _stance(value: Any, stances: Iterable[str]) -> str | None:
    if isinstance(value, str):
        for stance in stances:
            if value.strip().casefold() == stance.casefold():
                return stance
    return None


def spread(quotes: Iterable[Quote], n: int) -> list[Quote]:
    """Up to `n` of `quotes` in their order, taking one from each model family in turn."""
    by_family: dict[str, list[Quote]] = {}
    for quote in quotes:
        by_family.setdefault(quote.family, []).append(quote)
    turns = zip_longest(*by_family.values())
    return [q for turn in turns for q in turn if q is not None][:n]


def _read_panel(given: PanelInput, data: dict[str, Any]) -> PanelProse:
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"summary must be text, got {summary!r}")
    voices = {q.id: q for q in given.voices}
    voiced = {q.stance for q in given.voices}
    used: set[str] = set()
    themes: list[Theme] = []
    for raw in _list(data.get("themes"), "themes"):
        theme = _object(raw, "a theme")
        stance, title = _stance(theme.get("stance"), voiced), theme.get("theme")
        if stance is None or not isinstance(title, str) or not title.strip():
            continue
        if sum(t.stance == stance for t in themes) == THEMES_PER_STANCE:
            continue
        ids = [
            i
            for i in _list(theme.get("quote_ids"), "quote_ids")
            if isinstance(i, str) and i in voices and voices[i].stance == stance and i not in used
        ]
        picks = spread((voices[i] for i in dict.fromkeys(ids)), QUOTES_PER_THEME)
        quotes = tuple(q.id for q in picks)
        if quotes:
            used.update(quotes)
            themes.append(Theme(stance, title.strip(), quotes))
    view_ids = {v.id for v in given.views}
    views: dict[str, tuple[str, ...]] = {}
    for raw in _list(data.get("estimate_views"), "estimate_views"):
        entry = _object(raw, "an estimate_views entry")
        stance = _stance(entry.get("stance"), set(given.stances) - voiced)
        ids = [i for i in _list(entry.get("view_ids"), "view_ids") if i in view_ids]
        if stance and ids:
            views[stance] = tuple(dict.fromkeys([*views.get(stance, ()), *ids]))[:POINTS]
    return PanelProse(
        summary.strip(), tuple(themes), views, _texts(data.get("would_change"), "would_change")
    )


def _shaped(given: ReportModelInput, data: dict[str, Any]) -> Prose:
    match given:
        case PanelInput():
            return _read_panel(given, data)
        case ExpertsInput():
            prose = ExpertsProse(
                _texts(data.get("agree"), "agree"), _texts(data.get("split"), "split")
            )
            if not prose.agree and not prose.split:
                raise ValueError("the reply names no point where the Experts agree or split")
            return prose


def written(prose: Prose) -> list[str]:
    match prose:
        case PanelProse():
            return [prose.summary, *(t.title for t in prose.themes), *prose.would_change]
        case ExpertsProse():
            return [*prose.agree, *prose.split]


def read(given: ReportModelInput, reply: Any) -> Prose:
    """The Report model's reply, keeping only picks that fit `given`: quotes of Voices it
    holds under their own stance, at most 3 themes a stance and 2 quotes a theme. Raises
    ValueError when the prose it keeps has a figure that counts."""
    prose = _shaped(given, _object(reply, "the reply"))
    guard.check(given, *written(prose))
    return prose


def sentences_in(reply: Any) -> list[str]:
    """Every sentence of prose in the Report model's `reply`, each once, whatever its picks. It
    depends on the reply alone, so the judge's verdicts still fit after the run's answers are
    edited and its Report rebuilt."""
    data = _object(reply, "the reply")
    themes = [_object(t, "a theme").get("theme") for t in _list(data.get("themes"), "themes")]
    lists = ("would_change", "agree", "split")
    texts = [data.get("summary"), *themes, *(t for k in lists for t in _list(data.get(k), k))]
    return judge.unique(t for t in texts if isinstance(t, str))


def read_summary(given: PanelInput, reply: Any) -> str:
    """The summary the Report model wrote again; raises ValueError as `read` does."""
    summary = _object(reply, "the reply").get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"summary must be text, got {summary!r}")
    guard.check(given, summary)
    return summary.strip()


def without[P: Prose](prose: P, flagged: Container[str]) -> P:
    """`prose` without the sentences in `flagged`. A theme, bullet, or point that loses every
    sentence is left out."""

    def kept(text: str) -> str:
        return " ".join(s for s in judge.sentences(text) if s not in flagged)

    def each(texts: Iterable[str]) -> tuple[str, ...]:
        return tuple(k for k in map(kept, texts) if k)

    match prose:
        case PanelProse():
            themes = tuple(replace(t, title=k) for t in prose.themes if (k := kept(t.title)))
            return replace(
                prose,
                summary=kept(prose.summary),
                themes=themes,
                would_change=each(prose.would_change),
            )
        case ExpertsProse():
            return replace(prose, agree=each(prose.agree), split=each(prose.split))


DIFFUSION_RULES = (
    "You write the prose parts of a Report on a simulated forum, where Personas argued about a"
    " question over several rounds and Events were pinned to the forum partway through. Code"
    " has measured how opinion moved and reports every number; you are not shown any of it,"
    " and you get forum posts only. Write labels for arguments and for how posts answered an"
    " Event's content. Never say or imply that anyone's view, the mood, or the forum moved,"
    " shifted, hardened, softened, grew, or changed, that people were won over or dug in, that"
    " talk differed between earlier and later rounds, or how much an Event did. Never say or"
    " imply how many Personas hold a view, how often a reason came up, which side is larger,"
    " or how opinion divides. Name each group by its view or its traits, never as some or"
    " others, rank no group above another, and never name or make up a person. Write no"
    " number, number word, fraction, percentage, share, or count, except a figure from the"
    " situation or an Event with the word it goes with there, and never next to Personas,"
    " people, or any other word for people. Reply with JSON only."
)
SIDES = ("for", "against")


@dataclass(frozen=True)
class DiffusionProse:
    themes: tuple[Theme, ...]
    """Arguments, each under "for" or "against", with up to 3 post ids."""
    reactions: tuple[Theme, ...]
    """How posts answered each Event, under its id, with up to 3 post ids."""
    would_change: tuple[str, ...]


def diffusion_messages(given: DiffusionInput) -> list[ChatCompletionMessageParam]:
    ask = (
        'Return this JSON: {"themes": [{"side": "for" or "against", "theme": "<at most 12'
        ' words: one argument>", "quote_ids": ["<2 to 4 ids of posts whose own words make that'
        ' argument, by different Personas and model families where you can>"]}],'
        ' "event_reactions": [{"event": "<an Event id>", "theme": "<at most 12 words: one way'
        ' posts answered what the Event says>", "quote_ids": ["<2 to 4 ids of posts from that'
        " Event's round or the round after>\"]}],"
        ' "would_change": ["<1 to 3 conditions that posts say would make their writer back or'
        ' reject the plan>"]}\n"for" argues yes to the question and "against" argues no; judge'
        " a post's side from its words alone. Give up to 3 themes for each side and up to 3"
        " for each Event, each for a distinct reason. A post's author is its handle in"
        ' "by", and one handle is one Persona in every Replicate. The Report quotes each'
        " Persona once, so across all themes and Event reactions pick posts by handles you"
        " have not picked yet."
    )
    return [
        {"role": "system", "content": DIFFUSION_RULES},
        {"role": "user", "content": f"{ask}\n\nRun data:\n{guard.sent(given)}"},
    ]


def _picks(raw: Any, posts: Mapping[str, ForumPost]) -> tuple[str, ...]:
    ids = [i for i in _list(raw, "quote_ids") if isinstance(i, str) and i in posts]
    return tuple(dict.fromkeys(ids))[:PICKS]


def read_diffusion(given: DiffusionInput, reply: Any) -> DiffusionProse:
    """The Report model's reply, keeping themes under a known side or Event that quote posts
    it was given, a reaction's only from its Event's round or the round after, and at most 3
    themes a side or Event. Raises ValueError when its prose has a figure that counts."""
    data = _object(reply, "the reply")
    posts = {p.id: p for p in given.posts}
    themes: list[Theme] = []
    for raw in _list(data.get("themes"), "themes"):
        theme = _object(raw, "a theme")
        side, title = _stance(theme.get("side"), SIDES), theme.get("theme")
        ids = _picks(theme.get("quote_ids"), posts)
        full = sum(t.stance == side for t in themes) == THEMES_PER_STANCE
        if side and isinstance(title, str) and title.strip() and ids and not full:
            themes.append(Theme(side, title.strip(), ids))
    events = {e.id: e for e in given.events}
    reactions: list[Theme] = []
    for raw in _list(data.get("event_reactions"), "event_reactions"):
        theme = _object(raw, "an event_reactions entry")
        event, title = events.get(str(theme.get("event")).strip()), theme.get("theme")
        if event is None or not isinstance(title, str) or not title.strip():
            continue
        near = {i: p for i, p in posts.items() if 0 <= p.round - event.round <= 1}
        ids = _picks(theme.get("quote_ids"), near)
        if ids and sum(t.stance == event.id for t in reactions) < THEMES_PER_STANCE:
            reactions.append(Theme(event.id, title.strip(), ids))
    prose = DiffusionProse(
        tuple(themes), tuple(reactions), _texts(data.get("would_change"), "would_change")
    )
    guard.check(given, *diffusion_written(prose))
    return prose


def diffusion_written(prose: DiffusionProse) -> list[str]:
    return [*(t.title for t in (*prose.themes, *prose.reactions)), *prose.would_change]


def diffusion_sentences(reply: Any) -> list[str]:
    """Every sentence of prose in the Report model's `reply`, each once, whatever its picks, so
    the judge's verdicts still fit after the stored run is edited and its Report rebuilt."""
    data = _object(reply, "the reply")
    titles = [
        _object(t, "a theme").get("theme")
        for key in ("themes", "event_reactions")
        for t in _list(data.get(key), key)
    ]
    texts = [*titles, *_list(data.get("would_change"), "would_change")]
    return judge.unique(t for t in texts if isinstance(t, str))


def unflagged(prose: DiffusionProse, flagged: Container[str]) -> DiffusionProse:
    """`prose` without each line that holds a flagged sentence: a whole label or bullet goes,
    so no part of a line that states movement or a share is left standing."""

    def ok(text: str) -> bool:
        return not any(s in flagged for s in judge.sentences(text))

    return DiffusionProse(
        tuple(t for t in prose.themes if ok(t.title)),
        tuple(t for t in prose.reactions if ok(t.title)),
        tuple(w for w in prose.would_change if ok(w)),
    )
