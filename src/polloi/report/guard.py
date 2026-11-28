"""What reaches the Report model and which figures in its prose count: the run data it reads,
without the Panel's labels; Estimate views cut to the sentences with no figure that counts; and
the check that rejects a reply holding such a figure."""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace

from polloi.report import judge
from polloi.words import casefolded

_NUMBER_WORD = (
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    r"|eighty|ninety|hundreds?|thousands?|millions?|billions?|dozens?|twice|thrice|double|triple"
)
_FRACTION_WORD = (
    r"halves|half|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?"
)
_WORDS = rf"\b(?:{_NUMBER_WORD})\b(?:[\s-]+\b(?:{_NUMBER_WORD})\b)*"
_FRACTION = rf"\b(?:(?:an?|{_NUMBER_WORD}|\d+)[\s-]+(?:{_FRACTION_WORD})|half|halves)\b"
_ATOM = rf"(?:{_FRACTION}|\d+(?:[.,]\d+)*|\.\d+|[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞]|{_WORDS})"
_JOIN = r"(?:\s*[-–—/:]\s*|\s+(?:to|in|out\s+of(?:\s+every)?|of(?:\s+every)?|and(?:\s+a)?|or)\s+)"
_UNIT = r"(?:\s*%|\s*(?:percentage\s+points?|percent|per\s+cent|pct|points?|pts|times)\b|(?-i:x)\b)"
_NUMERIC = re.compile(rf"{_ATOM}(?:{_JOIN}{_ATOM})*{_UNIT}?", re.IGNORECASE)
"""A numeric expression: digits, number words, fractions, ratios such as 61/26/13 or 1 in 8,
ranges such as 10-15, each with any percent or points unit."""
_PEOPLE = (
    r"personas?|voices?|experts?|estimates?|panell?ists?|members?|participants?|respondents?"
    r"|people|persons?|individuals?|folks?|riders?|commuters?|cyclists?|drivers?|residents?"
    r"|locals?|users?|voters?|citizens?|customers?|shoppers?|owners?|neighbou?rs?|famil(?:y|ies)"
    r"|households?|parents?|workers?|adults?|m[ae]n|wom[ae]n|others|them|who"
)
_PEOPLE_AFTER = re.compile(
    r"(?:\s+of(?:\s+(?:the|these|those|our|their))?)?"
    r"(?:\s+(?:other|more|older|younger|local|regular|individual|single|lone|sole|remaining))?"
    rf"\s+(?:{_PEOPLE})\b",
    re.IGNORECASE,
)
"""What follows a number that counts people: "two Personas", "one of the riders", "six who"."""
_PARTNER_AFTER = re.compile(r"[ -]?([^\W\d_]+)")
_PARTNER_BEFORE = re.compile(r"([^\W\d_]+)[ -]?$")
_NOTHING = re.compile(r"(?!)")


@dataclass(frozen=True)
class Quote:
    id: str
    stance: str
    text: str
    who: str
    """The Persona's age, gender, region, and political lean, where its card has them."""
    family: str


@dataclass(frozen=True)
class View:
    id: str
    text: str
    """An Estimate's minority view or reasoning; once `scrubbed`, without each sentence that
    holds a figure that counts."""


@dataclass(frozen=True)
class ExpertAnswer:
    """What the Report model reads of one Expert: never their pick, which code writes."""

    name: str
    answer: str
    would_change: str


@dataclass(frozen=True)
class PanelInput:
    """What the Report model reads about a Poll with Estimates. No field holds a split, a
    probability, a lift, or a count, so the Panel's numbers cannot reach the Report model."""

    question: str
    situation: str
    variants: Mapping[str, str]
    """The A/B variants' texts by name; empty for other questions."""
    stances: tuple[str, ...]
    views: tuple[View, ...]
    voices: tuple[Quote, ...]
    """At most VOICES_PER_STANCE of each stance's Voices, spread across model families."""
    labels: tuple[str, ...]
    """The Panel's attribute values that hold a digit, such as the age band 18-24. Not sent."""


@dataclass(frozen=True)
class ExpertsInput:
    question: str
    situation: str
    answers: tuple[ExpertAnswer, ...]


@dataclass(frozen=True)
class Speaker:
    who: str
    """Age, gender, the Audience's top attribute, and political lean, where the card has them."""
    family: str


@dataclass(frozen=True)
class ForumPost:
    id: str
    """"R<Replicate>-<item>", as in R3-57."""
    round: int
    by: str
    """The author's forum handle."""
    reply_to: str | None
    text: str


@dataclass(frozen=True)
class EventText:
    id: str
    """"E<n>" in Seed order."""
    label: str
    round: int
    source: str
    text: str


@dataclass(frozen=True)
class DiffusionInput:
    """What the Report model reads about a Diffusion readout: the Seed, the Events, and forum
    posts with who wrote them. No field holds a Stance, a Shift, a vote, or a count, so the
    readout's numbers cannot reach the Report model."""

    question: str
    situation: str
    events: tuple[EventText, ...]
    personas: Mapping[str, Speaker]
    """Each quoted handle's attribution."""
    posts: tuple[ForumPost, ...]
    labels: tuple[str, ...]
    """The Panel's attribute values that hold a digit, such as the age band 18-24. Not sent."""


type Given = PanelInput | ExpertsInput | DiffusionInput


def sent(given: Given) -> str:
    """The run data the Report model reads: `given` as JSON without its labels."""
    data = asdict(given)
    data.pop("labels", None)
    if isinstance(given, DiffusionInput):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(data, ensure_ascii=False, indent=1)


def check(given: Given, *texts: str) -> None:
    """Raises ValueError when any of `texts` holds a figure that counts, from what `given`
    holds: a number next to a word for people, or one its run data does not state."""
    match given:
        case PanelInput():
            known, named = _panel_known(given)
        case ExpertsInput():
            known, named = _experts_known(given)
        case DiffusionInput():
            known, named = _diffusion_known(given)
    found = [c for text in texts for c in _counts(text, known, named)]
    if found:
        raise ValueError(f"the prose counts: {', '.join(dict.fromkeys(found))}")


def scrubbed(given: PanelInput) -> PanelInput:
    """`given` with each Estimate view cut to the sentences that hold no figure that counts, so
    an Estimate that restates its split, probability, or lift in its own words cannot pass it
    on. A view left empty is dropped; the others keep their ids. Takes views not yet cut."""
    known, named = _views_known(given)
    views = (View(v.id, _uncounted(v.text, known, named)) for v in given.views)
    return replace(given, views=tuple(v for v in views if v.text))


def _views_known(given: PanelInput) -> tuple[str, re.Pattern[str]]:
    """What an Estimate view may cite: the Seed, the variants, the stances, and the Panel's
    labels."""
    texts = [given.question, given.situation, *given.variants.values(), *given.stances]
    return casefolded([*texts, *given.labels]), _names(given.labels, given.stances)


def _panel_known(given: PanelInput) -> tuple[str, re.Pattern[str]]:
    """What a Poll's prose may cite: the Seed, the Panel's labels, and the Voices sent."""
    texts = [
        given.question,
        given.situation,
        *given.variants.values(),
        *given.stances,
        *given.labels,
        *(t for q in given.voices for t in (q.text, q.who, q.family)),
    ]
    return casefolded(texts), _names(given.labels, given.stances)


def _experts_known(given: ExpertsInput) -> tuple[str, re.Pattern[str]]:
    """What an Experts Poll's prose may cite: the Seed and the Experts' answers."""
    texts = [
        given.question,
        given.situation,
        *(t for a in given.answers for t in (a.name, a.answer, a.would_change)),
    ]
    return casefolded(texts), _NOTHING


def _diffusion_known(given: DiffusionInput) -> tuple[str, re.Pattern[str]]:
    """What a Diffusion Report's prose may cite: the Seed, the Events, the posts, and their
    speakers. Whether posts and speakers belong here is open."""
    texts = [
        given.question,
        given.situation,
        *(t for e in given.events for t in (e.label, e.source, e.text)),
        *(p.text for p in given.posts),
        *(s.who for s in given.personas.values()),
    ]
    return casefolded(texts), _names(given.labels, ())


def _names(labels: Iterable[str], stances: Iterable[str]) -> re.Pattern[str]:
    """The stances that hold a number, and the Panel's attribute labels with any band such as
    18-34 or 45+ that joins their bounds. They name options and people, so what they hold is no
    Panel figure."""
    stances = [s for s in stances if _numeric(s)]
    labels = [label for label in labels if not label.isdigit()]
    bounds = {
        n
        for label in labels
        if re.fullmatch(r"\d+\s*(?:[-–]\s*\d+|\+)", label)
        for n in re.findall(r"\d+", label)
    }
    exact = [re.escape(t) for t in sorted({*labels, *stances}, key=len, reverse=True) if t]
    found = [rf"(?<!\w)(?:{'|'.join(exact)})(?!\w)(?!{_UNIT})"] if exact else []
    if bounds:
        bound = "|".join(sorted(bounds, key=len, reverse=True))
        band = rf"(?<![\w.])(?:{bound})\s*(?:[-–]\s*(?:{bound})|\+)(?!\d|[.,]\d)(?!{_UNIT})"
        found.append(band)
    return re.compile("|".join(found), re.IGNORECASE) if found else _NOTHING


def _numeric(text: str) -> list[str]:
    """The numeric expressions in `text`, but not a lone "one", which is mostly a pronoun."""
    found = (" ".join(m[0].split()).casefold() for m in _NUMERIC.finditer(text))
    return [n for n in found if n != "one"]


def _uncounted(text: str, known: str, named: re.Pattern[str]) -> str:
    """`text` without each sentence that holds a figure that counts, so an Estimate that
    restates its split, probability, or lift in its own words cannot pass it on. A figure that
    `known` holds with its word, such as "six-month" for the Seed's "six months", stays."""
    return " ".join(s for s in judge.sentences(text) if not _counts(s, known, named))


def _known(text: str, figure: re.Match[str], known: str) -> bool:
    """Whether `figure` with a word next to it, such as "six months" or "10am", occurs in
    `known`; "six-month" matches "six months". A lone number never does, as the same digits
    may count something else."""
    number = re.escape(" ".join(figure[0].split()).casefold())
    after = _PARTNER_AFTER.match(text, figure.end())
    before = _PARTNER_BEFORE.search(text, 0, figure.start())
    phrases: list[str] = []
    if after:
        word = after[1].casefold()
        phrases.append(rf"{number}[ -]?{re.escape(word.removesuffix('s') or word)}")
    if before:
        phrases.append(rf"{re.escape(before[1].casefold())}[ -]?{number}(?!\d)")
    return any(re.search(rf"(?<!\w){p}", known) for p in phrases)


def _counts(text: str, known: str, named: re.Pattern[str]) -> list[str]:
    """The figures in `text` that count: a number next to a word for people, or a number that
    `known` does not hold with a word next to it. What `named` matches is skipped."""
    found: list[str] = []
    for part in named.split(text):
        for m in _NUMERIC.finditer(part):
            people = _PEOPLE_AFTER.match(part, m.end())
            if people:
                found.append(part[m.start() : people.end()])
            elif " ".join(m[0].split()).casefold() != "one" and not _known(part, m, known):
                found.append(m[0])
    return found
