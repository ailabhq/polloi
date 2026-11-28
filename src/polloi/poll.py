import asyncio
import json
import math
import random
import sqlite3
import statistics
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar, cast

from polloi import inputs, ledger, panels
from polloi.anchors import Anchor, prompt_block
from polloi.batch import Offer
from polloi.engines import (
    ENGINES,
    MISSING,
    Cache,
    Caller,
    Missing,
    ModelRef,
    Prompt,
    families,
    prompt_tokens,
)
from polloi.panels.cards import (
    CORE,
    AudienceSource,
    ExpertsPanel,
    ExpertsSource,
    Material,
    Panel,
    PersonaCard,
    RecordsSource,
    Transcript,
    subset,
)
from polloi.panels.persona import card_of, identity
from polloi.words import plural

if TYPE_CHECKING:
    from polloi.forecast import Reference
    from polloi.runs import OnProgress, Run

ESTIMATES_PER_FAMILY = 3
VOICES = 30
TVD_LIMIT = 0.15
SPREAD_LIMIT = 0.2
OPTION_WIDTH = 36
"""The family table wraps a longer option over more lines."""
FAVOURABILITY = (
    "Very favourable",
    "Somewhat favourable",
    "Neither favourable nor unfavourable",
    "Somewhat unfavourable",
    "Very unfavourable",
)
VARIANTS: tuple[str, str] = ("A", "B")
LABELS: tuple[str, str] = ("X", "Y")
"""Prompts name the variants X and Y in their shown order, so a model cannot favour the name A."""

ANALYST = (
    "You are an expert analyst of public opinion, markets, and current events."
    " Reply with JSON only."
)

Answer = dict[str, Any]
"""A parsed reply as `asks.answer` stores it, in the question's own terms."""
Parse = Callable[[Any], Answer]


def _object(reply: Any) -> dict[str, Any]:
    if not isinstance(reply, dict):
        raise ValueError(f"expected a JSON object, got {reply!r}")
    return cast(dict[str, Any], reply)


def _number(value: Any, low: float, high: float, name: str) -> float:
    """Raises only ValueError: the range test also rejects NaN and infinities, and runs before
    any float conversion, which would overflow on a huge integer."""
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if not number or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low:g} to {high:g}, got {value!r}")
    return float(value)


def _whole_percent(value: Any, high: int, name: str) -> int:
    """A JSON integer only, so a fraction such as 0.7 is refused instead of read as 0.7%."""
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= high:
        raise ValueError(f"{name} must be a whole number from 0 to {high}, got {value!r}")
    return value


def _text(value: Any, name: str) -> str:
    """A Voice's words, which every Voice kind and an Expert's answer give."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be text, got {value!r}")
    text = value.strip()
    if len(text) > inputs.MAX_VOICE:
        raise inputs.InputError(
            f"{name} is {len(text):,} characters; a Voice holds at most {inputs.MAX_VOICE:,}"
        )
    return text


def _texts(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"expected a list of text, got {value!r}")
    return [str(v).strip() for v in cast(list[Any], value) if str(v).strip()]


def choice_key(text: str) -> str:
    """What makes two options or replies the same choice: case and surrounding space do not."""
    return text.strip().casefold()


def _pick(value: Any, choices: Sequence[str], name: str) -> str:
    if isinstance(value, str):
        for choice in choices:
            if choice_key(value) == choice_key(choice):
                return choice
    raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")


def _listed(choices: Iterable[str]) -> str:
    return "\n".join(f"- {c}" for c in choices)


def _percent(share: float) -> str:
    return f"{round(100 * share)}%"


def _shares(
    raw: dict[str, Any],
    options: Sequence[str],
    read: Callable[[Any, str], float],
    name: str,
) -> dict[str, float]:
    """One share per option, keyed as asked, from percents that sum to between 90 and 110, as
    no engine can enforce the sum; rescaled to sum to 1."""
    shares = {
        _pick(k, options, f"a {name} key"): read(v, f"the share of {k}") for k, v in raw.items()
    }
    if len(shares) != len(raw) or set(shares) != set(options):
        raise ValueError(f"the {name} must give one share per option, got {raw!r}")
    total = sum(shares.values())
    if not 90 <= total <= 110:
        raise ValueError(f"the {name} sums to {total:g}, not 100")
    return {o: shares[o] / total for o in options}


@dataclass(frozen=True)
class Family:
    name: str
    models: tuple[str, ...]
    asked: int
    answers: tuple[Answer, ...]
    """The valid answers; `asked` also counts missing and unanswered Estimates."""

    @property
    def valid(self) -> str:
        return f"{len(self.answers)} of {self.asked}"


def by_family(rows: Sequence[tuple[ModelRef, Answer | None]]) -> list[Family]:
    groups: dict[str, list[tuple[ModelRef, Answer | None]]] = {}
    for model, answer in rows:
        groups.setdefault(model.family, []).append((model, answer))
    return [
        Family(
            name,
            tuple(dict.fromkeys(str(m) for m, _ in group)),
            len(group),
            tuple(a for _, a in group if a is not None),
        )
        for name, group in groups.items()
    ]


@dataclass(frozen=True)
class Gap:
    """The widest difference between two families' results, and whether it passes its limit."""

    measure: str
    value: float
    limit: float
    between: tuple[str, str]

    @property
    def flagged(self) -> bool:
        # Rounding keeps a gap of exactly the limit, such as 0.65 - 0.5, from passing it in float.
        return round(self.value, 9) > self.limit

    def line(self) -> str:
        a, b = self.between
        if self.flagged:
            return (
                f"flag: families disagree · {self.measure} {self.value:.2f} between {a} and {b}"
                f" (above {self.limit:g})"
            )
        return (
            f"families agree · widest {self.measure} {self.value:.2f}, between {a} and {b}"
            f" (flag above {self.limit:g})"
        )


def widest[T](
    results: Mapping[str, T], distance: Callable[[T, T], float], measure: str, limit: float
) -> Gap | None:
    pairs = [(distance(results[a], results[b]), (a, b)) for a, b in combinations(results, 2)]
    if not pairs:
        return None
    value, between = max(pairs, key=lambda pair: pair[0])
    return Gap(measure, value, limit, between)


def tvd(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    return sum(abs(p[k] - q[k]) for k in p) / 2


def _counted(how: str, families: Sequence[Family]) -> str:
    n = sum(len(f.answers) for f in families)
    k = sum(bool(f.answers) for f in families)
    return f"{how} of {plural(n, 'Estimate')} across {plural(k, 'model family', 'model families')}"


def _note(how: str, families: Sequence[Family]) -> str:
    return f"({_counted(how, families)})"


def _gap_line(gap: Gap | None) -> str:
    return gap.line() if gap else "fewer than two families answered, so none were compared"


@dataclass(frozen=True)
class SplitResult:
    options: tuple[str, ...]
    split: Mapping[str, float] | None
    families: tuple[Family, ...]
    family_splits: Mapping[str, Mapping[str, float]]
    gap: Gap | None

    @property
    def headline(self) -> str:
        if self.split is None:
            return "no valid Estimates"
        split = self.split
        ranked = sorted(self.options, key=lambda o: -split[o])
        return " · ".join(f"{o} {_percent(split[o])}" for o in ranked)

    @property
    def note(self) -> str:
        return _note("mean", self.families)

    def table(self) -> list[str]:
        """Each family's models and valid count, then one row per option, so the table's width
        grows with the families and not with the number or length of options."""
        columns = [(f.name, self.family_splits.get(f.name)) for f in self.families]
        return [
            *_family_lines(self.families),
            *_option_rows(self.options, columns),
            _gap_line(self.gap),
        ]


def _family_lines(families: Sequence[Family]) -> list[str]:
    lines = [f"{'family':<10} {'model':<34} {'valid':>6}"]
    return lines + [f"{f.name:<10} {', '.join(f.models):<34} {f.valid:>6}" for f in families]


def _option_rows(
    options: Sequence[str], columns: Sequence[tuple[str, Mapping[str, float] | None]]
) -> list[str]:
    """A blank line, then a row per option with each column's share, "-" where it has none."""
    names = {o: textwrap.wrap(o, OPTION_WIDTH) or [o] for o in options}
    width = max(len("option"), *(len(line) for wrapped in names.values() for line in wrapped))
    widths = [max(len(name), 4) for name, _ in columns]

    def row(label: str, cells: Sequence[str]) -> str:
        return f"{label:<{width}}" + "".join(
            f"  {c:>{w}}" for c, w in zip(cells, widths, strict=True)
        )

    lines = ["", row("option", [name for name, _ in columns])]
    for o in options:
        first, *rest = names[o]
        lines += [row(first, [_percent(s[o]) if s else "-" for _, s in columns]), *rest]
    return lines


@dataclass(frozen=True)
class SharesResult:
    """A multi-outcome or numeric Forecast's chance of each option."""

    options: tuple[str, ...]
    ordered: bool
    """The options are ranges, lowest first."""
    shares: Mapping[str, float] | None
    families: tuple[Family, ...]
    family_shares: Mapping[str, Mapping[str, float]]
    gap: Gap | None

    def said(self, shares: Mapping[str, float]) -> str:
        """`shares` largest first, or ranges in their order."""
        order = self.options if self.ordered else sorted(self.options, key=lambda o: -shares[o])
        return " · ".join(f"{o} {_percent(shares[o])}" for o in order)

    @property
    def headline(self) -> str:
        return "no valid Estimates" if self.shares is None else self.said(self.shares)

    @property
    def note(self) -> str:
        return _note("median", self.families)

    def table(self) -> list[str]:
        columns = [("headline", self.shares)]
        columns += [(f.name, self.family_shares.get(f.name)) for f in self.families]
        return [
            *_family_lines(self.families),
            *_option_rows(self.options, columns),
            _gap_line(self.gap),
        ]


@dataclass(frozen=True)
class ProbabilityResult:
    probability: float | None
    """The Panel's view: the mean of the family medians, so a family with fewer valid Estimates
    weighs the same."""
    families: tuple[Family, ...]
    medians: Mapping[str, float]
    gap: Gap | None
    reference: "Reference | None" = None

    @property
    def headline(self) -> str:
        return yes_no_headline(self.probability, self.reference)

    @property
    def note(self) -> str:
        how = "mean of the family medians"
        if self.reference is None:
            return _note(how, self.families)
        return (
            f"(Reference: {self.reference.source}; never shown to the Panel. Panel's view:"
            f" {_counted(how, self.families)})"
        )

    def table(self) -> list[str]:
        lines = [f"{'family':<10} {'model':<34} {'valid':>6}  {'median':>6}  each"]
        for f in self.families:
            median = _percent(self.medians[f.name]) if f.name in self.medians else "-"
            each = " · ".join(_percent(a["probability"]) for a in f.answers) or "-"
            lines.append(
                f"{f.name:<10} {', '.join(f.models):<34} {f.valid:>6}  {median:>6}  {each}"
            )
        return [*lines, _gap_line(self.gap)]


def yes_no_headline(probability: float | None, reference: "Reference | None") -> str:
    """The Panel's view, or with a Reference, the Reference with the Panel's view beside it: the
    backtest found the Reference alone beat the Panel and any pool of the two."""
    view = None if probability is None else _percent(probability)
    if reference is None:
        return f"{view} chance of yes" if view else "no valid Estimates"
    beside = f"Panel's view {view}" if view else "no valid Estimates"
    return f"{_percent(reference.p)} chance of yes by the Reference · {beside}"


def winner(votes: Mapping[str, int]) -> str | None:
    """The variant more Estimates picked; None on a tie."""
    return None if votes["A"] == votes["B"] else max(VARIANTS, key=votes.__getitem__)


@dataclass(frozen=True)
class FieldResult:
    winner: str | None
    """None on a tie."""
    votes: Mapping[str, int]
    lift: float | None
    families: tuple[Family, ...]
    picks: Mapping[str, Mapping[str, int]]
    """How many of each family's valid Estimates picked A and B; only families with one."""
    gap: Gap | None

    @property
    def headline(self) -> str:
        n = sum(self.votes.values())
        if not n:
            return "no valid Estimates"
        if self.winner is None or self.lift is None:
            return f"A and B tie in the field · {self.votes['A']} of {n} Estimates picked each"
        return (
            f"{self.winner} does better in the field, by about {round(self.lift, 1):g}%"
            f" (relative) · {self.votes[self.winner]} of {n} Estimates picked it"
        )

    @property
    def note(self) -> str:
        return _note("majority vote", self.families)

    def pick(self, family: str) -> str:
        """The family's pick as its table row prints it."""
        votes = self.picks.get(family)
        return "-" if votes is None else winner(votes) or "tie"

    def table(self) -> list[str]:
        lines = [f"{'family':<10} {'model':<34} {'valid':>6}  {'pick':>4}  each pick and lift"]
        for f in self.families:
            pick = self.pick(f.name)
            each = " · ".join(lift_text(a) for a in f.answers) or "-"
            lines.append(f"{f.name:<10} {', '.join(f.models):<34} {f.valid:>6}  {pick:>4}  {each}")
        return [*lines, _gap_line(self.gap)]


def lift_text(answer: Answer) -> str:
    """An Estimate's pick and lift as the family table prints them."""
    return f"{answer['winner']} +{round(answer['lift_pct'], 1):g}%"


Result = SplitResult | ProbabilityResult | FieldResult | SharesResult


@dataclass(frozen=True)
class OneIdea:
    options: tuple[str, ...]
    """The response options, or FAVOURABILITY when the question gives none."""

    voices_by_default: ClassVar[bool] = True

    @property
    def estimate_choices(self) -> tuple[str, ...]:
        return self.options

    @property
    def voice_choices(self) -> tuple[str, ...]:
        return self.options

    def estimate_ask(self, question: str, shown: Sequence[str]) -> str:
        return (
            f"Describe how these people split on this question.\nQuestion: {question}\n"
            f"Options:\n{_listed(shown)}\n"
            'Reply as JSON: {"split": {"<option copied exactly>": <percent>, ...one key per'
            ' option, summing to 100}, "minority_views": ["<a view held by a minority, and who'
            ' holds it>", ...]}'
        )

    def parse_estimate(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            raw = _object(data["split"])
            return {
                "split": _shares(raw, self.options, lambda v, n: _number(v, 0, 100, n), "split"),
                "minority_views": _texts(data.get("minority_views")),
            }

        return parse

    def present(self, question: str, shown: Sequence[str]) -> str:
        return f"Question: {question}\nOptions:\n{_listed(shown)}"

    def voice_reply(self, shown: Sequence[str]) -> str:
        return (
            'Reply as JSON: {"choice": "<copy one option exactly>", "reason": "<one or two'
            ' sentences in your own voice>"}'
        )

    def parse_voice(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            return {
                "stance": _pick(data["choice"], self.options, "choice"),
                "text": _text(data["reason"], "reason"),
            }

        return parse

    def combine(self, rows: Sequence[tuple[ModelRef, Answer | None]]) -> SplitResult:
        families = by_family(rows)
        means = {f.name: self._mean([a["split"] for a in f.answers]) for f in families if f.answers}
        every = [a["split"] for f in families for a in f.answers]
        return SplitResult(
            self.options,
            self._mean(every) if every else None,
            tuple(families),
            means,
            widest(means, tvd, "TVD", TVD_LIMIT),
        )

    def _mean(self, splits: Sequence[Mapping[str, float]]) -> dict[str, float]:
        return {o: statistics.fmean(s[o] for s in splits) for o in self.options}


@dataclass(frozen=True)
class AB:
    variants: tuple[str, str]
    """The texts of variants A and B."""

    voices_by_default: ClassVar[bool] = True
    estimate_choices: ClassVar[tuple[str, ...]] = VARIANTS
    voice_choices: ClassVar[tuple[str, ...]] = VARIANTS

    def _versions(self, shown: Sequence[str]) -> str:
        text = dict(zip(VARIANTS, self.variants, strict=True))
        return "\n".join(
            f"Version {label}: {text[v]}" for label, v in zip(LABELS, shown, strict=True)
        )

    def _variant(self, label: Any, shown: Sequence[str], name: str) -> str:
        return dict(zip(LABELS, shown, strict=True))[_pick(label, LABELS, name)]

    def estimate_ask(self, question: str, shown: Sequence[str]) -> str:
        return (
            "Two versions were tried in the field on real people like these, each person seeing"
            f" one version.\n{self._versions(shown)}\nQuestion put to them: {question}\n"
            "Which version does better with real people in the field, on the outcome the"
            " situation measures, and by roughly how much relative to the other?\n"
            'Reply as JSON: {"winner": "X" or "Y", "lift_percent": <whole number: how many'
            ' percent better than the other version, so 12 means 12% better>, "reasoning": "<two'
            ' sentences>"}'
        )

    def parse_estimate(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            return {
                "winner": self._variant(data["winner"], shown, "winner"),
                "lift_pct": _whole_percent(data["lift_percent"], 1000, "lift_percent"),
                "reasoning": str(data.get("reasoning") or "").strip(),
            }

        return parse

    def present(self, question: str, shown: Sequence[str]) -> str:
        return f"{self._versions(shown)}\nQuestion: {question}"

    def voice_reply(self, shown: Sequence[str]) -> str:
        return (
            "Thinking only about yourself: which version would more likely move you?\n"
            'Reply as JSON: {"prefer": "X" or "Y", "reason": "<one or two sentences in your own'
            ' voice>"}'
        )

    def parse_voice(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            return {
                "stance": self._variant(data["prefer"], shown, "prefer"),
                "text": _text(data["reason"], "reason"),
            }

        return parse

    def combine(self, rows: Sequence[tuple[ModelRef, Answer | None]]) -> FieldResult:
        families = by_family(rows)
        picks = {
            f.name: {v: sum(a["winner"] == v for a in f.answers) for v in VARIANTS}
            for f in families
            if f.answers
        }
        votes = {v: sum(p[v] for p in picks.values()) for v in VARIANTS}
        top = winner(votes)
        lifts = [a["lift_pct"] for f in families for a in f.answers if a["winner"] == top]
        shares = {name: {v: n / sum(p.values()) for v, n in p.items()} for name, p in picks.items()}
        return FieldResult(
            top,
            votes,
            statistics.median(lifts) if lifts else None,
            tuple(families),
            picks,
            widest(shares, tvd, "TVD", TVD_LIMIT),
        )


@dataclass(frozen=True)
class Forecast:
    asked: date
    resolves: date
    options: tuple[str, ...] = ()
    """Empty asks yes/no; otherwise exactly one option happens, a multi-outcome Forecast."""
    ordered: bool = False
    """The options are ranges, lowest first: a numeric Forecast."""

    voices_by_default: ClassVar[bool] = False

    @property
    def estimate_choices(self) -> tuple[str, ...]:
        return self.options

    @property
    def voice_choices(self) -> tuple[str, ...]:
        return self.options or ("yes", "no")

    def _when(self) -> str:
        return f"Today is {self.asked}. The question resolves on {self.resolves}."

    def estimate_ask(self, question: str, shown: Sequence[str]) -> str:
        if not self.options:
            return (
                f"{self._when()}\nQuestion: {question}\n"
                "Before giving a number, write the strongest case that the answer is yes and the"
                " strongest case that it is no.\n"
                'Reply as JSON: {"case_for_yes": "<two sentences>", "case_for_no": "<two'
                ' sentences>", "yes_percent": <whole number from 0 to 100: the percent chance'
                " that the answer is yes>}"
            )
        one = (
            "Exactly one of these ranges will hold, listed lowest first:"
            if self.ordered
            else "Exactly one of these options will happen:"
        )
        return (
            f"{self._when()}\nQuestion: {question}\n{one}\n{_listed(shown)}\n"
            'Reply as JSON: {"chances": {"<option copied exactly>": <whole number: the percent'
            ' chance it happens>, ...one key per option, summing to 100}, "reasoning": "<two'
            ' sentences>"}'
        )

    def parse_estimate(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            if not self.options:
                return {
                    "probability": _whole_percent(data["yes_percent"], 100, "yes_percent") / 100,
                    "case_for_yes": str(data.get("case_for_yes") or "").strip(),
                    "case_for_no": str(data.get("case_for_no") or "").strip(),
                }
            raw = _object(data["chances"])
            return {
                "shares": _shares(
                    raw, self.options, lambda v, n: _whole_percent(v, 100, n), "chances"
                ),
                "reasoning": str(data.get("reasoning") or "").strip(),
            }

        return parse

    def present(self, question: str, shown: Sequence[str]) -> str:
        if not self.options:
            return f"{self._when()}\nQuestion: {question}"
        return f"{self._when()}\nQuestion: {question}\nOptions:\n{_listed(shown)}"

    def voice_reply(self, shown: Sequence[str]) -> str:
        if self.options:
            return (
                "Which option do you expect to happen?\n"
                'Reply as JSON: {"expects": "<copy one option exactly>", "reason": "<one or two'
                ' sentences in your own voice>"}'
            )
        first, second = shown
        return (
            f"Do you expect the answer to be {first} or {second}?\n"
            f'Reply as JSON: {{"expects": "{first}" or "{second}", "reason": "<one or two'
            ' sentences in your own voice>"}'
        )

    def parse_voice(self, shown: Sequence[str]) -> Parse:
        def parse(reply: Any) -> Answer:
            data = _object(reply)
            return {
                "stance": _pick(data["expects"], self.voice_choices, "expects"),
                "text": _text(data["reason"], "reason"),
            }

        return parse

    def combine(
        self, rows: Sequence[tuple[ModelRef, Answer | None]]
    ) -> ProbabilityResult | SharesResult:
        families = by_family(rows)
        if self.options:
            pooled = {
                f.name: self._pool([a["shares"] for a in f.answers]) for f in families if f.answers
            }
            every = [a["shares"] for f in families for a in f.answers]
            return SharesResult(
                self.options,
                self.ordered,
                self._pool(every) if every else None,
                tuple(families),
                pooled,
                widest(pooled, tvd, "TVD", TVD_LIMIT),
            )
        medians = {
            f.name: statistics.median(a["probability"] for a in f.answers)
            for f in families
            if f.answers
        }
        return ProbabilityResult(
            statistics.fmean(medians.values()) if medians else None,
            tuple(families),
            medians,
            widest(medians, lambda p, q: abs(p - q), "probability spread", SPREAD_LIMIT),
        )

    def _pool(self, estimates: Sequence[Mapping[str, float]]) -> dict[str, float]:
        """Ranges take the median of the chance at or below each boundary, which keeps them in
        order and summing to 1. Other options take each option's median, rescaled to sum to 1,
        or the mean when every median is 0, which no rescaling can fix."""
        if self.ordered:
            below = [
                min(
                    1.0,
                    statistics.median(sum(e[o] for o in self.options[: i + 1]) for e in estimates),
                )
                for i in range(len(self.options) - 1)
            ]
            bounds = [0.0, *below, 1.0]
            return {o: bounds[i + 1] - bounds[i] for i, o in enumerate(self.options)}
        medians = {o: statistics.median(e[o] for e in estimates) for o in self.options}
        total = sum(medians.values())
        if not total:
            return {o: statistics.fmean(e[o] for e in estimates) for o in self.options}
        return {o: m / total for o, m in medians.items()}


Question = OneIdea | AB | Forecast


def question_json(question: Question) -> dict[str, Any]:
    match question:
        case OneIdea(options=options):
            return {"kind": "one-idea", "options": list(options)}
        case AB(variants=variants):
            return {"kind": "ab", "variants": list(variants)}
        case Forecast(asked=asked, resolves=resolves, options=options, ordered=ordered):
            fields = {"kind": "forecast", "asked": str(asked), "resolves": str(resolves)}
            return fields | ({"options": list(options), "ordered": ordered} if options else {})


def question_from_json(raw: dict[str, Any]) -> Question:
    match raw["kind"]:
        case "one-idea":
            return OneIdea(tuple(raw["options"]))
        case "ab":
            a, b = raw["variants"]
            return AB((a, b))
        case "forecast":
            return Forecast(
                date.fromisoformat(raw["asked"]),
                date.fromisoformat(raw["resolves"]),
                tuple(raw.get("options", ())),
                raw.get("ordered", False),
            )
        case kind:
            raise ValueError(f"unknown question kind {kind!r}")


@dataclass(frozen=True)
class Poll:
    panel: str
    question: Question
    text: str
    """The question as the Seed words it."""
    situation: str
    """The Seed text."""
    seed: int
    models: tuple[ModelRef, ...]
    batch: bool
    """Send the calls of engines with Batches as one Batch, not live."""
    anchors: tuple[Anchor, ...] = ()
    """Shown to split Estimates only, never to a Voice or an Expert."""

    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "panel": self.panel,
            "question": question_json(self.question),
            "text": self.text,
            "situation": self.situation,
            "seed": self.seed,
            "models": [str(m) for m in self.models],
            "batch": self.batch,
        }
        if self.anchors:
            params["anchors"] = [a.json() for a in self.anchors]
        return params

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Poll":
        return cls(
            params["panel"],
            question_from_json(params["question"]),
            params["text"],
            params["situation"],
            params["seed"],
            tuple(ModelRef.parse(m) for m in params["models"]),
            # A Poll stored before Batches has no `batch` key, and it ran every call live.
            params.get("batch", False),
            tuple(Anchor.from_json(a) for a in params.get("anchors", [])),
        )

    def batches(self, ref: ModelRef) -> bool:
        return self.batch and ENGINES[ref.engine].batch_discount is not None


def reads_people(question: "Question") -> bool:
    """Whether an Estimate is told about the Panel's people: all but a yes/no Forecast's."""
    return not (isinstance(question, Forecast) and not question.options)


def describe(panel: Panel) -> str:
    """What an Estimate is told about the people it describes."""
    match panel.source:
        case AudienceSource(text=text):
            return text
        case RecordsSource():
            return records_summary(panel)
        case ExpertsSource():
            raise ValueError("an Experts Panel gets no Estimate")


def records_summary(panel: Panel) -> str:
    n = len(panel.cards)
    lines = [f"{n} people, one per record."]
    for name in CORE:
        values = Counter(c.core[name].value for c in panel.cards if name in c.core)
        if not values:
            continue
        shares = ", ".join(f"{v} {_percent(k / n)}" for v, k in values.most_common())
        blank = n - values.total()
        lines.append(f"{name}: {shares}" + (f" ({blank} not recorded)" if blank else ""))
    transcripts = sum(isinstance(c.material, Transcript) for c in panel.cards)
    if transcripts:
        lines.append(f"{transcripts} of them gave an interview transcript.")
    return "\n".join(lines)


def _estimate_prompt(poll: Poll, panel: Panel, ask: "Ask") -> Prompt:
    """A family's Estimates repeat the people, the Seed and its Anchors and differ only in the
    question's shuffled order, so that lead is the cached part. A yes/no Forecast's Estimate
    reads no people: whether it happens isn't about them."""
    situation = poll.situation + (f"\n\n{prompt_block(poll.anchors)}" if poll.anchors else "")
    people = f"The people:\n{describe(panel)}\n\n" if reads_people(poll.question) else ""
    lead = f"{people}Situation:\n{situation}\n\n"
    return Prompt(ANALYST, lead + poll.question.estimate_ask(poll.text, ask.shown), lead)


def _voice_prompt(poll: Poll, panel: Panel, ask: "Ask") -> Prompt:
    """No two Voices share more than the opening line, which is far short of what Claude
    caches, so a Voice gets no cache marker."""
    lead = "You are role-playing one specific person answering an anonymous survey."
    return Prompt(
        f"{identity(card_of(panel, ask.persona), lead)}\n"
        "Answer exactly as this person would, from their own circumstances, knowledge, and"
        " views. Do not try to be balanced or representative: real people are often blunt,"
        " uninformed, or contrarian. Reply with JSON only.",
        f"Situation:\n{poll.situation}\n\n{poll.question.present(poll.text, ask.shown)}\n"
        + poll.question.voice_reply(ask.shown),
    )


def _expert_json(key: str, pick: str) -> str:
    return (
        "Answer as yourself, in your own voice.\n"
        f'Reply as JSON: {{"{key}": "<{pick}>", "answer": "<80 to 150 words>", "would_change":'
        ' "<what would change your mind, in one sentence>"}'
    )


EXPERT_REPLY = _expert_json("stance", f"how favourable you are, one of: {', '.join(FAVOURABILITY)}")
EXPERT_EXPECTS = _expert_json("expects", "copy the one option you expect to happen")
EXPERT_CHOOSES = _expert_json("choice", "copy the one option you choose")


@dataclass(frozen=True)
class ExpertPick:
    """What an Expert is asked to pick, from which options, and the reply it is told to give."""

    key: str
    options: tuple[str, ...]
    reply: str


def expert_pick(question: Question) -> ExpertPick:
    """A Reaction test's Expert picks one of its options (FAVOURABILITY when it gives none), a
    multi-outcome or numeric Forecast's the option it expects, any other Expert a stance."""
    match question:
        case OneIdea(options=options):
            return ExpertPick("choice", options, EXPERT_CHOOSES)
        case Forecast(options=options) if options:
            return ExpertPick("expects", options, EXPERT_EXPECTS)
        case _:
            return ExpertPick("stance", FAVOURABILITY, EXPERT_REPLY)


def _expert_prompt(poll: Poll, panel: Panel, ask: "Ask") -> Prompt:
    """The Expert's docs, its system part, repeat on a retry and in the next Poll."""
    assert isinstance(panel, ExpertsPanel)
    reply = expert_pick(poll.question).reply
    return Prompt(
        f"{identity(card_of(panel, ask.persona))}\n\nReply with JSON only.",
        f"Situation:\n{poll.situation}\n\n{poll.question.present(poll.text, ask.shown)}\n" + reply,
        "",
    )


def _parse_expert(question: Question, _shown: Sequence[str]) -> Parse:
    pick = expert_pick(question)

    def parse(reply: Any) -> Answer:
        data = _object(reply)
        return {
            "stance": _pick(data[pick.key], pick.options, pick.key),
            "answer": _text(data["answer"], "answer"),
            "would_change": str(data.get("would_change") or "").strip(),
        }

    return parse


@dataclass(frozen=True)
class AskKind:
    name: str
    tokens_out: int
    """Reply tokens for the cost estimate, at or above the most Claude Haiku 5.5 wrote for
    this kind in the P7 live runs."""
    choices: Callable[[Question], tuple[str, ...]]
    """What the call shows in a shuffled order."""
    prompt: Callable[[Poll, Panel, "Ask"], Prompt]
    parse: Callable[[Question, Sequence[str]], Parse]


ESTIMATE = AskKind(
    "estimate",
    300,
    lambda q: q.estimate_choices,
    _estimate_prompt,
    lambda q, shown: q.parse_estimate(shown),
)
VOICE = AskKind(
    "voice", 150, lambda q: q.voice_choices, _voice_prompt, lambda q, shown: q.parse_voice(shown)
)
EXPERT = AskKind("expert", 400, lambda q: q.voice_choices, _expert_prompt, _parse_expert)
KINDS: Mapping[str, AskKind] = {k.name: k for k in (ESTIMATE, VOICE, EXPERT)}


@dataclass(frozen=True)
class Ask:
    """One planned call: an Estimate, a Voice, or an Expert's answer."""

    item: str
    kind: AskKind
    model: ModelRef
    persona: int | None
    shown: tuple[str, ...]
    """The order the call shows the options or variants in."""


def spread(
    cards: Sequence[PersonaCard[Material]], models: Sequence[ModelRef], seed: int
) -> list[tuple[PersonaCard[Material], ModelRef]]:
    """Deal the families round-robin over the Personas in a seeded order, and each family's
    models round-robin over its share, so each family answers an even share and no Persona
    attribute decides which model answers."""
    rng = random.Random(f"{seed}:models")
    order, deck = list(cards), list(families(models).values())
    rng.shuffle(order)
    rng.shuffle(deck)
    dealt: list[tuple[PersonaCard[Material], ModelRef]] = []
    for i, card in enumerate(order):
        family = deck[i % len(deck)]
        dealt.append((card, family[i // len(deck) % len(family)]))
    return sorted(dealt, key=lambda pair: pair[0].persona)


def orders(choices: Sequence[str], n: int, rng: random.Random) -> list[tuple[str, ...]]:
    """`n` shuffled orders of `choices`, all different until every order has been drawn,
    so a family's repeats balance position bias."""
    distinct = min(n, math.factorial(len(choices)))
    drawn: list[tuple[str, ...]] = []
    while len(drawn) < distinct:
        order = list(choices)
        rng.shuffle(order)
        if tuple(order) not in drawn:
            drawn.append(tuple(order))
    return drawn + [rng.choice(drawn) for _ in range(n - distinct)]


def plan(poll: Poll, panel: Panel, personas: int) -> list[Ask]:
    """Every call the Poll makes. Each family's Estimates take their orders from one RNG seeded
    from the run seed and the family, and each Voice or Expert shuffles with its own RNG seeded
    from the run seed and its item, so the orders do not depend on which call runs first. A
    numeric Forecast's ranges are never shuffled, so every call shows them lowest first."""
    experts = isinstance(panel.source, ExpertsSource)
    ranges = isinstance(poll.question, Forecast) and poll.question.ordered
    asks: list[Ask] = []
    if not experts:
        choices = ESTIMATE.choices(poll.question)
        for family, models in families(poll.models).items():
            rng = random.Random(f"{poll.seed}:estimate:{family}")
            shown = (
                [choices] * ESTIMATES_PER_FAMILY
                if ranges
                else orders(choices, ESTIMATES_PER_FAMILY, rng)
            )
            asks += [
                Ask(f"estimate:{family}#{i + 1}", ESTIMATE, models[i % len(models)], None, order)
                for i, order in enumerate(shown)
            ]
    kind = EXPERT if experts else VOICE
    if personas:
        cards = subset(panel, personas, poll.seed)
        for card, model in spread(cards, poll.models, poll.seed):
            item = f"{kind.name}:{card.persona}"
            shown = list(kind.choices(poll.question))
            if not ranges:
                random.Random(f"{poll.seed}:{item}").shuffle(shown)
            asks.append(Ask(item, kind, model, card.persona, tuple(shown)))
    return asks


@dataclass(frozen=True)
class Stored:
    ask: Ask
    answer: Answer | Missing | None
    """None while the call has no final answer."""
    counted: tuple[int, int | None] | None = None
    """Claude's count of the prompt's tokens and of those through its cache marker; None
    until counted, and for engines with no counter."""


def save_asks(db: sqlite3.Connection, run_id: str, asks: Sequence[Ask]) -> None:
    db.executemany(
        "INSERT INTO asks (run_id, item, kind, model, persona, shown) VALUES (?, ?, ?, ?, ?, ?)",
        ((run_id, a.item, a.kind.name, str(a.model), a.persona, json.dumps(a.shown)) for a in asks),
    )


def _stored_answer(row: sqlite3.Row) -> Answer | Missing | None:
    match row["status"]:
        case "ok":
            return json.loads(row["answer"])
        case "missing":
            return MISSING
        case _:
            return None


def load_asks(db: sqlite3.Connection, run_id: str) -> list[Stored]:
    rows = db.execute("SELECT * FROM asks WHERE run_id = ? ORDER BY rowid", (run_id,))
    return [
        Stored(
            Ask(
                row["item"],
                KINDS[row["kind"]],
                ModelRef.parse(row["model"]),
                row["persona"],
                tuple(json.loads(row["shown"])),
            ),
            _stored_answer(row),
            None if row["prompt_tokens"] is None else (row["prompt_tokens"], row["cached_tokens"]),
        )
        for row in rows
    ]


def save_answer(db: sqlite3.Connection, run_id: str, item: str, answer: Answer | Missing) -> None:
    ok = not isinstance(answer, Missing)
    db.execute(
        "UPDATE asks SET status = ?, answer = ? WHERE run_id = ? AND item = ?",
        ("ok" if ok else "missing", json.dumps(answer) if ok else None, run_id, item),
    )


async def count(caller: Caller, run: "Run") -> None:
    """Store the engine's token count for each prompt the run has left and not counted, where
    the engine has a counter."""
    db = caller.db
    poll = Poll.from_params(run.params)
    panel = panels.load(db, poll.panel)
    todo = [s.ask for s in load_asks(db, run.id) if s.answer is None and s.counted is None]
    counts = await asyncio.gather(
        *(caller.count(a.model, a.kind.prompt(poll, panel, a)) for a in todo)
    )
    db.executemany(
        "UPDATE asks SET prompt_tokens = ?, cached_tokens = ? WHERE run_id = ? AND item = ?",
        (
            (*counted, run.id, a.item)
            for a, counted in zip(todo, counts, strict=True)
            if counted is not None
        ),
    )


def _cached(stored: Stored) -> int:
    """The prompt tokens Claude caches for this ask: its counted lead, when that is long enough
    to cache, else 0."""
    through = stored.counted[1] if stored.counted else None
    least = stored.ask.model.model.cache_min
    return through if through and least and through >= least else 0


def _lead(poll: Poll, panel: Panel, stored: Stored) -> tuple[ModelRef, str, str | None]:
    """What two calls must share to read one cache entry: the model and the cached text."""
    prompt = stored.ask.kind.prompt(poll, panel, stored.ask)
    return stored.ask.model, prompt.system, prompt.lead


def _prices(
    poll: Poll, panel: Panel, asks: Iterable[Stored], batched: Callable[[Ask], bool]
) -> list[tuple[Stored, float]]:
    """The cost of sending each of `asks`, batched or live as `batched` says.

    Live calls that share a cached lead run after the first one writes it, so only the first
    pays the write. A batched call may pay the write every time, as Anthropic gives cache hits
    in a Batch on a best-effort basis only. An engine with no token counter is charged by the
    shared token estimate.
    """
    prices: list[tuple[Stored, float]] = []
    written: set[tuple[ModelRef, str, str | None]] = set()
    for stored in asks:
        ask = stored.ask
        in_batch = batched(ask)
        if stored.counted is None:
            prompt = ask.kind.prompt(poll, panel, ask)
            dollars = ask.model.model.cost(prompt_tokens(prompt.messages), ask.kind.tokens_out)
        else:
            cached, lead = _cached(stored), _lead(poll, panel, stored)
            if not cached:
                cache = Cache()
            elif in_batch:
                cache = Cache(write_1h=cached)
            elif lead in written:
                cache = Cache(read=cached)
            else:
                cache = Cache(write_5m=cached)
                written.add(lead)
            dollars = ask.model.model.cost(stored.counted[0] - cached, ask.kind.tokens_out, cache)
        discount = ENGINES[ask.model.engine].batch_discount if in_batch else None
        prices.append((stored, dollars * (discount or 1.0)))
    return prices


def cost_estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    """A call waiting on a sent Batch costs nothing more: the Batch booked it when sent."""
    poll = Poll.from_params(run.params)
    panel = panels.load(db, poll.panel)
    held = ledger.carried(db, run.id)
    left = [s for s in load_asks(db, run.id) if s.answer is None and s.ask.item not in held.booked]
    cost: dict[str, float] = {}
    priced = _prices(poll, panel, left, lambda a: poll.batches(a.model) and a.item not in held.ever)
    for stored, price in priced:
        engine = stored.ask.model.engine
        cost[engine] = cost.get(engine, 0.0) + price
    return cost


async def work(caller: Caller, run: "Run", progress: "OnProgress") -> None:
    """Calls go live, except a batching Poll sends its Claude calls as one Batch first and
    collects it while the live calls run. A resumed run waits on the Batch it already sent,
    and finds a Batch whose create reply it lost by the marker its requests carry."""
    db = caller.db
    poll = Poll.from_params(run.params)
    panel = panels.load(db, poll.panel)
    stored = load_asks(db, run.id)
    left = [s for s in stored if s.answer is None]
    finished = len(stored) - len(left)
    progress(finished, len(stored))
    await caller.resolve(s.ask.model for s in left)

    batchable = [s for s in left if poll.batches(s.ask.model)]
    offers = [
        Offer(
            s.ask.item,
            s.ask.model,
            s.ask.kind.prompt(poll, panel, s.ask),
            price,
            s.ask.kind.parse(poll.question, s.ask.shown),
        )
        for s, price in _prices(poll, panel, batchable, lambda _ask: True)
    ]
    carried = await caller.batch(
        run.id, offers, lambda item, answer: save_answer(db, run.id, item, answer)
    )
    by_item = {s.ask.item: s.ask for s in left}

    async def one(ask: Ask) -> None:
        nonlocal finished
        prompt = ask.kind.prompt(poll, panel, ask)
        answer = await caller.call_json(
            run.id,
            ask.item,
            ask.model,
            prompt.messages,
            ask.kind.parse(poll.question, ask.shown),
            tokens_out=ask.kind.tokens_out,
            lead=prompt.lead,
        )
        save_answer(db, run.id, ask.item, answer)
        finished += 1
        progress(finished, len(stored))

    async def chain(asks: Sequence[Ask], group: asyncio.TaskGroup) -> None:
        """The first call writes the shared lead to the cache, and the rest then read it."""
        await one(asks[0])
        for ask in asks[1:]:
            group.create_task(one(ask))

    async def collect(group: asyncio.TaskGroup) -> None:
        """Collect the Batch, then retry the failed items live on the same model."""
        nonlocal finished
        retry = await carried.collect()
        finished += len(carried.items) - len(retry)
        progress(finished, len(stored))
        for item in retry:
            group.create_task(one(by_item[item]))

    chains: dict[object, list[Ask]] = {}
    for s in left:
        if s.ask.item not in carried.items:
            key = _lead(poll, panel, s) if _cached(s) else s.ask.item
            chains.setdefault(key, []).append(s.ask)
    async with asyncio.TaskGroup() as group:
        for asks in chains.values():
            group.create_task(chain(asks, group))
        if carried.items:
            group.create_task(collect(group))


def _valid(answer: Answer | Missing | None) -> Answer | None:
    return None if answer is None or isinstance(answer, Missing) else answer


def result(poll: Poll, stored: Sequence[Stored], reference: "Reference | None" = None) -> Result:
    """The combined Estimates; a yes/no Forecast's `reference` leads its headline."""
    rows = [(s.ask.model, _valid(s.answer)) for s in stored if s.ask.kind is ESTIMATE]
    combined = poll.question.combine(rows)
    if isinstance(combined, ProbabilityResult):
        return replace(combined, reference=reference)
    return combined


def lines(
    poll: Poll, panel: Panel, stored: Sequence[Stored], reference: "Reference | None"
) -> list[str]:
    """The printed outcome: the code headline and family table, or each Expert's answer."""
    if isinstance(panel, ExpertsPanel):
        return _expert_lines(panel, stored)
    outcome = result(poll, stored, reference)
    out = [outcome.headline, outcome.note, "", *outcome.table()]
    voices = [s for s in stored if s.ask.kind is VOICE]
    if voices:
        ok = sum(_valid(s.answer) is not None for s in voices)
        out += ["", f"Voices: {ok} of {len(voices)} answered · stored to quote, never counted"]
    return out


def _expert_lines(panel: ExpertsPanel, stored: Sequence[Stored]) -> list[str]:
    out: list[str] = []
    for s in stored:
        expert = card_of(panel, s.ask.persona).material
        answer = _valid(s.answer)
        small = f"  {s.ask.model} · skill version {expert.version}"
        if answer is None:
            why = "no valid answer" if isinstance(s.answer, Missing) else "not answered yet"
            out += [f"{expert.name} · {why}", small, ""]
            continue
        out += [f"{expert.name} · {answer['stance']}", small, _wrap(answer["answer"])]
        if answer["would_change"]:
            out.append(_wrap(f"Would change: {answer['would_change']}"))
        out.append("")
    return out[:-1]


def _wrap(text: str) -> str:
    return textwrap.fill(text, 98, initial_indent="  ", subsequent_indent="  ")
