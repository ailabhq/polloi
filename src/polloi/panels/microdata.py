import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, cast

from polloi.panels.audience import STANDARD, AudienceError
from polloi.panels.cards import ACTIVITY, CORE, Attr, PersonaCard, Provenance, impute
from polloi.panels.datasets import (
    DATASETS,
    Age,
    Amount,
    Cached,
    Coded,
    Dataset,
    DatasetError,
    Held,
    Ranked,
    Region,
    Sample,
    Values,
    code_labels,
)

KEYS = {"name", "top", "dataset", "country", "filters"}
FILTERABLE = ("age", "gender", "region", "income", "education", "lean")
"""The core attributes a filter takes, where the dataset carries them."""
AGE_BANDS = ((18, "under 18"), (25, "18-24"), (35, "25-34"), (45, "35-44"), (55, "45-54"))
UNSTATED = "no stated lean"
LEAN_TILT = -0.145
"""Meta-analytic correlation of openness with conservatism (Osborne, Satherley & Sibley)."""
OVERSIZE = 0.25


class TooFewRows(DatasetError):
    """A size above the rows that match the country and filters."""


Bounds = tuple[int | None, int | None]
"""The least and most kept, either open."""


@dataclass(frozen=True)
class Filters:
    age_min: int | None = None
    age_max: int | None = None
    values: Mapping[str, frozenset[str]] = field(default_factory=dict[str, frozenset[str]])
    """Allowed recoded values per core attribute or circumstance, by card name."""
    scores: Mapping[str, Bounds] = field(default_factory=dict[str, Bounds])
    """The scores kept per Trait, by card name."""

    def keeps(self, age: int | None, attrs: Mapping[str, Attr], scores: Mapping[str, int]) -> bool:
        if not _within((self.age_min, self.age_max), age):
            return False
        if not all(_within(bounds, scores.get(name)) for name, bounds in self.scores.items()):
            return False
        return all(
            name in attrs and attrs[name].value in allowed for name, allowed in self.values.items()
        )

    def describe(self) -> tuple[str, ...]:
        bounds = [("age", (self.age_min, self.age_max)), *self.scores.items()]
        ranges = [
            f"{name} {sign} {bound}"
            for name, (least, most) in bounds
            for sign, bound in ((">=", least), ("<=", most))
            if bound is not None
        ]
        listed = [f"{name} in {', '.join(sorted(v))}" for name, v in self.values.items()]
        return tuple(ranges + listed)


def _within(bounds: Bounds, value: int | None) -> bool:
    least, most = bounds
    if least is None and most is None:
        return True
    return (
        value is not None and (least is None or value >= least) and (most is None or value <= most)
    )


@dataclass(frozen=True)
class GeneralAudience:
    """An Audience whose Personas are whole rows of public survey microdata."""

    name: str | None
    top: str
    dataset: Dataset
    countries: tuple[str, ...]
    filters: Filters
    description: str


def general_audience(front: Mapping[Any, Any], description: str) -> GeneralAudience:
    """The general-population Audience in an Audience file's parsed front matter, which names
    a dataset, and description."""
    unknown = set(front) - KEYS
    if unknown:
        raise AudienceError(
            f"a general-population Audience takes {', '.join(sorted(KEYS))};"
            f" unknown: {', '.join(sorted(map(str, unknown)))}"
        )
    key = str(front["dataset"])
    if key not in DATASETS:
        raise AudienceError(f"unknown dataset {key!r}; datasets are {', '.join(DATASETS)}")
    data = DATASETS[key]
    raw_countries: Any = front.get("country", data.nation)
    if raw_countries is None:
        raise AudienceError(f"{data.title} covers many countries; name one under country")
    countries = tuple(
        str(c).upper()
        for c in (
            cast(list[Any], raw_countries) if isinstance(raw_countries, list) else [raw_countries]
        )
    )
    if data.nation is not None and countries != (data.nation,):
        raise AudienceError(f"{data.title} covers {data.nation} only, not {', '.join(countries)}")
    # Refuses several countries in a file that has no weight across countries.
    data.weight_for(countries)
    tops = {**{name: name for name in data.carries}, **{_key(name): name for name in data.traits}}
    top = str(front.get("top", "lean" if data.lean else "income"))
    if top not in tops:
        raise AudienceError(f"top must be one of {', '.join(tops)}, which {data.title} carries")
    name = front.get("name")
    return GeneralAudience(
        name=None if name is None else str(name),
        top=tops[top],
        dataset=data,
        countries=countries,
        filters=_filters(front.get("filters"), data),
        description=description,
    )


def _key(name: str) -> str:
    """The name an Audience file gives a circumstance or Trait: its card name, with
    underscores for spaces."""
    return name.replace(" ", "_")


def _filters(raw: Any, data: Dataset) -> Filters:
    if raw is None:
        return Filters()
    if not isinstance(raw, dict):
        raise AudienceError("filters map attributes to the values to keep")
    given = cast(dict[Any, Any], raw)
    listed_names = {
        **{name: name for name in FILTERABLE if name in data.carries},
        **{_key(name): name for name in data.circumstances},
    }
    traits = {_key(name): name for name in data.traits}
    takes = [*listed_names, *traits]
    unknown = set(map(str, given)) - set(takes)
    if unknown:
        raise AudienceError(
            f"filters take {', '.join(takes)}; unknown: {', '.join(sorted(unknown))}"
        )
    values: dict[str, frozenset[str]] = {}
    scores: dict[str, Bounds] = {}
    age_min = age_max = None
    for key, spec in given.items():
        if key == "age":
            age_min, age_max = _bounds(spec, "filter age takes {min: N, max: N} in whole years")
        elif key in traits:
            name = traits[key]
            most = data.traits[name].most
            low, high = bounds = _bounds(
                spec, f"filter {key} takes {{min: N, max: N}} with whole scores from 0 to {most}"
            )
            if any(b is not None and not 0 <= b <= most for b in bounds):
                raise AudienceError(f"filter {key} scores run from 0 to {most}")
            if low is not None and high is not None and low > high:
                raise AudienceError(f"filter {key} has min {low} above max {high}")
            scores[name] = bounds
        else:
            listed = cast(list[Any], spec) if isinstance(spec, list) else [spec]
            values[listed_names[key]] = frozenset(map(_value, listed))
    return Filters(age_min, age_max, values, scores)


def _bounds(spec: Any, form: str) -> Bounds:
    if not isinstance(spec, dict) or not set(cast(dict[Any, Any], spec)) <= {"min", "max"}:
        raise AudienceError(form)
    bounds = cast(dict[str, Any], spec)
    if not all(type(v) is int for v in bounds.values()):
        raise AudienceError(form)
    return bounds.get("min"), bounds.get("max")


def _value(given: Any) -> str:
    """A listed filter value as a card holds it. YAML reads yes and no as true and false."""
    if isinstance(given, bool):
        return "yes" if given else "no"
    return str(given)


@dataclass
class Respondent:
    """One survey row on its way to a card; `attrs`, the core attributes, and `extra` fill in
    as the recodes run."""

    id: str
    country: str
    weight: float
    age: int | None
    attrs: dict[str, Attr]
    extra: dict[str, Attr]
    scores: dict[str, int]
    """Each Trait's score."""
    row: Mapping[str, str]

    @property
    def every(self) -> dict[str, Attr]:
        return {**self.attrs, **self.extra}


def draw_microdata(
    audience: GeneralAudience, cached: Cached, size: int, seed: int
) -> tuple[tuple[PersonaCard[None], ...], Sample]:
    """Sample whole rows by systematic PPS on the survey weight. An answer the row lacks stays
    blank; only attributes the dataset does not carry are imputed."""
    data = audience.dataset.labelled(cached.labels)
    weight = data.weight_for(audience.countries).column
    people = [
        _recode(data, row, weight)
        for row in cached.rows
        if (row[data.country] if data.country else data.nation) in audience.countries
    ]
    found = {p.country for p in people}
    if missing := [c for c in audience.countries if c not in found]:
        codes = sorted({row[data.country] for row in cached.rows}) if data.country else []
        raise DatasetError(
            f"{data.title} has no rows for {', '.join(missing)}; its countries are"
            f" {', '.join(codes)}"
        )
    _rank(data, people)
    _check_filters(audience.filters, people)
    frame = [p for p in people if p.weight > 0 and audience.filters.keeps(p.age, p.every, p.scores)]
    if size > len(frame):
        raise TooFewRows(
            f"only {len(frame)} {data.title} rows match the country and filters;"
            f" draw at most {len(frame)} Personas"
        )
    rng = random.Random(seed)
    picked = [frame[i] for i in pps([p.weight for p in frame], size, rng)]
    if "openness" in data.imputes:
        _impute_openness(rng, data, people, picked)
    if "temperament" in data.imputes:
        dealt = impute(rng, STANDARD["temperament"], size)
        for p, temperament in zip(picked, dealt, strict=True):
            p.attrs["temperament"] = temperament
    activity = impute(rng, ACTIVITY, size)
    order = [*data.observed, *data.circumstances, *data.traits]
    cards = tuple(
        PersonaCard(
            persona=n,
            core={name: p.attrs[name] for name in CORE if name in p.attrs},
            activity=act,
            extra={name: p.extra[name] for name in order if name in p.extra},
            material=None,
        )
        for n, (p, act) in enumerate(zip(picked, activity, strict=True), 1)
    )
    sample = Sample(
        dataset=data.key,
        title=data.title,
        doi=data.doi,
        version=data.version,
        weight=weight,
        countries=audience.countries,
        filters=audience.filters.describe(),
        file=cached.file,
        rows=len(frame),
        ids=tuple(p.id for p in picked),
        traits=tuple(audience.filters.scores),
    )
    return cards, sample


def oversized(size: int, sample: Sample) -> bool:
    return size > OVERSIZE * sample.rows


def pps(weights: Sequence[float], n: int, rng: random.Random) -> list[int]:
    """n distinct indices by randomised systematic PPS: each index is included with probability
    n * weight / total, and an index whose probability would pass 1 is always included."""
    certain: list[int] = []
    rest = [i for i, w in enumerate(weights) if w > 0]
    while True:
        k = n - len(certain)
        total = sum(weights[i] for i in rest)
        big = [i for i in rest if weights[i] * k >= total]
        if not big or k == 0:
            break
        certain += big
        rest = [i for i in rest if weights[i] * k < total]
    if k == 0:
        return certain
    rng.shuffle(rest)
    step = total / k
    point = rng.random() * step
    picked: list[int] = []
    reached = 0.0
    for j, i in enumerate(rest):
        reached = math.inf if j == len(rest) - 1 else reached + weights[i]
        if reached > point:
            picked.append(i)
            point += step
            if len(picked) == k:
                break
    return certain + picked


def _recode(data: Dataset, row: Mapping[str, str], weight: str) -> Respondent:
    age = _age(data.age, row)
    found = {
        "age": Attr(_age_band(age), str(age), "observed") if age is not None else None,
        "gender": _coded(data.gender, row),
        "region": _region(data.region, data.key, row) if data.region else None,
        "income": _coded(data.income, row) if isinstance(data.income, Coded) else None,
        "education": _coded(data.education, row),
        "lean": _coded(data.lean, row) if data.lean else None,
    }
    circumstances = {
        name: _circumstance(spec, row)
        for name, spec in data.circumstances.items()
        if not isinstance(spec, Amount)
    }
    scores = {
        name: score
        for name, trait in data.traits.items()
        if (score := trait.score(row)) is not None
    }
    traits = {
        name: Attr(str(score), data.traits[name].reads.format(score=score), "observed")
        for name, score in scores.items()
    }
    number = _number(row[weight]) or 0.0
    return Respondent(
        id=":".join(row[c] for c in data.ids),
        country=row[data.country] if data.country else str(data.nation),
        weight=number,
        age=age,
        attrs={name: attr for name, attr in found.items() if attr is not None},
        extra={
            **_observed(data, row),
            **{name: attr for name, attr in circumstances.items() if attr is not None},
            **traits,
        },
        scores=scores,
        row=row,
    )


def _number(cell: str) -> float | None:
    try:
        number = float(cell)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _circumstance(spec: Coded | Held, row: Mapping[str, str]) -> Attr | None:
    if isinstance(spec, Coded):
        return _coded(spec, row)
    amounts = [n for column in spec.columns if (n := _number(row[column])) is not None]
    if not amounts:
        return None
    held = any(n > 0 for n in amounts)
    return Attr("yes" if held else "no", spec.holds if held else spec.lacks, "observed")


def _age(spec: Age, row: Mapping[str, str]) -> int | None:
    try:
        number = int(row[spec.column])
    except ValueError:
        return None
    age = spec.surveyed - number if spec.surveyed else number
    return age if 0 < age < 120 else None


def _age_band(age: int) -> str:
    for limit, band in AGE_BANDS:
        if age < limit:
            return band
    return "55-64" if age < 65 else "65+"


def _coded(spec: Coded, row: Mapping[str, str]) -> Attr | None:
    code = row[spec.column].strip()
    if code in spec.codes:
        value, raw = spec.codes[code]
        return Attr(value, raw, "observed")
    if code in spec.unstated:
        return Attr(UNSTATED, spec.unstated[code], "observed")
    return None


def _observed(data: Dataset, row: Mapping[str, str]) -> dict[str, Attr]:
    """Each observed attribute the row answers, from the first of its columns that does."""
    found = {
        name: next((attr for spec in specs if (attr := _coded(spec, row))), None)
        for name, specs in data.observed.items()
    }
    return {name: attr for name, attr in found.items() if attr is not None}


def _region(spec: Region | Coded, key: str, row: Mapping[str, str]) -> Attr | None:
    if isinstance(spec, Coded):
        return _coded(spec, row)
    code = row[spec.column].strip()
    if not code or code in spec.missing:
        return None
    names = spec.names if spec.names is not None else code_labels(key, spec.column)
    return Attr(names.get(code, code), code, "observed")


def _check_filters(filters: Filters, people: list[Respondent]) -> None:
    for name, wanted in filters.values.items():
        seen = {attrs[name].value for p in people if name in (attrs := p.every)}
        if unknown := wanted - seen:
            shown = ", ".join(sorted(seen)[:40])
            raise AudienceError(
                f"filter {name}: no rows have {', '.join(sorted(unknown))}; values here: {shown}"
            )


def _rank(data: Dataset, people: list[Respondent]) -> None:
    """Cut ranked income, money amounts, and ESS openness at weighted terciles within each
    country."""
    by_country: dict[str, list[Respondent]] = {}
    for p in people:
        by_country.setdefault(p.country, []).append(p)
    amounts = {name: s for name, s in data.circumstances.items() if isinstance(s, Amount)}
    for group in by_country.values():
        income = data.income
        if not isinstance(income, Coded):
            scores = [_ranked(income, p.row) for p in group]
            for p, attr in zip(group, _tercile(group, "income", scores, "observed"), strict=True):
                if attr:
                    p.attrs["income"] = attr
        for name, spec in amounts.items():
            scores = [_ranked(spec, p.row) for p in group]
            for p, attr in zip(group, _tercile(group, "income", scores, "observed"), strict=True):
                if attr:
                    p.extra[name] = attr
        if data.openness is not None:
            scores = [_openness(data.openness, p.row) for p in group]
            for p, attr in zip(group, _tercile(group, "openness", scores, "derived"), strict=True):
                if attr:
                    p.attrs["openness"] = attr


Scored = tuple[float, str]
"""A score to rank by and the raw label the card keeps."""


def _tercile(
    group: list[Respondent], bands: str, scores: list[Scored | None], provenance: Provenance
) -> list[Attr | None]:
    """Each score's band among the standard bands of `bands`, cut at the weighted terciles."""
    pairs = sorted((s[0], p.weight) for s, p in zip(scores, group, strict=True) if s)
    total = sum(w for _, w in pairs)
    cuts: list[float] = []
    reached = 0.0
    for value, w in pairs:
        reached += w
        while len(cuts) < 2 and reached >= total * (len(cuts) + 1) / 3:
            cuts.append(value)
    named = tuple(STANDARD[bands])
    return [
        Attr(named[sum(s[0] > c for c in cuts)], s[1], provenance) if s else None for s in scores
    ]


def _ranked(spec: Ranked | Amount, row: Mapping[str, str]) -> Scored | None:
    code = row[spec.column].strip()
    if isinstance(spec, Amount):
        amount = _number(code)
        if amount is None:
            return None
        sign = "-" if amount < 0 else ""
        return amount, f"{sign}${abs(amount):,.0f} {spec.reads}"
    labels = list(spec.labels)
    return (labels.index(code), spec.labels[code]) if code in spec.labels else None


def _openness(spec: Values, row: Mapping[str, str]) -> Scored | None:
    """The mean of the openness items minus the mean of all 21, each reversed so that a higher
    number means more like me; centring removes each respondent's own use of the scale."""

    def liked(column: str) -> int | None:
        code = row[column].strip()
        return 7 - int(code) if code in {"1", "2", "3", "4", "5", "6"} else None

    own = [liked(c) for c in spec.openness]
    every = [v for c in spec.every if (v := liked(c)) is not None]
    if any(v is None for v in own) or not every:
        return None
    score = sum(v for v in own if v is not None) / len(own) - sum(every) / len(every)
    return score, f"{score:+.2f} centred openness to change, Human Values Scale"


def _impute_openness(
    rng: random.Random, data: Dataset, people: list[Respondent], picked: list[Respondent]
) -> None:
    """Openness tilted by lean: z_open = r * z_right + sqrt(1 - r^2) * noise, where z_right is
    the weighted, within-country standardised left-right score and is 0 without a stated lean."""
    stats: dict[str, tuple[float, float]] = {}
    for country in {p.country for p in picked}:
        rights = [(_right(data, p), p.weight) for p in people if p.country == country]
        scored = [(s, w) for s, w in rights if s is not None]
        total = sum(w for _, w in scored) or 1.0
        mean = sum(s * w for s, w in scored) / total
        sd = math.sqrt(sum(w * (s - mean) ** 2 for s, w in scored) / total) or 1.0
        stats[country] = mean, sd
    low, high = NormalDist().inv_cdf(1 / 3), NormalDist().inv_cdf(2 / 3)
    bands = tuple(STANDARD["openness"])
    for p in picked:
        right = _right(data, p)
        mean, sd = stats[p.country]
        z = (right - mean) / sd if right is not None else 0.0
        z_open = LEAN_TILT * z + math.sqrt(1 - LEAN_TILT**2) * rng.gauss()
        band = bands[(z_open > low) + (z_open > high)]
        p.attrs["openness"] = Attr(band, band, "imputed")


def _right(data: Dataset, p: Respondent) -> float | None:
    if data.lean is None:
        return None
    code = p.row[data.lean.column].strip()
    return float(code) if code in data.lean.codes else None
