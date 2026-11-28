import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Generic, Literal, TypeVar

from polloi import inputs
from polloi.panels.datasets import Sample

Provenance = Literal["observed", "derived", "imputed"]

CORE = ("age", "gender", "region", "income", "education", "lean", "openness", "temperament")
ACTIVITY: Mapping[str, float] = {"lurker": 50, "occasional": 30, "active": 20}


@dataclass(frozen=True)
class Attr:
    value: str
    raw: str
    provenance: Provenance


@dataclass(frozen=True)
class Transcript:
    file: str
    text: str


@dataclass(frozen=True)
class ExpertDocs:
    name: str
    folder: str
    version: str
    opinions: str
    voice: str


Material = Transcript | ExpertDocs | None
M = TypeVar("M", bound=Material, covariant=True)
"""Covariant, so a reader of any card takes PersonaCard[Material]. Pyright infers a type
parameter of a frozen dataclass invariant, so the class declares M the old way."""


@dataclass(frozen=True)
class PersonaCard(Generic[M]):  # noqa: UP046
    """One Persona; `M` is what its Panel's source gives it besides attributes."""

    persona: int
    core: Mapping[str, Attr]
    """Blank core attributes are absent."""
    activity: Attr
    extra: Mapping[str, Attr]
    material: M

    @property
    def attrs(self) -> dict[str, Attr]:
        return {**self.core, "activity": self.activity, **self.extra}


@dataclass(frozen=True)
class AudienceSource:
    file: str
    text: str
    """The Audience file as drawn, so the Panel outlives edits to the file."""
    top: str
    sample: Sample | None = None
    """The microdata rows of a general-population Audience; None for a niche Audience."""


@dataclass(frozen=True)
class RecordsSource:
    path: str
    records: int


@dataclass(frozen=True)
class ExpertsSource:
    folders: tuple[str, ...]


Source = AudienceSource | RecordsSource | ExpertsSource


@dataclass(frozen=True)
class AudiencePanel:
    name: str
    seed: int
    source: AudienceSource
    cards: tuple[PersonaCard[None], ...]


@dataclass(frozen=True)
class RecordsPanel:
    name: str
    seed: int
    source: RecordsSource
    cards: tuple[PersonaCard[Transcript | None], ...]
    """A transcript record's card holds its Transcript; a CSV row's holds None."""


@dataclass(frozen=True)
class ExpertsPanel:
    name: str
    seed: int
    source: ExpertsSource
    cards: tuple[PersonaCard[ExpertDocs], ...]


Panel = AudiencePanel | RecordsPanel | ExpertsPanel


def label(source: Source) -> str:
    match source:
        case AudienceSource(file=file):
            return f"Audience {file}"
        case RecordsSource(path=path):
            return f"Records {path.rstrip('/').rsplit('/', 1)[-1]}"
        case ExpertsSource(folders=folders):
            return "Experts " + ", ".join(f.rstrip("/").rsplit("/", 1)[-1] for f in folders)


def allocate[K: Hashable](weights: Mapping[K, float], n: int) -> dict[K, int]:
    """Split n by weight with largest remainders, so each count is within 1 of its share."""
    total = sum(weights.values())
    exact = {key: n * w / total for key, w in weights.items()}
    counts = {key: int(share) for key, share in exact.items()}
    order = sorted(exact, key=lambda key: counts[key] - exact[key])
    for key in order[: n - sum(counts.values())]:
        counts[key] += 1
    return counts


def impute(rng: random.Random, spread: Mapping[str, float], n: int) -> list[Attr]:
    """n imputed values dealt from a spread by largest remainder, in seeded order."""
    pool = [value for value, k in allocate(spread, n).items() for _ in range(k)]
    rng.shuffle(pool)
    return [Attr(value, value, "imputed") for value in pool]


class TooMany(inputs.InputError):
    """More items than a Panel holds, with no size to sample them down to."""

    def __init__(self, have: int) -> None:
        super().__init__(
            f"{have:,} Personas is more than a Panel holds; the most is"
            f" {inputs.MAX_PANEL:,}, so pass --size N to draw a sample"
        )
        self.have = have


def take[T](items: Sequence[T], size: int | None, rng: random.Random) -> list[T]:
    """Every item when size is None or above the count, else a seeded sample in item order.
    Refuses, when size is None, more items than a Panel holds."""
    if size is None and len(items) > inputs.MAX_PANEL:
        raise TooMany(len(items))
    if size is None or size >= len(items):
        return list(items)
    return [items[i] for i in sorted(rng.sample(range(len(items)), size))]


def subset(panel: Panel, n: int, seed: int) -> tuple[PersonaCard[Material], ...]:
    """n Personas in the Panel's proportions on the Audience's top attribute.

    The returned cards carry their Persona numbers, which a run records.
    """
    if not 0 < n <= len(panel.cards):
        raise ValueError(f"a subset of Panel {panel.name} takes 1 to {len(panel.cards)} Personas")
    top = panel.source.top if isinstance(panel.source, AudienceSource) else None
    groups: dict[str | None, list[PersonaCard[Material]]] = {}
    for card in panel.cards:
        attr = card.attrs.get(top) if top else None
        groups.setdefault(attr.value if attr else None, []).append(card)
    quotas = allocate({key: float(len(cards)) for key, cards in groups.items()}, n)
    rng = random.Random(seed)
    picked = [card for key, cards in groups.items() for card in rng.sample(cards, quotas[key])]
    return tuple(sorted(picked, key=lambda card: card.persona))


def card_json(card: PersonaCard[Material]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "core": {name: asdict(a) for name, a in card.core.items()},
        "activity": asdict(card.activity),
        "extra": {name: asdict(a) for name, a in card.extra.items()},
    }
    match card.material:
        case Transcript():
            out["transcript"] = asdict(card.material)
        case ExpertDocs():
            out["expert"] = asdict(card.material)
        case None:
            pass
    return out


def panel_from_json(
    name: str, seed: int, source: Source, cards: Sequence[tuple[int, dict[str, Any]]]
) -> Panel:
    """The Panel of a stored source and its stored cards, refusing a card that holds material
    its source never gives."""

    def parse[M: Material](
        key: str | None, material: Callable[[Any], M]
    ) -> tuple[PersonaCard[M], ...]:
        out: list[PersonaCard[M]] = []
        for persona, raw in cards:
            if stray := ({"transcript", "expert"} - {key}) & raw.keys():
                raise ValueError(
                    f"Panel {name} Persona {persona} holds {', '.join(stray)} material"
                )
            out.append(
                PersonaCard(
                    persona,
                    {attr: Attr(**a) for attr, a in raw["core"].items()},
                    Attr(**raw["activity"]),
                    {attr: Attr(**a) for attr, a in raw["extra"].items()},
                    material(raw.get(key) if key else None),
                )
            )
        return tuple(out)

    match source:
        case AudienceSource():
            return AudiencePanel(name, seed, source, parse(None, lambda _: None))
        case RecordsSource():
            transcripts = parse("transcript", lambda raw: Transcript(**raw) if raw else None)
            return RecordsPanel(name, seed, source, transcripts)
        case ExpertsSource():
            return ExpertsPanel(name, seed, source, parse("expert", lambda raw: ExpertDocs(**raw)))


def source_json(source: Source) -> tuple[str, dict[str, Any]]:
    match source:
        case AudienceSource():
            return "audience", asdict(source)
        case RecordsSource():
            return "records", asdict(source)
        case ExpertsSource():
            return "experts", {"folders": list(source.folders)}


def source_from_json(kind: str, raw: dict[str, Any]) -> Source:
    match kind:
        case "audience":
            sample = raw.get("sample")
            return AudienceSource(
                raw["file"], raw["text"], raw["top"], sample and Sample.from_json(sample)
            )
        case "records":
            return RecordsSource(**raw)
        case "experts":
            return ExpertsSource(tuple(raw["folders"]))
        case _:
            raise ValueError(f"unknown Panel source {kind!r}")
