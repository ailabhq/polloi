import csv
import io
import os
import re
import sqlite3
import urllib.request
import zipfile
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache
from http.client import HTTPResponse
from importlib import resources
from pathlib import Path
from typing import IO, Any

from polloi.panels import stata
from polloi.store import now

FIELD_LIMIT = 64 * 1024 * 1024
"""The same cell limit as Records CSVs; the csv module's limit is process-wide."""

Band = tuple[str, str]
"""A recoded value and the raw label the card keeps."""


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Sample:
    """Where a general-population Panel's Personas came from. Seed lives on the Panel."""

    dataset: str
    title: str
    doi: str | None
    version: str
    weight: str
    countries: tuple[str, ...]
    filters: tuple[str, ...]
    file: str
    """The file the user fetched or imported, as named when it was imported."""
    rows: int
    """Rows left after the country and the filters, which the draw sampled from."""
    ids: tuple[str, ...]
    """The source row id of each Persona, in Persona order."""
    traits: tuple[str, ...] = ()
    """The Traits the filters bound, on which Estimates measured worse; empty for a
    Panel drawn before Traits."""

    @staticmethod
    def from_json(raw: Mapping[str, Any]) -> "Sample":
        sample = Sample(**raw)
        return replace(
            sample,
            countries=tuple(sample.countries),
            filters=tuple(sample.filters),
            ids=tuple(sample.ids),
            traits=tuple(sample.traits),
        )


Labels = Mapping[str, Mapping[str, str]]
"""Each column's code labels as `polloi data import` read them from the user's own file."""


@dataclass(frozen=True)
class Coded:
    """A categorical column. Listed codes recode to a Band; `unstated` codes become "no stated
    lean"; every other code (refusal, no answer, not asked) leaves the attribute blank."""

    column: str
    codes: Mapping[str, Band]
    unstated: Mapping[str, str] = field(default_factory=dict[str, str])
    imported: "Callable[[Mapping[str, str]], Coded] | None" = None
    """For a column whose labels come from the user's own file: the Coded those labels make.
    Until a draw makes it, `codes` is empty."""

    def made(self, labels: Labels) -> "Coded":
        return self.imported(_Unlabelled(labels.get(self.column, {}))) if self.imported else self


@dataclass(frozen=True)
class Ranked:
    """An ordinal column cut at the weighted terciles of the country's rows into low, middle,
    and high. Unlisted codes, such as refusals, stay blank."""

    column: str
    labels: Mapping[str, str]
    """Each listed code's raw label, from lowest to highest."""
    imported: "Callable[[Mapping[str, str]], Ranked] | None" = None
    """For a column whose labels come from the user's own file: the Ranked those labels make."""

    def made(self, labels: Labels) -> "Ranked":
        return self.imported(_Unlabelled(labels.get(self.column, {}))) if self.imported else self


@dataclass(frozen=True)
class Region:
    """A region code named from the dataset's code labels. A code without a label keeps the
    code."""

    column: str
    missing: frozenset[str] = frozenset()
    imported: bool = False
    """Whether the names come from the user's own file rather than `labels/`."""
    names: Mapping[str, str] | None = None
    """The imported names, once a draw has read them."""

    def made(self, labels: Labels) -> "Region":
        return replace(self, names=labels.get(self.column, {})) if self.imported else self


@dataclass(frozen=True)
class Age:
    column: str
    surveyed: int | None = None
    """The survey year when the column holds the year of birth, not the age."""


@dataclass(frozen=True)
class Amount:
    """A money amount cut at the weighted terciles of the country's rows into low, middle, and
    high. A blank cell stays blank."""

    column: str
    reads: str
    """What the amount is, after it in the raw label, such as "family income in 2024"."""


@dataclass(frozen=True)
class Held:
    """Yes when any column holds an amount above 0, else no; blank when every column is."""

    columns: tuple[str, ...]
    holds: str
    """The raw label of yes."""
    lacks: str
    """The raw label of no."""


@dataclass(frozen=True)
class Trait:
    """A Trait measured by named survey items: each item's code gives points, and the score is
    their sum, from 0 to `most`. An item answered with an unlisted code leaves the Trait blank."""

    items: Mapping[str, Mapping[str, int]]
    reads: str
    """The card's reading of a score, formatted with `{score}`: the number with its scale."""

    @property
    def most(self) -> int:
        return sum(max(points.values()) for points in self.items.values())

    def score(self, row: Mapping[str, str]) -> int | None:
        points = [items.get(row[column].strip()) for column, items in self.items.items()]
        return None if None in points else sum(p for p in points if p is not None)


Circumstance = Coded | Held | Amount
"""What a card says of a Persona's holdings or situation, which an Audience can filter on."""


@dataclass(frozen=True)
class Values:
    """The Human Values Scale items, each 1 (very much like me) to 6 (not like me at all)."""

    openness: tuple[str, ...]
    every: tuple[str, ...]
    """All 21 items; each respondent's mean over them centres the openness items."""


@dataclass(frozen=True)
class Weight:
    column: str
    why: str | None = None
    """Why a country departs from the dataset's usual weight; the draw prints it."""


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    doi: str | None
    version: str
    licence: str
    citation: str
    get: str
    """Where the user gets the file, or the URL `polloi data fetch` downloads."""
    fetch: bool
    country: str | None
    """The column naming each row's country; None for a one-country file."""
    nation: str | None
    """The country of a one-country file."""
    weight: str
    weight_in: Mapping[str, Weight]
    """One-country draws whose weight departs from `weight`."""
    weight_across: str | None
    """The weight for an Audience over several countries; None when the file has none."""
    rows: int | None
    """Rows in this version's file; None when the version has no known count."""
    ids: tuple[str, ...]
    age: Age
    gender: Coded
    region: Region | Coded | None
    """None when the file names no region, so cards leave it out."""
    income: Coded | Ranked | Amount
    education: Coded
    lean: Coded | None
    """None when the file asks no political lean, so cards leave it out."""
    openness: Values | None
    """Values when openness is derived from the row's own answers."""
    imputes: tuple[str, ...]
    """The core attributes the draw deals each card: openness, imputed from lean, and
    temperament, dealt at random. A dataset leaves out what it neither carries nor imputes."""
    observed: Mapping[str, tuple[Coded, ...]]
    """The row's other answers a card carries as extra attributes, in card order. The first
    column with a listed code gives the value, so a follow-up and the question that routed past
    it can fill one attribute. An attribute the dataset never asks is absent."""
    circumstances: Mapping[str, Circumstance] = field(default_factory=dict[str, Circumstance])
    """Holdings and situation, carried after the observed attributes and filterable by their
    names with underscores for spaces."""
    traits: Mapping[str, Trait] = field(default_factory=dict[str, Trait])
    """Traits measured per row, carried last and filterable by score."""
    files: tuple[str, ...] = ("<file>",)
    """What `polloi data import` takes, in order."""
    reader: "Reader | None" = None
    """How the files become one CSV's lines; None for a dataset of one CSV file."""
    delimiter: str = ","

    @property
    def columns(self) -> tuple[str, ...]:
        held = [
            column
            for spec in self.circumstances.values()
            for column in (spec.columns if isinstance(spec, Held) else (spec.column,))
        ]
        named = [
            *self.ids,
            *(c for c in (self.country, self.weight, self.weight_across) if c),
            *(w.column for w in self.weight_in.values()),
            self.age.column,
            self.gender.column,
            *((self.region.column,) if self.region else ()),
            self.income.column,
            self.education.column,
            *((self.lean.column,) if self.lean else ()),
            *(self.openness.every if self.openness else ()),
            *(spec.column for specs in self.observed.values() for spec in specs),
            *held,
            *(column for trait in self.traits.values() for column in trait.items),
        ]
        return tuple(dict.fromkeys(named))

    @property
    def carries(self) -> tuple[str, ...]:
        """The core attributes its cards carry, observed, derived, or imputed, in card order."""
        return (
            "age",
            "gender",
            *(("region",) if self.region else ()),
            "income",
            "education",
            *(("lean",) if self.lean else ()),
            *(("openness",) if self.openness or "openness" in self.imputes else ()),
            *(("temperament",) if "temperament" in self.imputes else ()),
        )

    def weight_for(self, countries: tuple[str, ...]) -> Weight:
        if len(countries) == 1:
            return self.weight_in.get(countries[0], Weight(self.weight))
        if self.weight_across is None:
            raise DatasetError(f"{self.title} has no weight across countries; name one country")
        return Weight(self.weight_across)

    def _specs(self) -> Iterator[Coded | Ranked | Region]:
        for spec in (
            self.gender,
            self.region,
            self.income,
            self.education,
            self.lean,
            *(spec for specs in self.observed.values() for spec in specs),
            *self.circumstances.values(),
        ):
            if isinstance(spec, Coded | Ranked | Region):
                yield spec

    @property
    def imported(self) -> tuple[str, ...]:
        """The columns whose labels `polloi data import` reads from the user's own file."""
        return tuple(dict.fromkeys(spec.column for spec in self._specs() if spec.imported))

    def labelled(self, labels: Labels) -> "Dataset":
        """The dataset with each column whose labels come from the user's own file made from
        `labels`."""
        if not self.imported:
            return self
        return replace(
            self,
            gender=self.gender.made(labels),
            region=self.region.made(labels) if self.region else None,
            income=self.income if isinstance(self.income, Amount) else self.income.made(labels),
            education=self.education.made(labels),
            lean=self.lean.made(labels) if self.lean else None,
            observed={
                name: tuple(spec.made(labels) for spec in specs)
                for name, specs in self.observed.items()
            },
            circumstances={
                name: spec.made(labels) if isinstance(spec, Coded) else spec
                for name, spec in self.circumstances.items()
            },
        )


Reader = Callable[[Sequence[Path], Sequence[str], dict[str, dict[str, str]]], Iterator[str]]
"""A dataset's files and the columns it needs, to the lines of one CSV holding them. A reader
whose files carry value labels adds each column's to the dict it is given."""


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _bands(cuts: Mapping[str, Iterable[int]], raw: Callable[[int], str]) -> dict[str, Band]:
    return {str(code): (value, raw(code)) for value, codes in cuts.items() for code in codes}


def _same(labels: Mapping[str, str], raw: Mapping[str, str]) -> dict[str, Band]:
    """Each value's space-separated codes, keeping the codebook label as the raw label."""
    return {code: (value, raw[code]) for value, codes in labels.items() for code in codes.split()}


def _named(values: Mapping[str, str], raw: Mapping[str, str]) -> dict[str, Band]:
    """Each code's value, keeping the codebook label as the raw label."""
    return {code: (value, raw[code]) for code, value in values.items()}


def _labelled(
    labels: Mapping[str, str], values: Mapping[str, str] | None = None
) -> dict[str, Band]:
    """Each code's codebook label as its raw label and, unless `values` gives it another, as its
    value."""
    other = values or {}
    return {code: (other.get(code, label), label) for code, label in labels.items()}


def _sizes(sizes: Iterable[int]) -> dict[str, Band]:
    return {str(n): (str(n), str(n)) for n in sizes}


class _Unlabelled(dict[str, str]):
    """Labels read from the user's own file, where a code the file leaves unlabelled reads as
    itself."""

    def __missing__(self, code: str) -> str:
        return code


def _imported(
    column: str,
    codes: Callable[[Mapping[str, str]], Mapping[str, Band]],
    unstated: tuple[str, ...] = (),
) -> Coded:
    """A column whose raw labels `polloi data import` reads from the user's own file: `codes`
    makes its codes from them, and each `unstated` code keeps its label."""
    return Coded(
        column,
        {},
        imported=lambda raw: Coded(column, codes(raw), {code: raw[code] for code in unstated}),
    )


def _only(raw: Mapping[str, str], codes: Iterable[int]) -> dict[str, str]:
    """The labels of `codes`, leaving out the file's reserve codes such as don't know."""
    return {str(code): raw[str(code)] for code in codes}


RENAMED = [
    (re.compile(pattern, re.IGNORECASE), name)
    for pattern, name in [
        (r"\bNegro( black)?\b", "Black"),
        (r"\bMulatt?o(\(a\))?", "Mixed Black and White"),
        (r"\b(\w+) half-breed\b", r"Mixed \1"),
        (r"\bHalf Blood\b", "Mixed race"),
        (r"\bCross[- ]?breed\b", "Mixed race"),
        (r"\b(Roma/)?Gyps(y|ie)\b(?! or Irish Traveller)", "Roma"),
        (r"\bOriental\b", "East Asian"),
    ]
]
"""Slurs and dated names for a group in the codebooks' labels, and the name each card carries."""


def current_name(label: str) -> str:
    """The label with each slur or dated name for a group replaced by the group's current name."""
    for dated, name in RENAMED:
        label = dated.sub(name, label)
    return label


@cache
def _label_files() -> dict[tuple[str, str], dict[str, str]]:
    """Every code label under `labels/`, by dataset and column. Each file holds one source's
    labels, so each carries that source's licence."""
    labels: dict[tuple[str, str], dict[str, str]] = {}
    for file in (resources.files("polloi.panels") / "labels").iterdir():
        if not file.name.endswith(".tsv"):
            continue
        lines = file.read_text(encoding="utf-8").splitlines()
        for r in csv.DictReader(lines, delimiter="\t"):
            labels.setdefault((r["dataset"], r["column"]), {})[r["code"]] = r["label"]
    return labels


def code_labels(key: str, column: str) -> dict[str, str]:
    """The codebook label of each code of the dataset's column, from `labels/`."""
    return _label_files()[key, column]


def _listed(labels: Mapping[str, str]) -> dict[str, Band]:
    """The codes of a long country-specific list. The value drops the WVS country tag, as in
    "BR: White", and ESS's "nfs" (not further specified)."""
    plain = re.compile(r"^[A-Z]{2,3}: | nfs$")
    values = {code: UNNAMED.get(label, plain.sub("", label)) for code, label in labels.items()}
    return {code: (v, labels[code]) for code, v in values.items() if v is not None}


ISCED = ("ISCED 0-2", "ISCED 3-4", "ISCED 5+")
LOW, MIDDLE, HIGH = "low", "middle", "high"

ESS_VALUES = (
    "ipcrtiva",
    "impricha",
    "ipeqopta",
    "ipshabta",
    "impsafea",
    "impdiffa",
    "ipfrulea",
    "ipudrsta",
    "ipmodsta",
    "ipgdtima",
    "impfreea",
    "iphlppla",
    "ipsucesa",
    "ipstrgva",
    "ipadvnta",
    "ipbhprpa",
    "iprspota",
    "iplylfra",
    "impenva",
    "imptrada",
    "impfuna",
)
CITIZEN, NOT_CITIZEN = "citizen", "not a citizen"
NO_RELIGION, NO_PARTY = "none", "no party"
UNNAMED: Mapping[str, str | None] = {"I do not support anyone": NO_PARTY, "Not classifiable": None}
"""Listed answers that name no party or group: the value they recode to, or None to stay blank."""
ESS_PARTIES = (
    "prtcleat",
    "prtclebe",
    "prtclfbg",
    "prtclbhr",
    "prtclccy",
    "prtcliee",
    "prtclgfi",
    "prtclgfr",
    "prtclgde",
    "prtclegr",
    "prtclihu",
    "prtcleis",
    "prtclfie",
    "prtclfil",
    "prtclfit",
    "prtclblv",
    "prtclclt",
    "prtclbme",
    "prtclhnl",
    "prtclcno",
    "prtcljpl",
    "prtclgpt",
    "prtclbrs",
    "prtclesk",
    "prtclgsi",
    "prtclhes",
    "prtclese",
    "prtclhch",
    "prtcleua",
    "prtcldgb",
)
"""Each country's "Which party do you feel closer to?", asked of those close to one."""
GSS_PARTYID = {
    "0": "Strong Democrat",
    "1": "Not very strong Democrat",
    "2": "Independent, close to Democrat",
    "3": "Independent",
    "4": "Independent, close to Republican",
    "5": "Not very strong Republican",
    "6": "Strong Republican",
    "7": "Other party",
}
GSS_RELIG = {
    "1": "Protestant",
    "2": "Catholic",
    "3": "Jewish",
    "4": NO_RELIGION,
    "5": "Other",
    "6": "Buddhism",
    "7": "Hinduism",
    "8": "Other Eastern religions",
    "9": "Muslim/Islam",
    "10": "Orthodox Christian",
    "11": "Christian",
    "12": "Native American",
    "13": "Inter-nondenominational",
}
GSS_ATTEND = {
    "0": "Never",
    "1": "Less than once a year",
    "2": "About once or twice a year",
    "3": "Several times a year",
    "4": "About once a month",
    "5": "2-3 times a month",
    "6": "Nearly every week",
    "7": "Every week",
    "8": "Several times a week",
}
GSS_MARITAL = {
    "1": "Married",
    "2": "Widowed",
    "3": "Divorced",
    "4": "Separated",
    "5": "Never married",
}
GSS_WRKSTAT = {
    "1": "Working full time",
    "2": "Working part time",
    "3": "With a job, but not at work",
    "4": "Unemployed, laid off, looking for work",
    "5": "Retired",
    "6": "In school",
    "7": "Keeping house",
    "8": "Other",
}
GSS_HOMPOP = {**_sizes(range(1, 14)), "14": ("14 or more", "14 or more")}
WVS_Q240 = _bands(
    {"left": range(1, 5), "centre": range(5, 7), "right": range(7, 11)},
    lambda n: f"{n} on a 1 (left) to 10 (right) scale",
)
SCF_EDUC = {
    "-1": "Less than 1st grade",
    "1": "1st, 2nd, 3rd, or 4th grade",
    "2": "5th or 6th grade",
    "3": "7th or 8th grade",
    "4": "9th grade",
    "5": "10th grade",
    "6": "11th grade",
    "7": "12th grade, no diploma",
    "8": "High school graduate - high school diploma or equivalent",
    "9": "Some college but no degree",
    "10": "Associate degree in college - occupation/vocation program",
    "11": "Associate degree in college - academic program",
    "12": "Bachelor's degree",
    "13": "Master's degree",
    "14": "Professional school or doctorate degree",
}
SCF_RACE = {
    "1": "White non-Hispanic",
    "2": "Black/African-American",
    "3": "Hispanic",
    "4": "Asian",
    "5": "Other",
}
SCF_MARRIED = {
    "1": "Married or living with partner",
    "2": "Neither married nor living with partner",
}
SCF_OCCAT1 = {
    "1": "Works for someone else",
    "2": "Self-employed or partnership",
    "3": "Retired, disabled, or not working and 65 or older",
    "4": "Not working, under 65",
}


@contextmanager
def _member(path: Path, suffix: str) -> Generator[IO[bytes]]:
    """`path`, or the one `suffix` file in it when it is a zip file as downloaded."""
    if not zipfile.is_zipfile(path):
        with path.open("rb") as f:
            yield f
        return
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(suffix)]
        if len(names) != 1:
            raise DatasetError(f"{path.name} holds {len(names)} {suffix} files, not one")
        with z.open(names[0]) as f:
            yield f


def _line_writer() -> Callable[[Sequence[str]], str]:
    """A function that writes one row as a CSV line."""
    out = io.StringIO()
    writer = csv.writer(out)

    def line(cells: Sequence[str]) -> str:
        out.seek(0)
        out.truncate()
        writer.writerow(cells)
        return out.getvalue()

    return line


def _stata_file(
    files: Sequence[Path], columns: Sequence[str], labels: dict[str, dict[str, str]]
) -> Iterator[str]:
    """One Stata file, as published or zipped, with its value labels."""
    [file] = files
    if file.suffix.lower() == ".csv":
        raise DatasetError(
            f"{file.name} is a CSV file; polloi imports this dataset from its Stata (.dta)"
            " download, whose value labels give the cards their raw labels"
        )
    line = _line_writer()
    with _member(file, ".dta") as raw:
        for row in stata.columns(raw, file.name, columns, labels):
            yield line(row)


def _implicate_one(
    files: Sequence[Path], columns: Sequence[str], labels: dict[str, dict[str, str]]
) -> Iterator[str]:
    """SCF's full public file, in Stata, and its summary extract, in CSV, joined on Y1 as one
    CSV of each family's first implicate (Y1 = YY1 * 10 + 1). Columns come from the extract
    where it has them and from the full file otherwise."""
    full, extract = files
    csv.field_size_limit(FIELD_LIMIT)
    with _member(extract, ".csv") as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        reader = csv.reader(text)
        header = [c.lower() for c in next(reader, list[str]())]
        if "y1" not in header:
            raise DatasetError(f"{extract.name} is not the SCF summary extract; it lacks Y1")
        at = header.index("y1")
        families = {
            int(row[at]): dict(zip(header, row, strict=False))
            for row in reader
            if len(row) > at and row[at].isdigit() and int(row[at]) % 10 == 1
        }
    rest = [c for c in columns if c.lower() not in header]
    line = _line_writer()

    yield line(columns)
    joined = 0
    with _member(full, ".dta") as raw:
        rows = stata.columns(raw, full.name, ["Y1", *rest])
        next(rows)
        for y1, *cells in rows:
            family = families.get(int(y1)) if y1.isdigit() else None
            if family is None:
                continue
            family.update(zip((c.lower() for c in rest), cells, strict=True))
            joined += 1
            yield line([family.get(c.lower(), "") for c in columns])
    if joined != len(families):
        raise DatasetError(
            f"{full.name} holds {joined:,} of the {len(families):,} families in {extract.name};"
            " import the full file and the extract of the same release"
        )


def _ess_design(where: str) -> Weight:
    return Weight(
        "dweight",
        f"ESS11 pspwght misplaces regional shares in {where}, so this draw uses the design weight"
        " dweight, which corrects no nonresponse",
    )


# Codes and labels come from each file's codebook: the ESS11 e04_2 codebook HTML, the CES 2024
# guide and pre-election questionnaire, the WVS7 V6.0 Variables Report, and the GSS 2024 R3a
# codebook. ESS and CES labels are in labels/, one file per source; scripts/codebook-labels.py
# writes the long ESS lists. WVS and GSS labels come from the user's own Stata file at import.
# The values are polloi's own. GSS reserve codes are Stata letters (.d don't know).
DATASETS: Mapping[str, Dataset] = {
    d.key: d
    for d in (
        Dataset(
            key="ess11",
            title="ESS11",
            doi="10.21338/ess11e04_2",
            version="edition 4.2",
            licence="CC BY-NC-SA 4.0",
            citation="European Social Survey European Research Infrastructure (ESS ERIC) (2026)"
            " ESS11 - integrated file, edition 4.2. Sikt. doi:10.21338/ess11e04_2",
            get="https://doi.org/10.21338/ess11e04_2",
            fetch=False,
            country="cntry",
            nation=None,
            weight="pspwght",
            weight_in={
                "DE": _ess_design("Germany (Rheinland-Pfalz 18.5% for about 5% of Germans)"),
                "AT": _ess_design("Austria (Salzburg 12.9% for about 6% of Austrians)"),
            },
            weight_across="anweight",
            rows=50_116,
            ids=("cntry", "idno"),
            age=Age("agea"),
            gender=Coded("gndr", _named({"1": "man", "2": "woman"}, code_labels("ess11", "gndr"))),
            region=Region("region"),
            income=Coded(
                "hinctnta",
                _bands(
                    {LOW: range(1, 4), MIDDLE: range(4, 8), HIGH: range(8, 11)},
                    lambda n: f"household net income in the {_ordinal(n)} national decile",
                ),
            ),
            education=Coded(
                "edulvlb",
                _same(
                    {
                        ISCED[0]: "0 113 129 212 213 221 222 223 229",
                        ISCED[1]: "311 312 313 321 322 323 412 413 421 422 423",
                        ISCED[2]: "510 520 610 620 710 720 800",
                    },
                    code_labels("ess11", "edulvlb"),
                ),
            ),
            lean=Coded(
                "lrscale",
                _bands(
                    {"left": range(0, 4), "centre": range(4, 7), "right": range(7, 11)},
                    lambda n: f"{n} on a 0 (left) to 10 (right) scale",
                ),
                unstated=code_labels("ess11", "lrscale"),
            ),
            openness=Values(("ipcrtiva", "impfreea", "impdiffa", "ipadvnta"), ESS_VALUES),
            imputes=("temperament",),
            observed={
                "party": (
                    *(Coded(c, _listed(code_labels("ess11", c))) for c in ESS_PARTIES),
                    Coded("clsprty", _named({"2": NO_PARTY}, code_labels("ess11", "clsprty"))),
                ),
                "race/ethnicity": (Coded("anctrya1", _listed(code_labels("ess11", "anctrya1"))),),
                "religion": (
                    Coded("rlgdnm", _labelled(code_labels("ess11", "rlgdnm"))),
                    Coded("rlgblg", _named({"2": NO_RELIGION}, code_labels("ess11", "rlgblg"))),
                ),
                "attends services": (Coded("rlgatnd", _labelled(code_labels("ess11", "rlgatnd"))),),
                "marital status": (
                    Coded(
                        "maritalb",
                        _labelled(code_labels("ess11", "maritalb"), {"6": "Never married"}),
                    ),
                ),
                "employment": (Coded("mnactic", _labelled(code_labels("ess11", "mnactic"))),),
                "household size": (Coded("hhmmb", _sizes(range(1, 77))),),
                "citizenship": (
                    Coded(
                        "ctzcntr",
                        _named({"1": CITIZEN, "2": NOT_CITIZEN}, code_labels("ess11", "ctzcntr")),
                    ),
                ),
            },
        ),
        Dataset(
            key="ces2024",
            title="CES 2024",
            doi="10.7910/DVN/X11EP6",
            version="V9",
            licence="CC0 1.0",
            citation="Schaffner, Shih, Ansolabehere, Pope (2025) Cooperative Election Study"
            " Common Content, 2024. Harvard Dataverse, V9. doi:10.7910/DVN/X11EP6",
            get="https://dataverse.harvard.edu/api/access/datafile/12050325",
            fetch=True,
            country=None,
            nation="US",
            weight="commonweight",
            weight_in={},
            weight_across=None,
            rows=60_000,
            ids=("caseid",),
            age=Age("birthyr", surveyed=2024),
            gender=Coded(
                "gender4",
                _named(
                    {"1": "man", "2": "woman", "3": "non-binary", "4": "other"},
                    code_labels("ces2024", "gender4"),
                ),
            ),
            region=Region("inputstate"),
            income=Ranked("faminc_new", code_labels("ces2024", "faminc_new")),
            education=Coded(
                "educ",
                _same(
                    {ISCED[0]: "1", ISCED[1]: "2 3", ISCED[2]: "4 5 6"},
                    code_labels("ces2024", "educ"),
                ),
            ),
            lean=Coded(
                "ideo5",
                _same(
                    {"left": "1 2", "centre": "3", "right": "4 5"}, code_labels("ces2024", "ideo5")
                ),
                unstated={"6": code_labels("ces2024", "ideo5")["6"]},
            ),
            openness=None,
            imputes=("openness", "temperament"),
            observed={
                "party": (Coded("pid7", _labelled(code_labels("ces2024", "pid7"))),),
                "race/ethnicity": (Coded("race", _labelled(code_labels("ces2024", "race"))),),
                "religion": (Coded("religpew", _labelled(code_labels("ces2024", "religpew"))),),
                "attends services": (
                    Coded("pew_churatd", _labelled(code_labels("ces2024", "pew_churatd"))),
                ),
                "marital status": (Coded("marstat", _labelled(code_labels("ces2024", "marstat"))),),
                "employment": (Coded("employ", _labelled(code_labels("ces2024", "employ"))),),
                "citizenship": (
                    Coded(
                        "cit1",
                        _named({"1": CITIZEN, "2": NOT_CITIZEN}, code_labels("ces2024", "cit1")),
                    ),
                ),
            },
        ),
        Dataset(
            key="wvs7",
            title="WVS Wave 7",
            doi="10.14281/18241.24",
            version="v6.0",
            licence="WVSA terms: non-profit use, no redistribution",
            citation="Haerpfer, C. et al. (eds.) (2024) World Values Survey: Round Seven,"
            " Country-Pooled Datafile. JD Systems Institute and WVSA Secretariat."
            " Version 6.0.0. doi:10.14281/18241.24",
            get="https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp",
            fetch=False,
            country="B_COUNTRY_ALPHA",
            nation=None,
            weight="W_WEIGHT",
            weight_in={},
            weight_across=None,
            rows=97_220,
            ids=("B_COUNTRY_ALPHA", "S007"),
            age=Age("Q262"),
            gender=_imported("Q260", lambda raw: _named({"1": "man", "2": "woman"}, raw)),
            region=Region("N_REGION_ISO", frozenset({"-1", "-2", "-4", "-5"}), imported=True),
            income=_imported("Q288R", lambda raw: _named({"1": LOW, "2": MIDDLE, "3": HIGH}, raw)),
            education=_imported(
                "Q275",
                lambda raw: _same({ISCED[0]: "0 1 2", ISCED[1]: "3 4", ISCED[2]: "5 6 7 8"}, raw),
            ),
            lean=_imported("Q240", lambda _: WVS_Q240, unstated=("-1",)),
            openness=None,
            imputes=("openness", "temperament"),
            observed={
                "race/ethnicity": (
                    _imported(
                        "Q290",
                        lambda raw: _listed({c: name for c, name in raw.items() if c.isdigit()}),
                    ),
                ),
                "religion": (
                    _imported(
                        "Q289",
                        lambda raw: _labelled(
                            _only(raw, range(0, 10)), {"0": NO_RELIGION, "4": "Jewish"}
                        ),
                    ),
                ),
                "attends services": (
                    _imported("Q171", lambda raw: _labelled(_only(raw, range(1, 8)))),
                ),
                "marital status": (
                    _imported("Q273", lambda raw: _labelled(_only(raw, range(1, 7)))),
                ),
                "employment": (_imported("Q279", lambda raw: _labelled(_only(raw, range(1, 9)))),),
                "household size": (
                    Coded(
                        "Q270",
                        {
                            **_sizes(range(1, 7)),
                            **_bands({"7 or more": range(7, 90)}, lambda _: "7 persons or more"),
                        },
                    ),
                ),
                "citizenship": (
                    _imported(
                        "Q269",
                        lambda raw: _named(
                            {"1": CITIZEN, "2": NOT_CITIZEN, "3": "applied, awaiting decision"},
                            raw,
                        ),
                    ),
                ),
            },
            reader=_stata_file,
        ),
        Dataset(
            key="gss2024",
            title="GSS 2024",
            doi=None,
            version="Release 3a",
            licence="NORC GSS terms: cite, no redistribution",
            citation="NORC at the University of Chicago, General Social Survey 2024,"
            " Release 3a (July 2026). gss.norc.org",
            get="https://gss.norc.org/get-the-data/stata.html",
            fetch=False,
            country=None,
            nation="US",
            weight="wtssnrps",
            weight_in={},
            weight_across=None,
            rows=None,
            ids=("id",),
            age=Age("age"),
            gender=_imported("sex", lambda raw: _named({"1": "man", "2": "woman"}, raw)),
            region=_imported(
                "region",
                lambda raw: _named(
                    {"1": "Northeast", "2": "Midwest", "3": "South", "4": "West"}, raw
                ),
            ),
            income=Ranked(
                "income16", {}, imported=lambda raw: Ranked("income16", _only(raw, range(1, 27)))
            ),
            education=_imported(
                "degree", lambda raw: _same({ISCED[0]: "0", ISCED[1]: "1", ISCED[2]: "2 3 4"}, raw)
            ),
            lean=_imported(
                "polviews",
                lambda raw: _same({"left": "1 2 3", "centre": "4", "right": "5 6 7"}, raw),
                unstated=(".d",),
            ),
            openness=None,
            imputes=("openness", "temperament"),
            observed={
                "party": (_imported("partyid", lambda raw: _named(GSS_PARTYID, raw)),),
                "race/ethnicity": (
                    _imported(
                        "race", lambda raw: _named({"1": "White", "2": "Black", "3": "Other"}, raw)
                    ),
                ),
                "religion": (_imported("relig", lambda raw: _named(GSS_RELIG, raw)),),
                "attends services": (_imported("attend", lambda raw: _named(GSS_ATTEND, raw)),),
                "marital status": (_imported("marital", lambda raw: _named(GSS_MARITAL, raw)),),
                "employment": (_imported("wrkstat", lambda raw: _named(GSS_WRKSTAT, raw)),),
                # Each half of the 2024 sample answered one wording of the household question.
                "household size": (Coded("hompop", GSS_HOMPOP), Coded("hompop_exp", GSS_HOMPOP)),
                # `uscitzn` asks the foreign-born; `citizen`, in the ISSP module, half the sample.
                "citizenship": (
                    _imported("uscitzn", lambda raw: _named({"1": CITIZEN, "2": NOT_CITIZEN}, raw)),
                    _imported("citizen", lambda raw: _named({"1": CITIZEN, "2": NOT_CITIZEN}, raw)),
                ),
            },
            reader=_stata_file,
        ),
        Dataset(
            key="scf2025",
            title="SCF 2025",
            doi="10.17016/8799.1",
            version="public data of 9 Oct 2026, implicate 1",
            licence="Public domain (US federal government work)",
            citation="Board of Governors of the Federal Reserve System (2026) 2025 Survey of"
            " Consumer Finances. doi:10.17016/8799.1",
            get="https://www.federalreserve.gov/econres/scfindex.htm",
            fetch=False,
            country=None,
            nation="US",
            weight="WGT",
            weight_in={},
            weight_across=None,
            rows=4_360,
            ids=("YY1",),
            # Demographics are the reference person's; income, holdings, and the risk answer,
            # "you (and your partner)", are the family's.
            age=Age("AGE"),
            gender=Coded("HHSEX", {"1": ("man", "Male"), "2": ("woman", "Female")}),
            region=None,
            income=Amount("INCOME", "family income in 2024, in 2025 dollars"),
            education=Coded(
                "EDUC",
                _same(
                    {
                        ISCED[0]: "-1 1 2 3 4 5 6 7",
                        ISCED[1]: "8 9",
                        ISCED[2]: "10 11 12 13 14",
                    },
                    SCF_EDUC,
                ),
            ),
            lean=None,
            # SCF asks no values items and no lean, and a random temperament beside a real
            # risk score would contradict it.
            openness=None,
            imputes=(),
            observed={
                "race/ethnicity": (Coded("RACE", _labelled(SCF_RACE)),),
                "marital status": (Coded("MARRIED", _labelled(SCF_MARRIED)),),
                "employment": (Coded("OCCAT1", _labelled(SCF_OCCAT1)),),
                "household size": (
                    Coded("X101", {**_sizes(range(1, 12)), "12": ("12 or more", "12 or more")}),
                ),
            },
            circumstances={
                # A retail investor holds stocks or stock or mixed funds outside retirement
                # accounts.
                "stocks": Held(
                    ("HSTOCKS", "STMUTF", "COMUTF"),
                    "holds stocks, or stock or mixed mutual funds, outside retirement accounts",
                    "holds no stocks, and no stock or mixed mutual funds, outside retirement"
                    " accounts",
                ),
                "home": Coded(
                    "HOUSECL",
                    {
                        "1": ("owns", "owns ranch/farm/mobile home/house/condo/coop/etc."),
                        "2": ("does not own", "otherwise"),
                    },
                ),
                "retirement account": Held(
                    ("HRETQLIQ",),
                    "has IRAs, thrift accounts, or pensions with a balance",
                    "has no IRA, thrift account, or pension with a balance",
                ),
                "net worth": Amount("NETWORTH", "family net worth, in 2025 dollars"),
            },
            traits={
                "risk tolerance": Trait(
                    {"X7557": {"-1": 0, **{str(n): n for n in range(1, 11)}}},
                    "{score} on 0–10 willingness to take financial risks"
                    " (0 = not at all, 10 = very)",
                ),
                # The Big Three; don't know and refused, combined in the public file, count as
                # wrong.
                "financial literacy": Trait(
                    {
                        "X7558": {"5": 1, "1": 0, "-2": 0},
                        "X7559": {"1": 1, "3": 0, "5": 0, "-2": 0},
                        "X7560": {"5": 1, "1": 0, "3": 0, "-2": 0},
                    },
                    "{score} of 3 basic finance questions answered correctly",
                ),
            },
            files=("<full-file>", "<extract-file>"),
            reader=_implicate_one,
        ),
    )
}
TRAITS = frozenset(name for data in DATASETS.values() for name in data.traits)
"""Every Trait a dataset measures, by card name. A card reads a Trait's score with its scale."""


def cache_file(home: Path, data: Dataset) -> Path:
    return home / "cache" / f"{data.key}.csv"


def labels_file(home: Path, data: Dataset) -> Path:
    """The code labels `polloi data import` read from the user's own file."""
    return home / "cache" / f"{data.key}.labels.tsv"


class NotImported(DatasetError):
    def __init__(self, data: Dataset, state: str = "is not in the cache") -> None:
        how = (
            f"run: polloi data fetch {data.key}"
            if data.fetch
            else f"download it from {data.get}, then run: {import_command(data)}"
        )
        super().__init__(f"{data.title} {state}; {how}")


def import_command(data: Dataset) -> str:
    return f"polloi data import {data.key} {' '.join(data.files)}"


@dataclass(frozen=True)
class Cached:
    file: str
    rows: list[dict[str, str]]
    labels: Labels = field(default_factory=dict[str, Mapping[str, str]])


def read_cache(db: sqlite3.Connection, home: Path, data: Dataset) -> Cached:
    row = db.execute(
        "SELECT file FROM imports WHERE dataset = ? ORDER BY id DESC LIMIT 1", (data.key,)
    ).fetchone()
    path = cache_file(home, data)
    if row is None or not path.exists():
        raise NotImported(data)
    labels = _read_labels(home, data) if data.imported else {}
    csv.field_size_limit(FIELD_LIMIT)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not set(data.columns) <= set(reader.fieldnames or ()):
            raise NotImported(data, "is cached without columns this version of polloi reads")
        return Cached(row["file"], list(reader), labels)


def _read_labels(home: Path, data: Dataset) -> dict[str, dict[str, str]]:
    path = labels_file(home, data)
    if not path.exists():
        raise NotImported(data, "is cached without the code labels this version of polloi reads")
    labels: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            labels.setdefault(r["column"], {})[r["code"]] = r["label"]
    return labels


def _write_labels(path: Path, data: Dataset, labels: Labels, name: str) -> None:
    """The imported columns' labels, each slur or dated name for a group renamed. Refuses a file
    that labels none of them, such as one saved as CSV first."""
    if not any(column in labels for column in data.imported):
        raise DatasetError(
            f"{name} holds no value labels for {data.title}; import the Stata file as published"
        )
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["column", "code", "label"])
        for column in data.imported:
            for code, label in labels.get(column, {}).items():
                writer.writerow([column, code, current_name(label)])


def trim(
    db: sqlite3.Connection,
    home: Path,
    data: Dataset,
    source: Iterable[str],
    name: str,
    expect: int | None = None,
    labels: Labels | None = None,
) -> int:
    """Write the dataset's needed columns from `source` to the cache, record the import, and
    return the row count. For a dataset whose labels come from the user's file, also write the
    `labels` the source's reader found. The cache changes only once the whole file has been read
    and, when `expect` is given, held exactly that many rows."""
    csv.field_size_limit(FIELD_LIMIT)
    reader = csv.reader(source, delimiter=data.delimiter)
    path = cache_file(home, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    labelled = labels_file(home, data)
    labelled_partial = labelled.with_suffix(".partial")
    rows = 0
    try:
        header = next(reader, None) or []
        where = {column.lower(): i for i, column in enumerate(header)}
        missing = [c for c in data.columns if c.lower() not in where]
        if missing:
            raise DatasetError(
                f"{name} is not the {data.title} file this version reads;"
                f" it lacks {', '.join(missing)}"
            )
        picks = [where[c.lower()] for c in data.columns]
        with partial.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(data.columns)
            for row in reader:
                if len(row) != len(header):
                    raise DatasetError(
                        f"{name} line {reader.line_num} has {len(row)} fields, not {len(header)}"
                    )
                writer.writerow([_whole(row[i]) for i in picks])
                rows += 1
        if expect is not None and rows != expect:
            raise DatasetError(
                f"{name} has {rows:,} rows, not the {expect:,} of {data.title} {data.version};"
                " the cache is unchanged"
            )
        if data.imported:
            _write_labels(labelled_partial, data, labels or {}, name)
            os.replace(labelled_partial, labelled)
        os.replace(partial, path)
    except csv.Error as e:
        raise DatasetError(f"{name} line {reader.line_num} is not readable CSV: {e}") from e
    finally:
        partial.unlink(missing_ok=True)
        labelled_partial.unlink(missing_ok=True)
    db.execute(
        "INSERT INTO imports (dataset, file, rows, imported_at) VALUES (?, ?, ?, ?)",
        (data.key, name, rows, now()),
    )
    return rows


def _whole(cell: str) -> str:
    """A whole-number float such as 3.0 as 3: a Stata or SPSS file saved as CSV can write its
    codes as floats."""
    return cell[:-2] if cell.endswith(".0") and cell[:-2].lstrip("-").isdigit() else cell


def import_files(db: sqlite3.Connection, home: Path, data: Dataset, files: Sequence[Path]) -> int:
    """Cache the dataset from the files `data.files` names, in that order."""
    if len(files) != len(data.files):
        raise DatasetError(f"{data.title} takes {len(data.files)} files: {import_command(data)}")
    name = " + ".join(f.name for f in files)
    if data.reader is not None:
        labels: dict[str, dict[str, str]] = {}
        lines = data.reader(files, data.columns, labels)
        return trim(db, home, data, lines, name, labels=labels)
    [file] = files
    with file.open(encoding="utf-8", errors="replace", newline="") as source:
        return trim(db, home, data, source, name)


def fetch(db: sqlite3.Connection, home: Path, data: Dataset) -> int:
    """Download the dataset into the cache, refusing a download that ends short."""
    if data.rows is None:
        raise DatasetError(f"{data.title} has no known row count to check a download against")
    # Dataverse answers 403 to urllib's default User-Agent.
    request = urllib.request.Request(data.get, headers={"User-Agent": "polloi"})
    with urllib.request.urlopen(request, timeout=60) as response:
        name = response.headers.get_filename() or data.key
        return trim(db, home, data, _lines(response, name), name, data.rows)


def _lines(response: HTTPResponse, name: str) -> Iterator[str]:
    """The response's lines. http.client ends them quietly when the connection drops, so a
    body shorter than its Content-Length raises here."""
    promised = response.headers.get("Content-Length")
    got = 0
    for line in response:
        got += len(line)
        yield line.decode("utf-8", errors="replace")
    if promised is not None and got != int(promised):
        raise DatasetError(
            f"the download of {name} stopped after {got:,} of {int(promised):,} bytes;"
            " the cache is unchanged"
        )
