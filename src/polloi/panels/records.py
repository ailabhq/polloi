import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

from polloi import inputs
from polloi.panels.cards import (
    ACTIVITY,
    CORE,
    Attr,
    PersonaCard,
    RecordsSource,
    Transcript,
    impute,
    take,
)

CUT = 6000
"""About 1.5k tokens of transcript per Persona."""
SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?=\s|$)")
WORD_END = re.compile(r"\S(?=\s)")
TRANSCRIPT_SUFFIXES = {".txt", ".md"}
FIELD_LIMIT = 64 * 1024 * 1024
"""Characters allowed in one CSV cell; the csv module's 131,072 default rejects a pasted
transcript."""


class RecordsError(inputs.InputError):
    pass


@dataclass(frozen=True)
class Record:
    core: dict[str, Attr]
    extra: dict[str, Attr]
    transcript: Transcript | None


def cut(text: str, limit: int = CUT) -> str:
    """At most `limit` characters, ending at the last sentence end, else the last word end,
    in the second half of the budget; a hard cut at `limit` when neither is there."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    for boundary in (SENTENCE_END, WORD_END):
        ends = [m.end() for m in boundary.finditer(head) if limit // 2 <= m.end() <= limit]
        if ends:
            return text[: ends[-1]]
    return text[:limit]


def read_records(path: Path) -> list[Record]:
    if path.is_dir():
        files = sorted(
            p
            for p in path.iterdir()
            if p.suffix.lower() in TRANSCRIPT_SUFFIXES
            and not p.name.startswith(".")
            and p.is_file()
        )
        if not files:
            raise RecordsError(f"{path} holds no .txt or .md transcripts")
        return [_transcript(f) for f in files]
    if not path.is_file():
        raise RecordsError(f"{path} is not a file or folder")
    if path.suffix.lower() == ".csv":
        return _csv_rows(path)
    return [_transcript(path)]


def _transcript(file: Path) -> Record:
    try:
        text = file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise RecordsError(f"{file} is not UTF-8 text ({e.reason} at byte {e.start})") from e
    return Record({}, {}, Transcript(file.name, cut(text)))


def _csv_rows(path: Path) -> list[Record]:
    csv.field_size_limit(FIELD_LIMIT)
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except csv.Error as e:
        raise RecordsError(f"{path} is not a readable CSV: {e}") from e
    records: list[Record] = []
    for row in rows:
        attrs = {
            column.strip().lower(): Attr(value, value, "observed")
            for column, cell in row.items()
            if column and isinstance(cell, str) and (value := cut(cell))
        }
        if not attrs:
            continue
        core = {name: attrs[name] for name in CORE if name in attrs}
        extra = {name: a for name, a in attrs.items() if name not in CORE}
        records.append(Record(core, extra, None))
    if not records:
        raise RecordsError(f"{path} has no rows under its header")
    return records


def draw_records(
    path: Path, size: int | None, seed: int
) -> tuple[tuple[PersonaCard[Transcript | None], ...], RecordsSource]:
    records = read_records(path)
    rng = random.Random(seed)
    chosen = take(records, size, rng)
    activity = impute(rng, ACTIVITY, len(chosen))
    cards = tuple(
        PersonaCard(i, r.core, act, r.extra, r.transcript)
        for i, (r, act) in enumerate(zip(chosen, activity, strict=True), 1)
    )
    return cards, RecordsSource(str(path.resolve()), len(records))
