"""The Seed and Audience files in `$POLLOI_HOME/seeds/` and `$POLLOI_HOME/audiences/`, which the UI
lists, edits, and creates, and which the CLI reads by path."""

import re
import sqlite3
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from polloi import inputs, seed
from polloi.panels import audience, microdata
from polloi.panels.audience import Audience
from polloi.panels.datasets import Dataset, DatasetError, cache_file, import_command
from polloi.panels.microdata import GeneralAudience
from polloi.seed import Seed

MAX_BYTES = audience.MAX_BYTES
"""The largest file the UI reads, so one stray file cannot stall the list. It is the Audience
cap; a Seed that big would fill every prompt it goes into."""
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAX_SLUG = 64

Parsed = Seed | Audience | GeneralAudience

SEED_TEMPLATE = """\
---
# question: what a Poll asks every Persona. A Seed without it cannot start a Poll.
question: Should the council close Main Street to through traffic?
# stance_question: what a Simulation's Personas give a private 0 to 10 Stance on.
# A Seed without it cannot start a Simulation.
stance_question: Should the council close Main Street to through traffic?
# events: news pinned above every feed in one round of a Simulation, from round 2.
events:
  - label: Traffic study
    round: 2
    source: Local paper
    text: The council's traffic study says the closure adds 6 minutes to cross-town trips.
---

The situation every Persona reads before the question. Say where, who, and what is proposed.
"""

AUDIENCE_TEMPLATE = """\
---
name: new-audience
top: age
attributes:
  age:
    18-34: 30
    35-54: 40
    55+: 30
---

Who these people are, in a sentence or two.
"""


def _audience(text: str) -> Audience | GeneralAudience:
    front, description = audience.front_matter(text)
    if "dataset" in front:
        return microdata.general_audience(front, description)
    return audience.niche_audience(front, description)


@dataclass(frozen=True)
class Folder:
    dir: str
    noun: str
    template: str
    parse: Callable[[str], Parsed]
    keys: Callable[[Collection[str]], Collection[str]]
    """The front matter keys a file with these keys may have."""
    uses: str
    """SQL giving each file name and the run or Panel that used it, newest first."""

    def href(self, name: str) -> str:
        """The page that edits the file `name` in this folder."""
        return f"/{self.dir}/{quote(name)}"


FOLDERS = {
    f.dir: f
    for f in (
        Folder(
            "seeds",
            "Seed",
            SEED_TEMPLATE,
            seed.parse_seed,
            lambda _: seed.KEYS,
            "SELECT json_extract(params, '$.seed_file'), id FROM runs"
            " WHERE json_extract(params, '$.seed_file') IS NOT NULL ORDER BY created_at DESC",
        ),
        Folder(
            "audiences",
            "Audience",
            AUDIENCE_TEMPLATE,
            _audience,
            lambda keys: microdata.KEYS if "dataset" in keys else audience.KEYS,
            "SELECT json_extract(source, '$.file'), name FROM panels"
            " WHERE source_kind = 'audience' ORDER BY created_at DESC",
        ),
    )
}


@dataclass(frozen=True)
class Opened:
    text: str | None
    """None when the UI cannot show the file: it is past MAX_BYTES, not UTF-8, unreadable, or
    a link to a file outside its folder. `problem` then says which."""
    modified: int
    """The file's modified time in nanoseconds, which a save compares."""
    problem: str | None
    parsed: Parsed | None


@dataclass(frozen=True)
class Row:
    file: str
    opened: Opened
    used: tuple[str, ...]
    """The runs that used a Seed, or the Panels drawn from an Audience, newest first."""
    uncached: Dataset | None
    """The dataset a general-population Audience draws from, when it is not imported yet."""

    @property
    def modified(self) -> str:
        return datetime.fromtimestamp(self.opened.modified / 1e9, UTC).strftime("%Y-%m-%d %H:%M")

    @property
    def command(self) -> str | None:
        """The CLI command that puts the uncached dataset in the cache."""
        data = self.uncached
        if data is None:
            return None
        return f"polloi data fetch {data.key}" if data.fetch else import_command(data)


@dataclass(frozen=True)
class Changed:
    """A save refused because the file changed on disk since the editor loaded it."""

    current: Opened | None
    """The file as it is now; None when it was deleted."""


@dataclass(frozen=True)
class Refused:
    text: str


def listing(home: Path, folder: Folder, db: sqlite3.Connection) -> list[Row]:
    """Every `*.md` file directly in the folder, newest modified first."""
    used: dict[str, list[str]] = {}
    for file, by in db.execute(folder.uses):
        used.setdefault(file, []).append(by)
    where = home / folder.dir
    names = [p.name for p in where.glob("*.md") if named(p.name) and p.is_file()]
    rows = (_row(home, folder, db, name, used.get(name, [])) for name in names)
    return sorted((r for r in rows if r is not None), key=lambda r: r.opened.modified, reverse=True)


def _row(
    home: Path, folder: Folder, db: sqlite3.Connection, name: str, used: list[str]
) -> Row | None:
    opened = read(home / folder.dir / name, folder)
    if opened is None:
        return None
    uncached = None
    if isinstance(opened.parsed, GeneralAudience):
        data = opened.parsed.dataset
        imported = db.execute("SELECT 1 FROM imports WHERE dataset = ?", (data.key,)).fetchone()
        if imported is None or not cache_file(home, data).exists():
            uncached = data
    return Row(name, opened, tuple(used), uncached)


def named(name: str) -> bool:
    """Whether `name` is a file name the UI shows: a visible `*.md` name with no folder in it."""
    return (
        name.endswith(".md")
        and not name.startswith(".")
        and "\x00" not in name
        and Path(name).name == name
    )


def find(home: Path, folder: Folder, name: str) -> Opened | None:
    """The listed file called `name`, or None when there is none."""
    file = home / folder.dir / name
    return read(file, folder) if named(name) and file.is_file() else None


def read(file: Path, folder: Folder) -> Opened | None:
    """The file as the CLI reads it, with CRLF line endings read as \\n, or None when it was
    deleted since it was listed."""
    try:
        stat = file.stat()
    except FileNotFoundError:
        return None
    modified = stat.st_mtime_ns
    target = file.resolve()
    if not target.is_relative_to(file.parent.resolve()):
        problem = (
            f"{file.name} links to {target}, outside {folder.dir}/; polloi ui does not open it"
        )
        return Opened(None, modified, problem, None)
    if stat.st_size > MAX_BYTES:
        problem = f"{file.name} is {stat.st_size:,} bytes; the most polloi ui reads is 64 KiB"
        return Opened(None, modified, problem, None)
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        return Opened(None, modified, f"{file.name} is not UTF-8 text", None)
    except OSError as e:
        return Opened(None, modified, f"polloi ui cannot read {file.name}: {e.strerror}", None)
    try:
        return Opened(text, modified, None, folder.parse(text))
    except (inputs.InputError, DatasetError) as e:
        return Opened(text, modified, _located(text, folder, str(e)), None)


def _located(text: str, folder: Folder, problem: str) -> str:
    """`problem` with the line it is on. YAML errors carry theirs; an unknown key is found here."""
    if problem.startswith("line "):
        return problem
    match = inputs.FRONT_MATTER.match(text.removeprefix("\ufeff"))
    if match is None:
        return problem
    loader: Any = yaml.SafeLoader(match[1] or "")
    try:
        node = loader.get_single_node()
    except (yaml.YAMLError, RecursionError):
        # Front matter the parser refused for its nesting, which composing it here would recurse.
        return problem
    finally:
        loader.dispose()
    if not isinstance(node, yaml.MappingNode):
        return problem
    lines = {k.value: k.start_mark.line + inputs.FIRST_LINE for k, _ in node.value}
    allowed = folder.keys(lines)
    unknown = [line for key, line in lines.items() if key not in allowed]
    return f"line {min(unknown)}: {problem}" if unknown else problem


def save(home: Path, folder: Folder, name: str, text: str, loaded: int) -> Changed | Refused | None:
    """Writes `text` over the file the editor loaded at modified time `loaded`, whether or not
    it parses. Writes nothing when the file changed on disk since, or is one the UI cannot
    show."""
    current = find(home, folder, name)
    if current is None:
        return Changed(None)
    if current.modified != loaded:
        return Changed(current)
    if current.text is None:
        return Refused(str(current.problem))
    if refused := _too_big(text):
        return refused
    try:
        (home / folder.dir / name).write_text(text, encoding="utf-8")
    except OSError as e:
        return Refused(f"polloi ui cannot write {folder.dir}/{name}: {e.strerror}")
    return None


def create(home: Path, folder: Folder, name: str, text: str) -> str | Refused:
    """Writes `text` to a new file `name`.md and returns its file name. Never overwrites."""
    name = name.strip().removesuffix(".md")
    if not (SLUG.fullmatch(name) and len(name) <= MAX_SLUG):
        return Refused(
            f"a new file name is up to {MAX_SLUG} lower-case letters, digits, and single"
            " hyphens, such as main-street"
        )
    if refused := _too_big(text):
        return refused
    file = home / folder.dir / f"{name}.md"
    try:
        file.parent.mkdir(exist_ok=True)
        with open(file, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        return Refused(f"{folder.dir}/{file.name} exists; pick a new name")
    except OSError as e:
        return Refused(f"polloi ui cannot write {folder.dir}/{file.name}: {e.strerror}")
    return file.name


def _too_big(text: str) -> Refused | None:
    size = len(text.encode())
    if size > MAX_BYTES:
        return Refused(f"the text is {size:,} bytes; the most polloi ui saves is 64 KiB")
    return None
