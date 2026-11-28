import json
import re
import sqlite3
from dataclasses import dataclass

from polloi.panels.cards import (
    Panel,
    Source,
    card_json,
    label,
    panel_from_json,
    source_from_json,
    source_json,
)
from polloi.store import now
from polloi.words import plural

SLUG = 64
"""The most characters a new Panel name may have."""


class PanelExists(Exception):
    """A Panel of this name is stored already, and a Panel never changes in place."""


@dataclass(frozen=True)
class Listing:
    name: str
    size: int
    seed: int
    source: Source
    created_at: str


def save(db: sqlite3.Connection, panel: Panel) -> None:
    kind, source = source_json(panel.source)
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute(
            "INSERT INTO panels (name, seed, source_kind, source, size, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (panel.name, panel.seed, kind, json.dumps(source), len(panel.cards), now()),
        )
        db.executemany(
            "INSERT INTO personas (panel, persona, card) VALUES (?, ?, ?)",
            (
                (panel.name, c.persona, json.dumps(card_json(c)))
                for c in sorted(panel.cards, key=lambda c: c.persona)
            ),
        )
        db.execute("COMMIT")
    except sqlite3.IntegrityError as e:
        db.execute("ROLLBACK")
        raise PanelExists(panel.name) from e
    except BaseException:
        db.execute("ROLLBACK")
        raise


def exists(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM panels WHERE name = ?", (name,)).fetchone() is not None


def slug_ok(name: str) -> bool:
    """Whether `name` may name a new Panel: 1 to 64 lowercase letters, digits, and hyphens.
    Panels drawn before the rule keep their names."""
    return re.fullmatch(f"[a-z0-9-]{{1,{SLUG}}}", name) is not None


def next_free(db: sqlite3.Connection, stem: str) -> str:
    """`stem` while no Panel has it, else the first free `stem-2`, `stem-3`, …, with `stem` cut
    to keep the name within a slug's length."""
    name, n = stem, 1
    while exists(db, name):
        n += 1
        suffix = f"-{n}"
        name = stem[: SLUG - len(suffix)] + suffix
    return name


def headline(panel: Panel) -> str:
    personas = plural(len(panel.cards), "Persona")
    return f"Panel {panel.name} · {personas} · {label(panel.source)} · seed {panel.seed}"


def all_panels(db: sqlite3.Connection) -> list[Listing]:
    return [
        Listing(
            name=row["name"],
            size=row["size"],
            seed=row["seed"],
            source=source_from_json(row["source_kind"], json.loads(row["source"])),
            created_at=row["created_at"],
        )
        for row in db.execute("SELECT * FROM panels ORDER BY created_at DESC")
    ]


def load(db: sqlite3.Connection, name: str) -> Panel:
    row = db.execute("SELECT * FROM panels WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise KeyError(name)
    cards = [
        (r["persona"], json.loads(r["card"]))
        for r in db.execute(
            "SELECT persona, card FROM personas WHERE panel = ? ORDER BY persona", (name,)
        )
    ]
    source = source_from_json(row["source_kind"], json.loads(row["source"]))
    return panel_from_json(name, row["seed"], source, cards)
