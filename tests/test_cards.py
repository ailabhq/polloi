import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from polloi import panels
from polloi.panels.audience import draw_niche, parse_audience
from polloi.panels.cards import (
    AudiencePanel,
    AudienceSource,
    RecordsPanel,
    RecordsSource,
    card_json,
    source_json,
    subset,
)
from polloi.panels.records import draw_records
from polloi.store import open_db

EXAMPLES = Path(__file__).parent.parent / "examples"
AUDIENCE = EXAMPLES / "audiences" / "cycling-commuters.md"


def audience_panel(size: int, seed: int = 7) -> AudiencePanel:
    text = AUDIENCE.read_text()
    audience = parse_audience(text)
    source = AudienceSource(AUDIENCE.name, text, audience.top)
    return AudiencePanel("p", seed, source, draw_niche(audience, size, seed))


@pytest.mark.parametrize(("size", "n"), [(200, 30), (200, 7), (97, 50), (10, 10)])
def test_subset_keeps_top_attribute_proportions_within_one_persona(size: int, n: int) -> None:
    panel = audience_panel(size)
    assert isinstance(panel.source, AudienceSource)
    top = panel.source.top
    picked = subset(panel, n, seed=11)

    assert len(picked) == n
    assert len({card.persona for card in picked}) == n
    whole = Counter(card.attrs[top].value for card in panel.cards)
    part = Counter(card.attrs[top].value for card in picked)
    for value, k in whole.items():
        assert abs(part[value] - n * k / size) < 1, value
    assert subset(panel, n, seed=11) == picked


def test_subset_refuses_more_personas_than_the_panel_has() -> None:
    with pytest.raises(ValueError, match="1 to 10"):
        subset(audience_panel(10), 11, seed=1)


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE personas SET card = '{}' WHERE panel = 'p'",
        "DELETE FROM personas WHERE panel = 'p' AND persona = 40",
        "INSERT INTO personas SELECT panel, 41, card FROM personas WHERE persona = 1",
        "INSERT INTO personas SELECT panel, 0, card FROM personas WHERE persona = 1",
        "INSERT OR REPLACE INTO personas SELECT panel, persona, '{}' FROM personas WHERE persona = 1",
        "DELETE FROM panels WHERE name = 'p'",
        "INSERT OR REPLACE INTO panels SELECT name, 8, source_kind, source, 41, created_at"
        " FROM panels",
    ],
)
def test_saved_panel_loads_identical_and_never_changes_in_place(
    db: sqlite3.Connection, change: str
) -> None:
    panel = audience_panel(40)
    panels.save(db, panel)
    assert panels.load(db, "p") == panel

    with pytest.raises(panels.PanelExists):
        panels.save(db, audience_panel(40, seed=8))
    db.execute("PRAGMA foreign_keys = OFF")
    with pytest.raises(sqlite3.IntegrityError, match="never changes in place"):
        db.execute(change)
    assert panels.load(db, "p") == panel


def test_a_stored_card_holding_material_its_source_never_gives_is_refused(
    db: sqlite3.Connection,
) -> None:
    panel = audience_panel(1)
    kind, source = source_json(panel.source)
    card = card_json(panel.cards[0]) | {
        "expert": {"name": "Ada", "folder": "/ada", "version": "1", "opinions": "", "voice": ""}
    }
    db.execute(
        "INSERT INTO panels VALUES ('mixed', 7, ?, ?, 1, '2026-11-19')", (kind, json.dumps(source))
    )
    db.execute("INSERT INTO personas VALUES ('mixed', 1, ?)", (json.dumps(card),))
    with pytest.raises(ValueError, match="Panel mixed Persona 1 holds expert material"):
        panels.load(db, "mixed")


def test_records_panel_round_trips_with_its_source(db: sqlite3.Connection) -> None:
    cards, source = draw_records(EXAMPLES / "records" / "interviews.csv", None, seed=1)
    panels.save(db, RecordsPanel("r", 1, source, cards))
    loaded = panels.load(db, "r")
    assert isinstance(loaded.source, RecordsSource)
    assert loaded.cards == cards
    assert [listing.name for listing in panels.all_panels(db)] == ["r"]
