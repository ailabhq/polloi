import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from polloi import budget
from polloi.store import MIGRATIONS, now, open_db, read_only, unknown_migrations

SHIPPED = sorted(f.name for f in MIGRATIONS.iterdir() if f.name.endswith(".sql"))


def applied(home: Path) -> list[str]:
    db = open_db(home, home / "none")
    return [r[0] for r in db.execute("SELECT name FROM migrations ORDER BY name")]


def test_fresh_home_gets_the_core_tables(tmp_path: Path) -> None:
    db = open_db(tmp_path / "home")
    assert [r[0] for r in db.execute("SELECT name FROM migrations ORDER BY name")] == SHIPPED
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"runs", "calls", "migrations"} <= tables


def test_openers_racing_on_a_fresh_home_all_open_it_and_migrate_it_once(tmp_path: Path) -> None:
    for attempt in range(20):
        home = tmp_path / str(attempt)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(open_db, [home] * 4))
        names = read_only(home).execute("SELECT name FROM migrations ORDER BY name")
        assert [r[0] for r in names] == SHIPPED


def test_a_read_only_connection_reads_and_refuses_an_insert(tmp_path: Path) -> None:
    open_db(tmp_path).close()
    db = read_only(tmp_path)
    assert db.execute("SELECT count(*) FROM migrations").fetchone()[0] == len(SHIPPED)
    with pytest.raises(sqlite3.OperationalError):
        db.execute("INSERT INTO migrations VALUES ('999_future.sql', ?)", (now(),))


def test_a_migrated_store_opens_while_another_connection_holds_the_write_lock(
    tmp_path: Path,
) -> None:
    open_db(tmp_path).close()
    writer = sqlite3.connect(tmp_path / "polloi.db", autocommit=True)
    writer.execute("BEGIN IMMEDIATE")
    db = open_db(tmp_path)
    assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
    writer.execute("COMMIT")


def test_unknown_migrations_names_a_row_not_in_the_shipped_names(tmp_path: Path) -> None:
    db = open_db(tmp_path)
    assert unknown_migrations(db, SHIPPED) == []
    db.execute("INSERT INTO migrations VALUES ('999_future.sql', ?)", (now(),))
    assert unknown_migrations(read_only(tmp_path), SHIPPED) == ["999_future.sql"]


def test_a_lower_numbered_migration_arriving_late_still_applies(tmp_path: Path) -> None:
    files = tmp_path / "migrations"
    files.mkdir()
    (files / "001_core.sql").write_text((MIGRATIONS / "001_core.sql").read_text())
    (files / "004_polls.sql").write_text("CREATE TABLE polls (id INTEGER PRIMARY KEY);")
    home = tmp_path / "home"
    (home / "none").mkdir(parents=True)

    db = open_db(home, files)
    db.execute("INSERT INTO polls VALUES (7)")
    db.close()
    assert applied(home) == ["001_core.sql", "004_polls.sql"]

    (files / "003_microdata.sql").write_text("CREATE TABLE microdata (id INTEGER PRIMARY KEY);")
    db = open_db(home, files)
    db.execute("INSERT INTO microdata VALUES (1)")
    assert db.execute("SELECT id FROM polls").fetchone()[0] == 7
    db.close()
    assert applied(home) == ["001_core.sql", "003_microdata.sql", "004_polls.sql"]

    open_db(home, files).close()
    assert applied(home) == ["001_core.sql", "003_microdata.sql", "004_polls.sql"]


def test_an_upgraded_home_books_its_old_spend_where_the_old_polloi_did(tmp_path: Path) -> None:
    """Before the ledger, all of an engine's month spend booked to the allowance config named
    when spend was checked: claude_credit once set, cash before. Old rows keep that rule."""
    files = tmp_path / "migrations"
    files.mkdir()
    for f in MIGRATIONS.iterdir():
        if f.name.endswith(".sql") and f.name != "010_ledger.sql":
            (files / f.name).write_text(f.read_text())
    home = tmp_path / "home"
    db = open_db(home, files)
    stamp = now()
    db.execute(
        "INSERT INTO runs (id, kind, state, params, created_at, updated_at)"
        " VALUES ('r1', 'check', 'done', '{}', ?, ?)",
        (stamp, stamp),
    )
    for engine, cost in (("claude", 6.0), ("ollama-cloud", 2.0), ("ollama-local", 0.0)):
        db.execute(
            "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, tokens_in,"
            " tokens_out, cost, started_at, ended_at, status) VALUES ('r1', ?, 0, ?, 'm', 'v',"
            " 1, 1, ?, ?, ?, 'ok')",
            (engine, engine, cost, stamp, stamp),
        )
    db.close()

    db = open_db(home)
    credit = {"cash": 5.0, "claude_credit": 6.0001, "ollama-cloud": 60.0}
    assert [o.allowance for o in budget.overruns(db, credit, {"claude": 0.001})] == [
        "claude_credit"
    ]
    with pytest.raises(budget.AllowanceFull, match="claude_credit"):
        budget.check_room(db, credit, "claude", cost=0.001)
    cash = {"cash": 6.0005, "ollama-cloud": 2.0005}
    over = budget.overruns(db, cash, {"claude": 0.001, "ollama-cloud": 0.001})
    assert sorted(o.allowance for o in over) == ["cash", "ollama-cloud"]


def test_pending_migrations_apply_by_number_not_by_name(tmp_path: Path) -> None:
    files = tmp_path / "migrations"
    files.mkdir()
    (files / "9_lanes.sql").write_text("CREATE TABLE lanes (id INTEGER PRIMARY KEY);")
    (files / "10_lanes_by_id.sql").write_text("CREATE INDEX lanes_by_id ON lanes (id);")

    open_db(tmp_path / "home", files).execute("INSERT INTO lanes VALUES (1)")


def schema(db: sqlite3.Connection) -> dict[str, object]:
    """Each table's columns as a set, since a late ALTER TABLE appends its columns, and every
    other object's SQL."""
    out: dict[str, object] = {}
    for kind, name, sql in db.execute(
        "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    ):
        columns = db.execute(f"PRAGMA table_info({name})")
        out[f"{kind} {name}"] = sorted(tuple(c)[1:] for c in columns) if kind == "table" else sql
    return out


@pytest.mark.parametrize("late", SHIPPED)
def test_a_shipped_migration_arriving_after_later_ones_leaves_a_fresh_homes_schema(
    tmp_path: Path, late: str
) -> None:
    files = tmp_path / "migrations"
    files.mkdir()
    home = tmp_path / "home"
    for name in SHIPPED:
        if name == late:
            continue
        (files / name).write_text((MIGRATIONS / name).read_text())
        try:
            open_db(home, files).close()
        except sqlite3.DatabaseError:
            # It builds on `late`, so no branch could have shipped it first.
            (files / name).unlink()

    upgraded = open_db(home, MIGRATIONS)
    assert schema(upgraded) == schema(open_db(tmp_path / "fresh"))


BACKFILL = [
    ("poll", "planned", "refused: ollama-cloud would pass its $60.00 allowance", "allowance"),
    (
        "simulation",
        "done",
        "refused: ollama-cloud would pass its $60.00 allowance",
        "report_refused",
    ),
    ("followup", "done", "refused: ollama-cloud would pass its $60.00 allowance", "allowance"),
    (
        "check",
        "paused",
        "ollama-cloud would pass its $0.0010 allowance with $0.0005 more",
        "allowance",
    ),
    ("poll", "waiting_on_batch", "cash reached its $5.00 allowance", "allowance"),
    ("simulation", "done", "ollama-cloud reached its $60.00 allowance", "report_refused"),
    ("poll", "done", "cash would pass its $5.00 allowance with $1.00 more", "report_refused"),
    ("poll", "paused", "interrupted by Ctrl-C", "interrupted"),
    ("check", "planned", "interrupted by SIGTERM", "interrupted"),
    ("simulation", "done", "Report stopped by SIGTERM", "report_interrupted"),
    ("check", "paused", "its process ended without saving", "process_ended"),
    ("followup", "planned", "its process ended without saving", "process_ended"),
    ("poll", "paused", "stopped by CancelledError: stopped", "crashed"),
    ("check", "done", "crashed: ValueError: boom · traceback in /home/logs/r.log", "crashed"),
    (
        "poll",
        "done",
        "cannot write the Report to /h/reports/r.md (Permission denied: /h)",
        "report_unwritable",
    ),
    ("simulation", "done", "run r has no Report model to write its Report with", "no_report_model"),
    (
        "poll",
        "done",
        "run r finished before polloi wrote Reports, so it has no Report-model answer to write one from",
        "no_report_model",
    ),
    (
        "check",
        "paused",
        "ollama-cloud is unreachable at http://localhost:1 (OSError())",
        "engine_down",
    ),
    (
        "poll",
        "waiting_on_batch",
        "claude needs ANTHROPIC_API_KEY in the environment",
        "engine_down",
    ),
    (
        "simulation",
        "planned",
        "ollama-cloud failed 3 attempts at ollama-cloud:gemma4 (2 slow)",
        "engine_down",
    ),
    (
        "followup",
        "done",
        "ollama-cloud is unreachable at http://localhost:1 (OSError())",
        "engine_down",
    ),
    ("check", "done", "no model gave a valid answer", "none"),
    ("draft", "done", "no draft: the Report model gave no valid Audience in 3 tries", "none"),
    ("poll", "done", None, "none"),
    ("check", "running", None, "none"),
]


def test_migration_016_backfills_each_runs_stop_cause_from_its_note(tmp_path: Path) -> None:
    files = tmp_path / "migrations"
    files.mkdir()
    for f in MIGRATIONS.iterdir():
        if f.name.endswith(".sql") and f.name != "016_stop_cause.sql":
            (files / f.name).write_text(f.read_text())
    home = tmp_path / "home"
    old = open_db(home, files)
    stamp = now()
    for i, (kind, state, note, _) in enumerate(BACKFILL):
        old.execute(
            "INSERT INTO runs (id, kind, state, params, note, created_at, updated_at)"
            " VALUES (?, ?, ?, '{}', ?, ?, ?)",
            (f"r{i}", kind, state, note, stamp, stamp),
        )
    old.close()

    upgraded = open_db(home)
    got = dict(upgraded.execute("SELECT id, stop_cause FROM runs"))
    assert got == {f"r{i}": cause for i, (*_, cause) in enumerate(BACKFILL)}
    upgraded.execute(
        "INSERT INTO runs (id, kind, state, params, created_at, updated_at)"
        " VALUES ('new', 'check', 'planned', '{}', ?, ?)",
        (stamp, stamp),
    )
    assert upgraded.execute("SELECT stop_cause FROM runs WHERE id = 'new'").fetchone()[0] == "none"
