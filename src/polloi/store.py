import sqlite3
import time
from collections.abc import Collection
from contextlib import closing
from datetime import UTC, datetime
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

MIGRATIONS = resources.files("polloi") / "migrations"
BUSY_TIMEOUT = 30


class StoreError(Exception):
    """`polloi.db` cannot be opened, such as in a read-only POLLOI_HOME."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def open_db(home: Path, migrations: Traversable = MIGRATIONS) -> sqlite3.Connection:
    migrate(home, migrations)
    return connect(home)


def migrate(home: Path, migrations: Traversable = MIGRATIONS) -> None:
    """Apply, in the order of their numbers, every migration file the `migrations` table does
    not list. The write lock is taken only while a file is pending, so a store with nothing to
    apply opens alongside a writer without waiting on it.

    Names, not PRAGMA user_version, track what ran: sibling branches add numbered files
    independently, so a lower number can arrive after a higher one.
    """
    with closing(connect(home)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at TEXT)")
        applied = _applied(db)
        pending = (
            f for f in migrations.iterdir() if f.name.endswith(".sql") and f.name not in applied
        )
        for file in sorted(pending, key=lambda f: (int(f.name.split("_", 1)[0]), f.name)):
            db.execute("BEGIN IMMEDIATE")
            try:
                if not db.execute(
                    "SELECT 1 FROM migrations WHERE name = ?", (file.name,)
                ).fetchone():
                    db.executescript(file.read_text())
                    db.execute("INSERT INTO migrations VALUES (?, ?)", (file.name, now()))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise


def connect(home: Path) -> sqlite3.Connection:
    """A read-write connection to `home/polloi.db` that applies no migration."""
    path = home / "polloi.db"
    try:
        home.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, autocommit=True, timeout=BUSY_TIMEOUT)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        _use_wal(db)
    except (OSError, sqlite3.DatabaseError) as e:
        raise StoreError(f"cannot open {path} ({e})") from e
    return db


def _use_wal(db: sqlite3.Connection) -> None:
    """Two processes switching a fresh store to WAL at once each hold a lock the other needs,
    so SQLite fails one at once instead of waiting; that one tries again."""
    deadline = time.monotonic() + BUSY_TIMEOUT
    while True:
        try:
            db.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as e:
            if e.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def read_only(home: Path) -> sqlite3.Connection:
    """A connection to `home/polloi.db` that SQLite refuses every write on."""
    path = home / "polloi.db"
    try:
        db = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode=ro", uri=True, autocommit=True, timeout=BUSY_TIMEOUT
        )
        db.row_factory = sqlite3.Row
    except sqlite3.DatabaseError as e:
        raise StoreError(f"cannot open {path} ({e})") from e
    return db


def unknown_migrations(db: sqlite3.Connection, shipped: Collection[str]) -> list[str]:
    """Migrations the store lists that are not in `shipped`: a newer polloi has written to it."""
    return sorted(_applied(db) - set(shipped))


def _applied(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM migrations")}
