"""The calls ledger and the Batch records: every statement on `calls`, `batches`,
`batch_items` and `batch_sends` that books, settles or waits on a call."""

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from polloi import engines
from polloi.store import now

if TYPE_CHECKING:
    from polloi.engines import Missing, ModelRef, Reply

Book = Callable[[str, float], str | None]
"""The allowance a call on `engine` books to; raises when it has no room for `cost` more."""


def reserve(
    db: sqlite3.Connection,
    run_id: str,
    item: str,
    attempt: int,
    ref: "ModelRef",
    version: str,
    cost: float,
    book: Book,
) -> int:
    """Book a call about to be sent as pending at its estimated `cost`, and return its
    row. Raises when its allowance has no room, counting other pending rows at theirs."""
    db.execute("BEGIN IMMEDIATE")
    try:
        row = _pending(db, run_id, item, attempt, ref, version, cost, book)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return row


def _pending(
    db: sqlite3.Connection,
    run_id: str,
    item: str,
    attempt: int,
    ref: "ModelRef",
    version: str,
    cost: float,
    book: Book,
) -> int:
    """`reserve` inside a transaction the caller holds."""
    allowance = book(ref.engine, cost)
    written = db.execute(
        "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, allowance,"
        " cost, started_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
        (run_id, item, attempt, ref.engine, str(ref), version, allowance, cost, now()),
    )
    assert written.lastrowid is not None
    return written.lastrowid


def settle(
    db: sqlite3.Connection,
    row: int,
    version: str,
    status: str,
    reply: "Reply | None" = None,
    cost: float | None = 0.0,
    error: str | None = None,
) -> None:
    """Write what a pending call came to. `cost` None keeps its estimate, for a call that
    was billed though no reply says how much."""
    tokens = reply.tokens if reply else (0, 0) if cost is not None else (None, None)
    cache = reply.cache if reply else None
    db.execute(
        "UPDATE calls SET model_version = ?, status = ?, ended_at = ?, tokens_in = ?,"
        " tokens_out = ?, cost = COALESCE(?, cost), content = ?, error = ?, cache_read = ?,"
        " cache_write = ? WHERE id = ?",
        (
            version,
            status,
            now(),
            *tokens,
            cost,
            reply.content if reply else None,
            error,
            *((cache.read, cache.write) if cache else (None, None)),
            row,
        ),
    )


def tried(db: sqlite3.Connection, run_id: str, item: str) -> tuple[int, int]:
    """The attempt the item's next call is, and how many of its calls failed the check."""
    first, checks_failed = db.execute(
        "SELECT COALESCE(MAX(attempt) + 1, 0), COALESCE(SUM(status = 'invalid'), 0)"
        " FROM calls WHERE run_id = ? AND item = ?",
        (run_id, item),
    ).fetchone()
    return first, checks_failed


def answered[T](
    db: sqlite3.Connection, run_id: str, item: str, parse: Callable[[Any], T]
) -> "T | Missing | None":
    """The item's final answer as `calls` holds it: None when it has none yet, MISSING when it
    got no valid one or `parse` now refuses the stored one."""
    row = db.execute(
        "SELECT status, content FROM calls WHERE run_id = ? AND item = ?"
        " AND status IN ('ok', 'missing') ORDER BY id DESC LIMIT 1",
        (run_id, item),
    ).fetchone()
    if row is None:
        return None
    if row["status"] == "missing":
        return engines.MISSING
    try:
        return parse(json.loads(engines.strip_fences(row["content"])))
    except ValueError:
        return engines.MISSING


@dataclass(frozen=True)
class Batch:
    id: str
    submitted_at: str


@dataclass(frozen=True)
class Send:
    """A Batch create whose reply is not stored, so the engine may or may not have the Batch."""

    marker: str
    """The start of every custom_id the Batch carries, which finds the Batch without its id."""
    sent_at: str
    items: tuple[str, ...]

    def custom_id(self, i: int) -> str:
        return f"{self.marker}-{i}"


SEND_ROWS = (
    "batch_id IS NULL AND status = 'pending'"
    " AND run_id = (SELECT run_id FROM batch_sends WHERE marker = :marker)"
    " AND item IN (SELECT value FROM json_each("
    "(SELECT items FROM batch_sends WHERE marker = :marker)))"
)
"""The pending calls rows a send booked. Its items have no other rows until it is collected."""


def book_send(
    db: sqlite3.Connection,
    run_id: str,
    engine: str,
    send: Send,
    calls: Iterable[tuple[str, "ModelRef", str, float]],
    book: Book,
) -> None:
    """Book each `(item, model, version, cost)` of the send as a pending first attempt, and
    store the send, in one transaction."""
    db.execute("BEGIN IMMEDIATE")
    try:
        for item, ref, version, cost in calls:
            _pending(db, run_id, item, 0, ref, version, cost, book)
        db.execute(
            "INSERT INTO batch_sends (marker, run_id, engine, sent_at, items)"
            " VALUES (?, ?, ?, ?, ?)",
            (send.marker, run_id, engine, send.sent_at, json.dumps(send.items)),
        )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def keep(db: sqlite3.Connection, run_id: str, engine: str, send: Send, batch_id: str) -> Batch:
    """Store the Batch the engine made for `send`, in place of the send."""
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute(
            "INSERT INTO batches (id, run_id, engine, submitted_at) VALUES (?, ?, ?, ?)",
            (batch_id, run_id, engine, send.sent_at),
        )
        db.executemany(
            "INSERT INTO batch_items (batch_id, custom_id, item) VALUES (?, ?, ?)",
            ((batch_id, send.custom_id(i), item) for i, item in enumerate(send.items)),
        )
        db.execute(
            f"UPDATE calls SET batch_id = :batch WHERE {SEND_ROWS}",
            {"batch": batch_id, "marker": send.marker},
        )
        db.execute("DELETE FROM batch_sends WHERE marker = ?", (send.marker,))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return Batch(batch_id, send.sent_at)


def forget(db: sqlite3.Connection, send: Send) -> None:
    """Drop a send the engine made no Batch for, and the calls it booked: none was billed."""
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute(f"DELETE FROM calls WHERE {SEND_ROWS}", {"marker": send.marker})
        db.execute("DELETE FROM batch_sends WHERE marker = ?", (send.marker,))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def open_send(db: sqlite3.Connection, run_id: str) -> Send | None:
    """The run's Batch create with no stored reply; a run has at most one."""
    row = db.execute(
        "SELECT marker, sent_at, items FROM batch_sends WHERE run_id = ?", (run_id,)
    ).fetchone()
    return Send(row["marker"], row["sent_at"], tuple(json.loads(row["items"]))) if row else None


def open_batch(db: sqlite3.Connection, run_id: str) -> Batch | None:
    """The run's Batch that is sent and not yet collected; a run has at most one."""
    row = db.execute(
        "SELECT id, submitted_at FROM batches WHERE run_id = ? AND collected_at IS NULL",
        (run_id,),
    ).fetchone()
    return Batch(row["id"], row["submitted_at"]) if row else None


def batched(db: sqlite3.Connection, run_id: str) -> dict[str, str]:
    """Each item a Batch of the run carried, with that Batch's id."""
    rows = db.execute(
        "SELECT i.item, b.id FROM batch_items i JOIN batches b ON b.id = i.batch_id"
        " WHERE b.run_id = ?",
        (run_id,),
    )
    return dict(rows.fetchall())


def known(db: sqlite3.Connection) -> set[str]:
    """Every Batch the ledger holds, of any run."""
    return {batch_id for (batch_id,) in db.execute("SELECT id FROM batches")}


def custom_ids(db: sqlite3.Connection, batch_id: str) -> dict[str, str]:
    """The item each custom_id of the Batch asks."""
    return dict(
        db.execute("SELECT custom_id, item FROM batch_items WHERE batch_id = ?", (batch_id,))
    )


def waiting(db: sqlite3.Connection, batch_id: str) -> dict[str, int]:
    """The pending calls row of each item the Batch carries."""
    return dict(
        db.execute(
            "SELECT item, id FROM calls WHERE batch_id = ? AND status = 'pending'", (batch_id,)
        ).fetchall()
    )


def mark_collected(db: sqlite3.Connection, batch_id: str) -> None:
    db.execute("UPDATE batches SET collected_at = ? WHERE id = ?", (now(), batch_id))


@dataclass(frozen=True)
class Batches:
    """What a run's Batches hold of its items."""

    booked: frozenset[str]
    """Items the open Batch or Batch create booked, so they cost nothing more."""
    ever: frozenset[str]
    """Items any Batch of the run carried; they never go in another."""
    waits: bool
    """The run has a Batch out, or a Batch create with no reply, to wait on."""


def carried(db: sqlite3.Connection, run_id: str) -> Batches:
    batch, send = open_batch(db, run_id), open_send(db, run_id)
    ever = batched(db, run_id)
    return Batches(
        frozenset(item for item, batch_id in ever.items() if batch and batch_id == batch.id)
        | frozenset(send.items if send else ()),
        frozenset(ever),
        bool(batch or send),
    )


def stranded(
    db: sqlite3.Connection, *, run_id: str | None, start: str | None, end: str | None
) -> list[sqlite3.Row]:
    """`(run, run state, engine, cost)` of the pending calls of one run, or of all runs, started
    in [start, end), that wait on no Batch and no Batch create with no reply."""
    return db.execute(
        "SELECT calls.run_id, runs.state, calls.engine, SUM(calls.cost) FROM calls"
        " JOIN runs ON runs.id = calls.run_id WHERE calls.status = 'pending'"
        " AND calls.batch_id IS NULL AND (?1 IS NULL OR calls.run_id = ?1)"
        " AND NOT EXISTS (SELECT 1 FROM batch_sends s, json_each(s.items) j"
        " WHERE s.run_id = calls.run_id AND j.value = calls.item)"
        " AND (?2 IS NULL OR calls.started_at >= ?2) AND (?3 IS NULL OR calls.started_at < ?3)"
        " GROUP BY calls.run_id, calls.engine",
        (run_id, start, end),
    ).fetchall()
