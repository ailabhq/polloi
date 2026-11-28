import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime

from polloi.engines import ENGINES


def money(amount: float) -> str:
    """Cents from $1 up, or the exact amount when it has 3 or 4 places, as an allowance in
    config may; 4 places below $1, and more below $0.0001."""
    if amount >= 1:
        if round(amount, 2) != amount and round(amount, 4) == amount:
            return f"${amount:.4f}".rstrip("0")
        return f"${amount:.2f}"
    if amount >= 0.0001 or amount == 0:
        return f"${amount:.4f}"
    return f"${amount:.8f}".rstrip("0")


def month_of(moment: datetime) -> tuple[str, str]:
    """The UTC calendar month holding `moment`, as [start, end) bounds on `calls.started_at`."""
    start = date(moment.year, moment.month, 1)
    end = date(start.year + start.month // 12, start.month % 12 + 1, 1)
    return start.isoformat(), end.isoformat()


def month_spend(db: sqlite3.Connection, moment: datetime) -> dict[str, float]:
    """Each engine's booked cost this month, pending calls at their estimate."""
    rows = db.execute(
        "SELECT engine, SUM(cost) FROM calls WHERE started_at >= ? AND started_at < ?"
        " GROUP BY engine",
        month_of(moment),
    )
    return {engine: total for engine, total in rows}


def allowance_of(engine: str, allowances: Mapping[str, float]) -> str | None:
    """The allowance an engine's spend books to: its credit once config sets one."""
    credit = ENGINES[engine].credit
    return credit if credit in allowances else ENGINES[engine].allowance


def _booked(
    db: sqlite3.Connection, allowances: Mapping[str, float], moment: datetime
) -> dict[str, float]:
    """Each allowance's booked cost this month, by the allowance each call booked to. A call
    from before the ledger has none, and books where its engine books under `allowances`."""
    rows = db.execute(
        "SELECT allowance, engine, SUM(cost) FROM calls WHERE started_at >= ? AND started_at < ?"
        " GROUP BY allowance, engine",
        month_of(moment),
    )
    totals: dict[str, float] = {}
    for allowance, engine, total in rows:
        name = allowance or allowance_of(engine, allowances)
        if name:
            totals[name] = totals.get(name, 0.0) + total
    return totals


def _by_allowance(
    per_engine: Mapping[str, float], allowances: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for engine, amount in per_engine.items():
        allowance = allowance_of(engine, allowances)
        if allowance:
            totals.setdefault(allowance, {})[engine] = amount
    return totals


@dataclass(frozen=True)
class Overrun:
    allowance: str
    limit: float
    engines: tuple[str, ...]
    """The engines whose estimate books to this allowance."""
    by: float
    """How far this month's spend plus the estimate would pass the limit."""

    def __str__(self) -> str:
        if self.engines == (self.allowance,):
            return f"{self.allowance} would pass its {money(self.limit)} allowance"
        engines = ", ".join(self.engines)
        return f"{engines} would pass the {self.allowance} allowance of {money(self.limit)}"


REFUSED = "refused: "
"""How the note of a refusal starts, as the runner and a Follow-up's turn write it. The note only
says it; the run's Stop cause decides what to do."""


class AllowanceFull(Exception):
    def __init__(self, allowance: str, limit: float, cost: float = 0.0) -> None:
        if cost:
            super().__init__(
                f"{allowance} would pass its {money(limit)} allowance with {money(cost)} more"
            )
        else:
            super().__init__(f"{allowance} reached its {money(limit)} allowance")


def overruns(
    db: sqlite3.Connection,
    allowances: Mapping[str, float],
    estimate: Mapping[str, float],
    moment: datetime | None = None,
) -> list[Overrun]:
    spent = _booked(db, allowances, moment or datetime.now(UTC))
    over: list[Overrun] = []
    for name, costs in _by_allowance(estimate, allowances).items():
        by = spent.get(name, 0.0) + sum(costs.values()) - allowances[name]
        if by > 0:
            over.append(Overrun(name, allowances[name], tuple(sorted(costs)), by))
    return over


def check_room(
    db: sqlite3.Connection,
    allowances: Mapping[str, float],
    engine: str,
    moment: datetime | None = None,
    cost: float = 0.0,
) -> None:
    """Raises AllowanceFull when the engine's allowance is spent, or has less than `cost` left."""
    allowance = allowance_of(engine, allowances)
    if allowance is None:
        return
    total = _booked(db, allowances, moment or datetime.now(UTC)).get(allowance, 0.0)
    limit = allowances[allowance]
    if total >= limit or total + cost > limit:
        raise AllowanceFull(allowance, limit, cost)


@dataclass(frozen=True)
class Left:
    allowance: str
    limit: float
    left: float
    """What the allowance has left this month, pending calls at their estimate; never below 0."""


def left(
    db: sqlite3.Connection,
    allowances: Mapping[str, float],
    engine: str,
    moment: datetime | None = None,
) -> Left | None:
    """The engine's allowance and what it has left this month; None for an engine with none."""
    allowance = allowance_of(engine, allowances)
    if allowance is None:
        return None
    limit = allowances[allowance]
    spent = _booked(db, allowances, moment or datetime.now(UTC)).get(allowance, 0.0)
    return Left(allowance, limit, max(limit - spent, 0.0))


def gate(
    db: sqlite3.Connection, allowances: Mapping[str, float], allow_over: bool
) -> Callable[[str, float], str | None]:
    """Caller.book for a run: the allowance a call books to, refused unless it has room for
    the call's cost or the run may pass it."""

    def book(engine: str, cost: float) -> str | None:
        if not allow_over:
            check_room(db, allowances, engine, cost=cost)
        return allowance_of(engine, allowances)

    return book
