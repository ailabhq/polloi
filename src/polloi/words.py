from collections.abc import Iterable
from datetime import UTC, date, datetime


def plural(n: int, word: str, many: str | None = None) -> str:
    """`n` and `word`, or `many` (by default `word` + "s") unless `n` is 1."""
    return f"{n} {word if n == 1 else many or f'{word}s'}"


def casefolded(texts: Iterable[str]) -> str:
    return " ".join(" ".join(texts).split()).casefold()


def ago(stamp: str) -> str:
    seconds = max(0, int((datetime.now(UTC) - datetime.fromisoformat(stamp)).total_seconds()))
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds // size} {unit} ago"
    return f"{seconds} s ago"


def clock(moment: datetime) -> str:
    """Local time of day, with the day when it is not today."""
    local = moment.astimezone()
    days = (local.date() - date.today()).days
    day = {0: "", 1: " tomorrow", -1: " yesterday"}.get(days, f" on {local:%Y-%m-%d}")
    return f"{local:%H:%M}{day}"
