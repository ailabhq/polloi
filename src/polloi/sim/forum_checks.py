"""The forum checks every Diffusion Report and `polloi readout` show: the thread
profile, feed fallbacks, and exposure herding. Each counts the Replicates' posts or feed slots,
never Personas, and none changes a verdict word."""

import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

FALLBACK_FROM = 3
FALLBACK_LIMIT = 4
"""The fallback callout fires when, from round FALLBACK_FROM on, more than 1 in FALLBACK_LIMIT
of the `newest` and `random` slots fell back."""
RULES = ("newest", "random", "fallback:newest", "fallback:random")
"""The slot kinds the fallback callout counts."""
NOT_RECORDED = (
    "Feed fallbacks: not recorded, as this run was stored before polloi kept a fallback slot apart"
    " from a random one"
)


@dataclass(frozen=True)
class Round:
    """One round's counts, summed over the Replicates."""

    posts: int
    """New top-level posts."""
    replies: int
    slots: Counter[str]
    """Feed slots by kind."""
    n_eff: float | None
    """Kish's effective number of threads in the round's feeds, (Σc)² / Σc² with c each
    thread's slots, averaged over the Replicates; None in a round with no feed."""
    threads: float
    """Threads open at the round's start, averaged over the Replicates."""


@dataclass(frozen=True)
class ForumChecks:
    rounds: dict[int, Round]
    fallbacks_recorded: bool
    """False for a run stored before fallback slots had kinds of their own, which stored them
    as `random`."""


def load(
    db: sqlite3.Connection, run_id: str, replicates: int, rounds: int, recorded: bool
) -> ForumChecks:
    where = "WHERE run_id = ? AND replicate BETWEEN 1 AND ?"
    key = (run_id, replicates)
    posts: Counter[int] = Counter()
    replies: Counter[int] = Counter()
    for round, top, n in db.execute(
        f"SELECT round, parent IS NULL, COUNT(*) FROM posts {where} GROUP BY 1, 2", key
    ):
        (posts if top else replies)[round] = n
    slots: dict[int, Counter[str]] = {}
    for round, kind, n in db.execute(
        f"SELECT round, kind, COUNT(*) FROM feed_slots {where} GROUP BY round, kind", key
    ):
        slots.setdefault(round, Counter())[kind] = n
    shown: dict[int, dict[int, list[int]]] = {}
    for replicate, round, n in db.execute(
        f"SELECT replicate, round, COUNT(*) FROM feed_slots {where} GROUP BY replicate, round, post",
        key,
    ):
        shown.setdefault(round, {}).setdefault(replicate, []).append(n)

    def kish(counts: list[int]) -> float:
        return sum(counts) ** 2 / sum(c * c for c in counts)

    out: dict[int, Round] = {}
    for r in range(1, rounds + 1):
        feeds = shown.get(r, {})
        n_eff = sum(map(kish, feeds.values())) / len(feeds) if feeds else None
        threads = sum(posts[o] for o in range(1, r)) / replicates
        out[r] = Round(posts[r], replies[r], slots.get(r, Counter()), n_eff, threads)
    return ForumChecks(out, recorded)


def _fell(rounds: Iterable[Round]) -> tuple[int, int]:
    """The `newest` and `random` slots that fell back, and all `newest` and `random` slots."""
    fell = total = 0
    for c in rounds:
        fell += c.slots["fallback:newest"] + c.slots["fallback:random"]
        total += sum(c.slots[k] for k in RULES)
    return fell, total


def fallbacks(checks: ForumChecks) -> tuple[int, int]:
    """`_fell` from round FALLBACK_FROM on, which the callout reads."""
    return _fell(c for r, c in checks.rounds.items() if r >= FALLBACK_FROM)


def over_limit(checks: ForumChecks) -> bool:
    """Whether the fallback callout fires; never for a run whose fallbacks were not recorded."""
    fell, total = fallbacks(checks)
    return checks.fallbacks_recorded and FALLBACK_LIMIT * fell > total


def percent(part: int, whole: int) -> str:
    """A whole percent, with as many places as it takes for a share past the callout's limit
    not to print as the limit."""
    share = 100 * part / whole
    at_limit = FALLBACK_LIMIT * part == whole
    text = f"{share:.0f}"
    for places in (1, 2):
        if (float(text) * FALLBACK_LIMIT == 100) == at_limit:
            break
        text = f"{share:.{places}f}"
    return f"{text}%"


def _by_round(values: dict[int, str]) -> str:
    """`rounds 2 to 10: a, b, …`, one value per round in order, so runs compare column by
    column."""
    first, last = min(values), max(values)
    span = f"round {first}" if first == last else f"rounds {first} to {last}"
    return f"{span}: {', '.join(values.values())}"


def thread_line(checks: ForumChecks) -> str:
    shares = {
        r: percent(c.posts, c.posts + c.replies) if c.posts + c.replies else "–"
        for r, c in checks.rounds.items()
    }
    posts = sum(c.posts for c in checks.rounds.values())
    replies = sum(c.replies for c in checks.rounds.values())
    per = f"{replies / posts:.1f} replies per post" if posts else "no posts"
    return (
        f"Thread profile: new posts' share of new items, {_by_round(shares)}; {per}"
        f" ({replies} replies to {posts} posts)"
    )


def _fell_back(rounds: Sequence[Round], rule: str) -> str:
    """The share of `rule`'s slots that fell back over `rounds`, or – when it filled none."""
    fell = sum(c.slots[f"fallback:{rule}"] for c in rounds)
    total = fell + sum(c.slots[rule] for c in rounds)
    return percent(fell, total) if total else "–"


def fallback_line(checks: ForumChecks) -> str:
    if not checks.fallbacks_recorded:
        return NOT_RECORDED
    fell, total = fallbacks(checks)
    late = [c for r, c in checks.rounds.items() if r >= FALLBACK_FROM]
    each = f"newest {_fell_back(late, 'newest')}, random {_fell_back(late, 'random')}"
    parts = [
        f"{percent(fell, total)} of newest and random slots fell back to a random post from"
        f" round {FALLBACK_FROM} on ({fell} in {total} slots; {each})"
        if total
        else f"no newest or random slot from round {FALLBACK_FROM} on"
    ]
    by_round = {r: _fell([c]) for r, c in checks.rounds.items() if r > 1}
    if by_round:
        parts.append(_by_round({r: percent(*n) if n[1] else "–" for r, n in by_round.items()}))
    replies = _fell_back(list(checks.rounds.values()), "replies_to_you")
    parts.append(f"replies-to-you slots that fell back {replies}")
    return f"Feed fallbacks: {'; '.join(parts)}"


def herding_line(checks: ForumChecks) -> str:
    """Never a callout: the hot rule shows the top two posts to everyone by design."""
    shown = {
        r: f"{c.n_eff:.1f}/{c.threads:.1f}" if c.n_eff is not None else "–"
        for r, c in checks.rounds.items()
        if r > 1
    }
    if not any(c.n_eff for c in checks.rounds.values()):
        return "Exposure herding: no feed slots"
    return (
        "Exposure herding: effective threads in feeds (Kish n_eff) / threads open,"
        f" {_by_round(shown)}; mean over Replicates"
    )


def lines(checks: ForumChecks) -> list[str]:
    return [thread_line(checks), fallback_line(checks), herding_line(checks)]
