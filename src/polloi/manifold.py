"""Manifold markets, looked up when a Forecast is asked with one as its Resolution source, and
again when `polloi resolve` checks whether it has resolved.

A lookup honours the proxy environment and gives up after TIMEOUT seconds, so `polloi poll`,
`polloi resolve` and a form never hang on Manifold."""

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx2

API = "https://api.manifold.markets/v0"
TIMEOUT = 10.0
MAX_BYTES = 2 * 1024 * 1024
"""The most of an answer read; real markets, even a multiple-choice one with 265 answers, are
under 200 KiB."""
YES_NO = "BINARY"
ORDERED: Mapping[str, bool] = {"MULTIPLE_CHOICE": False, "MULTI_NUMERIC": True}
"""The types of market with answers a Forecast takes as its options, and whether they are ranges,
lowest first."""
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_NOT_USERS = frozenset(
    [
        "admin",
        "ai",
        "api",
        "browse",
        "charity",
        "community-guidelines",
        "dashboard",
        "election",
        "embed",
        "explore",
        "group",
        "groups",
        "home",
        "jobs",
        "leagues",
        "link",
        "messages",
        "news",
        "og-test",
        "old-charity",
        "post",
        "prize",
        "public-messages",
        "sports",
        "topic",
        "tv",
        "yap",
    ]
)
"""First path parts of manifold.markets pages that hold no market: the folders beside
`[username]` in Manifold's web/pages, with `group` and `groups` of its older URLs."""
_NOT_MARKETS = frozenset({"calibration"})
"""Second path parts of a user's pages that are not markets."""


class NotFound(Exception):
    """Manifold has no market with this slug."""


class Unreachable(Exception):
    """Manifold did not answer in time, or not with a market."""


class TooLarge(Unreachable):
    """Manifold's answer passed MAX_BYTES, so it was not read."""


@dataclass(frozen=True)
class Answer:
    """One of a multiple-choice or numeric market's answers."""

    id: str
    text: str
    probability: float
    created: datetime


@dataclass(frozen=True)
class Market:
    id: str
    url: str
    title: str
    outcome_type: str
    """Manifold's type, such as BINARY for yes/no or MULTIPLE_CHOICE."""
    probability: float | None
    """A yes/no market's price for yes."""
    closes: datetime | None
    """When trading closes; None when the market never closes."""
    resolution: str | None
    """How the market resolved, such as YES, CANCEL, or the id of the answer that won; None while
    it is unresolved."""
    resolution_probability: float | None
    """The price a market resolved MKT settled at."""
    fetched_at: datetime
    answers: tuple[Answer, ...] = ()
    """A multiple-choice or numeric market's answers, in Manifold's order."""
    sums_to_one: bool = False
    """Exactly one of its answers happens, so their prices add up to 1."""

    @property
    def closed(self) -> bool:
        return self.closes is not None and self.closes <= self.fetched_at

    @property
    def winner(self) -> Answer | None:
        """The answer a multiple-choice or numeric market resolved to."""
        return next((a for a in self.answers if a.id == self.resolution), None)


def slug(link: str) -> str | None:
    """The market's slug in a manifold.markets URL, with or without its scheme, or a bare slug;
    None when `link` is neither."""
    text = link.strip()
    if _SLUG.fullmatch(text):
        return text
    parts = urlsplit(text if "//" in text else f"https://{text}")
    host = (parts.hostname or "").removeprefix("www.")
    path = [p for p in parts.path.split("/") if p]
    if host != "manifold.markets" or len(path) != 2:
        return None
    user, market = path
    if user.lower() in _NOT_USERS or market.lower() in _NOT_MARKETS:
        return None
    return market if _SLUG.fullmatch(market) else None


def by_slug(slug: str, transport: httpx2.AsyncBaseTransport | None = None) -> Market:
    """The market with this slug, now. Raises NotFound, or Unreachable when Manifold does not
    answer within TIMEOUT seconds with a market."""
    return asyncio.run(_get(f"slug/{slug}", transport))


def by_id(market_id: str, transport: httpx2.AsyncBaseTransport | None = None) -> Market:
    """The market with this id, now, as `by_slug`."""
    return asyncio.run(_get(f"market/{market_id}", transport))


async def _get(path: str, transport: httpx2.AsyncBaseTransport | None) -> Market:
    body = bytearray()
    try:
        async with (
            asyncio.timeout(TIMEOUT),
            httpx2.AsyncClient(transport=transport, timeout=TIMEOUT) as client,
            client.stream("GET", f"{API}/{path}") as response,
        ):
            if response.status_code == 404:
                raise NotFound(path)
            if response.status_code != 200:
                raise Unreachable(f"HTTP {response.status_code}")
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise TooLarge(f"over {MAX_BYTES // 1024 // 1024} MiB")
    except TimeoutError:
        raise Unreachable(f"no answer in {TIMEOUT:g} seconds") from None
    except httpx2.HTTPError as e:
        raise Unreachable(str(e) or type(e).__name__) from None
    try:
        return _market(json.loads(body), datetime.now(UTC))
    except (KeyError, TypeError, ValueError):
        raise Unreachable("its answer is not a market") from None


def _market(data: dict[str, Any], fetched_at: datetime) -> Market:
    kind = data["outcomeType"]
    probability = float(data["probability"]) if kind == YES_NO else None
    if probability is not None and not 0 <= probability <= 1:
        raise ValueError(probability)
    resolution = str(data.get("resolution") or "unknown") if data["isResolved"] else None
    fields = (data["id"], data["url"], data["question"], kind)
    if not all(isinstance(f, str) and f for f in fields):
        raise TypeError(fields)
    closes = _time(data.get("closeTime"))
    settled = data.get("resolutionProbability")
    if not isinstance(settled, int | float) or isinstance(settled, bool):
        settled = None
    answers = tuple(_answer(a) for a in data["answers"]) if kind in ORDERED else ()
    sums_to_one = data.get("shouldAnswersSumToOne") is True
    return Market(
        *fields, probability, closes, resolution, settled, fetched_at, answers, sums_to_one
    )


def _answer(data: dict[str, Any]) -> Answer:
    probability = float(data["probability"])
    created = _time(data["createdTime"])
    fields = (data["id"], data["text"])
    if not all(isinstance(f, str) and f for f in fields) or created is None:
        raise TypeError(fields)
    if not 0 <= probability <= 1:
        raise ValueError(probability)
    return Answer(*fields, probability, created)


def _time(ms: object) -> datetime | None:
    if not isinstance(ms, int | float) or isinstance(ms, bool):
        return None
    try:
        return datetime.fromtimestamp(ms / 1000, UTC)
    except (OverflowError, OSError, ValueError):
        return None
