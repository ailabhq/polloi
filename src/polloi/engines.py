import asyncio
import fcntl
import ipaddress
import json
import math
import os
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlparse

import httpx2
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared import ReasoningEffort

from polloi import ledger

if TYPE_CHECKING:
    from polloi.batch import Carried, Offer

Role = Literal["poll", "expert", "simulation", "report", "check"]

ATTEMPTS = 3
SLOT_POLL = 0.05
"""Seconds between tries at an engine's lock files while every slot is taken."""


@dataclass(frozen=True)
class Cache:
    """Prompt tokens a call read from the engine's prompt cache, and wrote to it for 5 minutes
    or for an hour."""

    read: int = 0
    write_5m: int = 0
    write_1h: int = 0

    @property
    def write(self) -> int:
        return self.write_5m + self.write_1h


@dataclass(frozen=True)
class Model:
    served: str
    family: str
    price_in: float
    price_out: float
    cache_read: float = 0.0
    cache_write_5m: float = 0.0
    cache_write_1h: float = 0.0
    cache_min: int | None = None
    """The fewest prompt tokens the engine caches; None where it has no prompt cache."""
    long_prompt: int | None = None
    """Prompt tokens past which every price is `long_factor` times higher."""
    long_factor: float = 1.0

    def cost(self, tokens_in: int, tokens_out: int, cache: Cache = Cache()) -> float:
        prompt = tokens_in + cache.read + cache.write
        long = self.long_prompt is not None and prompt > self.long_prompt
        dollars = (
            tokens_in * self.price_in
            + tokens_out * self.price_out
            + cache.read * self.cache_read
            + cache.write_5m * self.cache_write_5m
            + cache.write_1h * self.cache_write_1h
        )
        return dollars * (self.long_factor if long else 1.0) / 1e6


@dataclass(frozen=True)
class Engine:
    base_url: str
    limit: int
    roles: frozenset[Role]
    allowance: str | None
    key_env: str | None
    catalogue: Mapping[str, Model] | None
    """Priced models this engine accepts; None means any pulled model, free."""
    sdk: Literal["openai", "anthropic"] = "openai"
    credit: str | None = None
    """The allowance this engine books to once config sets it, instead of `allowance`."""
    batch_discount: float | None = None
    """The price factor for batched calls; None where the engine has no batches."""
    persona_model: str | None = None
    """The model that joins the default Persona mix when config enables this engine."""
    key_url: str | None = None
    """The base_url when the environment gives `key_env` and config names no base_url."""
    fix: str | None = None
    """How to connect this engine, for a server that is unreachable or answers HTTP 401."""


ENGINES: Mapping[str, Engine] = {
    "ollama-cloud": Engine(
        base_url="http://localhost:11434/v1",
        limit=3,
        roles=frozenset({"poll", "expert", "simulation", "report", "check"}),
        allowance="ollama-cloud",
        key_env="OLLAMA_API_KEY",
        key_url="https://ollama.com/v1",
        fix="start the Ollama app or run `ollama signin`, or export OLLAMA_API_KEY",
        catalogue={
            "gemma4": Model("gemma4:31b", "gemma4", 0.14, 0.40),
            "gpt-oss:20b": Model("gpt-oss:20b", "gpt-oss", 0.07, 0.30),
            "deepseek-v4.1-flash": Model("deepseek-v4.1-flash", "deepseek", 0.30, 1.20),
            "mimo-v2.6-flash": Model("mimo-v2.6-flash", "mimo", 0.14, 0.28),
            "deepseek-v4-pro": Model("deepseek-v4-pro", "deepseek", 1.32, 3.96),
        },
    ),
    "ollama-local": Engine(
        base_url="http://localhost:11434/v1",
        limit=2,
        roles=frozenset({"poll", "check"}),
        allowance=None,
        key_env=None,
        catalogue=None,
    ),
    "claude": Engine(
        base_url="https://api.anthropic.com",
        limit=8,
        roles=frozenset({"poll", "expert", "simulation", "report", "check"}),
        allowance="cash",
        key_env="ANTHROPIC_API_KEY",
        catalogue={
            "haiku": Model(
                "claude-haiku-5-5",
                "claude",
                0.10,
                0.50,
                cache_read=0.01,
                cache_write_5m=0.125,
                cache_write_1h=0.20,
                cache_min=512,
                long_prompt=100_000,
                long_factor=5.0,
            ),
            "sonnet": Model(
                "claude-sonnet-5-5",
                "claude",
                2.0,
                10.0,
                cache_read=0.10,
                cache_write_5m=2.50,
                cache_write_1h=4.0,
                cache_min=512,
            ),
        },
        sdk="anthropic",
        credit="claude_credit",
        batch_discount=0.5,
        persona_model="haiku",
    ),
}

THINKING: Mapping[str, ReasoningEffort] = {"deepseek": "none", "mimo": "none", "gpt-oss": "low"}
"""gpt-oss cannot turn thinking off, so it gets the lowest setting."""


@dataclass(frozen=True)
class ModelRef:
    engine: str
    name: str

    @classmethod
    def parse(cls, text: str) -> "ModelRef":
        engine, _, name = text.partition(":")
        if engine not in ENGINES or not name:
            raise ValueError(f"{text!r} is not engine:model; engines are {', '.join(ENGINES)}")
        catalogue = ENGINES[engine].catalogue
        if catalogue is not None and name not in catalogue:
            raise ValueError(f"{engine} has no model {name!r}; known: {', '.join(catalogue)}")
        return cls(engine, name)

    def __str__(self) -> str:
        return f"{self.engine}:{self.name}"

    @property
    def model(self) -> Model:
        catalogue = ENGINES[self.engine].catalogue
        if catalogue is None:
            return Model(self.name, self.name.split(":")[0], 0.0, 0.0)
        return catalogue[self.name]

    @property
    def family(self) -> str:
        return self.model.family


def families(models: Sequence[ModelRef]) -> dict[str, list[ModelRef]]:
    """The run's models by family, in the order the run lists them."""
    grouped: dict[str, list[ModelRef]] = {}
    for model in models:
        grouped.setdefault(model.family, []).append(model)
    return grouped


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    limit: int
    api_key: str | None

    def __post_init__(self) -> None:
        url = urlparse(self.base_url)
        if self.api_key and url.scheme != "https" and not _is_loopback(url.hostname):
            raise ValueError(f"{self.base_url} would send an API key over plain http; use https")

    @property
    def native_url(self) -> str:
        return self.base_url.rstrip("/").removesuffix("/v1")

    @property
    def is_cloud_api(self) -> bool:
        """True for Ollama's hosted API; any other host is an Ollama daemon."""
        return urlparse(self.base_url).hostname == "ollama.com"


def _is_loopback(host: str | None) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def wire_name(ref: ModelRef, endpoint: Endpoint) -> str:
    """A daemon serves cloud models under a `-cloud` or `:cloud` suffix."""
    if ENGINES[ref.engine].catalogue is None or endpoint.is_cloud_api:
        return ref.model.served
    served = ref.model.served
    return f"{served}-cloud" if ":" in served else f"{served}:cloud"


class Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = Missing()


class EngineDown(Exception):
    def __init__(self, engine: str, reason: str) -> None:
        super().__init__(f"{engine} {reason}")
        self.engine = engine


def unconnected(engine: str, reason: str) -> EngineDown:
    """An unreachable server or an HTTP 401, with how to connect the engine where it has a fix."""
    fix = ENGINES[engine].fix
    return EngineDown(engine, f"{reason}; {fix}" if fix else reason)


def missing_key(engine: str, endpoint: Endpoint) -> str | None:
    """The variable the endpoint needs to call with and the environment does not give."""
    spec = ENGINES[engine]
    hosted = spec.sdk == "anthropic" or endpoint.is_cloud_api
    return spec.key_env if hosted and not endpoint.api_key else None


def not_found(ref: ModelRef, endpoint: Endpoint) -> EngineDown:
    name = wire_name(ref, endpoint)
    if ENGINES[ref.engine].catalogue is None:
        return EngineDown(ref.engine, f"has no model {name} (run: ollama pull {name})")
    return EngineDown(ref.engine, f"has no model {name} at {endpoint.base_url}")


def strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


@dataclass(frozen=True)
class Prompt:
    """A system and a user message, and the part other calls repeat, for engines that cache."""

    system: str
    user: str
    lead: str | None = None
    """The start of `user` that other calls of the run repeat word for word. Claude caches the
    prompt through it, or through the system part alone when it is ""; None caches nothing."""

    @property
    def messages(self) -> list[ChatCompletionMessageParam]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]


Tokens = tuple[int | None, int | None]
"""Tokens in and out; None where the engine did not report the count."""

CHARS_PER_TOKEN = 3.2
"""ASCII characters per token in every estimate. deepseek-v4-pro counted 3.43 on run
71e11c86's posts, so 3.2 keeps a real prompt about 7% under the estimate."""


def _weight(c: str) -> int:
    """Tokens a non-ASCII character counts as. A letter, mark, digit or punctuation mark in the
    Basic Multilingual Plane, such as Japanese or Chinese text, takes about one token or shares
    one. A tokenizer that works on UTF-8 bytes, as gpt-oss's o200k_base does, can spend up to
    a token per byte on anything else, such as an emoji, a flag or a joiner, so it counts that."""
    if ord(c) < 0x10000 and unicodedata.category(c)[0] in "LMNP":
        return 1
    return len(c.encode())


def tokens(text: str) -> int:
    narrow = sum(c.isascii() for c in text)
    wide = sum(_weight(c) for c in text if not c.isascii())
    return wide + math.ceil(narrow / CHARS_PER_TOKEN)


def prompt_tokens(messages: Sequence[ChatCompletionMessageParam]) -> int:
    return tokens("".join(str(m.get("content", "")) for m in messages))


@dataclass(frozen=True)
class Reply:
    content: str
    tokens: Tokens
    cache: Cache | None = None
    """None where the engine has no prompt cache."""

    def cost(self, ref: ModelRef, messages: Sequence[ChatCompletionMessageParam]) -> float:
        """An unreported count is estimated, so the budget still charges the call."""
        tokens_in, tokens_out = self.tokens
        return ref.model.cost(
            prompt_tokens(messages) if tokens_in is None else tokens_in,
            tokens(self.content) if tokens_out is None else tokens_out,
            self.cache or Cache(),
        )


class NotACompletion(Exception):
    pass


class CallFailed(Exception):
    """One attempt that got no reply: a run-stopping `fatal`, or else worth a retry."""

    def __init__(self, error: str, fatal: EngineDown | None = None) -> None:
        super().__init__(error)
        self.error = error
        self.fatal = fatal


def read_completion(body: str) -> Reply:
    """Parse a chat completion body by hand, because the SDK builds replies unvalidated.

    An empty `choices` list is the model answering with nothing, so it reaches the schema
    check; a body with no `choices` list is not a completion at all.
    """
    try:
        data: object = json.loads(body)
    except ValueError:
        data = None
    choices = _field(data, "choices")
    if not isinstance(choices, list):
        raise NotACompletion(f"not a chat completion: {body[:80]!r}")
    first = cast(list[object], choices)[0] if choices else None
    content = _field(_field(first, "message"), "content")
    usage = _field(data, "usage")
    return Reply(
        content if isinstance(content, str) else "",
        (_count(_field(usage, "prompt_tokens")), _count(_field(usage, "completion_tokens"))),
    )


def _field(value: object, key: str) -> object:
    return cast(dict[str, object], value).get(key) if isinstance(value, dict) else None


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class Scheduler:
    """Engine slots shared by every polloi process on one POLLOI_HOME.

    Slot i of an engine is an flock on `home/slots/<engine>.<i>`, which the kernel drops when
    its holder exits, kill -9 included. The asyncio semaphore lets only `limit` of this
    process's waiters poll the lock files. A claim that finds a waiter in line (a shared flock
    on `<engine>.waiting`) joins the line and waits a poll before its first try, so a process
    cannot take back each slot it frees while another process waits.
    """

    def __init__(self, home: Path, limits: Mapping[str, int]) -> None:
        self._dir = home / "slots"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._limits = limits
        self._waiters = {engine: asyncio.Semaphore(n) for engine, n in limits.items()}

    @asynccontextmanager
    async def slot(self, engine: str) -> AsyncGenerator[None]:
        async with self._waiters[engine]:
            held = await self._claim(engine)
            try:
                yield
            finally:
                os.close(held)

    async def _claim(self, engine: str) -> int:
        line = self._dir / f"{engine}.waiting"
        if (nobody_waits := _flock(line, fcntl.LOCK_EX)) is not None:
            os.close(nobody_waits)
            if (held := self._take(engine)) is not None:
                return held
        waiting = os.open(line, os.O_RDWR | os.O_CREAT)
        fcntl.flock(waiting, fcntl.LOCK_SH)
        try:
            while True:
                await asyncio.sleep(SLOT_POLL)
                if (held := self._take(engine)) is not None:
                    return held
        finally:
            os.close(waiting)

    def _take(self, engine: str) -> int | None:
        for i in range(self._limits[engine]):
            if (held := _flock(self._dir / f"{engine}.{i}", fcntl.LOCK_EX)) is not None:
                return held
        return None


def _flock(path: Path, how: int) -> int | None:
    """A new descriptor on `path` holding a `how` flock, or None while another holds one."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, how | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


class Caller:
    def __init__(
        self,
        db: sqlite3.Connection,
        endpoints: Mapping[str, Endpoint],
        *,
        home: Path,
        book: Callable[[str, float], str | None] = lambda engine, _cost: ENGINES[engine].allowance,
        say: Callable[[str], None] = lambda _text: None,
        transport: httpx2.AsyncBaseTransport | None = None,
        backoff: float = 2.0,
    ) -> None:
        from polloi.claude import Claude  # claude.py builds on this module's types

        self.db = db
        self._endpoints = endpoints
        self.book = book
        """The allowance a call on `engine` books to; raises when it has no room for `cost` more."""
        self.say = say
        self._backoff = backoff
        self._http = httpx2.AsyncClient(transport=transport, timeout=180)
        self._clients = {
            name: AsyncOpenAI(
                base_url=ep.base_url,
                api_key=ep.api_key or "ollama",
                http_client=self._http,
                max_retries=0,
            )
            for name, ep in endpoints.items()
            if ENGINES[name].sdk == "openai"
        }
        self.claude = Claude(endpoints["claude"], self._http) if "claude" in endpoints else None
        self.scheduler = Scheduler(home, {name: ep.limit for name, ep in endpoints.items()})
        self.versions: dict[ModelRef, str] = {}

    async def __aenter__(self) -> "Caller":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def resolve(self, refs: Iterable[ModelRef]) -> None:
        """Pin each model's exact version before any call; fails fast on a dead engine."""
        await asyncio.gather(*(self._resolve(ref) for ref in set(refs) - set(self.versions)))

    async def _resolve(self, ref: ModelRef) -> None:
        if ref.engine == "claude" and self.claude:
            async with self.scheduler.slot(ref.engine):
                self.versions[ref] = await self.claude.version(ref)
            return
        endpoint = self._endpoints[ref.engine]
        if key := missing_key(ref.engine, endpoint):
            raise EngineDown(ref.engine, f"needs {key} in the environment")
        name = wire_name(ref, endpoint)
        headers = {"Authorization": f"Bearer {endpoint.api_key}"} if endpoint.api_key else {}
        try:
            async with self.scheduler.slot(ref.engine):
                reply = await self._http.post(
                    f"{endpoint.native_url}/api/show", json={"model": name}, headers=headers
                )
        except httpx2.HTTPError as e:
            raise unconnected(ref.engine, f"is unreachable at {endpoint.base_url} ({e!r})") from e
        if reply.status_code == 404:
            raise not_found(ref, endpoint)
        if reply.status_code == 401:
            raise unconnected(ref.engine, "answered HTTP 401 to /api/show")
        if reply.is_error:
            raise EngineDown(ref.engine, f"answered HTTP {reply.status_code} to /api/show")
        try:
            info: dict[str, Any] = reply.json()
            details: dict[str, Any] = info.get("details") or {}
            version = f"{details.get('parent_model') or name}@{info['modified_at']}"
        except (ValueError, AttributeError, KeyError) as e:
            raise EngineDown(ref.engine, f"sent an unexpected /api/show reply ({e!r})") from e
        self.versions[ref] = version

    async def call_json[T](
        self,
        run_id: str,
        item: str,
        ref: ModelRef,
        messages: Sequence[ChatCompletionMessageParam],
        parse: Callable[[Any], T],
        *,
        tokens_out: int,
        lead: str | None = None,
    ) -> T | Missing:
        """JSON mode, fence stripping, and `parse` as the schema check, up to 3 attempts.

        An item whose final answer `calls` holds gets it back with no call, so a run stopped
        after paying for an answer and before storing it never pays twice. An item gets at
        most 3 schema checks in all, counting the failed checks its earlier, paused calls left
        in `calls`. Each attempt is booked before it is sent, at its prompt and `tokens_out`
        reply tokens, and settled to what the reply reports. Any exception from `parse` fails
        the check, and the attempt keeps its paid row whatever `parse` raised. Raises
        EngineDown when 3 attempts end without an answer or a final failed check. `lead` is
        Prompt.lead, for the last message; only Claude reads it.
        """
        await self.resolve([ref])
        stored = ledger.answered(self.db, run_id, item, parse)
        if stored is not None:
            return stored
        estimate = ref.model.cost(prompt_tokens(messages), tokens_out)
        first, checks_failed = ledger.tried(self.db, run_id, item)
        failures: list[str] = []
        for retry in range(ATTEMPTS):
            if retry:
                await asyncio.sleep(self._backoff * 2 ** (retry - 1))
            async with self.scheduler.slot(ref.engine):
                row = ledger.reserve(
                    self.db,
                    run_id,
                    item,
                    first + retry,
                    ref,
                    self.versions[ref],
                    estimate,
                    self.book,
                )
                reply: Reply | None = None
                error = ""
                fatal: EngineDown | None = None
                try:
                    reply = await self._send(ref, messages, lead)
                except CallFailed as e:
                    error, fatal = e.error, e.fatal
                except NotACompletion as e:
                    error = str(e)
            if reply is None:
                ledger.settle(self.db, row, self.versions[ref], "error", error=error)
                if fatal:
                    raise fatal
                failures.append(error)
                continue
            cost = reply.cost(ref, messages)
            try:
                answer = parse(json.loads(strip_fences(reply.content)))
            except Exception as e:
                checks_failed += 1
                status = "missing" if checks_failed == ATTEMPTS else "invalid"
                ledger.settle(self.db, row, self.versions[ref], status, reply, cost, repr(e))
                if status == "missing":
                    return MISSING
                failures.append("reply failed the check")
                continue
            ledger.settle(self.db, row, self.versions[ref], "ok", reply, cost)
            return answer
        tally = ", ".join(f"{n} × {kind}" for kind, n in Counter(failures).items())
        raise EngineDown(ref.engine, f"failed {ATTEMPTS} attempts at {ref} ({tally})")

    async def _send(
        self, ref: ModelRef, messages: Sequence[ChatCompletionMessageParam], lead: str | None
    ) -> Reply:
        """One attempt. Raises CallFailed or NotACompletion when it brings no reply."""
        if ref.engine == "claude" and self.claude:
            return await self.claude.send(ref, messages, lead)
        endpoint = self._endpoints[ref.engine]
        effort = THINKING.get(ref.family)
        try:
            raw = await self._clients[ref.engine].chat.completions.with_raw_response.create(
                model=wire_name(ref, endpoint),
                messages=list(messages),
                response_format={"type": "json_object"},
                reasoning_effort=effort if effort else omit,
            )
        except APIConnectionError as e:
            raise CallFailed(f"{type(e).__name__}: {e}") from e
        except APIStatusError as e:
            error = f"HTTP {e.status_code}: {e.message}"
            if e.status_code == 404:
                raise CallFailed(error, not_found(ref, endpoint)) from e
            if e.status_code == 401:
                raise CallFailed(
                    error, unconnected(ref.engine, f"refused the call ({error})")
                ) from e
            if e.status_code != 429 and e.status_code < 500:
                raise CallFailed(
                    error, EngineDown(ref.engine, f"refused the call ({error})")
                ) from e
            raise CallFailed(error) from e
        return read_completion(raw.text)

    async def batch[T](
        self, run_id: str, offers: Sequence["Offer[T]"], store: Callable[[str, T], None]
    ) -> "Carried[T]":
        """Hand `offers` to the run's Batch, before any live call of the run: wait on the
        Batch it sent, find the one whose create reply it lost, or send the offers no Batch of
        the run carried, each booked at its price. `store` saves each answer in the
        transaction that settles its call."""
        from polloi.batch import send  # batch.py builds on this module's types

        return await send(self, run_id, offers, store)

    async def count(self, ref: ModelRef, prompt: Prompt) -> tuple[int, int | None] | None:
        """The prompt's input tokens, and those through its cache marker, from the engine's
        free token counter; None for an engine with no counter."""
        if ref.engine != "claude":
            return None
        assert self.claude
        async with self.scheduler.slot(ref.engine):
            return await self.claude.count(ref, prompt)
