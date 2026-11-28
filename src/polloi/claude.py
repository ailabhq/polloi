"""The Claude engine on the Anthropic SDK: live Messages calls and Message Batches."""

import asyncio
import json
from collections.abc import Container, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

import httpx2
from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic
from anthropic.types import (
    CacheControlEphemeralParam,
    MessageParam,
    TextBlockParam,
    ThinkingConfigParam,
)
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages import MessageBatchIndividualResponse
from anthropic.types.messages.batch_create_params import Request
from openai.types.chat import ChatCompletionMessageParam

from polloi.engines import (
    ENGINES,
    Cache,
    CallFailed,
    Endpoint,
    EngineDown,
    ModelRef,
    NotACompletion,
    Prompt,
    Reply,
    _count,
    _field,
)

ENGINE = "claude"
MAX_TOKENS = 2048
WAIT = 10.0
"""Seconds between checks on a Batch that has not ended."""
Ttl = Literal["5m", "1h"]
LIVE_TTL: Ttl = "5m"
BATCH_TTL: Ttl = "1h"
"""Anthropic's batch docs advise the 1-hour cache, as a Batch often takes longer than 5 minutes."""
SKEW = timedelta(hours=1)
"""How much earlier than this machine's send time Anthropic's clock may date a lost Batch."""
GONE = frozenset({404, 410})
LATE = timedelta(hours=1)
"""How long past its expiry, 24 hours after it was made, a Batch may still not have ended
before a run stops waiting on it."""

THINKING_OFF: Mapping[str, ThinkingConfigParam] = {
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
}
"""A Poll needs only the JSON answer. Sonnet 5.5 refuses `disabled`; with no tools,
`between_tools` leaves it no thinking."""

Outcome = Reply | str
"""A batched request's reply, or why it got none."""


def request(
    ref: ModelRef, messages: Sequence[ChatCompletionMessageParam], lead: str | None, ttl: Ttl
) -> dict[str, Any]:
    """The Messages request, with a cache marker at the end of `lead` (see Prompt.lead), which
    starts the last message."""
    said = [m for m in messages if m["role"] != "system"]
    system: TextBlockParam = {
        "type": "text",
        "text": "\n\n".join(str(m.get("content")) for m in messages if m["role"] == "system"),
    }
    blocks: list[list[TextBlockParam]] = [
        [{"type": "text", "text": str(m.get("content"))}] for m in said
    ]
    mark: CacheControlEphemeralParam = {"type": "ephemeral", "ttl": ttl}
    if lead:
        last = blocks[-1][0]["text"]
        assert last.startswith(lead), "a lead starts the last message"
        blocks[-1] = [{"type": "text", "text": lead, "cache_control": mark}]
        if rest := last.removeprefix(lead):
            blocks[-1].append({"type": "text", "text": rest})
    elif lead == "":
        system["cache_control"] = mark
    turns = [
        cast(MessageParam, {"role": m["role"], "content": b})
        for m, b in zip(said, blocks, strict=True)
    ]
    params: dict[str, Any] = {
        "model": ref.model.served,
        "max_tokens": MAX_TOKENS,
        "messages": turns,
        "thinking": THINKING_OFF[ref.model.served],
    }
    if system["text"]:
        params["system"] = [system]
    return params


def read_message(data: object) -> Reply:
    """Only the text blocks: thinking content is never read or stored."""
    content = _field(data, "content")
    if not isinstance(content, list):
        raise NotACompletion(f"not a Claude message: {json.dumps(data)[:80]!r}")
    blocks = cast(list[object], content)
    text = "".join(str(_field(b, "text") or "") for b in blocks if _field(b, "type") == "text")
    usage = _field(data, "usage")
    written = _count(_field(usage, "cache_creation_input_tokens")) or 0
    hour = _count(_field(_field(usage, "cache_creation"), "ephemeral_1h_input_tokens")) or 0
    return Reply(
        text,
        (_count(_field(usage, "input_tokens")), _count(_field(usage, "output_tokens"))),
        Cache(_count(_field(usage, "cache_read_input_tokens")) or 0, written - hour, hour),
    )


def _refused(ref: ModelRef, e: APIStatusError) -> CallFailed:
    error = f"HTTP {e.status_code}: {e.message}"
    if e.status_code == 404:
        return CallFailed(error, EngineDown(ENGINE, f"has no model {ref.model.served}"))
    if e.status_code != 429 and e.status_code < 500:
        return CallFailed(error, EngineDown(ENGINE, f"refused the call ({error})"))
    return CallFailed(error)


@contextmanager
def _reaching(what: str) -> Generator[None]:
    """Turn a failed API request into the EngineDown that stops the run."""
    try:
        yield
    except APIConnectionError as e:
        raise EngineDown(ENGINE, f"is unreachable ({e!r})") from e
    except APIStatusError as e:
        raise EngineDown(ENGINE, f"refused {what} (HTTP {e.status_code})") from e


class ResultsGone(Exception):
    """Anthropic no longer has the Batch's results; it keeps them 29 days."""


class BatchRefused(EngineDown):
    """Anthropic refused a Batch create, so it made no Batch."""


def batch_request(custom_id: str, ref: ModelRef, prompt: Prompt) -> Request:
    params = request(ref, prompt.messages, prompt.lead, BATCH_TTL)
    return Request(custom_id=custom_id, params=cast(MessageCreateParamsNonStreaming, params))


def need_key(endpoint: Endpoint) -> str:
    """The endpoint's API key; raises EngineDown when the environment gives none."""
    if not endpoint.api_key:
        raise EngineDown(ENGINE, f"needs {ENGINES[ENGINE].key_env} in the environment")
    return endpoint.api_key


class Claude:
    def __init__(self, endpoint: Endpoint, http: httpx2.AsyncClient) -> None:
        self._endpoint = endpoint
        self._http = http
        self._client: AsyncAnthropic | None = None

    @property
    def client(self) -> AsyncAnthropic:
        if self._client is None:
            self._client = AsyncAnthropic(
                api_key=need_key(self._endpoint),
                base_url=self._endpoint.base_url,
                http_client=self._http,
                max_retries=0,
            )
        return self._client

    async def version(self, ref: ModelRef) -> str:
        try:
            raw = await self.client.models.with_raw_response.retrieve(ref.model.served)
            info = json.loads(await raw.text())
            return f"{info['id']}@{info['created_at']}"
        except APIConnectionError as e:
            raise EngineDown(ENGINE, f"is unreachable ({e!r})") from e
        except APIStatusError as e:
            fatal = _refused(ref, e).fatal
            raise fatal or EngineDown(ENGINE, f"answered HTTP {e.status_code}") from e
        except (ValueError, KeyError, TypeError) as e:
            raise EngineDown(ENGINE, f"sent an unexpected model reply ({e!r})") from e

    async def count(self, ref: ModelRef, prompt: Prompt) -> tuple[int, int | None]:
        """The prompt's input tokens, and those through its cache marker, from Anthropic's free
        token counter."""
        whole = await self._count(ref, prompt)
        if prompt.lead is None:
            return whole, None
        # The prompt cut at its marker; a request needs a user turn, so a system-only lead
        # counts one stand-in character.
        return whole, await self._count(ref, Prompt(prompt.system, prompt.lead or ".", prompt.lead))

    async def _count(self, ref: ModelRef, prompt: Prompt) -> int:
        params = request(ref, prompt.messages, prompt.lead, LIVE_TTL)
        del params["max_tokens"]
        with _reaching("to count tokens"):
            return (await self.client.messages.count_tokens(**params)).input_tokens

    async def send(
        self, ref: ModelRef, messages: Sequence[ChatCompletionMessageParam], lead: str | None
    ) -> Reply:
        params = cast(MessageCreateParamsNonStreaming, request(ref, messages, lead, LIVE_TTL))
        try:
            raw = await self.client.messages.with_raw_response.create(**params)
            body = await raw.text()
        except APIConnectionError as e:
            raise CallFailed(f"{type(e).__name__}: {e}") from e
        except APIStatusError as e:
            raise _refused(ref, e) from e
        try:
            return read_message(json.loads(body))
        except ValueError as e:
            raise NotACompletion(f"not a Claude message: {body[:80]!r}") from e

    async def create(self, requests: list[Request]) -> str:
        """Create a Batch of `requests` and return its id. Raises BatchRefused when Anthropic
        made no Batch, and EngineDown when it may have made one."""
        try:
            created = await self.client.messages.batches.create(requests=requests)
        except APIConnectionError as e:
            raise EngineDown(ENGINE, f"is unreachable ({e!r})") from e
        except APIStatusError as e:
            refused = BatchRefused if e.status_code < 500 else EngineDown
            raise refused(ENGINE, f"refused the Batch (HTTP {e.status_code})") from e
        return created.id

    async def find(self, marker: str, size: int, sent_at: str, known: Container[str]) -> str | None:
        """The id of the Batch of `size` requests whose custom_ids start with `marker`, sent
        at `sent_at`, or None when Anthropic never made it. Only a Batch's results show its
        custom_ids, so this waits for each Batch not `known`, of that size, made since the
        send, to end."""
        since = datetime.fromisoformat(sent_at) - SKEW
        candidates: list[str] = []
        with _reaching("to list Batches"):
            async for batch in self.client.messages.batches.list(limit=100):
                if batch.created_at < since:
                    break
                counts = batch.request_counts
                made = (
                    counts.processing
                    + counts.succeeded
                    + counts.errored
                    + counts.canceled
                    + counts.expired
                )
                if batch.id not in known and made == size:
                    candidates.append(batch.id)
        for batch_id in reversed(candidates):
            try:
                lines = await self._results(batch_id)
            except ResultsGone:
                continue
            if any(line.custom_id.startswith(f"{marker}-") for line in lines):
                return batch_id
        return None

    async def outcomes(self, batch_id: str, items: Mapping[str, str]) -> dict[str, Outcome]:
        """Wait for the Batch to end, then the reply of each of its `items`, an item by its
        custom_id, or the reason it has none."""
        lines = await self._results(batch_id)
        out: dict[str, Outcome] = {item: "the Batch returned no result" for item in items.values()}
        for line in lines:
            item, result = items.get(line.custom_id), line.result
            if item is None:
                continue
            if result.type != "succeeded":
                out[item] = f"batched request {result.type}"
                continue
            try:
                out[item] = read_message(result.message.model_dump(mode="json"))
            except NotACompletion as e:
                out[item] = str(e)
        return out

    async def _results(self, batch_id: str) -> list[MessageBatchIndividualResponse]:
        """Wait for the Batch to end, then read its results. Raises EngineDown once it is LATE
        past its expiry and still not ended."""
        while True:
            try:
                batch = await self.client.messages.batches.retrieve(batch_id)
                if batch.processing_status == "ended":
                    if batch.results_url is None:
                        raise ResultsGone(f"batch {batch_id} has no results to download")
                    results = await self.client.messages.batches.results(batch_id)
                    return [line async for line in results]
                if datetime.now(UTC) > batch.expires_at + LATE:
                    why = f"has not ended Batch {batch_id}, an hour past its expiry"
                    raise EngineDown(ENGINE, why)
            except APIConnectionError:
                pass
            except APIStatusError as e:
                if e.status_code in GONE:
                    raise ResultsGone(f"batch {batch_id} answered HTTP {e.status_code}") from e
                if e.status_code != 429 and e.status_code < 500:
                    why = f"refused Batch {batch_id} (HTTP {e.status_code})"
                    raise EngineDown(ENGINE, why) from e
            await asyncio.sleep(WAIT)
