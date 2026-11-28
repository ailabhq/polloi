import asyncio
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest

from polloi import runs
from polloi.engines import MISSING, Caller, Endpoint, EngineDown, ModelRef, tokens
from polloi.store import open_db

LOCAL_DAEMON = "http://localhost:11434/v1"
ENDPOINTS = {
    "ollama-cloud": Endpoint(LOCAL_DAEMON, 3, None),
    "ollama-local": Endpoint(LOCAL_DAEMON, 2, None),
}
GEMMA = ModelRef.parse("ollama-cloud:gemma4")
OK = '{"answer": 4}'
CHECK = (runs.CHECK_MESSAGES, runs.parse_check)

Reply = str | int | None | type[httpx2.TransportError] | httpx2.Response
"""A scripted chat reply: message content, an HTTP error status, no choices at all, a
transport error, or a whole response."""


class FakeOllama:
    def __init__(
        self,
        script: Mapping[str, Sequence[Reply]] | None = None,
        pulled: bool = True,
        dies_after: int | None = None,
        modified_at: str = "2026-10-17T03:00:00Z",
    ):
        self.script = {model: list(replies) for model, replies in (script or {}).items()}
        self.pulled = pulled
        self.dies_after = dies_after
        self.modified_at = modified_at
        self.chats: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.headers.append(request.headers)
        if request.url.path == "/api/show":
            if not self.pulled:
                return httpx2.Response(404, json={"error": f"model '{body['model']}' not found"})
            return httpx2.Response(
                200, json={"details": {"parent_model": ""}, "modified_at": self.modified_at}
            )
        self.chats.append(body)
        if self.dies_after is not None and len(self.chats) > self.dies_after:
            raise httpx2.ConnectError("engine died", request=request)
        queue = self.script.get(body["model"], [])
        reply = queue.pop(0) if queue else OK
        if isinstance(reply, httpx2.Response):
            return reply
        if isinstance(reply, type):
            raise reply("scripted failure", request=request)
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"error": "scripted status"})
        choices = [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ]
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": choices if reply is not None else [],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            },
        )


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path)


def statuses(db: sqlite3.Connection, run_id: str) -> list[str]:
    return [
        r[0] for r in db.execute("SELECT status FROM calls WHERE run_id = ? ORDER BY id", (run_id,))
    ]


def home(db: sqlite3.Connection) -> Path:
    """The POLLOI_HOME that holds `db`."""
    return Path(db.execute("PRAGMA database_list").fetchone()["file"]).parent


def call(
    db: sqlite3.Connection,
    fake: FakeOllama,
    ref: ModelRef = GEMMA,
    endpoints: Mapping[str, Endpoint] = ENDPOINTS,
    parse: Callable[[Any], object] = runs.parse_check,
) -> tuple[str, object]:
    run = runs.create(db, "check", runs.check_params([ref], 1))

    async def go() -> object:
        async with Caller(
            db, endpoints, home=home(db), transport=fake.transport, backoff=0
        ) as caller:
            return await caller.call_json(
                run.id, "item", ref, runs.CHECK_MESSAGES, parse, tokens_out=40
            )

    return run.id, asyncio.run(go())


def test_fenced_json_reply_parses(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": ['```json\n{"answer": 4}\n```']})
    run_id, answer = call(db, fake)
    assert answer == 4
    row = db.execute("SELECT * FROM calls WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "ok"
    assert row["content"].startswith("```")
    assert (row["tokens_in"], row["tokens_out"]) == (20, 6)
    assert row["cost"] == pytest.approx((20 * 0.14 + 6 * 0.40) / 1e6)
    assert row["model_version"] == "gemma4:31b-cloud@2026-10-17T03:00:00Z"


def test_reply_failing_the_check_twice_then_passing_is_answered(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": ['{"answer": 5}', "not json", OK]})
    run_id, answer = call(db, fake)
    assert answer == 4
    assert statuses(db, run_id) == ["invalid", "invalid", "ok"]


def test_reply_failing_three_times_is_missing_with_three_rows(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": ['{"answer": 5}', "[]", '{"answer": "four"}']})
    run_id, answer = call(db, fake)
    assert answer is MISSING
    assert statuses(db, run_id) == ["invalid", "invalid", "missing"]


def test_a_validator_crash_is_a_recorded_invalid_attempt(db: sqlite3.Connection) -> None:
    def finite(value: Any) -> object:
        math.isfinite(value["answer"])
        return runs.parse_check(value)

    huge = '{"answer": 1' + "0" * 400 + "}"
    fake = FakeOllama({"gemma4:31b-cloud": [huge, huge, OK]})
    run_id, answer = call(db, fake, parse=finite)
    assert answer == 4
    rows = db.execute(
        "SELECT status, tokens_in, cost FROM calls WHERE run_id = ? ORDER BY id", (run_id,)
    ).fetchall()
    assert [(r[0], r[1], r[2] > 0) for r in rows] == [
        ("invalid", 20, True),
        ("invalid", 20, True),
        ("ok", 20, True),
    ]


def test_reply_with_no_choices_fails_the_check(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [None, None, OK]})
    run_id, answer = call(db, fake)
    assert answer == 4
    assert statuses(db, run_id) == ["invalid", "invalid", "ok"]


def completion(message: object, usage: object) -> httpx2.Response:
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return httpx2.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "choices": [choice],
            "usage": usage,
        },
    )


USAGE = {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26}


@pytest.mark.parametrize(
    "body",
    [
        lambda: httpx2.Response(
            200, text="<html>sign in</html>", headers={"content-type": "text/html"}
        ),
        lambda: httpx2.Response(200, json={"id": "c", "object": "chat.completion"}),
        lambda: httpx2.Response(200, json=["not", "an", "object"]),
    ],
    ids=["html", "no-choices-key", "json-list"],
)
def test_a_body_that_is_not_a_completion_writes_an_error_row_per_attempt(
    db: sqlite3.Connection, body: Callable[[], httpx2.Response]
) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [body() for _ in range(3)]})
    with pytest.raises(EngineDown, match="not a chat completion"):
        call(db, fake)
    assert [r[0] for r in db.execute("SELECT status FROM calls")] == ["error"] * 3


def test_a_null_message_fails_the_check(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [completion(None, USAGE), OK]})
    run_id, answer = call(db, fake)
    assert answer == 4
    assert statuses(db, run_id) == ["invalid", "ok"]


@pytest.mark.parametrize(
    "usage", [{"prompt_tokens": None, "completion_tokens": None}, None], ids=["null", "absent"]
)
def test_unknown_token_counts_are_stored_as_unknown_and_still_charged(
    db: sqlite3.Connection, usage: object
) -> None:
    reply = completion({"role": "assistant", "content": OK}, usage)
    run_id, answer = call(db, FakeOllama({"gemma4:31b-cloud": [reply]}))
    assert answer == 4
    row = db.execute("SELECT * FROM calls WHERE run_id = ?", (run_id,)).fetchone()
    assert (row["status"], row["tokens_in"], row["tokens_out"]) == ("ok", None, None)
    assert row["cost"] > 0


def test_version_lookups_share_the_engine_slots(db: sqlite3.Connection) -> None:
    fake = FakeOllama()
    active = peak = 0

    async def slow(request: httpx2.Request) -> httpx2.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return fake.handle(request)

    one_slot = {**ENDPOINTS, "ollama-cloud": Endpoint(LOCAL_DAEMON, 1, None)}
    names = ["gemma4", "gpt-oss:20b", "deepseek-v4.1-flash"]

    async def go() -> None:
        async with Caller(
            db, one_slot, home=home(db), transport=httpx2.MockTransport(slow)
        ) as caller:
            await caller.resolve(ModelRef.parse(f"ollama-cloud:{n}") for n in names)

    asyncio.run(go())
    assert peak == 1


@pytest.mark.parametrize(
    ("model", "wire", "effort"),
    [
        ("ollama-cloud:gemma4", "gemma4:31b-cloud", None),
        ("ollama-cloud:gpt-oss:20b", "gpt-oss:20b-cloud", "low"),
        ("ollama-cloud:deepseek-v4.1-flash", "deepseek-v4.1-flash:cloud", "none"),
        ("ollama-cloud:mimo-v2.6-flash", "mimo-v2.6-flash:cloud", "none"),
        ("ollama-local:qwen3:8b", "qwen3:8b", None),
    ],
)
def test_thinking_setting_follows_the_model_family(
    db: sqlite3.Connection, model: str, wire: str, effort: str | None
) -> None:
    fake = FakeOllama()
    call(db, fake, ModelRef.parse(model))
    (chat,) = fake.chats
    assert chat["model"] == wire
    assert chat["response_format"] == {"type": "json_object"}
    assert chat.get("reasoning_effort") == effort


def test_remote_endpoint_uses_bare_names_and_the_key(db: sqlite3.Connection) -> None:
    fake = FakeOllama()
    remote = {**ENDPOINTS, "ollama-cloud": Endpoint("https://ollama.com/v1", 3, "test-key")}
    call(db, fake, GEMMA, remote)
    assert fake.chats[0]["model"] == "gemma4:31b"
    assert all(h["authorization"] == "Bearer test-key" for h in fake.headers)


def test_unreachable_engine_raises_after_three_error_rows(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [httpx2.ConnectError] * 3})
    with pytest.raises(EngineDown, match="ollama-cloud"):
        call(db, fake)
    assert [r[0] for r in db.execute("SELECT status FROM calls")] == ["error"] * 3


def test_server_error_is_retried(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [503, 429, OK]})
    run_id, answer = call(db, fake)
    assert answer == 4
    assert statuses(db, run_id) == ["error", "error", "ok"]


def test_unpulled_local_model_names_the_pull_command(db: sqlite3.Connection) -> None:
    with pytest.raises(EngineDown, match="ollama pull qwen3:8b"):
        call(db, FakeOllama(pulled=False), ModelRef.parse("ollama-local:qwen3:8b"))
    assert db.execute("SELECT count(*) FROM calls").fetchone()[0] == 0


def test_backoff_waits_outside_the_engine_slot(db: sqlite3.Connection) -> None:
    fake = FakeOllama({"gemma4:31b-cloud": [503]})
    one_slot = {**ENDPOINTS, "ollama-cloud": Endpoint(LOCAL_DAEMON, 1, None)}
    run = runs.create(db, "check", runs.check_params([GEMMA], 2))

    async def go() -> None:
        async with Caller(
            db, one_slot, home=home(db), transport=fake.transport, backoff=0.2
        ) as caller:
            await asyncio.gather(
                caller.call_json(run.id, "first", GEMMA, *CHECK, tokens_out=40),
                caller.call_json(run.id, "second", GEMMA, *CHECK, tokens_out=40),
            )

    asyncio.run(go())
    rows = db.execute("SELECT item, status FROM calls ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("first", "error"), ("second", "ok"), ("first", "ok")]


class FakeCloud(ThreadingHTTPServer):
    """FakeOllama over real HTTP, so several processes can call it; counts chats in flight."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), CloudHandler)
        self.fake = FakeOllama()
        self.lock = threading.Lock()
        self.active = self.peak = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class CloudHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        cloud = cast(FakeCloud, self.server)
        body = self.rfile.read(int(self.headers["content-length"]))
        request = httpx2.Request("POST", f"http://fake{self.path}", content=body)
        chat = self.path != "/api/show"
        with cloud.lock:
            cloud.active += chat
            cloud.peak = max(cloud.peak, cloud.active)
        if chat:
            time.sleep(0.3)
        reply = cloud.fake.handle(request)
        with cloud.lock:
            cloud.active -= chat
        self.send_response(reply.status_code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply.content)))
        self.end_headers()
        self.wfile.write(reply.content)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def cloud() -> Iterator[FakeCloud]:
    server = FakeCloud()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


CALLS = """
import asyncio, sys
from pathlib import Path
from polloi import runs
from polloi.engines import Caller, Endpoint, ModelRef
from polloi.store import open_db

url, home, model, n, limit = sys.argv[1], Path(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:])
db = open_db(home)
ref = ModelRef.parse(model)
run = runs.create(db, "check", runs.check_params([ref], n))

async def go():
    async with Caller(db, {"ollama-cloud": Endpoint(url, limit, None)}, home=home) as caller:
        await asyncio.gather(*(
            caller.call_json(run.id, str(k), ref, runs.CHECK_MESSAGES, runs.parse_check, tokens_out=40)
            for k in range(n)
        ))

asyncio.run(go())
"""

HOLD_THE_SLOT = """
import asyncio, sys
from pathlib import Path
from polloi.engines import Caller, Endpoint
from polloi.store import open_db

url, home, seconds = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])

async def hold(caller):
    while True:
        async with caller.scheduler.slot("ollama-cloud"):
            print("held", flush=True)
            await asyncio.sleep(seconds)

async def go():
    async with Caller(open_db(home), {"ollama-cloud": Endpoint(url, 1, None)}, home=home) as c:
        await asyncio.gather(hold(c), hold(c))

asyncio.run(go())
"""


def polloi_process(script: str, cloud: FakeCloud, home: Path, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", script, cloud.url, str(home), *args],
        stdout=subprocess.PIPE,
        text=True,
    )


def test_two_processes_together_keep_to_the_engine_call_limit(
    cloud: FakeCloud, tmp_path: Path
) -> None:
    both = [polloi_process(CALLS, cloud, tmp_path, "ollama-cloud:gemma4", "6", "3") for _ in "ab"]
    assert [p.wait(timeout=60) for p in both] == [0, 0]
    assert len(cloud.fake.chats) == 12
    assert cloud.peak == 3


def test_a_process_that_keeps_claiming_the_slot_does_not_shut_out_another(
    cloud: FakeCloud, tmp_path: Path
) -> None:
    db = open_db(tmp_path)
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    one_slot = {"ollama-cloud": Endpoint(cloud.url, 1, None)}
    busy = polloi_process(HOLD_THE_SLOT, cloud, tmp_path, "1")

    async def go() -> object:
        async with Caller(db, one_slot, home=tmp_path) as caller:
            return await asyncio.wait_for(
                caller.call_json(
                    run.id, "item", GEMMA, runs.CHECK_MESSAGES, runs.parse_check, tokens_out=40
                ),
                timeout=4,
            )

    try:
        assert busy.stdout and busy.stdout.readline() == "held\n"
        assert asyncio.run(go()) == 4
    finally:
        busy.kill()
        busy.wait()


def test_a_slot_held_by_a_killed_process_comes_free(cloud: FakeCloud, tmp_path: Path) -> None:
    db = open_db(tmp_path)
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))
    one_slot = {"ollama-cloud": Endpoint(cloud.url, 1, None)}
    holder = polloi_process(HOLD_THE_SLOT, cloud, tmp_path, "60")

    async def go() -> object:
        async with Caller(db, one_slot, home=tmp_path) as caller:
            call = asyncio.create_task(
                caller.call_json(
                    run.id, "item", GEMMA, runs.CHECK_MESSAGES, runs.parse_check, tokens_out=40
                )
            )
            await asyncio.sleep(1)
            assert cloud.fake.chats == [], "a call went out while another process held the slot"
            os.kill(holder.pid, signal.SIGKILL)
            holder.wait()
            return await asyncio.wait_for(call, timeout=10)

    try:
        assert holder.stdout and holder.stdout.readline() == "held\n"
        assert asyncio.run(go()) == 4
    finally:
        holder.kill()
        holder.wait()
    assert len(cloud.fake.chats) == 1


@pytest.mark.parametrize("text", ["gemma4", "nope:gemma4", "ollama-cloud:", "ollama-cloud:llama9"])
def test_model_ref_rejects_unknown_names(text: str) -> None:
    with pytest.raises(ValueError):
        ModelRef.parse(text)


def test_model_ref_names_engine_model_and_family() -> None:
    ref = ModelRef.parse("ollama-cloud:gpt-oss:20b")
    assert (ref.engine, ref.name, ref.family, str(ref)) == (
        "ollama-cloud",
        "gpt-oss:20b",
        "gpt-oss",
        "ollama-cloud:gpt-oss:20b",
    )


def test_an_item_whose_answer_is_stored_is_never_paid_for_twice(db: sqlite3.Connection) -> None:
    fake = FakeOllama()
    run = runs.create(db, "check", runs.check_params([GEMMA], 1))

    async def go() -> object:
        async with Caller(
            db, ENDPOINTS, home=home(db), transport=fake.transport, backoff=0
        ) as caller:
            return await caller.call_json(run.id, "item", GEMMA, *CHECK, tokens_out=40)

    assert asyncio.run(go()) == 4
    assert asyncio.run(go()) == 4, "a run killed after booking the call resumes it"
    assert len(fake.chats) == 1


O200K = [
    (
        "The council plans to close Main Street to cars on weekends. Shop owners worry about"
        " deliveries, while cyclists say the street will finally feel safe. What do you expect"
        " to happen to footfall?",
        38,
    ),
    (
        "市議会は週末にメインストリートを車両通行止めにする計画です。商店主は配送を心配し、"
        "自転車利用者は通りがようやく安全になると言っています。人通りはどうなると思いますか？",
        62,
    ),
    (
        "市议会计划在周末禁止汽车进入主街。店主担心送货问题，而骑自行车的人说这条街终于会变得安全。"
        "你认为客流量会怎样变化？",
        44,
    ),
    ("안녕하세요 여러분, 주말에 메인 스트리트가 차 없는 거리가 됩니다.", 19),
    ("Bürgerversammlung: Straßensperrung am Wochenende — café owners say “non!” 😤", 23),
    ("Great idea 🚲🚲🎉 but my shop 😟📦 needs deliveries!! 👍👎🙂 🇬🇧 👨\u200d👩\u200d👧", 34),
    ("🚲🎉😟📦👍👎🙂😤🔥💯🚲🎉", 21),
    ("👨\u200d👩\u200d👧🇬🇧👨\u200d👩\u200d👧", 20),
    ("\u2764\ufe0f\u2600\ufe0f✅⚽☕✨⭐⚡", 13),
    ("👍🏽🧑🏿\u200d🦱🏳\ufe0f\u200d🌈🫠", 21),
]
"""Each text with its token count under o200k_base, gpt-oss's tokenizer, measured once with
tiktoken 0.12."""


@pytest.mark.parametrize(
    ("text", "real"),
    O200K,
    ids=[
        "ascii",
        "ja",
        "zh",
        "ko",
        "mixed",
        "emoji-mixed",
        "emoji",
        "family-flag",
        "bmp-emoji",
        "skin",
    ],
)
def test_an_estimate_never_counts_fewer_tokens_than_the_tokenizer(text: str, real: int) -> None:
    assert real <= tokens(text)


@pytest.mark.parametrize(("text", "real"), O200K[:4], ids=["ascii", "ja", "zh", "ko"])
def test_an_estimate_of_plain_text_stays_within_twice_its_tokens(text: str, real: int) -> None:
    assert tokens(text) <= 2 * real
