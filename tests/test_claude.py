import asyncio
import json
import re
import signal
import sqlite3
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai.types.chat import ChatCompletionMessageParam
from test_budget import spend
from test_diffusion_report import DiffusionFake
from test_poll import AUDIENCE, OPTIONS_ARG, POLL, PollFake, expert_panel

from polloi import cli, config, poll, runs
from polloi.engines import ENGINES, Cache, Caller, Endpoint, ModelRef
from polloi.store import now, open_db

HAIKU = ModelRef.parse("claude:haiku")
MODELS = ["--models", "ollama-cloud:gemma4", "claude:haiku"]
USAGE = {"input_tokens": 300, "output_tokens": 60, "cache_read_input_tokens": 100}
PRICED = HAIKU.model.cost(300, 60, Cache(read=100))
real_sleep = asyncio.sleep


class FakeClaude:
    """The Anthropic API in process, answering like PollFake. A Batch's items end as the
    `outcomes` script says, in request order, and `ok` past its end; `absent` leaves the item
    out of the results. The token counter answers `counts`: the whole prompt, or the part
    through the cache marker for a request that ends at one. `lose_create` drops the
    connection on a Batch create, after Anthropic made the Batch (`"made"`) or before
    (`"unmade"`); `create_status` refuses the create with that HTTP status. `retrieve_script`
    answers the Batch checks in turn before the usual reply: an HTTP status, or `"drop"` for a
    lost connection. `gone` names Batches whose results are gone, `old` how many of the first
    Batches were made two days ago, and `live_invalid` how many live calls reply with no JSON.
    Ollama calls go to PollFake."""

    def __init__(
        self,
        outcomes: Sequence[str] = (),
        checks_to_end: int = 1,
        on_check: Callable[[], None] = lambda: None,
        on_submit: Callable[[], None] = lambda: None,
        on_version: Callable[[], None] = lambda: None,
        counts: tuple[int, int] = (300, 100),
        lose_create: str | None = None,
        results_gone: bool = False,
        expires_at: str | None = None,
        create_status: int | None = None,
        retrieve_script: Sequence[int | str] = (),
        no_results_url: bool = False,
        gone: Sequence[str] = (),
        old: int = 0,
        live_invalid: int = 0,
    ) -> None:
        self.ollama = PollFake()
        self.outcomes = list(outcomes)
        self.checks_to_end = checks_to_end
        self.on_check = on_check
        self.on_submit = on_submit
        self.on_version = on_version
        self.counts = counts
        self.lose_create = lose_create
        self.results_gone = results_gone
        self.create_status = create_status
        self.retrieve_script = list(retrieve_script)
        self.no_results_url = no_results_url
        self.gone = set(gone)
        self.old = old
        self.live_invalid = live_invalid
        self.expires_at = expires_at or (datetime.now(UTC) + timedelta(days=1)).isoformat()
        self.live: list[dict[str, Any]] = []
        self.batches: list[list[dict[str, Any]]] = []
        self.checks = 0

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.host != "api.anthropic.com":
            return self.ollama.handle(request)
        path = request.url.path
        if path.startswith("/v1/models/"):
            self.on_version()
            model = path.rsplit("/", 1)[1]
            return httpx2.Response(
                200, json={"id": model, "created_at": "2026-10-07T00:00:00Z", "type": "model"}
            )
        if path == "/v1/messages":
            body = json.loads(request.content)
            self.live.append(body)
            if self.live_invalid:
                self.live_invalid -= 1
                return httpx2.Response(200, json=self.message(body, "not json"))
            return httpx2.Response(200, json=self.message(body))
        if path == "/v1/messages/count_tokens":
            last = json.loads(request.content)["messages"][-1]["content"][-1]
            whole, through_marker = self.counts
            tokens = through_marker if "cache_control" in last else whole
            return httpx2.Response(200, json={"input_tokens": tokens})
        if path == "/v1/messages/batches" and request.method == "GET":
            ended = self.checks >= self.checks_to_end
            data = [self.batch(i, ended) for i in reversed(range(len(self.batches)))]
            return httpx2.Response(200, json={"data": data, "has_more": False})
        if path == "/v1/messages/batches":
            if self.create_status:
                return error_reply(self.create_status)
            if self.lose_create == "unmade":
                raise httpx2.ConnectError("connection lost")
            self.batches.append(json.loads(request.content)["requests"])
            self.on_submit()
            if self.lose_create == "made":
                raise httpx2.ReadError("connection lost")
            return httpx2.Response(200, json=self.batch(len(self.batches) - 1, ended=False))
        index = int(path.split("/")[4].removeprefix("msgbatch_")) - 1
        if path.endswith("/results"):
            if self.results_gone or f"msgbatch_{index + 1}" in self.gone:
                error = {"type": "not_found_error", "message": "results expired"}
                return httpx2.Response(404, json={"type": "error", "error": error})
            lines = [self.result(i, r) for i, r in enumerate(self.batches[index])]
            kept = [x for x in lines if x is not None]
            return httpx2.Response(200, content="\n".join(json.dumps(x) for x in kept))
        if self.retrieve_script:
            step = self.retrieve_script.pop(0)
            if step == "drop":
                raise httpx2.ConnectError("connection lost")
            return error_reply(int(step))
        self.checks += 1
        self.on_check()
        return httpx2.Response(200, json=self.batch(index, self.checks >= self.checks_to_end))

    def message(self, params: dict[str, Any], text: str | None = None) -> dict[str, Any]:
        asked = "".join(block["text"] for block in params["messages"][-1]["content"])
        reply = text or json.dumps(self.ollama.reply(asked))
        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": params["model"],
            "content": [
                {"type": "thinking", "thinking": "private reasoning", "signature": "sig"},
                {"type": "text", "text": reply},
            ],
            "stop_reason": "end_turn",
            "usage": USAGE,
        }

    def batch(self, index: int, ended: bool) -> dict[str, Any]:
        batch_id, size = f"msgbatch_{index + 1}", len(self.batches[index])
        results = f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results"
        return {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": "ended" if ended else "in_progress",
            "request_counts": {
                "processing": 0 if ended else size,
                "succeeded": size if ended else 0,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": (
                datetime.now(UTC) - timedelta(days=2 if index < self.old else 0)
            ).isoformat(),
            "expires_at": self.expires_at,
            "results_url": results if ended and not self.no_results_url else None,
        }

    def result(self, i: int, request: dict[str, Any]) -> dict[str, Any] | None:
        outcome = self.outcomes[i] if i < len(self.outcomes) else "ok"
        custom_id = request["custom_id"]
        match outcome:
            case "ok":
                message = self.message(request["params"])
            case "invalid":
                message = self.message(request["params"], "not json")
            case "absent":
                return None
            case "errored":
                error = {"type": "error", "error": {"type": "api_error", "message": "boom"}}
                return {"custom_id": custom_id, "result": {"type": "errored", "error": error}}
            case _:
                return {"custom_id": custom_id, "result": {"type": outcome}}
        return {"custom_id": custom_id, "result": {"type": "succeeded", "message": message}}


def error_reply(status: int) -> httpx2.Response:
    error = {"type": "api_error", "message": f"HTTP {status} from the fake"}
    return httpx2.Response(status, json={"type": "error", "error": error})


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    async def no_wait(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_wait)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def claude_calls(home: Path) -> list[sqlite3.Row]:
    return db(home).execute("SELECT * FROM calls WHERE engine = 'claude' ORDER BY id").fetchall()


def ok_asks(home: Path) -> int:
    return db(home).execute("SELECT count(*) FROM asks WHERE status = 'ok'").fetchone()[0]


def only_run(home: Path) -> str:
    (row,) = db(home).execute("SELECT id FROM runs WHERE kind = 'poll'").fetchall()
    return row["id"]


def ctrl_c() -> None:
    signal.raise_signal(signal.SIGINT)


def test_a_batch_collects_mixed_results_and_retries_the_failed_items_live(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeClaude(outcomes=["errored", "expired", "invalid"], checks_to_end=3)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    out = capsys.readouterr().out
    assert "Claude batch msgbatch_1 submitted · waiting" in out
    assert "(mean of 6 Estimates across 2 model families)" in out
    assert len(fake.batches) == 1 and len(fake.batches[0]) == 18
    assert len(fake.live) == 3
    assert ok_asks(home) == 36

    rows = claude_calls(home)
    batched = [r for r in rows if r["batch_id"] == "msgbatch_1"]
    assert sorted(r["status"] for r in batched) == ["error", "error", "invalid"] + ["ok"] * 15
    assert all(r["cost"] == pytest.approx(PRICED / 2) for r in batched if r["status"] != "error")
    live = [r for r in rows if r["batch_id"] is None]
    assert [(r["status"], r["attempt"]) for r in live] == [("ok", 1)] * 3
    assert all(r["cost"] == pytest.approx(PRICED) for r in live)
    assert all(r["cache_read"] == 100 for r in live)
    assert {r["model_version"] for r in rows} == {"claude-haiku-5-5@2026-10-07T00:00:00Z"}
    assert not any("private reasoning" in (r["content"] or "") for r in rows)


def test_ctrl_c_while_waiting_leaves_the_run_on_its_batch_and_resume_sends_no_second(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = FakeClaude(checks_to_end=99, on_check=ctrl_c)
    code = cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport)
    assert code == 128 + signal.SIGINT
    run_id = only_run(home)
    assert runs.load(db(home), run_id).state == runs.RunState.WAITING_ON_BATCH
    assert "waiting on its Batch: interrupted by Ctrl-C" in capsys.readouterr().out

    then = FakeClaude()
    then.batches = first.batches
    assert cli.main(["resume", run_id], then.transport) == 0
    out = capsys.readouterr().out
    assert "estimate  claude" not in out
    assert "Claude batch msgbatch_1 was sent at" in out
    assert len(then.batches) == 1 and then.live == []
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert ok_asks(home) == 36
    assert len(claude_calls(home)) == 18


def test_a_batch_sent_before_the_ledger_is_collected_and_booked_after_the_upgrade(
    home: Path,
) -> None:
    first = FakeClaude(checks_to_end=99, on_check=ctrl_c)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport) == 128 + signal.SIGINT
    run_id = only_run(home)
    old = db(home)
    old.execute("DELETE FROM calls WHERE status = 'pending'")
    old.execute("DELETE FROM migrations WHERE name = '010_ledger.sql'")
    old.close()

    then = FakeClaude()
    then.batches = first.batches
    assert cli.main(["resume", run_id], then.transport) == 0
    assert len(then.batches) == 1 and ok_asks(home) == 36
    batched = [r for r in claude_calls(home) if r["batch_id"] == "msgbatch_1"]
    assert len(batched) == 18 and {r["status"] for r in batched} == {"ok"}
    assert all(r["cost"] == pytest.approx(PRICED / 2) for r in batched)


def test_ctrl_c_while_submitting_still_stores_the_batch(home: Path) -> None:
    first = FakeClaude(checks_to_end=99, on_submit=ctrl_c)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport) == 128 + signal.SIGINT
    run_id = only_run(home)
    assert runs.load(db(home), run_id).state == runs.RunState.WAITING_ON_BATCH
    assert db(home).execute("SELECT count(*) FROM batch_items").fetchone()[0] == 18

    then = FakeClaude()
    then.batches = first.batches
    assert cli.main(["resume", run_id], then.transport) == 0
    assert len(then.batches) == 1 and ok_asks(home) == 36


@pytest.mark.parametrize("made", [True, False])
def test_a_lost_create_reply_never_pays_for_a_second_batch(
    home: Path, capsys: pytest.CaptureFixture[str], made: bool
) -> None:
    first = FakeClaude(lose_create="made" if made else "unmade")
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport) == cli.EXIT_PAUSED
    run_id = only_run(home)
    assert runs.load(db(home), run_id).state == runs.RunState.WAITING_ON_BATCH
    assert len(first.batches) == int(made)
    capsys.readouterr()

    then = FakeClaude()
    then.batches = first.batches
    assert cli.main(["resume", run_id], then.transport) == 0
    out = capsys.readouterr().out
    assert len(then.batches) == 1
    if made:
        assert "Claude batch msgbatch_1 carries it · waiting" in out
    else:
        assert "Claude batch msgbatch_1 submitted · waiting" in out
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert ok_asks(home) == 36
    assert {r["batch_id"] for r in claude_calls(home)} == {"msgbatch_1"}


def test_a_batch_whose_results_are_gone_books_its_estimate_and_retries_its_calls_live(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeClaude(results_gone=True)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    out = capsys.readouterr().out
    assert len(re.findall("results are gone", out)) == 1
    rows = claude_calls(home)
    gone = [r for r in rows if r["batch_id"] == "msgbatch_1"]
    assert len(gone) == 18 and {r["status"] for r in gone} == {"error"}
    assert sum(r["cost"] for r in gone) == pytest.approx(estimate_line(out), abs=0.00005)
    assert len(fake.live) == 18 and ok_asks(home) == 36
    assert runs.load(db(home), only_run(home)).state == runs.RunState.DONE


def test_a_batch_that_never_ends_stops_the_run_waiting_on_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checks: list[None] = []

    def give_up_after_five() -> None:
        checks.append(None)
        if len(checks) == 5:
            ctrl_c()

    fake = FakeClaude(
        checks_to_end=10**9, expires_at="2026-01-01T00:00:00Z", on_check=give_up_after_five
    )
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    run = runs.load(db(home), only_run(home))
    assert run.state == runs.RunState.WAITING_ON_BATCH
    assert run.note and "msgbatch_1" in run.note
    assert len(checks) == 1


def sends(home: Path) -> list[sqlite3.Row]:
    return db(home).execute("SELECT * FROM batch_sends").fetchall()


def test_a_refused_batch_create_books_nothing_and_pauses_the_run(home: Path) -> None:
    fake = FakeClaude(create_status=400)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    run = runs.load(db(home), only_run(home))
    assert run.state == runs.RunState.PAUSED
    assert run.note == "claude refused the Batch (HTTP 400)"
    assert fake.batches == [] and claude_calls(home) == [] and sends(home) == []


@pytest.mark.parametrize("how", ["server error", "lost connection"])
def test_a_batch_create_that_fails_in_transit_keeps_its_send_and_the_run_waits(
    home: Path, how: str
) -> None:
    if how == "server error":
        fake, note = FakeClaude(create_status=500), "claude refused the Batch (HTTP 500)"
    else:
        fake, note = FakeClaude(lose_create="unmade"), "claude is unreachable"
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    run = runs.load(db(home), only_run(home))
    assert run.state == runs.RunState.WAITING_ON_BATCH
    assert run.note and run.note.startswith(note)
    (send,) = sends(home)
    assert send["run_id"] == run.id and len(json.loads(send["items"])) == 18
    rows = claude_calls(home)
    assert len(rows) == 18
    assert {(r["status"], r["attempt"], r["batch_id"]) for r in rows} == {("pending", 0, None)}


def test_an_item_the_batch_returns_no_result_for_is_retried_live(home: Path) -> None:
    fake = FakeClaude(outcomes=["absent"])
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    rows = claude_calls(home)
    (lost,) = [r for r in rows if r["status"] == "error"]
    assert lost["error"] == "the Batch returned no result" and lost["cost"] == 0
    (live,) = [r for r in rows if r["batch_id"] is None]
    assert (live["item"], live["status"], live["attempt"]) == (lost["item"], "ok", 1)
    assert len(fake.live) == 1 and ok_asks(home) == 36


@pytest.mark.parametrize(
    ("knob", "why"),
    [
        ({"no_results_url": True}, "batch msgbatch_1 has no results to download"),
        ({"retrieve_script": [404]}, "batch msgbatch_1 answered HTTP 404"),
    ],
    ids=["no results url", "404"],
)
def test_an_ended_batch_with_no_results_keeps_its_estimate_and_goes_live(
    home: Path, capsys: pytest.CaptureFixture[str], knob: dict[str, Any], why: str
) -> None:
    fake = FakeClaude(**knob)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    out = capsys.readouterr().out
    assert (
        f"Claude {why}: its results are gone, so its 18 calls stay booked at their estimate"
        " and are retried live"
    ) in out
    gone = [r for r in claude_calls(home) if r["batch_id"] == "msgbatch_1"]
    assert {(r["status"], r["error"]) for r in gone} == {("error", why)}
    assert sum(r["cost"] for r in gone) == pytest.approx(estimate_line(out), abs=0.00005)
    assert len(fake.live) == 18 and ok_asks(home) == 36


def test_checks_on_a_batch_ride_out_rate_limits_server_errors_and_lost_connections(
    home: Path,
) -> None:
    fake = FakeClaude(retrieve_script=[429, 503, "drop"])
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    assert fake.retrieve_script == [] and fake.live == [] and ok_asks(home) == 36
    assert {r["status"] for r in claude_calls(home)} == {"ok"}


def test_a_batch_check_the_engine_refuses_stops_the_run_waiting_on_it(home: Path) -> None:
    fake = FakeClaude(retrieve_script=[403])
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    run = runs.load(db(home), only_run(home))
    assert run.state == runs.RunState.WAITING_ON_BATCH
    assert run.note == "claude refused Batch msgbatch_1 (HTTP 403)"
    rows = claude_calls(home)
    assert {(r["status"], r["batch_id"]) for r in rows} == {("pending", "msgbatch_1")}


def test_finding_a_lost_batch_passes_over_old_gone_short_and_foreign_batches(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = FakeClaude(lose_create="made")
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport) == cli.EXIT_PAUSED
    run_id = only_run(home)
    (ours,) = first.batches
    foreign = [{**r, "custom_id": f"other-{i}"} for i, r in enumerate(ours)]
    capsys.readouterr()

    then = FakeClaude(old=1, gone=["msgbatch_2"])
    then.batches = [ours, ours, ours[:5], foreign, ours]
    assert cli.main(["resume", run_id], then.transport) == 0
    assert "Claude batch msgbatch_5 carries it · waiting" in capsys.readouterr().out
    assert len(then.batches) == 5 and then.live == []
    assert {r["batch_id"] for r in claude_calls(home)} == {"msgbatch_5"}
    assert runs.load(db(home), run_id).state == runs.RunState.DONE


def test_a_batched_invalid_reply_and_two_live_ones_leave_the_item_missing(home: Path) -> None:
    fake = FakeClaude(outcomes=["invalid"], live_invalid=2)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == 0
    (item,) = db(home).execute("SELECT item FROM batch_items WHERE custom_id LIKE '%-0'").fetchone()
    tried = [
        (r["status"], r["attempt"], r["batch_id"]) for r in claude_calls(home) if r["item"] == item
    ]
    assert tried == [("invalid", 0, "msgbatch_1"), ("invalid", 1, None), ("missing", 2, None)]
    status = db(home).execute("SELECT status FROM asks WHERE item = ?", (item,)).fetchone()[0]
    assert status == "missing" and len(fake.live) == 2


def test_a_send_with_no_reply_is_not_counted_as_interrupted_spend(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeClaude(lose_create="unmade")
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    capsys.readouterr()
    assert cli.main(["runs", "show", only_run(home)]) == 0
    assert "from interrupted calls" not in capsys.readouterr().out


@pytest.mark.parametrize("made", [True, False])
def test_a_resume_after_a_lost_send_prices_its_items_once(home: Path, made: bool) -> None:
    first = FakeClaude(lose_create="made" if made else "unmade")
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], first.transport) == cli.EXIT_PAUSED
    run_id = only_run(home)
    booked = sum(r["cost"] for r in claude_calls(home))
    (home / "config.toml").write_text(f"[allowances]\ncash = {booked * 1.5}\n")

    then = FakeClaude()
    then.batches = first.batches
    assert cli.main(["resume", run_id], then.transport) == 0
    assert len(then.batches) == 1 and ok_asks(home) == 36


def test_a_poll_stored_before_batches_shows_and_resumes(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeClaude()
    args = [*POLL, *OPTIONS_ARG, "--models", "ollama-cloud:gemma4"]
    assert cli.main(args, fake.transport) == 0
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.0000001\n")
    assert cli.main(args, fake.transport) == cli.EXIT_REFUSED
    db(home).execute("UPDATE runs SET params = json_remove(params, '$.batch')")
    done, planned = (
        r["id"] for r in db(home).execute("SELECT id FROM runs ORDER BY state = 'planned'")
    )
    capsys.readouterr()

    assert cli.main(["runs", "show", done]) == 0
    assert "(mean of 3 Estimates across 1 model family)" in capsys.readouterr().out
    assert cli.main(["resume", planned, "--allow-over"], fake.transport) == 0
    assert runs.load(db(home), planned).state == runs.RunState.DONE


def estimate_line(out: str) -> float:
    found = re.search(r"^estimate  claude +\$([\d.]+)", out, re.M)
    assert found, out
    return float(found[1])


def test_the_estimate_prices_claude_tokens_as_counted_with_the_cache_write(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    whole, lead = 20_000, 15_000
    rest, out = whole - lead, poll.ESTIMATE.tokens_out
    args = [*POLL, *OPTIONS_ARG, "--models", "claude:haiku", "--size", "0"]
    assert cli.main([*args, "--live"], FakeClaude(counts=(whole, lead)).transport) == 0
    first = rest * 0.10 + lead * 0.125 + out * 0.50
    after = rest * 0.10 + lead * 0.01 + out * 0.50
    assert estimate_line(capsys.readouterr().out) == pytest.approx(
        (first + 2 * after) / 1e6, abs=0.00005
    )

    assert cli.main(args, FakeClaude(counts=(whole, lead)).transport) == 0
    each = rest * 0.10 + lead * 0.20 + out * 0.50
    assert estimate_line(capsys.readouterr().out) == pytest.approx(3 * each / 2 / 1e6, abs=0.00005)


def test_the_estimate_halves_the_claude_line_for_a_batch(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake() -> httpx2.MockTransport:
        return FakeClaude(counts=(3000, 100)).transport

    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS, "--live"], fake()) == 0
    live = capsys.readouterr().out
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake()) == 0
    batched = capsys.readouterr().out
    assert estimate_line(batched) == pytest.approx(estimate_line(live) / 2, rel=0.01)
    assert "books to cash" in live
    assert db(home).execute("SELECT count(*) FROM batches").fetchone()[0] == 1


def test_a_batch_that_would_pass_the_allowance_is_never_sent(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text("[allowances]\ncash = 0.002\n")
    spent: list[bool] = []

    def another_run_spends() -> None:
        if not spent:
            spend(db(home), now(), 0.0015, "claude")
            spent.append(True)

    fake = FakeClaude(on_version=another_run_spends)
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_PAUSED
    assert "paused: cash would pass its $0.0020 allowance" in capsys.readouterr().out
    assert fake.batches == []
    assert runs.load(db(home), only_run(home)).state == runs.RunState.PAUSED


def test_claude_spend_books_to_cash_until_a_credit_is_set(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text("[allowances]\ncash = 0.0000001\n")
    fake = FakeClaude()
    assert cli.main([*POLL, *OPTIONS_ARG, *MODELS], fake.transport) == cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "refused: claude would pass the cash allowance of $0.0000001" in out
    assert fake.batches == [] and fake.live == []

    (home / "config.toml").write_text("[allowances]\ncash = 0.0000001\nclaude_credit = 20\n")
    assert cli.main([*POLL, *OPTIONS_ARG, "--models", "claude:haiku"], fake.transport) == 0
    assert "books to claude_credit" in capsys.readouterr().out


def test_setting_a_credit_mid_month_leaves_earlier_claude_spend_on_cash(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*POLL, *OPTIONS_ARG, "--models", "claude:haiku", "--live"]
    assert cli.main(args, FakeClaude().transport) == 0
    estimate = estimate_line(capsys.readouterr().out)
    spent = sum(r["cost"] for r in claude_calls(home))
    credit = estimate + spent / 2
    (home / "config.toml").write_text(f"[allowances]\nclaude_credit = {credit}\n")
    assert cli.main(args, FakeClaude().transport) == 0
    assert "books to claude_credit" in capsys.readouterr().out


BROOKFIELD = AUDIENCE.parent.parent / "seeds" / "brookfield.md"
SIMULATE = ["simulate", "--panel", "c1", "--seed-file", str(BROOKFIELD), "--replicates", "1"]


def test_a_claude_report_models_line_names_the_allowance_it_books_to(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text('[models]\nreport = "claude:haiku"\n')

    class ReportFake(FakeClaude):
        def message(self, params: dict[str, Any], text: str | None = None) -> dict[str, Any]:
            return super().message(params, text or "{}")

    claude, forum = ReportFake(), DiffusionFake()
    transport = httpx2.MockTransport(
        lambda r: claude.handle(r) if r.url.host == "api.anthropic.com" else forum.handle(r)
    )
    args = [*SIMULATE, "--rounds", "4", "--models", "ollama-cloud:gemma4"]
    assert cli.main(args, transport) == 0
    lines = capsys.readouterr().out.splitlines()
    for label in ("estimate", "report"):
        (line,) = [x for x in lines if x.startswith(f"{label:<9} claude ")]
        assert line.endswith("this month · books to cash)")
    assert claude.live


@pytest.mark.parametrize("command", [[*POLL, *OPTIONS_ARG], SIMULATE], ids=["poll", "simulate"])
def test_a_missing_key_stops_the_run_before_any_call_and_names_the_variable(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    fake = FakeClaude()
    assert cli.main([*command, *MODELS], fake.transport) == cli.EXIT_PAUSED
    (run_id,) = [r["id"] for r in db(home).execute("SELECT id FROM runs")]
    assert capsys.readouterr().out.splitlines()[-1] == (
        "stopped before any call: claude needs ANTHROPIC_API_KEY in the environment"
        f" · resume with: polloi resume {run_id}"
    )
    assert fake.ollama.chats == 0 and fake.batches == [] and fake.live == []


def marks(blocks: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [b["cache_control"] for b in blocks if "cache_control" in b]


def test_estimates_cache_their_shared_lead_and_voices_carry_no_marker(
    home: Path, tmp_path: Path
) -> None:
    fake = FakeClaude()
    assert cli.main([*POLL, *OPTIONS_ARG, "--models", "claude:haiku"], fake.transport) == 0
    requests = {r["custom_id"]: r["params"] for r in fake.batches[0]}
    items = dict(db(home).execute("SELECT custom_id, item FROM batch_items").fetchall())
    estimates = [p for c, p in requests.items() if items[c].startswith("estimate:")]
    voices = [p for c, p in requests.items() if items[c].startswith("voice:")]
    leads = {e["messages"][0]["content"][0]["text"] for e in estimates}
    assert len(estimates) == 3 and len(leads) == 1
    (lead,) = leads
    assert "Situation:" in lead and "Options:" not in lead
    for e in estimates:
        assert marks(e["messages"][0]["content"]) == [{"type": "ephemeral", "ttl": "1h"}]
        assert marks(e["system"]) == []
        assert "Options:" in e["messages"][0]["content"][1]["text"]
    for v in voices:
        assert marks(v["system"]) == marks(v["messages"][0]["content"]) == []
        assert v["thinking"] == {"type": "disabled"}

    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(POLL[-1]), *OPTIONS_ARG]
    assert cli.main([*args, "--models", "claude:haiku", "--live"], fake.transport) == 0
    (answer,) = [b for b in fake.live if "Pat likes small tools." in b["system"][0]["text"]]
    assert marks(answer["system"]) == [{"type": "ephemeral", "ttl": "5m"}]


def test_a_plain_message_list_reaches_claude_with_no_cache_marker(tmp_path: Path) -> None:
    fake, store = FakeClaude(), open_db(tmp_path)
    run = runs.create(store, "check", runs.check_params([HAIKU], 1))
    endpoints = {"claude": Endpoint("https://api.anthropic.com", 8, "test-key")}
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "Reply with JSON only."},
        {"role": "user", "content": 'Reply as JSON: {"stance": "<your stance>"}'},
    ]

    async def go() -> object:
        async with Caller(store, endpoints, home=tmp_path, transport=fake.transport) as caller:
            return await caller.call_json(
                run.id, "item", HAIKU, messages, lambda r: r["stance"], tokens_out=40
            )

    assert asyncio.run(go()) == "somewhat favourable"
    (sent,) = fake.live
    assert sent["system"] == [{"type": "text", "text": "Reply with JSON only."}]
    assert marks(sent["messages"][0]["content"]) == []


def test_enabling_claude_adds_haiku_to_the_default_persona_mix(tmp_path: Path) -> None:
    def persona(toml: str) -> list[str]:
        (tmp_path / "config.toml").write_text(toml)
        return [str(m) for m in config.load(tmp_path, env={}).persona_models]

    assert "claude:haiku" not in persona("")
    assert persona("[engines.claude]\nenabled = true\n")[-1] == "claude:haiku"


def test_a_prompt_past_haiku_long_threshold_pays_the_higher_prices() -> None:
    model = HAIKU.model
    assert model.cost(100_000, 0) == pytest.approx(0.01)
    assert model.cost(90_000, 0, Cache(read=20_000)) == pytest.approx(5 * (0.009 + 0.0002))
    assert ENGINES["claude"].batch_discount == 0.5
