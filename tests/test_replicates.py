import json
import random
import re
import sqlite3
from asyncio import sleep as real_sleep
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_next_step import held_by_another_process

from polloi import cli, panels, runs
from polloi.engines import ModelRef
from polloi.seed import parse_seed
from polloi.sim.feed import draw_feed
from polloi.sim.forum import Forum, Post
from polloi.sim.simulate import feed_rng, may_write
from polloi.store import open_db

ROOT = Path(__file__).parent.parent
AUDIENCE = ROOT / "examples" / "audiences" / "cycling-commuters.md"
BROOKFIELD = ROOT / "examples" / "seeds" / "brookfield.md"
SIMULATE = ["simulate", "--panel", "c1", "--seed-file", str(BROOKFIELD)]
FORUM_TABLES = ("turns", "feed_slots", "posts", "votes", "stances", "rounds")
"""Every table a Replicate's forum keeps by round."""


class EventFake:
    """Every Persona writes whenever let, a new post in odd rounds and a reply to the first item
    in even ones, and up-votes the first item. Its Stance starts at 3 to 7 by handle and sits 2
    lower while the Event is pinned or remembered, so only Stances tell a Control apart."""

    def __init__(self, dies_after: int | None = None) -> None:
        self.dies_after = dies_after
        self.chats = 0

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/show":
            return httpx2.Response(200, json={"details": {}, "modified_at": "v1"})
        self.chats += 1
        if self.dies_after is not None and self.chats > self.dies_after:
            raise httpx2.ConnectError("engine died", request=request)
        reply = self.act(json.loads(request.content)["messages"])
        if reply is None:
            return httpx2.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
            )
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 60},
            },
        )

    def act(self, messages: list[dict[str, str]]) -> dict[str, Any] | None:
        """A Persona's reply, or None to a prompt that is not a Persona's turn."""
        handle = re.search(r"forum: user_([a-z]{2})\.", messages[0]["content"])
        if handle is None:
            return None
        stance = 3 + sum(map(ord, handle[1])) % 5
        if any("PINNED" in m["content"] for m in messages[1:]):
            stance -= 2
        ask = messages[-1]["content"]
        ids = [int(i) for i in re.findall(r"^\s*\[(\d+)\]", ask, re.M)]
        votes = [{"id": ids[0], "dir": "up"}] if ids else []
        reply: dict[str, Any] = {"stance": stance, "votes": votes}
        if '"write"' in ask:
            round = re.match(r"Round (\d+)\.", ask)
            target = ids[0] if ids and round and int(round[1]) % 2 == 0 else None
            reply["write"] = {"reply_to": target, "text": "I cycle there daily."}
        return reply


class ClaudeEventFake(EventFake):
    """EventFake behind the Anthropic API too, where Claude Personas act as Ollama ones do.
    `sent` holds every Messages request Claude got."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[dict[str, Any]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.host != "api.anthropic.com":
            return super().handle(request)
        if request.url.path.startswith("/v1/models/"):
            model = request.url.path.rsplit("/", 1)[1]
            return httpx2.Response(
                200, json={"id": model, "created_at": "2026-10-07T00:00:00Z", "type": "model"}
            )
        body = json.loads(request.content)
        self.sent.append(body)
        system = "".join(b["text"] for b in body.get("system", []))
        said = [
            {"role": m["role"], "content": "".join(b["text"] for b in m["content"])}
            for m in body["messages"]
        ]
        reply = self.act([{"role": "system", "content": system}, *said])
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": json.dumps(reply or {})}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 900, "output_tokens": 60},
            },
        )


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def rows(home: Path, table: str, replicate: int, where: str) -> list[tuple[Any, ...]]:
    """Every column but `replicate`, in key order."""
    names = [r["name"] for r in db(home).execute(f"PRAGMA table_info({table})")]
    kept = ", ".join(n for n in names if n != "replicate")
    return [
        tuple(r)
        for r in db(home).execute(
            f"SELECT {kept} FROM {table} WHERE replicate = ? AND {where} ORDER BY {kept}",
            (replicate,),
        )
    ]


def test_a_control_shares_every_row_before_its_event_and_draws_as_its_replicate_after(
    home: Path,
) -> None:
    assert cli.main([*SIMULATE, "--replicates", "2", "--rounds", "6"], EventFake().transport) == 0
    controls = db(home).execute("SELECT replicate, of_replicate, event, round FROM controls")
    assert [tuple(c) for c in controls] == [(3, 1, 0, 4), (4, 2, 0, 4)]
    for control, replicate in ((3, 1), (4, 2)):
        for table in FORUM_TABLES:
            before = rows(home, table, replicate, "round < 4")
            assert before and rows(home, table, control, "round < 4") == before, table
        gates = "SELECT round, persona, may_write FROM turns WHERE replicate = ? AND round >= 4"
        slots = "SELECT round, persona, slot, kind, post FROM feed_slots WHERE replicate = ?"
        for sql in (gates, f"{slots} AND round >= 4"):
            mine = [tuple(r) for r in db(home).execute(f"{sql} ORDER BY 1, 2, 3", (control,))]
            theirs = [tuple(r) for r in db(home).execute(f"{sql} ORDER BY 1, 2, 3", (replicate,))]
            assert mine and mine == theirs
        prompts = db(home).execute(
            "SELECT replicate, round, prompt FROM turns WHERE replicate IN (?, ?) AND round >= 4",
            (control, replicate),
        )
        for track, round, prompt in prompts:
            assert ("PINNED" in prompt) == (track == replicate), (track, round)


def test_a_fallback_slot_is_stored_as_its_own_kind_and_a_control_copies_it(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether a rule runs out of posts depends on who the run's seed lets write, so the seed is
    pinned to one whose rounds 1 to 3 hold fallbacks."""

    def seed(_below: int) -> int:
        return 7

    monkeypatch.setattr("polloi.create.secrets.randbelow", seed)
    assert cli.main([*SIMULATE, "--replicates", "1", "--rounds", "5"], EventFake().transport) == 0
    rows = (
        "SELECT round, persona, slot, kind, post FROM feed_slots"
        " WHERE replicate = ? AND round < 4 ORDER BY round, persona, slot"
    )
    copied = db(home).execute(rows, (2,)).fetchall()
    assert any(kind.startswith("fallback:") for _, _, _, kind, _ in copied)
    assert copied == db(home).execute(rows, (1,)).fetchall()


def test_draws_are_keyed_by_replicate_round_and_persona(home: Path) -> None:
    """A Control matches its Replicate only because both draw under the Replicate's key, and
    a key missing its Replicate, round, or Persona would hand every one of those the same draw."""
    cards = panels.load(db(home), "c1").cards[:20]

    def gates(replicate: int, round: int) -> tuple[bool, ...]:
        return tuple(may_write(7, replicate, round, c) for c in cards)

    assert gates(1, 2) == gates(1, 2)
    assert gates(1, 2) != gates(2, 2)
    assert gates(1, 2) != gates(1, 3)
    for activity in ("occasional", "active"):
        same = [c for c in cards if c.activity.value == activity]
        assert len(same) > 1
        assert any(len({may_write(7, 1, r, c) for c in same}) == 2 for r in range(1, 11))

    forum = Forum(5, tuple(Post(i, 1 + i % 4, 2 + i % 7, f"post {i}", 0, 0, ()) for i in range(40)))

    def feed(replicate: int, round: int, persona: int) -> object:
        return draw_feed(forum, 99, set(), feed_rng(7, replicate, round, persona))

    assert feed(1, 5, 99) == feed(1, 5, 99)
    assert feed(1, 5, 99) != feed(2, 5, 99)
    assert feed(1, 5, 99) != feed(1, 6, 99)
    assert feed(1, 5, 99) != feed(1, 5, 98)


def test_a_post_only_one_forum_holds_changes_a_draw_only_by_being_drawn() -> None:
    """As when a Persona wrote in the Replicate but not in its Control."""
    posts = tuple(Post(i, 1 + i % 3, 2 + i % 5, f"post {i}", i % 4, 0, ()) for i in range(1, 25))
    whole = Forum(4, posts)
    same = 0
    for missing in (3, 8, 12, 17):
        lacking = Forum(4, tuple(p for p in posts if p.id != missing))
        for key in range(100):
            a = draw_feed(lacking, 1, {5, 6}, random.Random(key))
            b = draw_feed(whole, 1, {5, 6}, random.Random(key))
            assert a == b or missing in {s.post for s in b}, (missing, key)
            same += a == b
    assert 200 < same < 400


def test_the_readout_measures_the_event_against_its_controls_and_recomputes_without_calls(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no Solos, the plan, the readout, and the run's params are as before Solos."""
    args = [*SIMULATE, "--replicates", "3", "--rounds", "6", "--solos", "0"]
    assert cli.main(args, EventFake().transport) == 0
    out = capsys.readouterr().out.splitlines()
    assert [re.sub(r"\$[\d.]+$", "$", line) for line in out[:2]] == [
        "plan      3 Replicates × 6 rounds · 360 calls left · $",
        'plan      3 Controls × 3 rounds without "Traffic study" · 180 calls left · $',
    ]
    start = next(i for i, line in enumerate(out) if line.startswith("Readout · "))
    verdict = out[start : out.index("", start)]
    assert verdict[1:5] == [
        "Direction: toward against, -2.0 ± 0.0 simulated stance points (3 Replicates);"
        " 3 of 3 moved against",
        "Spread: held, ratio 1.00 ± 0.00 of round 1 (3 Replicates); 0 of 3 narrowed, 0 of 3 widened",
        "Churn: 2.0 ± 0.0 simulated stance points (3 Replicates)",
        "Traffic study (round 4): moved, -2.0 ± 0.0 against its Controls;"
        " 3 of 3 Replicates below their Control",
    ]
    assert verdict[-1] == "stances_ok 540 of 540"

    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    assert set(runs.load(db(home), run_id).params) == {
        *("panel", "stance_question", "situation", "events", "rounds", "replicates", "models"),
        *("seed", "seed_file", "report_model", "fallbacks_recorded"),
    }
    (calls,) = db(home).execute("SELECT COUNT(*) FROM calls").fetchone()
    for _ in range(2):
        assert cli.main(["readout", run_id]) == 0
        assert capsys.readouterr().out.splitlines() == verdict
    assert tuple(db(home).execute("SELECT COUNT(*) FROM calls").fetchone()) == (calls,)
    (stored,) = db(home).execute("SELECT COUNT(*) FROM readout").fetchone()
    assert stored == (3 * 6 + 3 * 3) * 4


def test_each_event_gets_its_own_controls_and_verdict_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = BROOKFIELD.read_text()
    second = (
        "  - label: Council vote\n    round: 5\n    source: Brookfield Council\n"
        "    text: The council confirms the closure.\n---\n"
    )
    seed = tmp_path / "two.md"
    seed.write_text(text.replace("\n---\n", "\n" + second, 1))
    args = ["simulate", "--panel", "c1", "--seed-file", str(seed), "--replicates", "2"]
    assert cli.main([*args, "--rounds", "6"], EventFake().transport) == 0
    out = capsys.readouterr().out
    controls = db(home).execute("SELECT of_replicate, event, round FROM controls ORDER BY 1, 2")
    assert [tuple(c) for c in controls] == [(1, 0, 4), (1, 1, 5), (2, 0, 4), (2, 1, 5)]
    assert re.search(r"^Traffic study \(round 4\): moved, ", out, re.M)
    assert re.search(r"^Council vote \(round 5\): ", out, re.M)


def test_a_run_stopped_inside_a_control_resumes_without_forking_or_paying_twice(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "5", "--solos", "0"]
    assert cli.main(args, EventFake(dies_after=110).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    assert cli.main(["resume", run_id], EventFake().transport) == 0
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    out = capsys.readouterr().out
    assert 'Control of Replicate 1 without "Traffic study" done · stances 40 of 40' in out
    turns = "SELECT item FROM calls WHERE status = 'ok' AND item LIKE 'turn:%'"
    ok = [item for (item,) in db(home).execute(turns)]
    assert len(ok) == 100 + 40 == len(set(ok))
    for table in FORUM_TABLES:
        before = rows(home, table, 1, "round < 4")
        assert rows(home, table, 2, "round < 4") == before, table


class ForumFake(EventFake):
    """EventFake whose Stance sits 1 higher whenever a prompt shows a forum item, which a
    Solo's never does."""

    def act(self, messages: list[dict[str, str]]) -> dict[str, Any] | None:
        reply = super().act(messages)
        if reply is not None and any(
            re.search(r"^\s*\[\d+\]", m["content"], re.M) for m in messages[1:]
        ):
            reply["stance"] += 1
        return reply


def test_every_replicate_gets_a_solo_that_sees_only_its_events_and_gives_only_its_stance(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*SIMULATE, "--replicates", "2", "--rounds", "5"], ForumFake().transport) == 0
    out = capsys.readouterr().out
    solos = db(home).execute("SELECT replicate, of_replicate FROM solos ORDER BY 1")
    assert [tuple(s) for s in solos] == [(5, 1), (6, 2)]
    assert 'Round 4/5 · Solo of Replicate 1 · Event "Traffic study" pinned · 20 Stances' in out
    assert "Solo of Replicate 2 done · stances 100 of 100" in out
    assert (
        "Forum effect: moved toward for, +1.0 ± 0.0 simulated stance points;"
        " 2 Replicates minus 2 Solos"
    ) in out
    for table in ("feed_slots", "posts", "votes"):
        assert rows(home, table, 5, "1") == rows(home, table, 6, "1") == [], table

    forum = {
        persona: json.loads(prompt)
        for persona, prompt in db(home).execute(
            "SELECT persona, prompt FROM turns WHERE replicate = 1 AND round = 1"
        )
    }
    found = re.search(r"Also say privately.*this number\.", forum[min(forum)][-1]["content"], re.S)
    assert found
    ask = f'{found[0]}\nReply as JSON: {{"stance": <0-10>}}'
    (event,) = parse_seed(BROOKFIELD.read_text(encoding="utf-8")).events
    pinned = f"\nPINNED · {event.source}: {event.text}"

    def feed(round: int) -> str:
        return f"Round {round}. You see no forum this round." + (pinned if round == 4 else "")

    solo = db(home).execute(
        "SELECT round, persona, may_write, prompt FROM turns WHERE replicate = 5"
    )
    for round, persona, gate, prompt in solo:
        system, *said, now = json.loads(prompt)
        assert not gate
        assert system == forum[persona][0]
        assert now["content"] == f"{feed(round)}\n\n{ask}"
        remembered = range(max(1, round - 3), round)
        assert [m["content"] for m in said[::2]] == [feed(r) for r in remembered]
        assert all(
            json.loads(m["content"]).keys() == {"stance", "write", "votes"} for m in said[1::2]
        )


def test_a_run_stopped_inside_a_solo_resumes_without_paying_twice(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "5"]
    assert cli.main(args, EventFake(dies_after=170).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    capsys.readouterr()
    assert cli.main(["runs", "show", run_id]) == 0
    assert track_lines(capsys.readouterr().out)[-1] == (
        "Solo of Replicate 1 at round 1 of 5 · stances 20 of 100"
    )

    assert cli.main(["resume", run_id], EventFake().transport) == 0
    assert "Solo of Replicate 1 done · stances 100 of 100" in capsys.readouterr().out
    turns = "SELECT item FROM calls WHERE status = 'ok' AND item LIKE 'turn:%'"
    ok = [item for (item,) in db(home).execute(turns)]
    assert len(ok) == 100 + 40 + 100 == len(set(ok))


@pytest.mark.parametrize("solos", ["3", "-1"])
def test_solos_past_one_per_replicate_or_below_0_are_refused(
    home: Path, capsys: pytest.CaptureFixture[str], solos: str
) -> None:
    fake = EventFake()
    assert cli.main([*SIMULATE, "--replicates", "2", "--solos", solos], fake.transport) == 2
    assert (
        f"--solos must be 0 to 2, at most one per Replicate, not {solos}" in capsys.readouterr().err
    )
    assert fake.chats == 0
    assert db(home).execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_more_than_50_replicates_is_refused(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = EventFake()
    assert cli.main([*SIMULATE, "--replicates", "51"], fake.transport) == 2
    assert "--replicates must be 1 to 50, not 51" in capsys.readouterr().err
    assert fake.chats == 0


def as_stored_by_p8(home: Path, run_id: str, replicates: int) -> None:
    """Leave only what P8 stored: its Replicates' rows, and no `controls`, `solos`, or `readout`
    rows."""
    con = db(home)
    for table in ("controls", "solos", "readout"):
        con.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
    for table in FORUM_TABLES:
        con.execute(f"DELETE FROM {table} WHERE run_id = ? AND replicate > ?", (run_id, replicates))
    con.commit()


def track_lines(out: str) -> list[str]:
    return [
        line for line in out.splitlines() if line.startswith(("Replicate ", "Control ", "Solo "))
    ]


def plan_lines(out: str) -> list[str]:
    return [
        re.sub(r" · \$[\d.]+$", "", line) for line in out.splitlines() if line.startswith("plan ")
    ]


def test_a_run_stored_before_controls_reads_as_replicates_with_no_controls(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*SIMULATE, "--replicates", "2", "--rounds", "5"], EventFake().transport) == 0
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    as_stored_by_p8(home, run_id, 2)
    capsys.readouterr()

    assert cli.main(["readout", run_id]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("Readout · 2 Replicates · 0 Controls · 20 Personas · ")
    predates = "Traffic study (round 4): no Control, as this run predates Controls"
    assert [line for line in out if "Traffic study" in line] == [predates] + [
        f"  {family} · {predates}" for family in ("gemma4", "gpt-oss", "deepseek")
    ]
    assert out[-1] == "stances_ok 200 of 200"

    assert cli.main(["runs", "show", run_id]) == 0
    assert track_lines(capsys.readouterr().out) == [
        "Replicate 1 done · stances 100 of 100",
        "Replicate 2 done · stances 100 of 100",
    ]


def test_a_run_paused_before_controls_resumes_as_replicates_only(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "5"]
    assert cli.main(args, EventFake(dies_after=50).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    as_stored_by_p8(home, run_id, 1)
    capsys.readouterr()

    fake = EventFake()
    assert cli.main(["resume", run_id], fake.transport) == 0
    out = capsys.readouterr().out
    assert plan_lines(out) == [
        "plan      1 Replicate × 5 rounds · 50 calls left",
        "plan      Diffusion Report · 2 calls left",
    ]
    assert track_lines(out) == ["Replicate 1 done · stances 100 of 100"]
    assert fake.chats == 50 + 1, "the turns left, then the Report model's call"


def test_one_replicate_control_and_solo_plan_in_the_singular(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "4"]
    assert cli.main(args, EventFake(dies_after=0).transport) == cli.EXIT_PAUSED
    assert plan_lines(capsys.readouterr().out) == [
        "plan      1 Replicate × 4 rounds · 80 calls left",
        'plan      1 Control × 1 round without "Traffic study" · 20 calls left',
        "plan      1 Solo × 4 rounds · 80 calls left",
        "plan      Diffusion Report · 2 calls left",
    ]


def test_a_control_that_has_not_started_says_so(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "4"]
    assert cli.main(args, EventFake(dies_after=30).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    capsys.readouterr()
    assert cli.main(["runs", "show", run_id]) == 0
    assert track_lines(capsys.readouterr().out) == [
        "Replicate 1 at round 1 of 4 · stances 20 of 80",
        'Control of Replicate 1 without "Traffic study" not started · stances 0 of 20',
        "Solo of Replicate 1 not started · stances 0 of 80",
    ]


@pytest.mark.parametrize(("command", "lacks"), [("readout", "readout"), ("report", "Report")])
def test_a_running_run_says_it_is_running_and_not_to_resume_it(
    home: Path, capsys: pytest.CaptureFixture[str], command: str, lacks: str
) -> None:
    args = [*SIMULATE, "--replicates", "1", "--rounds", "4"]
    assert cli.main(args, EventFake(dies_after=30).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    runs.advance(db(home), runs.load(db(home), run_id), runs.RunState.RUNNING)
    capsys.readouterr()
    with held_by_another_process(home, run_id) as holder:
        assert cli.main([command, run_id]) == 2
        err = capsys.readouterr().err
    assert f"run {run_id} is running in process {holder.pid}, so it has no {lacks} yet" in err
    assert "polloi resume" not in err

    assert cli.main([command, run_id]) == 2
    err = capsys.readouterr().err
    assert f"run {run_id} stopped when its process ended without saving" in err
    assert f"finish it with: polloi resume {run_id}" in err


def test_the_estimate_counts_each_non_ascii_character_of_the_seed_as_a_token(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    front = BROOKFIELD.read_text(encoding="utf-8").split("\n---\n", 1)[0]
    situation = "自転車" * 3000
    seed = tmp_path / "japanese.md"
    seed.write_text(f"{front}\n---\n\n{situation}\n", encoding="utf-8")
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.0\n", encoding="utf-8")
    args = ["simulate", "--panel", "c1", "--seed-file", str(seed), "--replicates", "1"]
    args += ["--rounds", "4", "--models", "ollama-cloud:gemma4"]
    assert cli.main(args, EventFake().transport) == cli.EXIT_REFUSED
    forum = re.findall(
        r"^plan .* · ([\d,]+) calls left · \$([\d.]+)$", capsys.readouterr().out, re.M
    )
    calls = sum(int(n.replace(",", "")) for n, _ in forum[:2])
    cost = sum(float(c) for _, c in forum[:2])
    gemma = ModelRef.parse("ollama-cloud:gemma4").model
    assert calls == 100
    assert cost >= calls * gemma.cost(len(situation), 0)


WITH_CLAUDE = [*SIMULATE, "--models", "ollama-cloud:gemma4", "claude:haiku"]


def test_claude_personas_play_replicates_and_controls_live_and_book_their_spend_to_cash(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake = ClaudeEventFake()
    assert cli.main([*WITH_CLAUDE, "--replicates", "2", "--rounds", "5"], fake.transport) == 0
    out = capsys.readouterr().out
    assert re.search(r"^estimate  claude +\$[\d.]+  \(spent .* · books to cash\)$", out, re.M)
    assert re.search(r"^  claude · Traffic study \(round 4\): moved, ", out, re.M), out
    (personas,) = (
        db(home)
        .execute("SELECT COUNT(*) FROM sim_personas WHERE model = 'claude:haiku'")
        .fetchone()
    )
    calls = db(home).execute("SELECT status, cost, batch_id FROM calls WHERE engine = 'claude'")
    turns = calls.fetchall()
    assert personas > 0
    assert len(turns) == len(fake.sent) == personas * (2 * 5 + 2 * 2 + 2 * 5), (
        "Replicates, then Controls, then Solos"
    )
    assert all(t["status"] == "ok" and t["batch_id"] is None and t["cost"] > 0 for t in turns)


def test_claude_personas_that_would_pass_the_cash_allowance_refuse_the_simulation(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    (home / "config.toml").write_text("[allowances]\ncash = 0.0000001\n", encoding="utf-8")
    fake = ClaudeEventFake()
    assert cli.main([*WITH_CLAUDE, "--replicates", "2"], fake.transport) == cli.EXIT_REFUSED
    assert "refused: claude would pass the cash allowance of $0.0000001" in capsys.readouterr().out
    assert fake.sent == [] and fake.chats == 0


class ExpertsFake(EventFake):
    """EventFake that also keeps each turn's system prompt."""

    def __init__(self) -> None:
        super().__init__()
        self.systems: list[str] = []

    def act(self, messages: list[dict[str, str]]) -> dict[str, Any] | None:
        self.systems.append(messages[0]["content"])
        return super().act(messages)


def test_an_experts_panel_plays_a_simulation_as_each_expert_from_its_docs(
    home: Path, tmp_path: Path
) -> None:
    folders: list[str] = []
    for i in range(20):
        folder = tmp_path / f"expert{i:02}"
        folder.mkdir()
        (folder / "OPINIONS.md").write_text(f"Expert {i} likes small tools.")
        (folder / "VOICE.md").write_text(f"Expert {i} writes short sentences.")
        folders.append(str(folder))
    assert cli.main(["panel", "draw", "ex", "--experts", *folders]) == 0
    fake = ExpertsFake()
    args = ["simulate", "--panel", "ex", "--seed-file", str(BROOKFIELD), "--rounds", "4"]
    assert cli.main([*args, "--replicates", "1"], fake.transport) == 0
    expert = next(s for s in fake.systems if s.startswith("You are expert07."))
    assert expert.startswith(
        "You are expert07. Everything below is distilled from your public work.\n\n"
        "Expert 7 likes small tools.\n\nExpert 7 writes short sentences.\n\n"
        "Your username on the forum: user_"
    )
