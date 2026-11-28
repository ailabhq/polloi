import dataclasses
import hashlib
import itertools
import json
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import zlib
from asyncio import sleep as real_sleep
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_markdown import overlong_quote_lines
from test_poll_report import poll_seed

from polloi import cli, inputs, runs
from polloi.engines import CHARS_PER_TOKEN, ModelRef, prompt_tokens
from polloi.report import diffusion_report, header, judge, post_picker, prose
from polloi.report.post_picker import Item, Vote, pick_posts
from polloi.report.report_model import DIFFUSION_RULES
from polloi.seed import Event
from polloi.sim import readout as R
from polloi.sim import replicates
from polloi.sim.simulate import Simulation, Track
from polloi.store import open_db

ROOT = Path(__file__).parent.parent
AUDIENCE = ROOT / "examples" / "audiences" / "cycling-commuters.md"
BROOKFIELD = ROOT / "examples" / "seeds" / "brookfield.md"
SIMULATE = [
    *("simulate", "--panel", "c1", "--seed-file", str(BROOKFIELD)),
    *("--replicates", "3", "--rounds", "6"),
]
MOVED = "Opposition hardened after the study"
WOULD = "Would back the lane if loading bays stay on Main Street"
BUSES = "Would accept the closure if buses keep their stops"
POLLOI = [sys.executable, "-c", "import sys; from polloi.cli import main; sys.exit(main())"]
JAPANESE = "自転車レーンは安全だと思うが、商店街の配達が心配だ。"


def _reply(content: dict[str, Any], prompt_tokens: int = 900) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(content)}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 60},
        },
    )


class DiffusionFake:
    """Personas write their handle and round, so quotes show who wrote them, and vote on the
    first item. Their Stance starts at 3 to 7 by handle, drifts by family (gemma4 up, the
    others down when `split`, all down otherwise), sits 2 lower while the Event is pinned or
    remembered, and moves by -1, 0, or +1 with a hash of the prompt, so Replicates differ.
    With `japanese` they write their handle and a long Japanese sentence; with `writes` off,
    nothing.

    The Report model picks the same Persona's posts for several themes, adds one theme that
    states movement, and one reaction to each Event, or answers nothing valid when
    `report_fails`; its reply bills `report_tokens` prompt tokens. The judge flags the
    sentences holding any of `flags`, or answers nothing valid when `judge_fails`; the rules it
    was sent are in `judge_rules`."""

    def __init__(
        self,
        split: bool = False,
        judge_fails: bool = False,
        flags: tuple[str, ...] = ("hardened",),
        writes: bool = True,
        japanese: bool = False,
        report_fails: bool = False,
        report_tokens: int = 900,
    ) -> None:
        self.split = split
        self.judge_fails = judge_fails
        self.flags = flags
        self.writes = writes
        self.japanese = japanese
        self.report_fails = report_fails
        self.report_tokens = report_tokens
        self.report_prompts: list[str] = []
        self.judged: list[list[str]] = []
        self.judge_rules: list[str] = []

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/show":
            return httpx2.Response(200, json={"details": {}, "modified_at": "v1"})
        body = json.loads(request.content)
        messages = body["messages"]
        system = messages[0]["content"]
        if system == DIFFUSION_RULES:
            return _reply(self.report(messages[-1]["content"]), self.report_tokens)
        if system == judge.DIFFUSION_RULE:
            self.judge_rules.append(system)
            return _reply(self.judge(messages[-1]["content"]))
        handle = re.search(r"forum: (user_[a-z]{2})\.", system)
        assert handle
        ask = messages[-1]["content"]
        round = int(m[1]) if (m := re.match(r"Round (\d+)\.", ask)) else 1
        if self.split:
            drift = (round - 1) * (1.0 if body["model"].startswith("gemma4") else -1.0)
        else:
            drift = (round - 1) * -0.5
        stance = 3 + sum(map(ord, handle[1])) % 5 + drift + zlib.crc32(request.content) % 3 - 1
        if any("PINNED" in m["content"] for m in messages[1:]):
            stance -= 2
        ids = [int(i) for i in re.findall(r"^\s*\[(\d+)\]", ask, re.M)]
        reply: dict[str, Any] = {
            "stance": max(0, min(10, stance)),
            "votes": [{"id": ids[0], "dir": "up"}] if ids else [],
        }
        if '"write"' in ask and self.writes:
            target = ids[0] if ids and round % 2 == 0 else None
            text = f"{handle[1]} {JAPANESE * 9}" if self.japanese else f"{handle[1]} speaks"
            reply["write"] = {"reply_to": target, "text": f"{text} in round {round}."}
        return _reply(reply)

    def report(self, ask: str) -> dict[str, Any]:
        self.report_prompts.append(ask)
        if self.report_fails:
            return {"themes": "none"}
        data = json.loads(ask.split("Run data:\n", 1)[1])
        by: dict[str, list[str]] = {}
        for p in data["posts"]:
            by.setdefault(p["by"], []).append(p["id"])
        writers = sorted(by, key=lambda h: -len(by[h]))
        a, b, c, d, e = writers[:5]

        def post(handle: str, n: int) -> str:
            return by[handle][min(n, len(by[handle]) - 1)]

        near = [p["id"] for p in data["posts"] if p["round"] in (4, 5) and p["by"] in writers[5:]]
        return {
            "themes": [
                {
                    "side": "for",
                    "theme": "A lane makes the school run safer",
                    "quote_ids": [post(a, 0), post(a, 1), post(b, 0)],
                },
                {
                    "side": "for",
                    "theme": "Cleaner air on Main Street",
                    "quote_ids": [post(a, 2), post(c, 0)],
                },
                {
                    "side": "for",
                    "theme": "Shops gain from people on foot",
                    "quote_ids": [post(a, 3)],
                },
                {
                    "side": "against",
                    "theme": "Side streets would clog",
                    "quote_ids": [post(d, 0)],
                },
                {"side": "against", "theme": MOVED, "quote_ids": [post(e, 0)]},
                {
                    "side": "against",
                    "theme": "Deliveries get harder",
                    "quote_ids": [post(d, 1)],
                },
            ],
            "event_reactions": [
                {
                    "event": "E1",
                    "theme": "Readers question the study's figures",
                    "quote_ids": near[:2],
                },
            ]
            if data["events"]
            else [],
            "would_change": [WOULD, BUSES],
        }

    def judge(self, ask: str) -> dict[str, Any]:
        said = json.loads(ask.split("Sentences:\n", 1)[1])
        self.judged.append(list(said.values()))
        if self.judge_fails:
            return {"nothing": True}
        return {
            "verdicts": [
                {"n": int(n), "breaks": any(f in s for f in self.flags), "why": ""}
                for n, s in said.items()
            ]
        }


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


def simulated(home: Path, fake: DiffusionFake, args: list[str] = SIMULATE) -> tuple[str, str]:
    assert cli.main(args, fake.transport) == 0
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    return run_id, (home / "reports" / f"{run_id}.md").read_text(encoding="utf-8")


def section(body: str, title: str) -> str:
    start = body.index(f"\n{title}\n")
    end = body.find("\n## ", start + 1)
    return body[start : end if end != -1 else None]


def _no_call(request: httpx2.Request) -> httpx2.Response:
    pytest.fail(f"a rebuild made a call to {request.url}")


NO_CALL = httpx2.MockTransport(_no_call)


def test_simulate_writes_the_report_and_report_rebuilds_it_byte_identically_without_a_call(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = DiffusionFake()
    run_id, text = simulated(home, fake)
    calls = db(home).execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    assert len(fake.report_prompts) == 1 and len(fake.judged) == 1
    capsys.readouterr()
    assert cli.main(["report", run_id], NO_CALL) == 0
    assert capsys.readouterr().out == f"Report written to {home / 'reports' / run_id}.md\n"
    assert (home / "reports" / f"{run_id}.md").read_text(encoding="utf-8") == text
    assert db(home).execute("SELECT COUNT(*) FROM calls").fetchone()[0] == calls


def test_the_body_follows_the_spec_order_with_no_summary(home: Path) -> None:
    _, text = simulated(home, DiffusionFake())
    fields, body = header.load(text)
    heads = [line for line in body.splitlines() if line.startswith("## ")]
    assert heads == [
        "## How it moved",
        "## Traffic study (round 4)",
        "## What people argued",
        "## What would change minds",
        "## By family",
        "## Forum checks",
        "## Gaps",
    ]
    assert body.index("Opinion moved **") < body.index("## How it moved")
    assert "summary" not in body.casefold()
    event = section(body, "## Traffic study (round 4)")
    gap = re.search(r"^round +4 +5 +6$\n^Event − Control( +-?[\d.]+ ± [\d.]+){3}$", event, re.M)
    assert gap, event
    assert event.index("Traffic study (round 4): **moved**") < event.index("### How the forum")
    assert fields["kind"] == "diffusion"
    assert "estimates_ok" not in fields and "voices_ok" not in fields
    assert fields["events"] == [
        {"label": "Traffic study", "round": 4, "source": "Brookfield Gazette"}
    ]
    assert (fields["personas"], fields["rounds"], fields["replicates"], fields["controls"]) == (
        20,
        6,
        3,
        3,
    )
    assert fields["stances_ok"] == "900 of 900" and fields["memory_window"] == 3
    assert fields["solos"] == 3
    assert fields["judge_model"] == "ollama-cloud:gemma4"


def _readout(
    direction: float, spread: float, effect: float | None, controlled: bool = True
) -> R.Readout:
    sim = Simulation(
        "c1",
        "Close Main Street?",
        "Brookfield.",
        (Event("Traffic study", 4, "Gazette", "News."),),
        6,
        3,
        (),
        7,
    )
    group = R.Group(
        R.Banded(direction, 0.2, (direction,) * 3),
        R.Banded(1.0, 0.1, (1.0,) * 3),
        R.Banded(spread, 0.1, (spread,) * 3),
        (None if effect is None else R.Banded(effect, 0.2, (effect,) * 3),),
    )
    tracks = (Track(1, 1), Track(4, 1, 0, 4)) if controlled else (Track(1, 1),)
    return R.Readout(sim, 20, group, {}, {}, (360, 360), tracks)


@pytest.mark.parametrize(
    ("direction", "spread", "effect"),
    list(itertools.product((0.5, -0.5, 0.1), (1.0, 0.5, 1.5), (0.6, -0.6, 0.1))),
)
def test_the_headline_says_the_readouts_verdict_words(
    direction: float, spread: float, effect: float
) -> None:
    readout = _readout(direction, spread, effect)
    line = diffusion_report.headline(readout)
    words = re.findall(r"\*\*(.+?)\*\*", line)
    printed = R.lines(readout)
    assert f"Direction: {words[0].casefold()}," in printed[1]
    assert f"Spread: {words[1]}," in printed[2]
    assert f"Traffic study (round 4): {words[2]}," in printed[4]
    if words[2] == "moved":
        assert line.endswith(f"**moved** it {'for' if effect > 0 else 'against'}.")
    lead = {0.5: "Opinion moved **toward for**", -0.5: "Opinion moved **toward against**"}
    assert line.startswith(lead.get(direction, "**No clear change** in direction"))
    middle = {1.0: "spread **held**", 0.5: "views **converged**", 1.5: "views **polarised**"}
    assert f"; {middle[spread]}; " in line
    assert "forum" not in line


@pytest.mark.parametrize(
    ("controlled", "printed", "clause"),
    [
        (False, "no Control", "has no Control to measure it against"),
        (True, "no effect", "has no effect reading"),
    ],
)
def test_the_headline_claims_no_effect_for_an_event_the_readout_could_not_measure(
    controlled: bool, printed: str, clause: str
) -> None:
    readout = _readout(-0.5, 1.0, None, controlled)
    line = diffusion_report.headline(readout)
    assert R.lines(readout)[4].startswith(f"Traffic study (round 4): {printed}, as ")
    assert line.endswith(f"; the Traffic study (round 4) {clause}.")
    assert "**moved**" not in line and "no clear effect" not in line


def _with_solos(readout: R.Readout, forum: float | None) -> R.Readout:
    """`readout` from a run with Solos, its forum effect `forum` ± 0.2."""
    contrast = None if forum is None else R.Contrast(forum, 0.2, (forum,) * 3, (0.0,) * 3)
    overall = dataclasses.replace(readout.overall, forum=contrast)
    solo = Track(5, 5, solo_of=1)
    return dataclasses.replace(readout, overall=overall, tracks=(*readout.tracks, solo))


@pytest.mark.parametrize(
    ("direction", "forum", "clause", "printed"),
    [
        (0.5, 0.1, "the forum had **no clear effect**", "no clear effect,"),
        (-0.5, -0.1, "the forum had **no clear effect**", "no clear effect,"),
        (0.1, 0.1, "the forum had **no clear effect**", "no clear effect,"),
        (0.5, 0.6, "the forum **moved** it toward for", "moved toward for,"),
        (-0.5, -0.6, "the forum **moved** it toward against", "moved toward against,"),
        (0.5, None, "the forum effect has no reading", "none, as"),
    ],
)
def test_the_headline_puts_the_forum_effect_beside_the_direction(
    direction: float, forum: float | None, clause: str, printed: str
) -> None:
    readout = _with_solos(_readout(direction, 1.0, 0.6), forum)
    line = diffusion_report.headline(readout)
    assert line.split("; ")[1] == clause
    assert any(text.startswith(f"Forum effect: {printed}") for text in R.lines(readout))
    sentence = (
        " The change also appears without the forum, so it may come from asking again rather"
        " than from the forum."
    )
    clear = abs(direction) > 0.2
    assert line.endswith(sentence) == (clear and printed == "no clear effect,")


def _plot(body: str) -> tuple[list[str], list[str]]:
    block = body.split("```text\n", 1)[1].split("\n```", 1)[0].splitlines()
    return block[: block.index("")], block[block.index("") + 1 :]


def test_the_dot_plot_has_its_markers_and_legend_and_each_band_spans_the_tables(
    home: Path,
) -> None:
    _, text = simulated(home, DiffusionFake())
    _, body = header.load(text)
    rows, legend = _plot(body)
    assert legend == [
        "● mean Shift with the Event · ─ its band · ○ its Controls, without the Event · × its"
        " Solos, without the forum · ┆ no change · ◀ the Event's round"
    ]
    head = re.fullmatch(r"round  (\S+) *(\S+)", rows[0])
    assert head
    lo, hi = float(head[1]), float(head[2])
    width = len(rows[0]) - len("round  ")
    step = (hi - lo) / (width - 1)
    table = [line for line in body.splitlines() if re.match(r"\| \d+ \|", line)]
    assert len(table) == len(rows) - 1 == 6
    for plot, line in zip(rows[1:], table, strict=True):
        cells = [c.strip() for c in line.strip("|").split("|")]
        mean, band = (float(x) for x in cells[1].split(" ± "))
        area = plot[len("    1  ") :]

        def col(x: float) -> int:
            return round((x - lo) / step)

        assert area[col(mean)] == "●", (plot, line)
        left, right = col(mean - band), col(mean + band)
        assert all(area[c] in "─●┆○×" for c in range(left, right + 1)), (plot, line)
        outside = [c for c in (left - 1, right + 1) if 0 <= c < len(area)]
        assert all(area[c] != "─" for c in outside), (plot, line)
        assert ("○" in area) == (int(cells[0]) >= 4)
        assert plot.endswith("◀ Traffic study") == (cells[0] == "4")
        assert cells[2] == "same" if int(cells[0]) < 4 else " ± " in cells[2]
        solo = float(cells[3].split(" ± ")[0])
        assert area[col(solo)] == ("●" if col(solo) == col(mean) else "×"), (plot, line)


def test_the_judge_drops_a_line_that_states_movement_and_gaps_says_where(home: Path) -> None:
    fake = DiffusionFake()
    _, text = simulated(home, fake)
    _, body = header.load(text)
    assert MOVED in fake.judged[0] and WOULD in fake.judged[0]
    assert "hardened" not in body
    assert "Side streets would clog" in body and WOULD in body
    gaps = section(body, "## Gaps")
    assert (
        "The judge dropped 1 Report-model line for stating or implying that views or the"
        " discussion moved or changed, an Event's effect, a count or share of Personas, how"
        " often a reason came up, which reason or side leads, or how opinion divides: 1 theme"
        " under Arguments against." in gaps
    )


def test_the_judge_is_sent_every_category_the_spec_says_breaks_a_diffusion_line(
    home: Path,
) -> None:
    fake = DiffusionFake()
    simulated(home, fake)
    (rule,) = fake.judge_rules
    categories = set(re.findall(r"^- ([A-Za-z' ]+):", rule, re.M))
    assert {
        "movement",
        "change over rounds",
        "an Event's effect",
        "quantity",
        "share or generality",
    } <= categories


def test_a_judge_that_fails_leaves_out_every_report_model_line(home: Path) -> None:
    fake = DiffusionFake(judge_fails=True)
    _, text = simulated(home, fake)
    fields, body = header.load(text)
    assert len(fake.judged) == 3
    for line in (
        "school run",
        "Cleaner air",
        "Side streets",
        "hardened",
        WOULD,
        "Readers question",
    ):
        assert line not in body
    assert "speaks in round" not in body
    assert "## What people argued" not in body and "## What would change minds" not in body
    assert "No judge passed the Report model's prose, so this Report leaves it out." in body
    assert body.index("## How it moved") < body.index("## By family")
    assert fields["judge_model"] == "ollama-cloud:gemma4"


def test_each_persona_is_quoted_once_across_replicates(home: Path) -> None:
    run_id, text = simulated(home, DiffusionFake())
    _, body = header.load(text)
    quoted = re.findall(r"^> (user_[a-z]{2}) speaks in round \d\.$", body, re.M)
    assert len(quoted) >= 4
    assert len(quoted) == len(set(quoted))
    italic = re.findall(r"^> _((?:[^\n]|\n> )+?)_$", body, re.M)
    attributions = [a.replace("\n> ", " ") for a in italic if "Replicate" in a]
    assert len(attributions) == len(quoted)
    assert all(
        re.match(r"P\d+ · \S+, (man|woman|non-binary), .+ · \S+ · round \d · Replicate [1-3]$", a)
        for a in attributions
    )
    rows = db(home).execute("SELECT handle, persona FROM sim_personas WHERE run_id = ?", (run_id,))
    persona = dict(rows.fetchall())
    assert [a.split(" · ", 1)[0] for a in attributions] == [f"P{persona[h]}" for h in quoted]


def test_persona_numbers_stay_out_of_the_report_models_input(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Report model reads the exact bytes it read on main at 1af5e56, with the run's seed
    set to 7, before attributions carried Persona numbers: they are added to the Report only
    after it has run."""
    monkeypatch.setattr("polloi.create.secrets.randbelow", poll_seed)
    simulated(home, DiffusionFake())
    (messages,) = db(home).execute("SELECT messages FROM report_prompts").fetchone()
    assert hashlib.sha256(messages.encode()).hexdigest() == (
        "e643caab2ae5cd1f597e1f38210a8ebe52f0ac6bd32d5d2fffcdde66acb6965b"
    )


def test_a_later_theme_keeps_its_only_speaker_when_an_earlier_one_can_quote_another(
    home: Path,
) -> None:
    _, text = simulated(home, DiffusionFake())
    argued = section(text, "## What people argued")
    shops = argued.split("**Shops gain from people on foot**\n\n", 1)[1]
    assert re.match(r"> user_[a-z]{2} speaks in round \d\.\n", shops), argued
    deliveries = argued.split("**Deliveries get harder**\n\n", 1)[1]
    assert deliveries.startswith(
        "_Each Persona is quoted once, and those who said this are under “Side streets would"
        " clog”._"
    )


def test_the_report_model_reads_capped_posts_from_replicates_only_with_no_numbers(
    home: Path,
) -> None:
    fake = DiffusionFake()
    run_id, _ = simulated(home, fake)
    (stored,) = db(home).execute("SELECT messages FROM report_prompts WHERE run_id = ?", (run_id,))
    messages = json.loads(stored[0])
    assert messages[-1]["content"] == fake.report_prompts[0]
    assert prompt_tokens(messages) <= diffusion_report.CAP
    data = json.loads(fake.report_prompts[0].split("Run data:\n", 1)[1])
    assert {int(p["id"].split("-")[0][1:]) for p in data["posts"]} == {1, 2, 3}
    assert all(set(p) == {"id", "round", "by", "reply_to", "text"} for p in data["posts"])
    assert all(p["text"] == f"{p['by']} speaks in round {p['round']}." for p in data["posts"])
    run_data = fake.report_prompts[0].split("Run data:\n", 1)[1]
    assert '"stance"' not in run_data and '"votes"' not in run_data and '"up"' not in run_data
    items, _ = post_picker.load(db(home), run_id, 3)
    assert {i.replicate for i in items} == {1, 2, 3}
    (controls,) = db(home).execute("SELECT COUNT(*) FROM posts WHERE replicate > 3").fetchone()
    assert controls > 0


def _item(replicate: int, id: int, round: int) -> Item:
    return Item(replicate, id, round, id % 20, None, f"post {replicate}-{id}")


def test_the_picker_takes_each_replicates_hottest_then_event_replies_within_its_budget() -> None:
    event = Event("Study", 4, "Gazette", "News.")
    items = [_item(r, i, 1 + (i - 1) // 4) for r in (1, 2) for i in range(1, 25)]
    votes = [*[Vote(1, 2, 10, True)] * 2, *[Vote(2, 6, 23, True)] * 2]
    picked = pick_posts(items, votes, [event], 6, 100, lambda _i: 10)
    assert len(picked.items) == 10
    keys = {(i.replicate, i.id) for i in picked.items}
    assert (1, 10) in keys, "the hottest item before the Event"
    assert (2, 23) in keys, "the hottest item after round k + 1"
    assert picked.reacting == 16 and picked.unread == 16 - 6
    near = [i for i in picked.items if i.round in (4, 5)]
    assert {i.replicate for i in near} == {1, 2}, "Event replies come from each Replicate in turn"
    everything = pick_posts(items, votes, [event], 6, 10_000, lambda _i: 10)
    assert everything.unread == 0
    assert {(i.replicate, i.id) for i in everything.items} >= {
        (i.replicate, i.id) for i in items if i.round in (4, 5)
    }


def test_the_disagreement_callout_sits_under_the_headline_with_the_flag(home: Path) -> None:
    _, text = simulated(home, DiffusionFake(split=True))
    fields, body = header.load(text)
    assert "family_disagreement" in fields["flag"]
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("> **Families disagree"))
    assert lines[start - 2].startswith("_20 Personas × 3 Replicates")
    said = " ".join(line.removeprefix("> ") for line in lines[start : lines.index("", start)])
    assert re.search(r"gemma4 \+[\d.]+ ± [\d.]+ toward for; .*deepseek -[\d.]+ ± [\d.]+", said)
    assert "toward against; each beyond its own band" in said
    assert overlong_quote_lines(body) == [], "every quote line fits inside glow's quote bar"


def test_forum_checks_print_as_the_readout_prints_them_and_by_family_gains_spread_and_churn(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, text = simulated(home, DiffusionFake())
    body = header.load(text)[1]
    capsys.readouterr()
    assert cli.main(["readout", run_id], NO_CALL) == 0
    printed = capsys.readouterr().out.splitlines()
    start = printed.index("Forum checks · 3 Replicates:")
    checks = [line.removeprefix("  ") for line in printed[start + 1 : start + 4]]
    assert [c.split(":", 1)[0] for c in checks] == [
        "Thread profile",
        "Feed fallbacks",
        "Exposure herding",
    ]
    section_lines = section(body, "## Forum checks").splitlines()
    assert [line.removeprefix("- ") for line in section_lines if line.startswith("- ")] == checks
    assert checks[1].startswith("Feed fallbacks: ") and "not recorded" not in checks[1]
    assert (
        section(body, "## By family")
        .splitlines()[3]
        .startswith("| family | direction | spread | churn | Traffic study (round 4) |")
    )
    for family in ("gemma4", "gpt-oss", "deepseek"):
        for measure in ("Spread", "Churn"):
            assert any(line.startswith(f"  {family} · {measure}: ") for line in printed)


def test_a_run_stored_before_fallback_kinds_says_not_recorded_in_its_report_and_readout(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, text = simulated(home, DiffusionFake())
    assert "> **Feed fallbacks above 25%.**" in text and "feed_fallbacks" in text
    conn = db(home)
    run = runs.load(conn, run_id)
    runs.set_params(conn, run, {k: v for k, v in run.params.items() if k != "fallbacks_recorded"})
    assert cli.main(["report", run_id], NO_CALL) == 0
    assert cli.main(["readout", run_id], NO_CALL) == 0
    not_recorded = (
        "Feed fallbacks: not recorded, as this run was stored before polloi kept a fallback slot"
        " apart from a random one"
    )
    assert f"  {not_recorded}" in capsys.readouterr().out.splitlines()
    fields, body = header.load((home / "reports" / f"{run_id}.md").read_text(encoding="utf-8"))
    assert f"- {not_recorded}" in section(body, "## Forum checks").splitlines()
    assert f"- {not_recorded}." in section(body, "## Gaps").splitlines()
    assert "Feed fallbacks above" not in body and "feed_fallbacks" not in (fields["flag"] or [])


def test_missing_stances_are_listed_by_family_and_by_replicate_or_solo(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, _ = simulated(home, DiffusionFake())
    conn = db(home)
    gemma = conn.execute(
        "SELECT persona FROM sim_personas WHERE model LIKE '%gemma4' ORDER BY persona LIMIT 1"
    ).fetchone()[0]
    conn.execute("DELETE FROM stances WHERE replicate = 2 AND round = 1 AND persona = ?", (gemma,))
    conn.execute(
        "DELETE FROM stances WHERE replicate = 1 AND round IN (3, 5) AND persona = ?", (gemma,)
    )
    solo = dict(
        conn.execute("SELECT of_replicate, replicate FROM solos WHERE run_id = ?", (run_id,))
    )
    conn.execute(
        "DELETE FROM stances WHERE replicate = ? AND round = 1 AND persona = ?", (solo[2], gemma)
    )
    conn.execute(
        "DELETE FROM stances WHERE replicate = ? AND round = 4 AND persona = ?", (solo[1], gemma)
    )
    conn.commit()
    assert cli.main(["report", run_id], DiffusionFake().transport) == 0
    fields, body = header.load((home / "reports" / f"{run_id}.md").read_text(encoding="utf-8"))
    gaps = section(body, "## Gaps")
    assert (
        "Replicate 1 · gemma4: 2 later Stances missing, in rounds 3, 5; each Persona is left out"
        " of that round only." in gaps
    )
    assert (
        "Replicate 2 · gemma4: no round-1 Stance from 1 Persona, left out of that Replicate and"
        " its Controls." in gaps
    )
    assert (
        "Solo of Replicate 1 · gemma4: 1 later Stance missing, in round 4; each Persona is left"
        " out of that round only." in gaps
    )
    assert (
        "Solo of Replicate 2 · gemma4: no round-1 Stance from 1 Persona, left out of that Solo."
        in gaps
    )
    assert f"Replicate {solo[1]}" not in gaps and f"Replicate {solo[2]}" not in gaps
    ok, asked = R.load(conn, runs.load(conn, run_id)).stances_ok
    assert fields["stances_ok"] == f"{ok} of {asked}" and asked - ok == 2 + 6 + 3 + 6 + 1


TWICE = (
    "events:\n  - label: Traffic study\n    round: 2\n    source: Radio\n    text: Early news.\n"
    "  - label: Traffic study\n    round: 2\n    source: Paper\n    text: Same day.\n"
)


def test_simulate_refuses_a_seed_whose_events_share_a_label_before_any_run(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "twice.md"
    path.write_text(BROOKFIELD.read_text(encoding="utf-8").replace("events:\n", TWICE, 1))
    assert cli.main([*SIMULATE[:4], str(path), *SIMULATE[5:]], DiffusionFake().transport) == 2
    assert "'Traffic study'" in capsys.readouterr().err
    assert open_db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_two_events_stored_with_one_label_stay_apart(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Simulation run before Seeds refused a repeated label keeps its Events apart."""

    def accept(*_args: object) -> None:
        pass

    monkeypatch.setattr(inputs, "unique", accept)
    seed = BROOKFIELD.read_text(encoding="utf-8").replace("events:\n", TWICE, 1)
    path = tmp_path / "twice.md"
    path.write_text(seed, encoding="utf-8")
    args = [*SIMULATE[:4], str(path), *SIMULATE[5:]]
    _, text = simulated(home, DiffusionFake(), args)
    _, body = header.load(text)
    heads = re.findall(r"^## (.+)$", body, re.M)
    assert heads[1:4] == [
        "Traffic study (round 2, Event 1)",
        "Traffic study (round 2, Event 2)",
        "Traffic study (round 4)",
    ]
    first = body.split("\n\n", 2)[1]
    for name in heads[1:4]:
        assert f"the {name} " in first
    rows, legend = _plot(body)
    assert rows[2].endswith("◀ Traffic study (round 2, Event 1) · Traffic study (round 2, Event 2)")
    assert rows[4].endswith("◀ Traffic study (round 4)")
    assert legend == [
        "● mean Shift with the Events · ─ its band · × its Solos, without the forum · ┆ no change"
        " · ◀ an Event's round",
        "○ Controls without Traffic study (round 2, Event 1)",
        "◇ Controls without Traffic study (round 2, Event 2)",
        "△ Controls without Traffic study (round 4)",
    ]


def _seeded(tmp_path: Path, seed: str) -> list[str]:
    path = tmp_path / "seed.md"
    path.write_text(seed, encoding="utf-8")
    return [*SIMULATE[:4], str(path), *SIMULATE[5:]]


def _bullets(body: str) -> list[str]:
    return [line for line in section(body, "## How it moved").splitlines() if line.startswith("- ")]


def test_gaps_counts_each_place_the_judge_emptied_and_an_emptied_side_says_so(
    home: Path,
) -> None:
    fake = DiffusionFake(flags=("hardened", "school run", "Cleaner air", "Shops gain", "Would"))
    _, text = simulated(home, fake)
    _, body = header.load(text)
    argued = section(body, "## What people argued")
    side = argued.split("### Arguments for\n\n", 1)[1].split("### Arguments against", 1)[0]
    assert side == (
        "_The judge dropped every argument the Report model gave this side; Gaps counts them._\n\n"
    )
    assert "Side streets would clog" in argued
    assert "## What would change minds" not in body
    assert (
        "The judge dropped 6 Report-model lines for stating or implying that views or the"
        " discussion moved or changed, an Event's effect, a count or share of Personas, how"
        " often a reason came up, which reason or side leads, or how opinion divides: 3 themes"
        " under Arguments for; 1 theme under Arguments against; 2 points under What would"
        " change minds." in section(body, "## Gaps")
    )


def test_a_report_model_with_no_valid_answer_leaves_its_prose_out_and_gaps_says_so(
    home: Path,
) -> None:
    fake = DiffusionFake(report_fails=True)
    _, text = simulated(home, fake)
    _, body = header.load(text)
    assert len(fake.report_prompts) == 3 and fake.judged == []
    assert "## What people argued" not in body and "### How the forum responded" not in body
    assert (
        "The Report model gave no valid answer, so this Report has no argument themes,"
        " reactions, or conditions from it." in section(body, "## Gaps")
    )


def test_a_report_model_reply_that_counts_people_is_retried_then_left_out(home: Path) -> None:
    class Counts(DiffusionFake):
        def report(self, ask: str) -> dict[str, Any]:
            reply = super().report(ask)
            reply["themes"][0]["theme"] = "Three residents say the lane is safer"
            return reply

    fake = Counts()
    run_id, text = simulated(home, fake)
    rows = db(home).execute(
        "SELECT status FROM calls WHERE run_id = ? AND item = 'report' ORDER BY id", (run_id,)
    )
    assert [s for (s,) in rows] == ["invalid", "invalid", "missing"]
    assert len(fake.report_prompts) == 3 and fake.judged == []
    _, body = header.load(text)
    assert "Three residents" not in body and "## What people argued" not in body
    assert (
        "The Report model gave no valid answer, so this Report has no argument themes,"
        " reactions, or conditions from it." in section(body, "## Gaps")
    )


def test_a_simulation_without_events_quotes_top_posts_from_round_1_and_the_last(
    home: Path, tmp_path: Path
) -> None:
    seed = re.sub(r"events:\n(?: .*\n)+", "", BROOKFIELD.read_text(encoding="utf-8"), count=1)
    fake = DiffusionFake()
    _, text = simulated(home, fake, _seeded(tmp_path, seed))
    data = json.loads(fake.report_prompts[0].split("Run data:\n", 1)[1])
    assert data["events"] == []
    assert {p["round"] for p in data["posts"]} == {1, 6}
    each = Counter(p["id"].split("-")[0] for p in data["posts"])
    assert set(each) == {"R1", "R2", "R3"}
    assert all(n <= 2 * post_picker.HOT for n in each.values())
    _, body = header.load(text)
    argued = section(body, "## What people argued")
    assert len(re.findall(r"^> user_[a-z]{2} speaks in round [16]\.$", argued, re.M)) >= 4
    assert "picked no argument" not in argued
    assert _plot(body)[1] == [
        "● mean Shift · ─ its band · × its Solos, without the forum · ┆ no change"
    ]


def test_one_replicate_has_no_band_in_the_legend_or_the_table_note(home: Path) -> None:
    _, text = simulated(
        home, DiffusionFake(), [*SIMULATE[:5], "--replicates", "1", "--rounds", "6"]
    )
    _, body = header.load(text)
    assert _plot(body)[1] == [
        "● mean Shift with the Event · ○ its Controls, without the Event · × its Solos, without"
        " the forum · ┆ no change · ◀ the Event's round"
    ]
    table = [line for line in body.splitlines() if re.match(r"\| \d+ \|", line)]
    assert len(table) == 6 and not any(" ± " in line for line in table)
    assert "; 1 Replicate gives no band._" in body and "t·SE" not in body


def test_the_solos_get_a_table_column_the_readouts_forum_line_and_a_header_count(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, text = simulated(home, DiffusionFake(), [*SIMULATE, "--solos", "2"])
    fields, body = header.load(text)
    assert fields["solos"] == 2
    table = [line for line in body.splitlines() if re.match(r"\| (round|\d+) \|", line)]
    assert table[0] == "| round | direction | Control | Solo | churn | spread ratio |"
    solos = [line.split(" | ")[3] for line in table[1:]]
    assert solos[0] == "0.0 ± 0.0" and all(" ± " in cell for cell in solos)
    assert "± is t·SE over 3 Replicates, and over 2 Solos in the Solo column._" in body
    capsys.readouterr()
    assert cli.main(["readout", run_id]) == 0
    (forum,) = [line for line in capsys.readouterr().out.splitlines() if "Forum effect" in line]
    assert [b.replace("**", "") for b in _bullets(body)][-1] == f"- {forum}"
    effect = re.search(r"Forum effect: [a-z ]+, ([-+]?[\d.]+)", forum)
    assert effect, forum
    direction, solo = (float(cell.split(" ± ")[0]) for cell in table[-1].split(" | ")[1:4:2])
    assert abs(direction - solo - float(effect[1])) <= 0.151, "the forum effect is the column gap"


def test_a_run_without_solos_has_no_solo_column_forum_line_or_header_count(home: Path) -> None:
    _, text = simulated(home, DiffusionFake(), [*SIMULATE, "--solos", "0"])
    fields, body = header.load(text)
    assert "solos" not in fields
    assert "Solo" not in body and "Forum effect" not in body
    headline = next(line for line in body.splitlines() if "Traffic study" in line)
    assert "forum" not in headline


def test_a_forum_with_no_posts_makes_no_report_model_call_and_gaps_says_so(home: Path) -> None:
    fake = DiffusionFake(writes=False)
    run_id, text = simulated(home, fake)
    assert fake.report_prompts == [] and fake.judged == []
    _, body = header.load(text)
    assert "## What people argued" not in body
    assert (
        "The forum has no posts, so the Report model was not called and this Report has no"
        " argument themes, reactions, or conditions." in section(body, "## Gaps")
    )
    assert cli.main(["report", run_id], NO_CALL) == 0
    assert (home / "reports" / f"{run_id}.md").read_text(encoding="utf-8") == text


def test_the_input_cap_counts_each_non_ascii_character_as_at_least_a_token(home: Path) -> None:
    run_id, _ = simulated(home, DiffusionFake(japanese=True))
    (stored,) = db(home).execute("SELECT messages FROM report_prompts WHERE run_id = ?", (run_id,))
    sent = "".join(m["content"] for m in json.loads(stored[0]))
    wide = sum(not c.isascii() for c in sent)
    assert wide > 5_000, "the forum is mostly Japanese"
    assert wide + (len(sent) - wide) / CHARS_PER_TOKEN <= diffusion_report.CAP


def test_simulate_estimates_its_report_calls_before_it_starts(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.0\n", encoding="utf-8")
    assert cli.main(SIMULATE, NO_CALL) == 3
    out = capsys.readouterr().out
    printed = re.search(r"^estimate  ollama-cloud +\$([\d.]+)", out, re.M)
    assert printed, out
    conn = db(home)
    (run_id,) = conn.execute("SELECT id FROM runs").fetchone()
    run = runs.load(conn, run_id)
    report = ModelRef.parse(run.params["report_model"])
    at_cap = report.model.cost(diffusion_report.CAP, diffusion_report.TOKENS.out)
    forum = replicates.estimate(conn, run)["ollama-cloud"]
    assert float(printed[1]) >= forum + at_cap - 0.00005


def test_event_labels_are_escaped_in_the_verdict_bullets(home: Path, tmp_path: Path) -> None:
    seed = BROOKFIELD.read_text(encoding="utf-8").replace(
        "label: Traffic study", "label: Traffic <b>study</b>", 1
    )
    _, text = simulated(home, DiffusionFake(), _seeded(tmp_path, seed))
    _, body = header.load(text)
    (bullet,) = [b for b in _bullets(body) if "(round 4)" in b]
    assert bullet.startswith("- Traffic &lt;b>study&lt;/b> (round 4): ")


def test_report_help_says_a_simulation_without_answers_makes_its_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["report", "--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "with no stored Report-model and judge answers first makes those calls" in said


def test_the_summary_after_simulate_counts_the_report_calls(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, _ = simulated(home, DiffusionFake())
    summary = re.search(r"^([\d,]+) calls · \$([\d.]+)", capsys.readouterr().out, re.M)
    assert summary
    costs = [c for (c,) in db(home).execute("SELECT cost FROM calls WHERE run_id = ?", (run_id,))]
    assert int(summary[1].replace(",", "")) == len(costs)
    assert float(summary[2]) == pytest.approx(sum(costs), abs=0.00005)


def test_the_plan_lines_add_up_to_the_estimate(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.0\n", encoding="utf-8")
    assert cli.main(SIMULATE, NO_CALL) == 3
    out = capsys.readouterr().out
    plans = [float(c) for c in re.findall(r"^plan .* · \$([\d.]+)$", out, re.M)]
    printed = re.search(r"^estimate  ollama-cloud +\$([\d.]+)", out, re.M)
    assert printed, out
    assert sum(plans) == pytest.approx(float(printed[1]), abs=0.00005 * (len(plans) + 1))


def as_stored_before_reports(home: Path, run_id: str) -> None:
    """Leave the Simulation as polloi stored it before Diffusion Reports: no Report-model or
    judge calls, no Report model in its params, and no Report."""
    conn = db(home)
    items = (prose.ITEM, judge.ITEM, judge.AGAIN)
    conn.execute("DELETE FROM calls WHERE run_id = ? AND item IN (?, ?, ?)", (run_id, *items))
    conn.execute("DELETE FROM report_prompts WHERE run_id = ?", (run_id,))
    conn.execute(
        "UPDATE runs SET params = json_remove(params, '$.report_model') WHERE id = ?", (run_id,)
    )
    conn.commit()
    (home / "reports" / f"{run_id}.md").unlink()


def test_an_allowance_the_report_models_call_fills_stops_polloi_report_until_allow_over(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, _ = simulated(home, DiffusionFake())
    as_stored_before_reports(home, run_id)
    (spent,) = db(home).execute("SELECT SUM(cost) FROM calls").fetchone()
    (home / "config.toml").write_text(
        f"[allowances]\nollama-cloud = {spent + 0.10:.6f}\n", encoding="utf-8"
    )
    pricey = DiffusionFake(report_tokens=1_000_000)
    capsys.readouterr()

    assert cli.main(["report", run_id], pricey.transport) == cli.EXIT_PAUSED
    assert len(pricey.report_prompts) == 1 and pricey.judged == []
    assert capsys.readouterr().err.endswith(
        f"; write the Report later with: polloi report {run_id} --allow-over\n"
    )
    assert runs.load(db(home), run_id).stop_cause == runs.StopCause.REPORT_REFUSED
    assert not (home / "reports" / f"{run_id}.md").exists()

    fake = DiffusionFake()
    assert cli.main(["report", run_id], fake.transport) == cli.EXIT_REFUSED
    assert cli.main(["report", run_id, "--allow-over"], fake.transport) == 0
    assert fake.report_prompts == [] and len(fake.judged) == 1
    assert (home / "reports" / f"{run_id}.md").exists()


class StoppingFake(DiffusionFake):
    """Ctrl-C as the Report model's call goes out."""

    def report(self, ask: str) -> dict[str, Any]:
        raise KeyboardInterrupt


def only_run(home: Path) -> runs.Run:
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    return runs.load(db(home), run_id)


def test_simulate_whose_report_calls_the_allowance_refuses_exits_3_and_stays_done(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def over(_db: sqlite3.Connection, _run: runs.Run) -> dict[str, float]:
        return {"ollama-cloud": 1000.0}

    monkeypatch.setattr(diffusion_report, "estimate", over)
    fake = DiffusionFake()
    assert cli.main(SIMULATE, fake.transport) == cli.EXIT_REFUSED
    run = only_run(home)
    out = capsys.readouterr().out
    assert (
        "refused: ollama-cloud would pass its $5.00 allowance;"
        f" write the Report with: polloi report {run.id} --allow-over\n"
    ) in out
    assert fake.report_prompts == [] and fake.judged == []
    assert (run.state, run.over_allowance) == (runs.RunState.DONE, None)
    assert not (home / "reports" / f"{run.id}.md").exists()


def test_ctrl_c_during_a_simulations_report_calls_exits_130_and_stays_done(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(SIMULATE, StoppingFake().transport) == 128 + signal.SIGINT
    run = only_run(home)
    out = capsys.readouterr().out
    assert f"\nReport stopped by Ctrl-C; write it with: polloi report {run.id}\n" in out
    assert run.state == runs.RunState.DONE
    assert not (home / "reports" / f"{run.id}.md").exists()


def test_ctrl_c_during_polloi_reports_calls_exits_130_and_stays_done(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, _ = simulated(home, DiffusionFake())
    as_stored_before_reports(home, run_id)
    capsys.readouterr()
    assert cli.main(["report", run_id], StoppingFake().transport) == 128 + signal.SIGINT
    out = capsys.readouterr().out
    assert out.endswith(f"\nReport stopped by Ctrl-C; write it with: polloi report {run_id}\n")
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert not (home / "reports" / f"{run_id}.md").exists()


class HeldReport(BaseHTTPRequestHandler):
    """Answers /api/show, then holds every chat until the test lets go."""

    chatting = threading.Event()
    release = threading.Event()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        if self.path == "/api/show":
            body: dict[str, Any] = {"details": {}, "modified_at": "v1"}
        else:
            self.chatting.set()
            self.release.wait(30)
            body = {"choices": []}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.mark.parametrize(
    ("sig", "why"), [(signal.SIGTERM, "SIGTERM"), (signal.SIGHUP, "SIGHUP")], ids=["TERM", "HUP"]
)
def test_a_signal_during_polloi_reports_calls_stops_them_like_ctrl_c(
    home: Path, sig: signal.Signals, why: str
) -> None:
    """SIGTERM and SIGHUP stop `polloi report`'s calls the way Ctrl-C does: the run stays done,
    the Report is not written, and `polloi` exits 128 plus the signal."""
    run_id, _ = simulated(home, DiffusionFake())
    as_stored_before_reports(home, run_id)
    HeldReport.chatting.clear()
    HeldReport.release.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), HeldReport)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (home / "config.toml").write_text(
        f'[engines.ollama-cloud]\nbase_url = "http://127.0.0.1:{server.server_port}/v1"\n'
    )
    try:
        child = subprocess.Popen(
            [*POLLOI, "report", run_id], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        assert HeldReport.chatting.wait(30), "polloi report never reached its first call"
        child.send_signal(sig)
        out, err = child.communicate(timeout=30)
    finally:
        HeldReport.release.set()
        server.shutdown()
    assert "Traceback" not in err
    assert out.endswith(f"\nReport stopped by {why}; write it with: polloi report {run_id}\n")
    assert child.returncode == 128 + sig
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert not (home / "reports" / f"{run_id}.md").exists()
