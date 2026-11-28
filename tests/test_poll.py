import asyncio
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

from polloi import cli, poll, runs
from polloi.engines import ModelRef
from polloi.panels.audience import draw_niche, parse_audience
from polloi.panels.cards import (
    Attr,
    AudiencePanel,
    AudienceSource,
    ExpertDocs,
    ExpertsPanel,
    ExpertsSource,
    Material,
    PersonaCard,
    RecordsPanel,
)
from polloi.panels.records import draw_records
from polloi.store import open_db

EXAMPLES = Path(__file__).parent.parent / "examples"
AUDIENCE = EXAMPLES / "audiences" / "cycling-commuters.md"
MAIN_STREET = EXAMPLES / "seeds" / "main-street.md"
FORECAST = EXAMPLES / "seeds" / "main-street-forecast.md"
GEMMA, GPT, DEEPSEEK = (
    ModelRef.parse(f"ollama-cloud:{m}") for m in ("gemma4", "gpt-oss:20b", "deepseek-v4.1-flash")
)
MODELS = (GEMMA, GPT, DEEPSEEK)
OPTIONS = ("Too fast", "About right", "Not fast enough")
ESTIMATED = {"Too fast": 20, "About right": 30, "Not fast enough": 50}
EXPERT_PICKS = ("About right", "Somewhat favourable")
"""What PollFake's Expert picks when shown it, so the pick is the same in any shuffled order."""
real_sleep = asyncio.sleep


def split(*shares: float, options: tuple[str, ...] = OPTIONS) -> poll.Answer:
    return {"split": dict(zip(options, shares, strict=True)), "minority_views": []}


def test_mean_split_leaves_out_missing_estimates() -> None:
    rows = [
        (GEMMA, split(0.6, 0.3, 0.1)),
        (GEMMA, None),
        (GEMMA, split(0.4, 0.4, 0.2)),
        (GPT, split(0.5, 0.3, 0.2)),
        (DEEPSEEK, None),
    ]
    result = poll.OneIdea(OPTIONS).combine(rows)
    assert result.split == pytest.approx(
        {"Too fast": 0.5, "About right": 1 / 3, "Not fast enough": 1 / 6}
    )
    assert result.headline == "Too fast 50% · About right 33% · Not fast enough 17%"
    assert result.note == "(mean of 3 Estimates across 2 model families)"
    assert [(f.name, f.valid) for f in result.families] == [
        ("gemma4", "2 of 3"),
        ("gpt-oss", "1 of 1"),
        ("deepseek", "0 of 1"),
    ]


def test_the_yes_no_headline_weighs_each_family_equally_and_leaves_out_missing_estimates() -> None:
    def p(x: float) -> poll.Answer:
        return {"probability": x, "reasoning": ""}

    rows = [(GEMMA, p(0.2)), (GEMMA, p(0.4)), (GEMMA, None), (GPT, p(0.7)), (DEEPSEEK, None)]
    result = poll.Forecast(date(2026, 11, 17), date(2027, 3, 1)).combine(rows)
    assert isinstance(result, poll.ProbabilityResult)
    assert result.medians == pytest.approx({"gemma4": 0.3, "gpt-oss": 0.7})
    assert result.probability == pytest.approx(0.5)
    assert result.headline == "50% chance of yes"
    assert result.note == "(mean of the family medians of 3 Estimates across 2 model families)"


def test_majority_vote_picks_the_variant_and_the_median_lift_of_its_voters() -> None:
    def pick(winner: str, lift: float) -> poll.Answer:
        return {"winner": winner, "lift_pct": lift, "reasoning": ""}

    rows = [
        (GEMMA, pick("B", 2)),
        (GEMMA, pick("B", 4)),
        (GEMMA, pick("A", 1)),
        (GPT, pick("B", 3)),
        (GPT, None),
        (DEEPSEEK, pick("A", 5)),
    ]
    result = poll.AB(("leaflet a", "leaflet b")).combine(rows)
    assert result.headline == (
        "B does better in the field, by about 3% (relative) · 3 of 5 Estimates picked it"
    )
    assert result.note == "(majority vote of 5 Estimates across 3 model families)"
    assert result.gap is not None and result.gap.flagged

    tie = poll.AB(("a", "b")).combine([(GEMMA, pick("A", 1)), (GPT, pick("B", 2))])
    assert tie.winner is None
    assert tie.headline == "A and B tie in the field · 1 of 2 Estimates picked each"


@pytest.mark.parametrize(
    ("other", "flagged"), [(0.65, False), (0.651, True)], ids=["at 0.15", "past 0.15"]
)
def test_tvd_flags_only_past_its_limit(other: float, flagged: bool) -> None:
    yes_no = ("Yes", "No")
    rows = [
        (GEMMA, split(0.5, 0.5, options=yes_no)),
        (GPT, split(other, 1 - other, options=yes_no)),
    ]
    gap = poll.OneIdea(yes_no).combine(rows).gap
    assert gap is not None
    assert gap.value == pytest.approx(other - 0.5)
    assert gap.flagged is flagged
    assert gap.line().startswith("flag: families disagree" if flagged else "families agree")


def test_the_family_table_stays_within_80_columns_however_many_and_long_the_options() -> None:
    options = (*poll.FAVOURABILITY, *(f"Option {i} with a fairly long label" for i in range(15)))
    shares = [1 / len(options)] * len(options)
    rows = [(m, split(*shares, options=options)) for m in MODELS for _ in range(3)]
    lines = poll.OneIdea(options).combine(rows).table()
    assert max(map(len, lines)) <= 80
    for option in options:
        assert option in " ".join(line.rstrip(" 0123456789%") for line in lines)


@pytest.mark.parametrize(
    ("other", "flagged"), [(0.5, False), (0.501, True)], ids=["at 0.2", "past 0.2"]
)
def test_probability_spread_flags_only_past_its_limit(other: float, flagged: bool) -> None:
    rows = [
        (GEMMA, {"probability": 0.3, "reasoning": ""}),
        (GPT, {"probability": other, "reasoning": ""}),
    ]
    gap = poll.Forecast(date(2026, 11, 17), date(2027, 3, 1)).combine(rows).gap
    assert gap is not None and gap.flagged is flagged


def commuters() -> AudiencePanel:
    text = AUDIENCE.read_text()
    audience = parse_audience(text)
    source = AudienceSource("a.md", text, audience.top)
    return AudiencePanel("c", 7, source, draw_niche(audience, 200, 7))


def one_idea(seed: int) -> poll.Poll:
    return poll.Poll(
        "c", poll.OneIdea(OPTIONS), "Too fast?", "Main Street closes.", seed, MODELS, batch=True
    )


def test_thirty_voices_spread_evenly_across_the_families() -> None:
    asks = poll.plan(one_idea(11), commuters(), 30)
    voices = [a for a in asks if a.kind is poll.VOICE]
    estimates = [a for a in asks if a.kind is poll.ESTIMATE]
    assert Counter(a.model.family for a in voices) == {"gemma4": 10, "gpt-oss": 10, "deepseek": 10}
    assert Counter(a.model.family for a in estimates) == {"gemma4": 3, "gpt-oss": 3, "deepseek": 3}
    assert len({a.persona for a in voices}) == 30


def test_a_family_makes_three_estimates_however_many_of_its_models_the_run_lists() -> None:
    pro = ModelRef.parse("ollama-cloud:deepseek-v4-pro")
    asks = poll.plan(replace(one_idea(11), models=(DEEPSEEK, pro, GEMMA)), commuters(), 30)
    estimates = [a.model for a in asks if a.kind is poll.ESTIMATE]
    voices = [a.model for a in asks if a.kind is poll.VOICE]
    assert Counter(m.family for m in estimates) == {"deepseek": 3, "gemma4": 3}
    assert {DEEPSEEK, pro} <= set(estimates)
    assert Counter(m.family for m in voices) == {"deepseek": 15, "gemma4": 15}
    assert sorted(Counter(m for m in voices if m.family == "deepseek").values()) == [7, 8]


@pytest.mark.parametrize(
    "question",
    [poll.OneIdea(OPTIONS), poll.OneIdea(("Yes", "No")), poll.AB(("a", "b"))],
    ids=["three options", "two options", "A/B"],
)
def test_a_familys_three_estimates_show_every_order_they_can(question: poll.Question) -> None:
    panel = commuters()
    for seed in range(200):
        orders: dict[str, list[tuple[str, ...]]] = {}
        for a in poll.plan(replace(one_idea(seed), question=question), panel, 0):
            orders.setdefault(a.model.family, []).append(a.shown)
        for shown in orders.values():
            assert len(set(shown)) == min(3, math.factorial(len(shown[0]))), (seed, shown)


def test_shuffle_orders_are_reproducible_from_the_run_seed() -> None:
    panel = commuters()
    first, again, other = (poll.plan(one_idea(s), panel, 30) for s in (11, 11, 12))
    assert first == again
    assert [a.shown for a in first] != [a.shown for a in other]
    assert all(sorted(a.shown) == sorted(OPTIONS) for a in first)
    assert len({a.shown for a in first if a.kind is poll.ESTIMATE}) > 1


def test_an_audience_voice_plays_its_imputed_attributes_and_the_estimate_reads_the_file() -> None:
    panel, question = commuters(), one_idea(11)
    asks = poll.plan(question, panel, 30)
    estimate = next(a for a in asks if a.kind is poll.ESTIMATE)
    voice = next(a for a in asks if a.kind is poll.VOICE)
    card = next(c for c in panel.cards if c.persona == voice.persona)
    system = poll.VOICE.prompt(question, panel, voice).system
    estimate_prompt = poll.ESTIMATE.prompt(question, panel, estimate).user
    for name in ("openness", "temperament"):
        assert card.core[name].provenance == "imputed"
        assert f"{name}: {card.core[name].value}" in system
        assert name not in estimate_prompt
    assert AUDIENCE.read_text() in estimate_prompt


def test_a_records_estimate_reads_a_summary_of_the_records() -> None:
    cards, source = draw_records(EXAMPLES / "records" / "interviews.csv", None, 1)
    summary = poll.describe(RecordsPanel("r", 1, source, cards))
    assert summary.startswith("12 people, one per record.")
    assert re.search(r"^age: .*\d+%", summary, re.M)


YES_NO = poll.Forecast(date(2026, 11, 17), date(2027, 3, 1))


def estimate_prompt(question: poll.Question, text: str = "Too fast?") -> poll.Prompt:
    spec = replace(one_idea(11), question=question, text=text)
    panel = commuters()
    ask = next(a for a in poll.plan(spec, panel, 0) if a.kind is poll.ESTIMATE)
    return poll.ESTIMATE.prompt(spec, panel, ask)


def test_a_yes_no_estimate_reads_no_people_and_argues_both_sides_before_the_number() -> None:
    prompt = estimate_prompt(YES_NO, "Will work start?")
    assert prompt.lead == "Situation:\nMain Street closes.\n\n"
    assert prompt.user == prompt.lead + (
        "Today is 2026-11-17. The question resolves on 2027-03-01.\nQuestion: Will work start?\n"
        "Before giving a number, write the strongest case that the answer is yes and the"
        " strongest case that it is no.\n"
        'Reply as JSON: {"case_for_yes": "<two sentences>", "case_for_no": "<two sentences>",'
        ' "yes_percent": <whole number from 0 to 100: the percent chance that the answer is yes>}'
    )


@pytest.mark.parametrize(
    "question",
    [poll.OneIdea(OPTIONS), poll.AB(("a", "b")), replace(YES_NO, options=("Lions", "Bears"))],
    ids=["one idea", "A/B", "multi-outcome"],
)
def test_every_other_estimate_still_reads_the_people(question: poll.Question) -> None:
    assert estimate_prompt(question).lead == (
        f"The people:\n{AUDIENCE.read_text()}\n\nSituation:\nMain Street closes.\n\n"
    )


def test_a_yes_no_estimate_keeps_its_case_for_each_side_and_its_chance_of_yes() -> None:
    parse = YES_NO.parse_estimate(())
    reply = {"case_for_yes": " It passed. ", "case_for_no": "Shops object.", "yes_percent": 30}
    assert parse(reply) == {
        "probability": 0.3,
        "case_for_yes": "It passed.",
        "case_for_no": "Shops object.",
    }
    assert parse({"yes_percent": 30}) == {"probability": 0.3, "case_for_yes": "", "case_for_no": ""}


def report_reply(data: dict[str, Any]) -> dict[str, Any]:
    """The Report model's answer to `data`: one theme per stance quoting up to 3 of its Voices,
    and the first Estimate view for every stance, or the Experts' points."""
    if "answers" in data:
        return {"agree": ["They want the work done."], "split": ["They differ on the timing."]}
    return {
        "summary": "The Estimates weigh the closure against the shops.",
        "themes": [
            {
                "stance": s,
                "theme": f"Why {s}",
                "quote_ids": [v["id"] for v in data["voices"] if v["stance"] == s][:3],
            }
            for s in data["stances"]
        ],
        "estimate_views": [
            {"stance": s, "view_ids": [v["id"] for v in data["views"]][:1]} for s in data["stances"]
        ],
        "would_change": ["A second drop-in session."],
    }


def judge_reply(ask: str, breaks: frozenset[str] = frozenset()) -> dict[str, Any]:
    """The judge's answer to `ask`: each sentence it lists breaks the rule only when in
    `breaks`."""
    listed: dict[str, str] = json.loads(ask.split("\nSentences:\n", 1)[1])
    return {
        "verdicts": [
            {"n": int(n), "breaks": s in breaks, "why": "a count"} for n, s in listed.items()
        ]
    }


class PollFake:
    """Answers each prompt by its reply shape: Estimates give ESTIMATED, and every Voice picks
    the first choice it was shown."""

    def __init__(self, dies_after: int | None = None) -> None:
        self.dies_after = dies_after
        self.chats = 0

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            return httpx2.Response(200, json={"details": {}, "modified_at": "v1"})
        self.chats += 1
        if self.dies_after is not None and self.chats > self.dies_after:
            raise httpx2.ConnectError("engine died", request=request)
        content = json.dumps(self.reply(body["messages"][-1]["content"]))
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 60},
            },
        )

    def reply(self, ask: str) -> dict[str, Any]:
        if "\nSentences:\n" in ask:
            return judge_reply(ask)
        if "\nRun data:\n" in ask:
            return report_reply(json.loads(ask.split("\nRun data:\n", 1)[1]))
        listed = re.findall(r"^- (.+)$", ask.split("\nOptions:\n", 1)[-1], re.M)
        if '"split"' in ask:
            return {"split": {o: ESTIMATED.get(o, 100 / len(listed)) for o in listed}}
        if '"yes_percent"' in ask:
            return {
                "case_for_yes": "The council voted for it.",
                "case_for_no": "The county has not approved it.",
                "yes_percent": 35,
            }
        if '"chances"' in ask:
            return {"chances": dict.fromkeys(listed, 100 // len(listed)), "reasoning": "Unclear."}
        if '"winner"' in ask:
            return {"winner": "X", "lift_percent": 12}
        if '"stance"' in ask:
            return {"stance": "somewhat favourable", "answer": "Ship it.", "would_change": "Data."}
        if '"choice"' in ask and '"answer"' in ask:
            pick = next((o for o in EXPERT_PICKS if o in listed), listed[0])
            return {"choice": pick, "answer": "Ship it.", "would_change": "Data."}
        reason = "It is how I see it."
        if '"choice"' in ask:
            return {"choice": listed[0], "reason": reason}
        if '"prefer"' in ask:
            return {"prefer": "X", "reason": reason}
        if '"answer"' in ask:
            return {"expects": listed[0], "answer": "Ship it.", "would_change": "Data."}
        if "<copy one option exactly>" in ask:
            return {"expects": listed[0], "reason": reason}
        first = re.search(r"to be (\w+) or", ask)
        assert first, ask
        return {"expects": first[1], "reason": reason}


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


def asks(home: Path, status: str = "ok") -> Counter[str]:
    rows = db(home).execute("SELECT kind FROM asks WHERE status = ?", (status,))
    return Counter(kind for (kind,) in rows)


POLL = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET)]
OPTIONS_ARG = ["--options", "|".join(OPTIONS)]


def test_a_one_idea_poll_headlines_the_estimates_and_never_counts_voices(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake().transport) == 0
    out = capsys.readouterr().out
    assert "Not fast enough 50% · About right 30% · Too fast 20%" in out
    assert "(mean of 9 Estimates across 3 model families)" in out
    assert re.search(r"^gemma4 .* 3 of 3$", out, re.M)
    for option, share in ESTIMATED.items():
        assert re.search(rf"^{option} +{share}% +{share}% +{share}%$", out, re.M)
    assert "families agree · widest TVD 0.00" in out
    assert "Voices: 30 of 30 answered" in out
    assert asks(home) == {"estimate": 9, "voice": 30}
    shown = {row[0] for row in db(home).execute("SELECT shown FROM asks WHERE kind = 'voice'")}
    stances = {
        json.loads(r[0])["stance"]
        for r in db(home).execute("SELECT answer FROM asks WHERE kind = 'voice'")
    }
    assert len(shown) > 1 and len(stances) > 1


def test_a_poll_without_options_asks_a_favourability_split(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(POLL, PollFake().transport) == 0
    headline = capsys.readouterr().out.splitlines()[1]
    assert sorted(headline.split(" · ")) == sorted(f"{o} 20%" for o in poll.FAVOURABILITY)


def test_an_ab_poll_maps_the_shown_labels_back_to_the_variants(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    variants = [str(EXAMPLES / "variants" / v) for v in ("a.md", "b.md")]
    assert cli.main([*POLL, "--ab", *variants], PollFake().transport) == 0
    out = capsys.readouterr().out
    rows = db(home).execute("SELECT kind, shown, answer FROM asks").fetchall()
    for kind, shown, answer in rows:
        picked = json.loads(answer)["winner" if kind == "estimate" else "stance"]
        assert picked == json.loads(shown)[0]
    estimates = [json.loads(a)["winner"] for k, _, a in rows if k == "estimate"]
    winner, votes = Counter(estimates).most_common(1)[0]
    assert f"{winner} does better in the field, by about 12% (relative)" in out
    assert f"{votes} of 9 Estimates picked it" in out


@pytest.mark.parametrize("second", ["the same file", "a copy"])
def test_an_ab_poll_with_the_same_text_twice_is_refused_before_any_call(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], second: str
) -> None:
    a = EXAMPLES / "variants" / "a.md"
    copy = tmp_path / "copy.md"
    copy.write_text(a.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    fake = PollFake()
    b = a if second == "the same file" else copy
    assert cli.main([*POLL, "--ab", str(a), str(b)], fake.transport) == 2
    assert "--ab" in capsys.readouterr().err
    assert fake.chats == 0
    assert db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


class LongVoiceFake(PollFake):
    """Gives every Voice a reason of `length` characters."""

    def __init__(self, length: int) -> None:
        super().__init__()
        self.length = length

    def reply(self, ask: str) -> dict[str, Any]:
        answer = super().reply(ask)
        if "reason" in answer:
            answer["reason"] = ("I ride it daily. " * self.length)[: self.length]
        return answer


@pytest.mark.parametrize(("length", "answered"), [(2000, 30), (2001, 0)])
def test_a_voice_longer_than_2000_characters_is_not_valid(
    home: Path, length: int, answered: int
) -> None:
    assert cli.main([*POLL, *OPTIONS_ARG], LongVoiceFake(length).transport) == 0
    assert asks(home)["voice"] == answered
    assert asks(home, "missing")["voice"] == 30 - answered


def test_a_forecast_without_resolves_is_refused_before_any_run(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"])
    assert code == 2
    assert "needs --resolves" in capsys.readouterr().err
    assert db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_a_forecast_has_voices_only_with_the_voices_flag(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    forecast = ["poll", "--panel", "c1", "--seed-file", str(FORECAST), "--forecast"]
    assert cli.main([*forecast, "--resolves", "2099-03-01"], PollFake().transport) == 0
    out = capsys.readouterr().out
    assert "35% chance of yes" in out and "(mean of the family medians of 9 Estimates" in out
    assert asks(home) == {"estimate": 9}

    assert cli.main([*forecast, "--resolves", "2099-03-01", "--voices"], PollFake().transport) == 0
    assert asks(home) == {"estimate": 18, "voice": 30}


def test_options_that_differ_only_in_case_or_spacing_are_refused_before_any_call(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = PollFake()
    assert cli.main([*POLL, "--options", "Yes| yes |No"], fake.transport) == 2
    err = capsys.readouterr().err
    assert "'Yes'" in err and "'yes'" in err
    assert fake.chats == 0
    assert db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


class FractionFake(PollFake):
    """Gives 0.7 for every number an Estimate asks for, which reads as 70% or as 0.7%."""

    def reply(self, ask: str) -> dict[str, Any]:
        numbers = re.findall(r'"(\w+)": <', ask)
        if not numbers:
            return super().reply(ask)
        return {"winner": "X", "reasoning": "It might.", **dict.fromkeys(numbers, 0.7)}


@pytest.mark.parametrize(
    "question",
    [
        ["--seed-file", str(FORECAST), "--forecast", "--resolves", "2099-03-01"],
        [
            "--seed-file",
            str(MAIN_STREET),
            "--ab",
            *(str(EXAMPLES / "variants" / v) for v in ("a.md", "b.md")),
        ],
    ],
    ids=["forecast probability", "A/B lift"],
)
def test_an_estimate_number_of_0_7_is_never_read_as_0_7_percent(
    home: Path, question: list[str]
) -> None:
    assert cli.main(["poll", "--panel", "c1", *question], FractionFake().transport) == 0
    assert asks(home, "missing") == {"estimate": 9}


def expert_panel(tmp_path: Path) -> None:
    folder = tmp_path / "pat"
    folder.mkdir()
    (folder / "OPINIONS.md").write_text("Pat likes small tools.")
    (folder / "VOICE.md").write_text("Pat writes short sentences.")
    assert cli.main(["panel", "draw", "ex", "--experts", str(folder)]) == 0


def test_an_experts_poll_refuses_local_models_before_any_run(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET), "--models"]
    assert cli.main([*args, "ollama-local:qwen3:8b"]) == 2
    assert "cloud engines only" in capsys.readouterr().err
    assert db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_an_experts_poll_prints_each_answer_with_no_estimate(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET), *OPTIONS_ARG]
    assert cli.main(args, PollFake().transport) == 0
    out = capsys.readouterr().out
    assert "pat · About right" in out and "Would change: Data." in out
    assert "%" not in out
    assert asks(home) == {"expert": 1}


def test_a_poll_paused_mid_run_resumes_to_exactly_its_planned_answers(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*POLL, *OPTIONS_ARG], PollFake(dies_after=10).transport) == cli.EXIT_PAUSED
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    planned = dict(db(home).execute("SELECT item, model FROM asks").fetchall())
    assert sum(asks(home).values()) == 10

    assert cli.main(["resume", run_id], PollFake().transport) == 0
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert asks(home) == {"estimate": 9, "voice": 30}
    assert dict(db(home).execute("SELECT item, model FROM asks").fetchall()) == planned
    ok = db(home).execute("SELECT item FROM calls WHERE status = 'ok'").fetchall()
    assert len(ok) == 41 == len(set(ok))


def hand_card[M: Material](material: M, **core: str) -> PersonaCard[M]:
    return PersonaCard(
        4,
        {n: Attr(v, v, "observed") for n, v in core.items()},
        Attr("poster", "poster", "imputed"),
        {"job": Attr("nurse", "nurse", "observed")} if core else {},
        material,
    )


def test_a_voice_prompt_is_exactly_its_lead_profile_and_task_without_the_activity() -> None:
    card = hand_card(None, age="35-44", lean="left")
    panel = AudiencePanel("c", 7, AudienceSource("a.md", "", ""), (card,))
    ask = poll.Ask("v4", poll.VOICE, GEMMA, 4, ("About right", "Too fast"))
    prompt = poll.VOICE.prompt(one_idea(11), panel, ask)
    assert prompt.system == (
        "You are role-playing one specific person answering an anonymous survey.\n"
        "Profile: age: 35-44; lean: left; job: nurse\n"
        "Answer exactly as this person would, from their own circumstances, knowledge, and views."
        " Do not try to be balanced or representative: real people are often blunt, uninformed,"
        " or contrarian. Reply with JSON only."
    )
    assert prompt.lead is None


def test_an_expert_prompt_is_exactly_the_docs_then_json_only_with_the_system_part_cached() -> None:
    docs = ExpertDocs("Pat", "/pat", "v1", "Pat likes small tools.", "Pat writes short.")
    panel = ExpertsPanel("ex", 7, ExpertsSource(("/pat",)), (hand_card(docs, age="35-44"),))
    ask = poll.Ask("e4", poll.EXPERT, GEMMA, 4, ("About right", "Too fast"))
    prompt = poll.EXPERT.prompt(one_idea(11), panel, ask)
    assert prompt.system == (
        "You are Pat. Everything below is distilled from your public work.\n\n"
        "Pat likes small tools.\n\nPat writes short.\n\nReply with JSON only."
    )
    assert prompt.lead == ""
