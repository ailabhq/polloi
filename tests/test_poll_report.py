import asyncio
import hashlib
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_markdown import overlong_quote_lines
from test_poll import (
    AUDIENCE,
    EXAMPLES,
    FORECAST,
    GEMMA,
    GPT,
    MAIN_STREET,
    OPTIONS,
    PollFake,
    expert_panel,
    judge_reply,
    report_reply,
    split,
)

from polloi import cli, panels, poll, runs
from polloi.engines import ModelRef
from polloi.panels.cards import Attr, ExpertDocs, PersonaCard
from polloi.panels.persona import card_of
from polloi.report import header, judge, poll_report
from polloi.report.guard import PanelInput, Quote
from polloi.report.poll_report import callout, who
from polloi.report.report_model import read
from polloi.seed import parse_seed
from polloi.store import open_db

real_sleep = asyncio.sleep


def poll_seed(_below: int) -> int:
    return 7


SPLIT = {"Too fast": 13, "About right": 26, "Not fast enough": 61}
PROBABILITY = 37
LIFT = 17
LEAKY_VIEWS = [
    "Roughly sixty-one percent want the lane sooner.",
    "Only about a quarter think it is about right.",
    "Not fast enough beats too fast by 61 to 13.",
    "The split is 61/26/13 by my count.",
    "Not fast enough leads by 48 percentage points.",
    "Too fast is .13 of the panel.",
    "About 1 in 8 say too fast.",
    "Nearly two thirds want it sooner; 26 pct say about right.",
    "Roughly 2 in 10 say too fast; 5 in 10 want it sooner.",
    "Cyclists sent approximately 10 % more replies, by roughly 15-25%.",
]
"""Estimate views stating their numbers in the forms the audits found leaking. The last is run
818944bc's lift, which the Seed's "before 10am" let through."""
SEED_VIEW = (
    "Shop owners call it too fast, as the six-month window and the 10am delivery cut-off leave"
    " them little time."
)
"""An Estimate view whose only figures are the Seed's own "six months" and "before 10am"."""
AB_VIEW = "Version {b} speaks to safety, and {a} to cost."
FORECAST_YES = "The town council already voted for it."
FORECAST_NO = "The county vote is the hurdle."
QUESTION = (
    "Is the council moving on the Main Street plan too fast, about right, or not fast enough?"
)
POLL = ["poll", "--panel", "c1", "--seed-file", str(MAIN_STREET)]
ONE_IDEA = [*POLL, "--options", "|".join(OPTIONS)]
AB = [*POLL, "--ab", str(EXAMPLES / "variants" / "a.md"), str(EXAMPLES / "variants" / "b.md")]
FORECAST_POLL = [
    *["poll", "--panel", "c1", "--seed-file", str(FORECAST)],
    *["--forecast", "--resolves", "2099-03-01"],
]
Reply = Callable[[dict[str, Any]], Any]
Ask = Callable[[str], Any]


def flags(*sentences: str) -> Ask:
    """A judge that finds exactly `sentences` break the rule."""
    return lambda ask: judge_reply(ask, frozenset(sentences))


class NumbersFake(PollFake):
    """Estimates give SPLIT, PROBABILITY, and LIFT, and restate them in their own words; A/B
    calls name the variants by the X and Y they showed. `report` answers the Report model's
    run data, `judge` the judge, and `again` the Report model's second try at a summary; the
    prompts are kept as sent."""

    def __init__(
        self,
        dies_after: int | None = None,
        report: Reply | None = None,
        judge: Ask | None = None,
        again: Ask | None = None,
    ) -> None:
        super().__init__(dies_after)
        self.report = report
        self.judge = judge
        self.again = again
        self.report_prompts: list[str] = []
        self.judge_asks: list[str] = []
        self.again_asks: list[str] = []

    def reply(self, ask: str) -> Any:
        if "\nSentences:\n" in ask:
            self.judge_asks.append(ask)
            return (self.judge or judge_reply)(ask)
        if '"<the new summary>"' in ask:
            self.again_asks.append(ask)
            assert self.again, ask
            return self.again(ask)
        if "\nRun data:\n" in ask:
            self.report_prompts.append(ask)
            data = json.loads(ask.split("\nRun data:\n", 1)[1])
            return (self.report or report_reply)(data)
        if '"split"' in ask:
            return {"split": SPLIT, "minority_views": [*LEAKY_VIEWS, SEED_VIEW]}
        if '"yes_percent"' in ask:
            return {
                "case_for_yes": f"I'd put it at 35 in 100 for yes. {FORECAST_YES}",
                "case_for_no": f"I'd put it at 65 in 100 for no. {FORECAST_NO}",
                "yes_percent": PROBABILITY,
            }
        if '"winner"' in ask:
            b = re.search(r"Version (\w): A leaflet headed \"A safer", ask)
            assert b, ask
            a = "Y" if b[1] == "X" else "X"
            return {
                "winner": b[1],
                "lift_percent": LIFT,
                "reasoning": f"Version {b[1]} lifts replies by {LIFT}% over {a}, about a third. "
                + AB_VIEW.format(b=b[1], a=a),
            }
        if '"prefer"' in ask:
            return {"prefer": "X", "reason": VOICE_AB}
        return super().reply(ask)


VOICE_AB = "Version X is the one for me; Y says nothing to Gen Y."


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    # A Poll draws a random seed, and about 1 in 500 (98, 766, 960, 1567 of 0-1999) gives some
    # option Voices from one model family only, so a test of the family spread fails on them.
    monkeypatch.setattr("polloi.create.secrets.randbelow", poll_seed)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


def db(home: Path) -> sqlite3.Connection:
    return open_db(home)


def only_run(home: Path) -> str:
    (run_id,) = db(home).execute("SELECT id FROM runs WHERE kind = 'poll'").fetchone()
    return run_id


def report(home: Path) -> str:
    return (home / "reports" / f"{only_run(home)}.md").read_text()


def headings(text: str, level: str) -> list[str]:
    return re.findall(rf"^{level} (.+)$", text, re.M)


def test_a_poll_writes_its_report_and_says_where(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    out = capsys.readouterr().out
    path = home / "reports" / f"{only_run(home)}.md"
    assert out.rstrip().endswith(f"Report written to {path}")
    text = path.read_text()
    fields, body = header.load(text)
    assert (fields["estimates_ok"], fields["voices_ok"], fields["flag"]) == (
        "9 of 9",
        "30 of 30",
        None,
    )
    assert fields["report_model"] == "ollama-cloud:deepseek-v4-pro"
    assert fields["calls"] == 41
    sections = [
        "**Not fast enough 61% · About right 26% · Too fast 13%**",
        "_(mean of 9 Estimates across 3 model families)_",
        "The Estimates weigh the closure against the shops.",
        "## What Personas say",
        "## What would change minds",
        "## By model family",
    ]
    assert [body.index(s) for s in sections] == sorted(body.index(s) for s in sections)
    assert "## Gaps" not in body and "<details>" not in body
    printed = out.splitlines()
    assert (
        printed[printed.index("Not fast enough 61% · About right 26% · Too fast 13%") + 3] in body
    )


def test_options_keep_question_order_however_the_headline_ranks_them(home: Path) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    text = report(home)
    assert headings(text, "###") == list(OPTIONS)
    for block in re.split(r"^### ", text, flags=re.M)[1:]:
        option = block.split("\n", 1)[0]
        themes = re.findall(r"^\*\*.+\*\*$", block, re.M)
        assert 1 <= len(themes) <= 3, option
        for theme in re.split(r"^\*\*.+\*\*$", block, flags=re.M)[1:]:
            attributions = re.findall(r"^> _(.+)_$", theme, re.M)
            assert 1 <= len(attributions) <= 2
            assert all(
                re.fullmatch(r"[^,]+, [\w-]+, [^,]+, (lean \w+|no stated lean) · \S+", a)
                for a in attributions
            )


def test_each_voice_quote_is_attributed_to_the_persona_number_that_said_it(home: Path) -> None:
    """A quote's P-number names the Voice ask it came from: that Persona's card, model family,
    and stance."""
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    conn = db(home)
    cards = {c.persona: c for c in panels.load(conn, "c1").cards}
    rows = conn.execute("SELECT persona, model, answer FROM asks WHERE kind = 'voice'")
    asked = {
        f"P{p}": (f"{who(cards[p])} · {ModelRef.parse(m).family}", json.loads(a)["stance"])
        for p, m, a in rows
    }
    quoted: list[str] = []
    for block in re.split(r"^### ", report(home), flags=re.M)[1:]:
        option = block.split("\n", 1)[0]
        for found in re.findall(r"^> _((?:[^\n]|\n> )+?)_$", block, re.M):
            number, said = found.replace("\n> ", " ").split(" · ", 1)
            assert asked[number] == (said, option)
            quoted.append(number)
    assert len(quoted) >= len(OPTIONS) and len(set(quoted)) == len(quoted)


def test_persona_numbers_stay_out_of_the_report_models_input(home: Path) -> None:
    """The Report model reads the exact bytes it read on main at 1af5e56, before attributions
    carried Persona numbers: they are added to the Report only after it has run."""
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    (messages,) = db(home).execute("SELECT messages FROM report_prompts").fetchone()
    assert hashlib.sha256(messages.encode()).hexdigest() == (
        "283a3f6011b99c6cf5373e5b03743dfc425628663b14e8e2a065cd54afffbdbd"
    )


def sent_data(prompt: str) -> dict[str, Any]:
    return json.loads(prompt.split("\nRun data:\n", 1)[1])


def calls_of_report(home: Path) -> list[str]:
    rows = db(home).execute("SELECT status FROM calls WHERE item = 'report' ORDER BY id")
    return [s for (s,) in rows]


@pytest.mark.parametrize(
    ("question", "seed", "kept"),
    [
        (ONE_IDEA, MAIN_STREET, {SEED_VIEW}),
        (AB, MAIN_STREET, {AB_VIEW.format(b="[B]", a="[A]")}),
        ([*FORECAST_POLL, "--voices"], FORECAST, {FORECAST_YES, FORECAST_NO}),
    ],
)
def test_the_report_model_reads_estimate_views_without_each_sentence_that_states_a_number(
    home: Path, question: list[str], seed: Path, kept: set[str]
) -> None:
    fake = NumbersFake()
    assert cli.main(question, fake.transport) == 0
    (prompt,) = fake.report_prompts
    data = sent_data(prompt)
    assert {v["text"] for v in data["views"]} == kept
    assert data["situation"] == parse_seed(seed.read_text()).text
    (stored,) = db(home).execute("SELECT messages FROM report_prompts").fetchone()
    assert json.loads(stored)[-1]["content"] == prompt


FIGURE_REPLIES: list[tuple[list[str], Reply]] = [
    (ONE_IDEA, lambda d: {**report_reply(d), "summary": "Roughly 61% want it sooner."}),
    (ONE_IDEA, lambda d: {**report_reply(d), "summary": "Two thirds, roughly half, say too fast."}),
    (
        ONE_IDEA,
        lambda d: {**report_reply(d), "summary": "Two Personas say so; six want it sooner."},
    ),
    (ONE_IDEA, lambda d: {**report_reply(d), "would_change": ["If 20 more people backed it."]}),
    (
        FORECAST_POLL,
        lambda d: {**report_reply(d), "summary": "About 35 in 100 households expect yes."},
    ),
]


@pytest.mark.parametrize(("question", "answer"), FIGURE_REPLIES)
def test_report_model_prose_with_a_figure_that_counts_is_retried_then_left_out(
    home: Path, question: list[str], answer: Reply
) -> None:
    fake = NumbersFake(report=answer)
    assert cli.main(question, fake.transport) == 0
    assert calls_of_report(home) == ["invalid", "invalid", "missing"]
    assert not fake.judge_asks
    text = report(home)
    assert answer(sent_data(fake.report_prompts[0]))["summary"] not in text
    assert headings(text, "##")[-1] == "Gaps"
    assert "The Report model gave no valid answer" in text.split("## Gaps", 1)[1]


def test_report_model_prose_may_restate_the_seeds_own_numbers(home: Path) -> None:
    summary = "Main Street carries 14,000 vehicles a day, and the work takes six months."
    fake = NumbersFake(report=lambda d: {**report_reply(d), "summary": summary})
    assert cli.main(ONE_IDEA, fake.transport) == 0
    assert calls_of_report(home) == ["ok"]
    assert summary in report(home)


def seed_input() -> PanelInput:
    """A one-idea Poll's input on the Main Street Seed, whose "Two side streets", "six months",
    "before 10am", and "60,000 people" put digits and number words in the run data."""
    seed = parse_seed(MAIN_STREET.read_text())
    voice = Quote("v1", "Too fast", "Version B wins me over, as one of 312 neighbours.", "", "x")
    return PanelInput(QUESTION, seed.text, {}, OPTIONS, (), (voice,), ("18-24", "25-34", "65+"))


def prose(summary: str) -> dict[str, Any]:
    return {"summary": summary, "would_change": ["A second drop-in session."]}


@pytest.mark.parametrize(
    "summary",
    [
        "Two Personas say it is too fast.",
        "Six riders want it sooner.",
        "10 respondents think it is about right.",
        "Six want it sooner.",
        "Only one Persona says too fast.",
        "One of the riders says too fast, and two of them want it sooner.",
        "The town's 60,000 people are split on it.",
        "312 neighbours back it.",
    ],
)
def test_prose_with_a_number_that_counts_fails_even_with_numbers_the_seed_holds(
    summary: str,
) -> None:
    with pytest.raises(ValueError, match="counts"):
        read(seed_input(), prose(summary))


@pytest.mark.parametrize(
    "summary",
    [
        "Shops fear six months of works with deliveries only before 10am.",
        "Two side streets become one-way, and one worry is the traffic they will take.",
        "Riders aged 18-34 and 65+ give different reasons.",
        "Above all, cautious riders would go ahead if the works had a timetable.",
    ],
)
def test_prose_may_name_seed_figures_with_their_words_and_the_panels_age_bands(
    summary: str,
) -> None:
    assert read(seed_input(), prose(summary))


def statuses(home: Path) -> list[tuple[str, str]]:
    rows = db(home).execute(
        "SELECT item, status FROM calls WHERE item LIKE 'report%' OR item LIKE 'judge%' ORDER BY id"
    )
    return [tuple(r) for r in rows]


def body_of(home: Path) -> str:
    return header.load(report(home))[1]


def option_block(body: str, option: str) -> str:
    return body.split(f"### {option}\n", 1)[1].split("\n#", 1)[0]


KEPT = "Riders who want it sooner describe close passes at the junction."
COUNTED = "Most Personas want it sooner."
OUTWEIGHED = "The cautious are outweighed."


def test_the_judge_drops_each_sentence_it_flags_and_keeps_the_rest(home: Path) -> None:
    def answer(data: dict[str, Any]) -> dict[str, Any]:
        reply = report_reply(data)
        reply["themes"][0]["theme"] = "The bulk want speed"
        return reply | {
            "summary": f"{KEPT} {COUNTED}",
            "would_change": ["A second drop-in session.", "If everyone agreed."],
        }

    flagged = flags(COUNTED, "The bulk want speed", "If everyone agreed.")
    assert cli.main(ONE_IDEA, NumbersFake(report=answer, judge=flagged).transport) == 0
    assert statuses(home) == [("report", "ok"), ("judge", "ok")]
    body = body_of(home)
    assert KEPT in body and COUNTED not in body
    first, *others = OPTIONS
    assert "The bulk want speed" not in body
    assert "**In their own words**" in option_block(body, first)
    assert all(f"**Why {o}**" in option_block(body, o) for o in others)
    changes = body.split("## What would change minds\n", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^- (.+)$", changes, re.M) == ["A second drop-in session."]
    assert "## Gaps" not in body


@pytest.mark.parametrize(
    ("second", "flagged", "shown", "gap"),
    [
        (KEPT, (), KEPT, None),
        (f"{OUTWEIGHED} {KEPT}", (OUTWEIGHED,), KEPT, poll_report.SUMMARY_CUT),
        (OUTWEIGHED, (OUTWEIGHED,), None, poll_report.SUMMARY_GONE),
    ],
)
def test_a_summary_the_judge_passes_none_of_is_asked_for_again_with_the_judges_reasons(
    home: Path, second: str, flagged: tuple[str, ...], shown: str | None, gap: str | None
) -> None:
    fake = NumbersFake(
        report=lambda d: {**report_reply(d), "summary": COUNTED},
        judge=flags(COUNTED, *flagged),
        again=lambda _ask: {"summary": second},
    )
    assert cli.main(ONE_IDEA, fake.transport) == 0
    assert statuses(home) == [
        ("report", "ok"),
        ("judge", "ok"),
        ("report:again", "ok"),
        ("judge:again", "ok"),
    ]
    (ask,) = fake.again_asks
    assert COUNTED in ask and "a count" in ask
    body = body_of(home)
    assert COUNTED not in body and OUTWEIGHED not in body
    assert (KEPT in body) == (shown is not None)
    assert all(f"**Why {o}**" in body for o in OPTIONS)
    assert "## What would change minds" in body
    gaps = body.split("## Gaps\n", 1)[1] if "## Gaps" in body else ""
    assert (gap in gaps) if gap else not gaps


def test_a_second_summary_that_counts_people_is_retried_then_left_out(home: Path) -> None:
    second = "Three residents want it sooner for the junction."
    fake = NumbersFake(
        report=lambda d: {**report_reply(d), "summary": COUNTED},
        judge=flags(COUNTED),
        again=lambda _ask: {"summary": second},
    )
    assert cli.main(ONE_IDEA, fake.transport) == 0
    assert statuses(home) == [
        ("report", "ok"),
        ("judge", "ok"),
        ("report:again", "invalid"),
        ("report:again", "invalid"),
        ("report:again", "missing"),
    ]
    assert len(fake.again_asks) == 3
    body = body_of(home)
    assert COUNTED not in body and second not in body
    assert all(f"**Why {o}**" in body for o in OPTIONS)
    assert poll_report.SUMMARY_GONE in body.split("## Gaps\n", 1)[1]


def test_when_the_judge_gives_no_valid_answer_no_report_model_prose_is_printed(
    home: Path,
) -> None:
    fake = NumbersFake(
        report=lambda d: {**report_reply(d), "summary": KEPT}, judge=lambda _ask: {"no": 1}
    )
    assert cli.main(ONE_IDEA, fake.transport) == 0
    assert statuses(home) == [
        ("report", "ok"),
        ("judge", "invalid"),
        ("judge", "invalid"),
        ("judge", "missing"),
    ]
    body = body_of(home)
    assert KEPT not in body and "**Why " not in body and "What would change minds" not in body
    assert all("**In their own words**" in option_block(body, o) for o in OPTIONS)
    assert poll_report.UNJUDGED in body.split("## Gaps\n", 1)[1]


@pytest.mark.parametrize(
    ("configured", "judged_by"),
    [(None, "ollama-cloud:gemma4"), ("ollama-cloud:gemma4", "ollama-cloud:mimo-v2.6-flash")],
)
def test_the_judge_call_is_in_calls_and_the_header_and_never_the_report_models_family(
    home: Path, configured: str | None, judged_by: str
) -> None:
    if configured:
        (home / "config.toml").write_text(f'[models]\nreport = "{configured}"\n')
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    (row,) = db(home).execute(
        "SELECT model, model_version, status, cost FROM calls WHERE item = 'judge'"
    )
    assert (row["model"], row["status"]) == (judged_by, "ok") and row["cost"] > 0
    fields, _ = header.load(report(home))
    assert (fields["judge_model"], fields["judge_model_version"]) == (
        row["model"],
        row["model_version"],
    )
    assert row["model_version"] in fields["model_versions"]
    report_family = ModelRef.parse(fields["report_model"]).family
    assert ModelRef.parse(fields["judge_model"]).family != report_family
    total = db(home).execute("SELECT count(*), sum(cost) FROM calls").fetchone()
    assert (fields["calls"], fields["cost_usd"]) == (total[0], round(total[1], 6))


def test_a_poll_paused_before_the_judge_estimates_and_makes_only_the_judge_call(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake(dies_after=40).transport) == cli.EXIT_PAUSED
    run = runs.load(db(home), only_run(home))
    gemma = ModelRef.parse("ollama-cloud:gemma4")
    assert poll_report.estimate(db(home), run) == {"ollama-cloud": gemma.model.cost(*judge.TOKENS)}
    fake = NumbersFake()
    assert cli.main(["resume", run.id], fake.transport) == 0
    assert fake.chats == 1 and len(fake.judge_asks) == 1
    assert "The Estimates weigh the closure against the shops." in report(home)


def test_the_report_model_reads_at_most_five_voices_an_option_spread_across_families(
    home: Path,
) -> None:
    fake = NumbersFake()
    assert cli.main(ONE_IDEA, fake.transport) == 0
    rows = db(home).execute(
        "SELECT json_extract(answer, '$.stance'), model FROM asks WHERE kind = 'voice'"
    )
    held: dict[str, Counter[str]] = {o: Counter() for o in OPTIONS}
    for stance, model in rows:
        held[stance][ModelRef.parse(model).family] += 1
    assert any(c.total() > 5 for c in held.values())
    sent = sent_data(fake.report_prompts[0])["voices"]
    for option, families in held.items():
        picked = Counter(v["family"] for v in sent if v["stance"] == option)
        assert picked.total() == min(5, families.total())
        assert len(picked) == min(len(families), picked.total())


def test_without_a_report_model_answer_code_quotes_voices_from_different_families(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake(report=lambda _d: {}).transport) == 0
    text = report(home)
    for option in OPTIONS:
        block = text.split(f"### {option}\n", 1)[1].split("\n#", 1)[0]
        families = re.findall(r"^> _.+ · (\S+)_$", block, re.M)
        assert len(families) == 2 and len(set(families)) == 2, block


def test_estimate_views_keep_the_panels_labels_and_drop_each_sentence_with_a_figure(
    home: Path,
) -> None:
    labelled = "Riders aged 18-34 or 55-64, and some 45+ riding over 15km, fear the side streets."
    view = f"{labelled} They put too fast at 34% and 25-34 pct."

    class Bands(NumbersFake):
        def reply(self, ask: str) -> Any:
            answer = super().reply(ask)
            if "minority_views" in answer:
                answer["minority_views"] = [view]
            return answer

    fake = Bands()
    assert cli.main(ONE_IDEA, fake.transport) == 0
    assert {v["text"] for v in sent_data(fake.report_prompts[0])["views"]} == {labelled}


def set_missing(home: Path, where: str) -> None:
    db(home).execute(f"UPDATE asks SET status = 'missing', answer = NULL WHERE {where}")


def test_gaps_appear_only_when_answers_are_missing_and_name_family_and_count(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    assert "## Gaps" not in report(home)
    set_missing(home, "item = 'estimate:gpt-oss#2'")
    set_missing(
        home,
        "item IN (SELECT item FROM asks WHERE kind = 'voice' AND model LIKE '%gpt-oss%'"
        " ORDER BY item LIMIT 2)",
    )
    assert cli.main(["report", only_run(home)]) == 0
    fields, body = header.load(report(home))
    assert (fields["estimates_ok"], fields["voices_ok"]) == ("8 of 9", "28 of 30")
    gaps = body.split("## Gaps\n", 1)[1].strip().splitlines()
    assert gaps == [
        "- 1 gpt-oss Estimate gave no valid answer.",
        "- 2 gpt-oss Voices gave no valid answer.",
    ]
    assert "_(mean of 8 Estimates across 3 model families)_" in body


def test_an_option_no_voice_holds_shows_the_estimates_views_marked_as_theirs(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    set_missing(home, "kind = 'voice' AND json_extract(answer, '$.stance') = 'Too fast'")
    assert cli.main(["report", only_run(home)]) == 0
    block = report(home).split("### Too fast\n", 1)[1].split("\n### ", 1)[0]
    assert "These views come from the Estimates, not from Personas" in block
    assert f"- {SEED_VIEW}" in block and "Roughly" not in block
    assert "> _" not in block


def test_without_a_report_model_answer_code_shows_the_estimates_views_for_an_unvoiced_option(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake(report=lambda _d: {}).transport) == 0
    assert calls_of_report(home) == ["invalid", "invalid", "missing"]
    set_missing(home, "kind = 'voice' AND json_extract(answer, '$.stance') = 'Too fast'")
    assert cli.main(["report", only_run(home)]) == 0
    block = report(home).split("### Too fast\n", 1)[1].split("\n### ", 1)[0]
    assert "These views come from the Estimates, not from Personas" in block
    assert re.findall(r"^- (.+)$", block, re.M) == [SEED_VIEW]
    assert "no Estimate" not in block


def test_a_rebuild_reuses_the_stored_answer_and_writes_the_same_bytes(home: Path) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    first = report(home)
    calls = db(home).execute("SELECT count(*) FROM calls").fetchone()[0]
    assert cli.main(["report", only_run(home)]) == 0
    assert cli.main(["report", only_run(home)]) == 0
    assert report(home) == first
    assert db(home).execute("SELECT count(*) FROM calls").fetchone()[0] == calls


def test_a_poll_paused_in_the_report_call_resumes_with_only_the_report_calls(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake(dies_after=39).transport) == cli.EXIT_PAUSED
    run_id = only_run(home)
    assert not (home / "reports").exists()
    assert cli.main(["report", run_id]) == 2
    assert capsys.readouterr().err.endswith(f"finish it with: polloi resume {run_id}\n")
    answers = db(home).execute("SELECT item, answer FROM asks ORDER BY item").fetchall()

    fake = NumbersFake()
    assert cli.main(["resume", run_id], fake.transport) == 0
    assert fake.chats == 2 and len(fake.report_prompts) == len(fake.judge_asks) == 1
    assert db(home).execute("SELECT item, answer FROM asks ORDER BY item").fetchall() == answers
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    assert "**Not fast enough 61%" in report(home)


@pytest.mark.parametrize(
    ("question", "command"), [(ONE_IDEA, ["report"]), (FORECAST_POLL, ["resolve", "yes"])]
)
def test_a_run_an_allowance_refused_says_to_finish_it_with_allow_over(
    home: Path, capsys: pytest.CaptureFixture[str], question: list[str], command: list[str]
) -> None:
    (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.000001\n")
    assert cli.main(question, NumbersFake().transport) == cli.EXIT_REFUSED
    run_id = only_run(home)
    capsys.readouterr()
    assert cli.main([command[0], run_id, *command[1:]]) == 2
    assert f"finish it with: polloi resume {run_id} --allow-over" in capsys.readouterr().err
    assert cli.main(["resume", run_id, "--allow-over"], NumbersFake().transport) == 0


def test_an_ab_report_puts_voices_under_stated_preference_and_lists_each_pick(
    home: Path,
) -> None:
    assert cli.main(AB, NumbersFake().transport) == 0
    text = report(home)
    assert f"**B does better in the field, by about {LIFT}% (relative)" in text
    section = text.split("## What Personas say they prefer\n", 1)[1]
    assert section.startswith("\n_Stated preference, not field behaviour, and not a count._")
    assert headings(text, "###") == ["Prefer A", "Prefer B"]
    assert re.search(rf"^gemma4 .* B \+{LIFT}% · B \+{LIFT}% · B \+{LIFT}%$", text, re.M)


def test_ab_voices_and_views_replace_each_label_with_the_variant_the_call_showed(
    home: Path,
) -> None:
    fake = NumbersFake()
    assert cli.main(AB, fake.transport) == 0
    text = report(home)
    for variant, other in (("A", "B"), ("B", "A")):
        block = text.split(f"### Prefer {variant}\n", 1)[1].split("\n## ", 1)[0]
        block = block.split("\n### ", 1)[0]
        quotes = re.findall(r"^> (Version .+)$", block, re.M)
        assert quotes and set(quotes) == {
            f"Version [{variant}] is the one for me; [{other}] says nothing to Gen Y."
        }
    data = sent_data(fake.report_prompts[0])
    assert {v["text"].split(";")[0] for v in data["voices"]} == {
        "Version [A] is the one for me",
        "Version [B] is the one for me",
    }
    assert {v["text"] for v in data["views"]} == {"Version [B] speaks to safety, and [A] to cost."}


def test_a_forecast_header_holds_its_dates_and_an_empty_outcome(home: Path) -> None:
    assert cli.main(FORECAST_POLL, NumbersFake().transport) == 0
    fields, body = header.load(report(home))
    assert fields["kind"] == "forecast"
    assert fields["resolves"] == "2099-03-01" and fields["outcome"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", fields["question_date"])
    assert fields["voices_ok"] is None
    assert f"**{PROBABILITY}% chance of yes**" in body
    assert "What Personas expect" not in body


@pytest.mark.parametrize(
    ("reference", "headline", "note"),
    [
        ([], f"**{PROBABILITY}% chance of yes**", "_(mean of the family medians of 9 Estimates"),
        (
            ["--reference", "0.6", "--reference-source", "Kalshi"],
            f"**60% chance of yes by the Reference · Panel's view {PROBABILITY}%**",
            "_(Reference: Kalshi; never shown to the Panel. Panel's view: mean of the family"
            " medians of 9 Estimates",
        ),
    ],
    ids=["no Reference", "Reference"],
)
def test_a_forecast_leads_with_its_reference_and_shows_the_panels_view_beside_it(
    home: Path, reference: list[str], headline: str, note: str
) -> None:
    assert cli.main([*FORECAST_POLL, *reference], NumbersFake().transport) == 0
    _, body = header.load(report(home))
    title, lead, after = body.lstrip("\n").split("\n\n")[:3]
    assert title.startswith("# ")
    assert lead == headline
    assert after.startswith(note)


def test_forecast_voices_group_under_expects_yes_and_no(home: Path) -> None:
    assert cli.main([*FORECAST_POLL, "--voices"], NumbersFake().transport) == 0
    text = report(home)
    assert "## What Personas expect" in text
    assert headings(text, "###") == ["Expects yes", "Expects no"]


def stance_views(text: str, stance: str) -> list[str]:
    block = text.split(f"### Expects {stance}\n", 1)[1].split("\n#", 1)[0]
    return re.findall(r"^- (.+)$", block, re.M)


def test_each_case_a_yes_no_estimate_makes_shows_under_its_own_side(home: Path) -> None:
    fake = NumbersFake(report=lambda _d: {})
    assert cli.main([*FORECAST_POLL, "--voices"], fake.transport) == 0
    set_missing(home, "kind = 'voice'")
    assert cli.main(["report", only_run(home)]) == 0
    text = report(home)
    assert stance_views(text, "yes") == [FORECAST_YES]
    assert stance_views(text, "no") == [FORECAST_NO]


def test_a_stored_yes_no_estimate_with_one_reasoning_speaks_for_the_side_it_picked(
    home: Path,
) -> None:
    fake = NumbersFake(report=lambda _d: {})
    assert cli.main([*FORECAST_POLL, "--voices"], fake.transport) == 0
    set_missing(home, "kind = 'voice'")
    stored = {"probability": PROBABILITY / 100, "reasoning": f"Not yet. {FORECAST_NO}"}
    db(home).execute("UPDATE asks SET answer = ? WHERE kind = 'estimate'", (json.dumps(stored),))
    assert cli.main(["report", only_run(home)]) == 0
    text = report(home)
    assert stance_views(text, "yes") == []
    assert stance_views(text, "no") == [f"Not yet. {FORECAST_NO}"]


def test_a_single_expert_report_has_no_agree_or_split_and_makes_no_report_model_call(
    home: Path, tmp_path: Path
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    fake = NumbersFake()
    assert cli.main(args, fake.transport) == 0
    text = report(home)
    fields, body = header.load(text)
    assert "%" not in text
    assert headings(body, "##") == ["P1 · pat (simulated) · Somewhat favourable"]
    assert body.split("\n## ", 1)[0].endswith(f"\n{poll_report.ALONE}\n")
    assert not fake.report_prompts and not fake.judge_asks and statuses(home) == []
    assert fields["judge_model"] is None
    assert list(fields["experts"]) == ["pat"]
    expert = body.split("## P1 · pat (simulated) · Somewhat favourable\n", 1)[1]
    assert expert.startswith("\nShip it.\n\n**Would change:** Data.\n")
    assert re.search(r"^_pat skill version sha256:\w+ · ollama-cloud:\S+_$", expert, re.M)
    assert "By model family" not in body


def test_an_experts_header_lists_only_the_models_its_experts_were_asked_on(
    home: Path, tmp_path: Path
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    assert cli.main(args, NumbersFake().transport) == 0
    fields, _ = header.load(report(home))
    (asked,) = {model for (model,) in db(home).execute("SELECT model FROM asks")}
    assert fields["persona_models"] == [asked]


def test_an_expert_answer_that_says_what_would_change_shows_it_once(
    home: Path, tmp_path: Path
) -> None:
    class Restates(NumbersFake):
        def reply(self, ask: str) -> Any:
            answer = super().reply(ask)
            if "would_change" in answer and "answer" in answer:
                answer["answer"] += "\n\nWould change: Data."
            return answer

    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    assert cli.main(args, Restates().transport) == 0
    expert = body_of(home).split("## P1 · pat (simulated) · Somewhat favourable\n", 1)[1]
    assert expert.startswith("\nShip it.\n\nWould change: Data.\n")
    assert expert.count("Data.") == 1


def two_expert_panel(tmp_path: Path) -> None:
    folders: list[str] = []
    for name in ("pat", "sam"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "OPINIONS.md").write_text(f"{name} likes small tools.")
        (tmp_path / name / "VOICE.md").write_text(f"{name} writes short sentences.")
        folders.append(str(tmp_path / name))
    assert cli.main(["panel", "draw", "ex", "--experts", *folders]) == 0


def test_two_experts_get_where_they_agree_and_split_and_no_one_else_is_spoken_for(
    home: Path, tmp_path: Path
) -> None:
    two_expert_panel(tmp_path)
    outsider = "Other experts might say the timetable is fine."
    points = {
        "agree": ["They want the work done."],
        "split": ["pat would ship it now, and sam wants a trial first.", outsider],
    }
    fake = NumbersFake(report=lambda _d: points, judge=flags(outsider))
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    assert cli.main(args, fake.transport) == 0
    body = body_of(home)
    assert headings(body, "##")[:2] == ["Where they agree", "Where they split"]
    assert "- They want the work done." in body
    assert "- pat would ship it now, and sam wants a trial first." in body
    assert outsider not in body and poll_report.ALONE not in body
    (ask,) = fake.judge_asks
    assert '"pat"' in ask and '"sam"' in ask


def test_each_expert_section_leads_with_its_persona_number_then_its_name(
    home: Path, tmp_path: Path
) -> None:
    two_expert_panel(tmp_path)
    fake = NumbersFake(report=lambda _d: {"agree": ["They want the work done."], "split": []})
    assert cli.main(["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)], fake.transport) == 0
    conn = db(home)
    panel = panels.load(conn, "ex")
    expected: list[list[str]] = []
    for (persona,) in conn.execute("SELECT persona FROM asks WHERE kind = 'expert'"):
        docs = card_of(panel, persona).material
        assert isinstance(docs, ExpertDocs)
        expected.append([f"P{persona}", f"{docs.name} (simulated)"])
    sections = [h.split(" · ")[:2] for h in headings(body_of(home), "##") if " · " in h]
    assert len(expected) == 2 and sorted(sections) == sorted(expected)


def test_an_experts_report_rebuilds_from_the_stored_answers_with_no_new_call(
    home: Path, tmp_path: Path
) -> None:
    two_expert_panel(tmp_path)
    points = {"agree": ["They want the work done."], "split": ["pat would ship it now."]}
    fake = NumbersFake(report=lambda _d: points)
    assert cli.main(["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)], fake.transport) == 0
    assert len(fake.report_prompts) == len(fake.judge_asks) == 1
    first = report(home)
    assert "- pat would ship it now." in first
    calls = db(home).execute("SELECT count(*) FROM calls").fetchone()[0]
    assert cli.main(["report", only_run(home)]) == 0
    assert report(home) == first
    assert db(home).execute("SELECT count(*) FROM calls").fetchone()[0] == calls


def test_an_experts_own_quantity_words_stay_and_a_count_of_the_experts_goes(
    home: Path, tmp_path: Path
) -> None:
    two_expert_panel(tmp_path)
    counted = "Both Experts want the shops consulted."
    own = "sam dismisses bike lanes as a fad for a loud few, while pat wants them now."
    points = {"agree": [counted, "pat and sam want the work done."], "split": [own]}
    fake = NumbersFake(report=lambda _d: points, judge=flags(counted))
    assert cli.main(["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)], fake.transport) == 0
    body = body_of(home)
    assert f"- {own}" in body and "- pat and sam want the work done." in body
    assert counted not in body
    (ask,) = fake.judge_asks
    assert counted in ask and own in ask


def card(**core: str) -> PersonaCard[None]:
    attrs = {name: Attr(value, value, "observed") for name, value in core.items()}
    return PersonaCard(1, attrs, Attr("lurker", "lurker", "imputed"), {}, None)


def test_a_quote_leaves_out_blank_attributes_rather_than_printing_none() -> None:
    assert who(card(age="34", gender="woman", region="Leeds", lean="left")) == (
        "34, woman, Leeds, lean left"
    )
    assert who(card(age="34", region="Leeds", gender="")) == "34, Leeds"
    assert who(card(lean="no stated lean")) == "no stated lean"
    assert who(card()) == ""


def test_report_refuses_an_unknown_run_and_a_run_with_no_report(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["report", "nope"]) == 2
    check = runs.create(db(home), "check", {"models": [], "repeat": 1})
    assert cli.main(["report", check.id]) == 2
    assert "only Polls and Simulations have Reports" in capsys.readouterr().err


def test_the_disagreement_callout_names_both_families_and_what_each_says() -> None:
    disagree = poll.OneIdea(OPTIONS).combine(
        [(GEMMA, split(0.6, 0.3, 0.1)), (GPT, split(0.2, 0.3, 0.5))]
    )
    assert callout(disagree) == (
        "**Families disagree.** gemma4 says Too fast 60% · About right 30% · Not fast enough 10%;"
        " gpt-oss says Not fast enough 50% · About right 30% · Too fast 20% (TVD 0.40, above 0.15)."
    )
    agree = poll.OneIdea(OPTIONS).combine(
        [(GEMMA, split(0.6, 0.3, 0.1)), (GPT, split(0.5, 0.3, 0.2))]
    )
    assert callout(agree) is None

    def pick(winner: str) -> poll.Answer:
        return {"winner": winner, "lift_pct": 5, "reasoning": ""}

    field = poll.AB(("a", "b")).combine([(GEMMA, pick("A")), (GEMMA, pick("A")), (GPT, pick("B"))])
    assert callout(field) == (
        "**Families disagree.** gemma4 picks A in 2 of 2 Estimates;"
        " gpt-oss picks B in 1 of 1 Estimates (TVD 1.00, above 0.15)."
    )


LONG_REASON = (
    "I ride Main Street every morning with my kid on the back, and this plan is the first thing"
    " the council has done in years that makes me feel seen; the minutes are at"
    " https://example.com/council/minutes/2026/main-street-closure-consultation-appendix-b.pdf"
)


class DisagreeingFake(PollFake):
    """gemma4's Estimates put Too fast first and the other families' put it last, so the
    callout fires; every Voice gives LONG_REASON."""

    model = ""

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/show":
            self.model = json.loads(request.content)["model"]
        return super().handle(request)

    def reply(self, ask: str) -> dict[str, Any]:
        if '"split"' in ask and self.model.startswith("gemma4"):
            return {"split": {"Too fast": 60, "About right": 30, "Not fast enough": 10}}
        if '"choice"' in ask:
            return {"choice": re.findall(r"^- (.+)$", ask, re.M)[0], "reason": LONG_REASON}
        return super().reply(ask)


def test_every_quote_line_of_a_poll_report_fits_inside_the_quote_bar(home: Path) -> None:
    assert cli.main(ONE_IDEA, DisagreeingFake().transport) == 0
    fields, body = header.load(report(home))
    assert fields["flag"] == "families_disagree"
    assert "> **Families disagree.**" in body and "example.com" in body
    assert overlong_quote_lines(body) == [], "every quote line fits inside glow's quote bar"


def as_p4_era(home: Path, run_id: str) -> None:
    """Make `run_id` look as a Poll started before Reports: no Report model in its params."""
    db(home).execute(
        "UPDATE runs SET params = json_remove(params, '$.report_model') WHERE id = ?", (run_id,)
    )


@pytest.mark.parametrize("stop", ["paused", "refused"])
def test_a_poll_stopped_before_reports_resumes_with_the_default_report_model(
    home: Path, stop: str
) -> None:
    if stop == "paused":
        assert cli.main(ONE_IDEA, NumbersFake(dies_after=10).transport) == cli.EXIT_PAUSED
        resume = ["resume", only_run(home)]
    else:
        (home / "config.toml").write_text("[allowances]\nollama-cloud = 0.000001\n")
        assert cli.main(ONE_IDEA, NumbersFake().transport) == cli.EXIT_REFUSED
        resume = ["resume", only_run(home), "--allow-over"]
    as_p4_era(home, only_run(home))
    assert cli.main(resume, NumbersFake().transport) == 0
    fields, _ = header.load(report(home))
    assert fields["report_model"] == "ollama-cloud:deepseek-v4-pro"
    assert runs.load(db(home), only_run(home)).state == runs.RunState.DONE


def test_report_gives_a_finished_poll_from_before_reports_the_default_report_model(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    run_id = only_run(home)
    db(home).execute("DELETE FROM calls WHERE item = 'report'")
    as_p4_era(home, run_id)
    (home / "reports" / f"{run_id}.md").unlink()
    assert cli.main(["report", run_id]) == 0
    fields, _ = header.load(report(home))
    assert fields["report_model"] == "ollama-cloud:deepseek-v4-pro"
    assert runs.load(db(home), run_id).params["report_model"] == fields["report_model"]


@pytest.mark.parametrize("blocked", ["a file", "read-only"])
def test_a_report_that_cannot_be_written_leaves_the_poll_done_and_says_how_to_retry(
    home: Path, capsys: pytest.CaptureFixture[str], blocked: str
) -> None:
    reports = home / "reports"
    if blocked == "a file":
        reports.write_text("")
    else:
        reports.mkdir()
        reports.chmod(0o500)
    try:
        assert cli.main(ONE_IDEA, NumbersFake().transport) == 2
    finally:
        if reports.is_dir():
            reports.chmod(0o700)
    run_id = only_run(home)
    assert runs.load(db(home), run_id).state == runs.RunState.DONE
    err = capsys.readouterr().err
    assert err.startswith("polloi: ") and err.count("\n") == 1
    assert str(reports / f"{run_id}.md") in err and f"polloi report {run_id}" in err
    if reports.is_file():
        reports.unlink()
    assert cli.main(["report", run_id]) == 0
    assert report(home).startswith("---\n")


HOSTILE = (
    "---\n# Injected heading\nkind: hacked\n<script>alert(1)</script><details>x</details>\n"
    "```\nunclosed fence\n> starts with quote\n---"
)
EXPERT_TEXT = "Fine.\n\n```python\nprint('never closed')\n\n# Not a heading\n---\nkind: injected"


class HostileFake(NumbersFake):
    """Voices, Expert answers, and Estimate views written as Markdown that would take over the
    Report around it."""

    def reply(self, ask: str) -> Any:
        answer = super().reply(ask)
        if "reason" in answer:
            answer["reason"] = HOSTILE
        if "minority_views" in answer:
            answer["minority_views"] = ["---\n# View heading\n> quoted view"]
        if "would_change" in answer and "answer" in answer:
            answer |= {"answer": EXPERT_TEXT, "would_change": EXPERT_TEXT}
        return answer


def hostile_prose(data: dict[str, Any]) -> dict[str, Any]:
    return {
        **report_reply(data),
        "summary": "Reasons:\n```\n\n---\n# Injected heading\n<details><summary>x</summary></details>",
        "themes": [{**t, "theme": "Title\n## Fake section"} for t in report_reply(data)["themes"]],
        "would_change": ["- nested\n# heading"],
    }


def block_lines(body: str, pattern: str) -> list[str]:
    """Lines that open `pattern` as a block, at the top level or inside a quote. The family
    table's code block counts by its fences alone."""
    outside = re.sub(r"^(`{3,})text\n.*?^\1$", r"\1text\n\1", body, flags=re.M | re.S)
    return re.findall(rf"^(?:> ?)*(?:{pattern}).*$", outside, re.M)


def test_voices_and_report_model_prose_cannot_change_the_report_structure(home: Path) -> None:
    assert cli.main([*ONE_IDEA, "--size", "6"], HostileFake(report=hostile_prose).transport) == 0
    _, body = header.load(report(home))
    assert block_lines(body, "#") == [
        f"# {QUESTION}",
        "## What Personas say",
        *(f"### {o}" for o in OPTIONS),
        "## What would change minds",
        "## By model family",
    ]
    assert block_lines(body, "```|~~~") == ["```text", "```"]
    assert block_lines(body, r" {0,3}(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$") == []
    assert not re.search(r"<(script|details)", body)
    hostile = body.count("unclosed fence")
    assert hostile and len(re.findall(r"^> _.+ · \S+_$", body, re.M)) == hostile


def test_an_expert_answer_stays_word_for_word_inside_its_own_section(
    home: Path, tmp_path: Path
) -> None:
    expert_panel(tmp_path)
    args = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
    assert cli.main(args, HostileFake().transport) == 0
    _, body = header.load(report(home))
    assert block_lines(body, "#|```|~~~|-{3,}") == [
        f"# {QUESTION}",
        "## P1 · pat (simulated) · Somewhat favourable",
    ]
    assert "print('never closed')" in body and "kind: injected" in body
    assert re.search(r"^_pat skill version sha256:\w+ · ollama-cloud:\S+_$", body, re.M)


def test_a_question_or_option_with_a_newline_stays_on_one_heading_line(
    home: Path, tmp_path: Path
) -> None:
    seed = tmp_path / "seed.md"
    seed.write_text('---\nquestion: "Is it too fast?\\n# Second line"\n---\n\nThe town.\n')
    option = "Too fast\n# injected"

    class TwoOptions(PollFake):
        def reply(self, ask: str) -> dict[str, Any]:
            if '"split"' in ask:
                return {"split": {option: 60, "About right": 40}}
            if '"choice"' in ask:
                return {"choice": option, "reason": "It is."}
            return super().reply(ask)

    args = ["poll", "--panel", "c1", "--seed-file", str(seed), "--options", f"{option}|About right"]
    assert cli.main([*args, "--size", "3"], TwoOptions().transport) == 0
    _, body = header.load(report(home))
    assert block_lines(body, "#") == [
        "# Is it too fast? # Second line",
        "## What Personas say",
        "### Too fast # injected",
        "### About right",
        "## What would change minds",
        "## By model family",
    ]
    assert "**Too fast # injected 60% · About right 40%**" in body
