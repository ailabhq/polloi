"""The law report-model-gets-no-panel-numbers in LAWS.md: the Report model never receives a
figure the run computed. Every Report-model prompt of a Poll and of a Simulation is read as
sent, retries and second summaries included."""

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from test_diffusion_report import AUDIENCE, SIMULATE, DiffusionFake, db
from test_poll_report import (
    AB,
    COUNTED,
    FORECAST_POLL,
    KEPT,
    MAIN_STREET,
    ONE_IDEA,
    OPTIONS,
    NumbersFake,
    flags,
    poll_seed,
    real_sleep,
    report,
    report_reply,
    statuses,
    two_expert_panel,
)

from polloi import cli
from polloi.report import header
from polloi.report.report_model import DIFFUSION_RULES, RULES

SPLIT = {"Too fast": 23, "About right": 36, "Not fast enough": 41}
PROBABILITY = 43
LIFT = 29
PER_FAMILY = 5
MODELS = [
    "--models",
    *("ollama-cloud:gemma4", "ollama-cloud:gpt-oss:20b"),
    *("ollama-cloud:deepseek-v4.1-flash", "ollama-cloud:mimo-v2.6-flash"),
]
"""Four model families of PER_FAMILY Estimates each, so the Report counts 20 Estimates, 4
families, and 5 of 5 valid, numbers no Poll prompt holds otherwise."""
FORUM = [*SIMULATE[:5], "--replicates", "7", "--rounds", "6", "--personas", "27"]
"""27 Personas and 7 Replicates, numbers no forum prompt holds otherwise: its rounds run 1 to 6."""
COUNT = re.compile(
    r"(\d+) of (\d+)|× (\d+)|(?<![^\W_]|[.,\-−+])(\d+)\s+(?:[\w-]+\s+)?(?:Estimates?|Replicates?"
    r"|Personas?|model famil(?:y|ies)|Voices?|Experts?|Report-model lines?|themes?|points?)\b"
)
Handle = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    monkeypatch.setattr("polloi.create.secrets.randbelow", poll_seed)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


class Distinct(NumbersFake):
    """NumbersFake with figures no Seed or Voice holds, which each Estimate also restates in
    its own words."""

    def reply(self, ask: str) -> Any:
        answer = super().reply(ask)
        if "split" in answer:
            answer["split"] = SPLIT
            answer["minority_views"] = [
                "Not fast enough takes 41% and too fast only 23%.",
                *answer["minority_views"],
            ]
        if "yes_percent" in answer:
            answer["yes_percent"] = PROBABILITY
            for case in ("case_for_yes", "case_for_no"):
                answer[case] = f"I put it at {PROBABILITY}%. {answer[case]}"
        if "lift_percent" in answer:
            answer["lift_percent"] = LIFT
            answer["reasoning"] = f"It lifts replies by {LIFT}%. {answer['reasoning']}"
        if "chances" in answer:
            answer["chances"] = SPLIT
            answer["reasoning"] = f"Not fast enough takes 41%. {answer['reasoning']}"
        return answer


def recorded(handle: Handle, sent: list[list[dict[str, str]]]) -> httpx2.MockTransport:
    """`handle` as a transport that keeps the messages of each call to the Report model."""

    def keep(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/show":
            messages = json.loads(request.content)["messages"]
            if messages[0]["content"] in (RULES, DIFFUSION_RULES):
                sent.append(messages)
        return handle(request)

    return httpx2.MockTransport(keep)


def run_data(messages: list[dict[str, str]]) -> Any:
    return json.loads(messages[1]["content"].split("\nRun data:\n", 1)[1])


def walk(data: Any, key: str | None = None) -> Iterator[tuple[str | None, Any]]:
    """Every key and every number, boolean included, in `data`, with the key it sits under."""
    match data:
        case dict():
            for k, v in cast(dict[str, Any], data).items():
                yield k, None
                yield from walk(v, k)
        case list():
            for v in cast(list[Any], data):
                yield from walk(v, key)
        case bool() | int() | float():
            yield key, data
        case _:
            pass


def figures(body: str) -> set[str]:
    """Each percentage and decimal the Report prints outside a quote, without its sign."""
    lines = [line for line in body.splitlines() if not line.startswith(">")]
    return {
        f.lstrip("+-−")
        for line in lines
        for f in re.findall(r"[+\-−]?\d+(?:\.\d+)?%|[+\-−]?\d+\.\d+", line)
    }


def counts(body: str) -> set[str]:
    """Each whole number the Report prints outside a quote as a count: either side of "N of M",
    the Replicates after "×", or a number of Estimates, Replicates, Personas, families, Voices,
    Experts, or lines."""
    lines = [line for line in body.splitlines() if not line.startswith(">")]
    return {n for line in lines for m in COUNT.finditer(line) for n in m.groups() if n}


def assert_unsent(found: set[str], sent: list[list[dict[str, str]]]) -> None:
    prompts = "\n".join(m["content"] for messages in sent for m in messages)
    leaked = [f for f in found if re.search(rf"(?<![\w.]){re.escape(f)}(?![\d%])", prompts)]
    assert not leaked


def assert_uncounted(found: set[str], sent: list[list[dict[str, str]]]) -> None:
    """No count in `found` is a whole number in any prompt; a post id's "R3-57" holds none."""
    prompts = "\n".join(m["content"] for messages in sent for m in messages)
    whole = [rf"(?<![\w\-−+])(?<!\d[.,]){n}(?![\w%])(?![.,]\d)" for n in found]
    assert [n for n, w in zip(found, whole, strict=True) if re.search(w, prompts)] == []


@pytest.mark.parametrize(
    ("question", "shown", "counted"),
    [
        (ONE_IDEA, {"41%", "36%", "23%"}, {"5", "20", "4"}),
        (AB, {f"{LIFT}%"}, {"5", "20", "4"}),
        ([*FORECAST_POLL, "--voices"], {f"{PROBABILITY}%"}, {"5", "20", "4"}),
        (
            [*FORECAST_POLL, "--options", "|".join(SPLIT), "--voices"],
            {"41%", "36%", "23%"},
            {"5", "20", "4"},
        ),
    ],
)
def test_a_polls_report_model_gets_no_label_list_and_no_figure_the_poll_computed(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    question: list[str],
    shown: set[str],
    counted: set[str],
) -> None:
    """The run data holds no number and no boolean at all, and no prompt holds a figure or a
    count the Report prints."""
    monkeypatch.setattr("polloi.poll.ESTIMATES_PER_FAMILY", PER_FAMILY)
    sent: list[list[dict[str, str]]] = []
    fake = Distinct(
        report=lambda d: {**report_reply(d), "summary": COUNTED},
        judge=flags(COUNTED),
        again=lambda _ask: {"summary": KEPT},
    )
    assert cli.main([*question, *MODELS], recorded(fake.handle, sent)) == 0
    assert [item for item, _ in statuses(home)] == [
        "report",
        "judge",
        "report:again",
        "judge:again",
    ]
    assert len(sent) == 2
    for messages in sent:
        data = run_data(messages)
        assert data["voices"] and data["views"]
        assert [(k, v) for k, v in walk(data) if k == "labels" or v is not None] == []
    body = header.load(report(home))[1]
    printed, numbered = figures(body), counts(body)
    assert shown <= printed and counted == numbered
    assert_unsent(printed, sent)
    assert_uncounted(numbered, sent)


def test_an_experts_polls_report_model_reads_each_answer_and_never_the_pick(
    home: Path, tmp_path: Path
) -> None:
    two_expert_panel(tmp_path)
    sent: list[list[dict[str, str]]] = []
    fake = NumbersFake(report=lambda _d: {"agree": ["They want the work done."], "split": []})
    args = [
        "poll",
        "--panel",
        "ex",
        "--seed-file",
        str(MAIN_STREET),
        "--options",
        "|".join(OPTIONS),
    ]
    assert cli.main(args, recorded(fake.handle, sent)) == 0
    picks = {r[0] for r in db(home).execute("SELECT json_extract(answer, '$.stance') FROM asks")}
    assert picks and picks <= set(OPTIONS)
    (messages,) = sent
    answers = run_data(messages)["answers"]
    assert len(answers) == 2
    assert all(set(a) == {"name", "answer", "would_change"} for a in answers)
    said = json.dumps(answers).casefold()
    assert not [o for o in OPTIONS if o.casefold() in said]


def test_compare_calls_no_model_and_no_prompt_holds_its_figures(home: Path, tmp_path: Path) -> None:
    two_expert_panel(tmp_path)
    sent: list[list[dict[str, str]]] = []
    experts_fake = NumbersFake(
        report=lambda _d: {"agree": ["They want the work done."], "split": []}
    )
    experts_poll = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET), "--options"]
    assert cli.main([*experts_poll, "|".join(OPTIONS)], recorded(experts_fake.handle, sent)) == 0
    assert cli.main([*ONE_IDEA, *MODELS], recorded(Distinct().handle, sent)) == 0
    experts, public = (r for (r,) in db(home).execute("SELECT id FROM runs ORDER BY rowid"))

    def no_call(request: httpx2.Request) -> httpx2.Response:
        pytest.fail(f"polloi compare sent {request.url}")

    made = db(home).execute("SELECT count(*) FROM runs").fetchone()[0]
    assert cli.main(["compare", experts, public], httpx2.MockTransport(no_call)) == 0
    assert db(home).execute("SELECT count(*) FROM runs").fetchone()[0] == made
    body = header.load((home / "reports" / f"{experts}-vs-{public}.md").read_text())[1]
    printed = figures(body)
    assert {"41%", "36%", "23%"} <= printed
    assert len(sent) == 2
    assert_unsent(printed, sent)


def test_a_simulations_report_model_gets_no_label_list_and_no_figure_the_run_computed(
    home: Path,
) -> None:
    """A post's or an Event's round is the forum's clock, set by the Simulation's spec, and is
    the only number the Report model reads; no boolean is sent, and no prompt holds a figure or
    a count the Report prints."""
    sent: list[list[dict[str, str]]] = []
    assert cli.main(FORUM, recorded(DiffusionFake(split=True, flags=()).handle, sent)) == 0
    assert len(sent) == 1
    data = run_data(sent[0])
    assert data["posts"] and data["events"]
    numbers = [(k, v) for k, v in walk(data) if v is not None]
    assert [k for k, _ in walk(data) if k == "labels"] == []
    assert {k for k, _ in numbers} == {"round"}
    assert all(type(v) is int for _, v in numbers)
    (run_id,) = db(home).execute("SELECT id FROM runs").fetchone()
    body = header.load((home / "reports" / f"{run_id}.md").read_text())[1]
    printed, numbered = figures(body), counts(body)
    assert printed and numbered == {"27", "7"}
    assert_unsent(printed, sent)
    assert_uncounted(numbered, sent)
