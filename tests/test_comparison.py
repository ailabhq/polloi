import json
import re
from pathlib import Path

import pytest
from test_poll import AUDIENCE
from test_poll_report import (
    AB,
    MAIN_STREET,
    OPTIONS,
    POLL,
    NumbersFake,
    db,
    poll_seed,
    real_sleep,
    two_expert_panel,
)

from polloi import cli, panels, poll, runs
from polloi.panels.cards import ExpertDocs
from polloi.panels.persona import card_of
from polloi.report import header

EXPERTS = ["poll", "--panel", "ex", "--seed-file", str(MAIN_STREET)]
WITH_OPTIONS = ["--options", "|".join(OPTIONS)]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    monkeypatch.setattr("polloi.create.secrets.randbelow", poll_seed)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    two_expert_panel(tmp_path)
    return tmp_path / "home"


def polled(home: Path, args: list[str], fake: NumbersFake | None = None) -> str:
    """The id of the finished Poll `args` start."""
    before = {r for (r,) in db(home).execute("SELECT id FROM runs")}
    assert cli.main([*args, "--size", "12"], (fake or NumbersFake()).transport) == 0
    (made,) = {r for (r,) in db(home).execute("SELECT id FROM runs")} - before
    return made


def experts_and_public(home: Path, fake: NumbersFake | None = None) -> tuple[str, str]:
    experts = polled(home, [*EXPERTS, *WITH_OPTIONS], fake)
    return experts, polled(home, [*POLL, *WITH_OPTIONS], fake)


def compared(home: Path, first: str, second: str) -> str:
    assert cli.main(["compare", first, second]) == 0
    experts, public = sorted((first, second), key=lambda r: not is_experts(home, r))
    return (home / "reports" / f"{experts}-vs-{public}.md").read_text()


def is_experts(home: Path, run_id: str) -> bool:
    return runs.load(db(home), run_id).params["panel"] == "ex"


def section(body: str, heading: str) -> str:
    """The lines under `heading` up to the next heading of the same or a higher level."""
    level = len(heading.split(" ", 1)[0])
    after = body.split(f"\n{heading}\n", 1)[1]
    return re.split(rf"^#{{1,{level}}} ", after, maxsplit=1, flags=re.M)[0]


def picks(home: Path, run_id: str, kind: str) -> dict[int, str]:
    rows = db(home).execute(
        "SELECT persona, answer FROM asks WHERE run_id = ? AND kind = ? AND status = 'ok'",
        (run_id, kind),
    )
    return {persona: json.loads(answer)["stance"] for persona, answer in rows}


def expert_name(home: Path, persona: int) -> str:
    docs = card_of(panels.load(db(home), "ex"), persona).material
    assert isinstance(docs, ExpertDocs)
    return docs.name


def refused(home: Path, first: str, second: str, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert cli.main(["compare", first, second]) == 2
    return capsys.readouterr().err


def test_each_expert_sits_with_their_answer_under_the_option_they_picked(home: Path) -> None:
    experts, public = experts_and_public(home)
    body = header.load(compared(home, experts, public))[1]
    spec = poll.Poll.from_params(runs.load(db(home), public).params)
    result = poll.result(spec, poll.load_asks(db(home), public))
    assert isinstance(result, poll.SplitResult) and result.split is not None
    picked = picks(home, experts, "expert")
    assert len(picked) == 2 and set(picked.values()) == {"About right"}
    names = ", ".join(expert_name(home, p) for p in sorted(picked))
    assert f"| About right | {poll._percent(result.split['About right'])} | {names} |" in body
    too_fast = poll._percent(result.split["Too fast"])
    assert f"| Too fast | {too_fast} | — |" in body
    chosen = section(section(body, "## About right"), "### Experts")
    for persona in picked:
        expert = section(chosen, f"#### P{persona} · {expert_name(home, persona)} (simulated)")
        assert expert.startswith("\nShip it.\n\n**Would change:** Data.\n")
    assert "_No Expert picked this._" in section(body, "## Too fast")


def test_each_public_voice_sits_under_the_option_it_chose(home: Path) -> None:
    experts, public = experts_and_public(home)
    body = header.load(compared(home, experts, public))[1]
    chose = picks(home, public, "voice")
    quoted = 0
    for option in OPTIONS:
        voices = section(section(body, f"## {option}"), "### The public's Voices")
        for persona in re.findall(r"^> _P(\d+) · ", voices, re.M):
            assert chose[int(persona)] == option
            quoted += 1
    assert quoted


def test_the_order_of_the_two_runs_does_not_change_the_report(home: Path) -> None:
    experts, public = experts_and_public(home)
    assert compared(home, experts, public) == compared(home, public, experts)


def seed(tmp_path: Path, question: str | None, extra: str) -> Path:
    text = MAIN_STREET.read_text()
    if question is not None:
        text = re.sub(r"^question: .*$", f"question: {question}", text, count=1, flags=re.M)
    path = tmp_path / "seed.md"
    path.write_text(text + extra)
    return path


@pytest.mark.parametrize(
    ("question", "extra", "asks", "says"),
    [
        (
            "Is the plan fair?",
            "",
            WITH_OPTIONS,
            'ask different questions: "Is the council moving on the Main Street plan too fast,'
            ' about right, or not fast enough?" and "Is the plan fair?"',
        ),
        (None, "\nOne more line.\n", WITH_OPTIONS, "have different Seed texts"),
        (
            None,
            "",
            ["--options", "Too fast|About right|Way too slow"],
            'have different options: only run {experts} has "Not fast enough";'
            ' only run {public} has "Way too slow"',
        ),
        (None, "", AB[5:], "run {public} is not a Reaction test; only Reaction tests are compared"),
    ],
)
def test_compare_refuses_two_polls_that_did_not_ask_the_same_thing(
    home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    question: str | None,
    extra: str,
    asks: list[str],
    says: str,
) -> None:
    experts = polled(home, [*EXPERTS, *WITH_OPTIONS])
    public_seed = seed(tmp_path, question, extra)
    other = polled(home, ["poll", "--panel", "c1", "--seed-file", str(public_seed), *asks])
    assert says.format(experts=experts, public=other) in refused(home, experts, other, capsys)
    assert not (home / "reports" / f"{experts}-vs-{other}.md").exists()


def test_compare_refuses_two_audience_polls(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first, second = polled(home, [*POLL, *WITH_OPTIONS]), polled(home, [*POLL, *WITH_OPTIONS])
    assert f"neither run {first} nor run {second} is on an Experts Panel" in refused(
        home, first, second, capsys
    )


def test_compare_refuses_an_experts_poll_whose_pick_is_not_an_option(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experts, public = experts_and_public(home)
    conn = db(home)
    conn.execute(
        "UPDATE asks SET answer = json_set(answer, '$.stance', 'Somewhat favourable')"
        " WHERE run_id = ? AND kind = 'expert'",
        (experts,),
    )
    conn.commit()
    err = refused(home, public, experts, capsys)
    assert f"in run {experts}, " in err
    assert 'picked "Somewhat favourable", which is not one of the options' in err
    assert "poll the Experts again" in err


def test_compare_refuses_a_run_that_does_not_exist(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experts = polled(home, [*EXPERTS, *WITH_OPTIONS])
    assert "polloi: no run nope" in refused(home, experts, "nope", capsys)
