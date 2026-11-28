"""A run's page shows its whole Report in order, each chart in place of the text it draws with
that text folded under "as text", and Persona text escaped."""

import json
import re
import shutil
import sqlite3
from asyncio import sleep as real_sleep
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx2
import pytest
from markdown_it import MarkdownIt
from test_charts import VariedFake
from test_diffusion_report import BROOKFIELD, SIMULATE, DiffusionFake, as_stored_before_reports
from test_poll import AUDIENCE, MAIN_STREET, PollFake
from test_poll_report import AB, FORECAST_POLL, ONE_IDEA, as_p4_era
from test_ui_guard import HOSTS, fetch

from polloi import cli, runs
from polloi.report import diffusion_report, header, poll_report
from polloi.report.charts import Follows, Replaces, Top
from polloi.sim import readout
from polloi.store import open_db
from polloi.ui import app

PORT = 8642
SCRIPT = "<script>alert(1)</script> and <img src=x onerror=alert(1)>"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    args = ["panel", "draw", "c1", "--audience", str(AUDIENCE), "--size", "60", "--seed", "7"]
    assert cli.main(args) == 0
    return tmp_path / "home"


VOID = {"br", "hr", "img", "input", "link", "meta", "col", "area", "wbr"}


class Shown(HTMLParser):
    """What a page shows: the Report's text in order, each piece marked by whether it sits in a
    closed disclosure, the text of the whole page, each chart's spec, and each link."""

    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.open: list[tuple[str, dict[str, str | None]]] = []
        self.report: list[tuple[str, bool]] = []
        self.text: list[str] = []
        self.charts: list[dict[str, Any]] = []
        self.links: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if "data-spec" in a:
            self.charts.append(json.loads(a["data-spec"] or ""))
        if tag == "a" and a.get("href"):
            self.links.append(a["href"] or "")
        if tag not in VOID:
            self.open.append((tag, a))

    def handle_endtag(self, tag: str) -> None:
        while self.open and self.open.pop()[0] != tag:
            pass

    def handle_data(self, data: str) -> None:
        self.text.append(data)
        tags = [t for t, _ in self.open]
        if "article" in tags and "summary" not in tags:
            folded = any(t == "details" and "open" not in a for t, a in self.open)
            self.report.append((data, folded))

    def body(self, folded: bool | None = None) -> str:
        return words("".join(t for t, f in self.report if folded is None or f == folded))

    def page(self) -> str:
        return words("".join(self.text))


def words(text: str) -> str:
    return " ".join(text.split())


def markdown_text(lines: list[str] | tuple[str, ...]) -> str:
    html = MarkdownIt("commonmark", {"html": False}).enable("table").render("\n".join(lines))
    return Shown(f"<article>{html}</article>").body()


def page(home: Path, path: str) -> httpx2.Response:
    response = fetch(app.create(home, PORT), "GET", path, {"host": HOSTS["own"]})
    assert response.status_code == 200
    return response


def only_run(home: Path, kind: str) -> tuple[sqlite3.Connection, runs.Run]:
    db = open_db(home)
    (run_id,) = db.execute("SELECT id FROM runs WHERE kind = ?", (kind,)).fetchone()
    return db, runs.load(db, run_id)


FIXTURES = {
    "one idea": (ONE_IDEA, VariedFake, "poll"),
    "A/B": (AB, VariedFake, "poll"),
    "Forecast": (
        [*FORECAST_POLL, "--reference", "0.42", "--reference-source", "Kalshi"],
        VariedFake,
        "poll",
    ),
    "Simulation": (SIMULATE, DiffusionFake, "simulation"),
}
REPORTS = {"poll": poll_report, "simulation": diffusion_report}


@pytest.mark.parametrize("fixture", FIXTURES)
def test_each_chart_stands_in_its_place_with_its_text_folded_and_no_report_text_lost(
    home: Path, fixture: str
) -> None:
    args, fake, kind = FIXTURES[fixture]
    assert cli.main(args, fake().transport) == 0
    db, run = only_run(home, kind)
    module = REPORTS[kind]
    _, body = header.load(module.render(db, run))
    charts = module.charts(db, run)
    shown = Shown(page(home, f"/runs/{run.id}").text)

    assert shown.body() == markdown_text(body.split("\n"))
    assert len(shown.charts) == len(charts)
    folded, visible = shown.body(folded=True), shown.body(folded=False)
    for chart in charts:
        text = markdown_text(chart.attach.lines)
        match chart.attach:
            case Replaces() | Top() if text:
                assert text in folded and text not in visible, (chart.kind, text)
            case Follows():
                assert text in visible, (chart.kind, text)
            case _:
                pass
    assert any(isinstance(c.attach, Replaces) for c in charts)


class ScriptVoice(PollFake):
    def reply(self, ask: str) -> dict[str, Any]:
        answer = super().reply(ask)
        if "reason" in answer:
            answer["reason"] = SCRIPT
        return answer


def test_html_in_a_voice_quote_or_the_seed_shows_as_text(home: Path) -> None:
    seed = home.parent / "seed.md"
    seed.write_text(MAIN_STREET.read_text(encoding="utf-8") + f"\n{SCRIPT}\n")
    args = [str(seed) if a == str(MAIN_STREET) else a for a in ONE_IDEA]
    assert cli.main(args, ScriptVoice().transport) == 0
    _, run = only_run(home, "poll")
    response = page(home, f"/runs/{run.id}")
    shown = Shown(response.text)
    assert SCRIPT in shown.body()
    assert shown.page().count(SCRIPT) > shown.body().count(SCRIPT)
    assert "<script>alert" not in response.text
    assert "<img src=x" not in response.text


def test_a_simulation_without_a_report_shows_its_curve_its_readout_and_how_to_write_one(
    home: Path,
) -> None:
    assert cli.main(SIMULATE, DiffusionFake().transport) == 0
    _, run = only_run(home, "simulation")
    as_stored_before_reports(home, run.id)
    db, run = only_run(home, "simulation")
    response = page(home, f"/runs/{run.id}")
    shown = Shown(response.text)
    tops = [c for c in diffusion_report.charts(db, run) if isinstance(c.attach, Top)]
    assert len(shown.charts) == len(tops) == 1
    for line in readout.lines(readout.load(db, run)):
        assert words(line) in shown.page()
    note = re.search(r'<p class="noreport">(.*?)</p>', response.text, re.S)
    assert note and f"polloi report {run.id}" in note.group(1)


def seeded_poll(home: Path) -> tuple[runs.Run, Path]:
    """A done Poll whose run names its Seed file in $POLLOI_HOME/seeds/."""
    assert cli.main(ONE_IDEA, VariedFake().transport) == 0
    db, run = only_run(home, "poll")
    (home / "seeds").mkdir(exist_ok=True)
    seed = home / "seeds" / MAIN_STREET.name
    shutil.copy(MAIN_STREET, seed)
    db.execute(
        "UPDATE runs SET params = json_set(params, '$.seed_file', ?) WHERE id = ?",
        (seed.name, run.id),
    )
    db.commit()
    return runs.load(db, run.id), seed


def test_seed_as_run_keeps_the_runs_text_and_flags_a_file_edited_since(home: Path) -> None:
    run, seed = seeded_poll(home)
    situation = words(run.params["situation"])

    before = Shown(page(home, f"/runs/{run.id}").text).page()
    assert str(seed) in before
    assert situation in before and "edited since" not in before

    seed.write_text(seed.read_text(encoding="utf-8").replace("Main Street", "High Street"))
    after = Shown(page(home, f"/runs/{run.id}").text).page()
    assert situation in after and "edited since" in after


def test_every_link_on_a_run_page_opens(home: Path) -> None:
    run, _ = seeded_poll(home)
    links = [link for link in Shown(page(home, f"/runs/{run.id}").text).links if link[0] == "/"]
    assert links
    for link in links:
        response = fetch(app.create(home, PORT), "GET", link, {"host": HOSTS["own"]})
        assert response.status_code == 200, link


def test_every_link_on_the_seed_and_audience_pages_opens(home: Path) -> None:
    _, seed = seeded_poll(home)
    examples = Path(__file__).parent.parent / "examples"
    shutil.copytree(examples / "seeds", home / "seeds", dirs_exist_ok=True)
    shutil.copytree(examples / "audiences", home / "audiences")
    for path in ("/seeds", "/audiences", f"/seeds/{seed.name}"):
        links = [link for link in Shown(page(home, path).text).links if link[0] == "/"]
        assert links, path
        for link in links:
            response = fetch(app.create(home, PORT), "GET", link, {"host": HOSTS["own"]})
            assert response.status_code == 200, (path, link)


def test_seed_as_run_links_its_file_to_the_files_page(home: Path) -> None:
    run, seed = seeded_poll(home)
    assert f"/seeds/{seed.name}" in Shown(page(home, f"/runs/{run.id}").text).links
    editor = Shown(page(home, f"/seeds/{seed.name}").text).page()
    assert f"seeds/{seed.name}" in editor
    assert words(run.params["situation"]) in editor


@pytest.mark.parametrize(
    ("where", "plain"),
    [("outside seeds/", False), ("in a parent folder", False), ("hidden in seeds/", True)],
)
def test_a_seed_file_the_seeds_page_does_not_open_gets_no_link(
    home: Path, where: str, plain: bool
) -> None:
    run, seed = seeded_poll(home)
    match where:
        case "outside seeds/":
            name = seed.name
            seed.rename(home / name)
        case "in a parent folder":
            name = f"../{seed.name}"
            seed.rename(home / seed.name)
        case _:
            name = f".{seed.name}"
            seed.rename(seed.with_name(name))
    db = open_db(home)
    db.execute(
        "UPDATE runs SET params = json_set(params, '$.seed_file', ?) WHERE id = ?", (name, run.id)
    )
    db.commit()
    shown = Shown(page(home, f"/runs/{run.id}").text)
    assert not [link for link in shown.links if link.startswith("/seeds/")]
    assert (f"Seed as run · {name}" in shown.page()) is plain
    assert words(run.params["situation"]) in shown.page()


@pytest.mark.parametrize("blocked", ["Seed file", "seeds folder", "reports folder", "locks folder"])
def test_a_file_polloi_ui_cannot_read_is_named_on_the_page_instead_of_guessed_at(
    home: Path, blocked: str
) -> None:
    run, seed = seeded_poll(home)
    named = {
        "Seed file": seed,
        "seeds folder": seed,
        "reports folder": home / "reports" / f"{run.id}.md",
        "locks folder": home / "locks" / f"{run.id}.lock",
    }[blocked]
    if blocked == "locks folder":
        named.parent.mkdir(exist_ok=True)
        db = open_db(home)
        db.execute("UPDATE runs SET state = 'paused' WHERE id = ?", (run.id,))
        db.commit()
    target = named if blocked == "Seed file" else named.parent
    target.chmod(0)
    try:
        shown = Shown(page(home, f"/runs/{run.id}").text).page()
    finally:
        target.chmod(0o700)
    assert f"cannot read {named}" in shown
    assert "edited since" not in shown
    assert words(run.params["situation"]) in shown


REPORT_CASES = {
    **{state.value: (False, False) for state in runs.RunState if state != runs.RunState.DONE},
    "Poll from before Reports": (False, True),
    "done Poll": (True, True),
    "Simulation from before Reports": (True, True),
}
# (the strip offers `polloi report`, `polloi report` writes the file). A Poll from before Reports has
# no Report-model answer to write one from, so nothing advises `polloi report`, though it takes
# today's Report model and writes the Report without prose.


@pytest.mark.parametrize("case", REPORT_CASES)
def test_the_strip_offers_polloi_report_only_when_polloi_report_writes_the_file(
    home: Path, case: str
) -> None:
    if case == "Simulation from before Reports":
        assert cli.main(SIMULATE, DiffusionFake().transport) == 0
        _, run = only_run(home, "simulation")
        as_stored_before_reports(home, run.id)
        fake = DiffusionFake()
    else:
        assert cli.main(ONE_IDEA, VariedFake().transport) == 0
        db, run = only_run(home, "poll")
        (home / "reports" / f"{run.id}.md").unlink()
        if case == "Poll from before Reports":
            as_p4_era(home, run.id)
        elif case != "done Poll":
            db.execute("UPDATE runs SET state = ? WHERE id = ?", (case, run.id))
            db.commit()
        fake = VariedFake()
    offered = f"polloi report {run.id}" in Shown(page(home, f"/runs/{run.id}").text).page()
    writes = cli.main(["report", run.id], fake.transport) == 0
    assert writes == (home / "reports" / f"{run.id}.md").is_file()
    assert (offered, writes) == REPORT_CASES[case]


SEPARATED = "Traffic\u2028study\u2029today"


def test_an_event_label_with_a_line_separator_reads_with_spaces_in_its_charts(home: Path) -> None:
    seed = home.parent / BROOKFIELD.name
    seed.write_text(
        BROOKFIELD.read_text(encoding="utf-8").replace(
            "label: Traffic study", 'label: "Traffic\\u2028study\\u2029today"'
        ),
        encoding="utf-8",
    )
    args = [str(seed) if a == str(BROOKFIELD) else a for a in SIMULATE]
    assert cli.main(args, DiffusionFake().transport) == 0
    _, run = only_run(home, "simulation")
    assert run.params["events"][0]["label"] == SEPARATED
    shown = Shown(page(home, f"/runs/{run.id}").text)
    specs = [json.dumps(c, ensure_ascii=False) for c in shown.charts]
    assert sum("Traffic study today" in s for s in specs) >= 2
    assert not [s for s in specs if "\u2028" in s or "\u2029" in s]
    assert SEPARATED in "".join(shown.text)


def test_a_run_whose_report_file_is_gone_points_to_polloi_report_and_still_shows_it(
    home: Path,
) -> None:
    assert cli.main(ONE_IDEA, VariedFake().transport) == 0
    db, run = only_run(home, "poll")
    report = home / "reports" / f"{run.id}.md"
    assert str(report) in Shown(page(home, f"/runs/{run.id}").text).page()
    report.unlink()
    shown = Shown(page(home, f"/runs/{run.id}").text)
    assert f"no file at {report}; polloi report {run.id} writes it" in shown.page()
    _, body = header.load(poll_report.render(db, run))
    assert shown.body() == markdown_text(body.split("\n"))


def test_the_run_list_links_each_run_to_its_page(home: Path) -> None:
    assert cli.main(ONE_IDEA, VariedFake().transport) == 0
    _, run = only_run(home, "poll")
    assert f'href="/runs/{run.id}"' in page(home, "/").text
    assert (
        fetch(app.create(home, PORT), "GET", "/runs/nope", {"host": HOSTS["own"]}).status_code
        == 404
    )
