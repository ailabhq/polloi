"""The run, draw, and draft forms plan a run or draw a Panel, show each refusal under its field
and in a linked summary, and reopen filled in after Discard and edit."""

import asyncio
import errno
import html
import os
import re
import shlex
import shutil
import sqlite3
import threading
import urllib.parse
from asyncio import sleep as real_sleep
from contextlib import closing
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path

import httpx2
import pytest
from fixtures.seed_forecasts import GEMMA, add
from test_anchors import ANCHOR, BAD
from test_forecast import SentFake
from test_manifold import CLOSES, OPEN, LinkedFake
from test_next_step import held_by_another_process
from test_ui_guard import HOSTS, OWN, PORT

from polloi import cli, forecast, panels, runs, store
from polloi.anchors import parse_anchors
from polloi.poll import AB, Forecast, OneIdea, Poll
from polloi.store import open_db
from polloi.ui import app

EXAMPLES = Path(__file__).parent.parent / "examples"
AUDIENCE = EXAMPLES / "audiences" / "cycling-commuters.md"
SAME_ORIGIN = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
Sent = list[tuple[str, str]]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Panel `ten` of 10 Personas, the example Seeds and one that doesn't parse, and an Ollama
    endpoint nothing listens on, so a Start panel's token count makes no call."""

    async def no_backoff(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("polloi.engines.asyncio.sleep", no_backoff)
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    draw = ["panel", "draw", "ten", "--audience", str(AUDIENCE), "--size", "10", "--seed", "7"]
    assert cli.main(draw) == 0
    shutil.copytree(EXAMPLES / "seeds", tmp_path / "seeds")
    (tmp_path / "seeds" / "broken.md").write_text("---\nquestion: [oops\n---\nText.\n")
    (tmp_path / "config.toml").write_text(
        '[engines.ollama-cloud]\nbase_url = "http://127.0.0.1:9/v1"\n'
        '[allowances]\n"ollama-cloud" = 0.0\ncash = 0.0\n'
    )
    return tmp_path


class Ui:
    def __init__(self, home: Path, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        self.home = home
        self.app = app.create(home, PORT, transport)

    def request(self, method: str, path: str, form: Sent | None = None) -> httpx2.Response:
        data: dict[str, list[str]] = {}
        for name, value in form or ():
            data.setdefault(name, []).append(value)

        async def go() -> httpx2.Response:
            transport = httpx2.ASGITransport(app=self.app)
            async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
                return await client.request(method, path, headers=SAME_ORIGIN, data=data)

        return asyncio.run(go())

    def plan(self, path: str, form: Sent) -> str:
        """Submits the form and returns the run it planned."""
        response = self.request("POST", path, form)
        assert response.status_code == 303, refusals(response.text)
        found = re.fullmatch(r"/runs/(\w+)", response.headers["location"])
        assert found is not None
        return found[1]

    def run_ids(self) -> list[str]:
        with closing(store.read_only(self.home)) as db:
            return [r.id for r in runs.all_runs(db)]


class Fields(HTMLParser):
    """What a browser submits for the run form on a page, field by field in page order."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: Sent = []
        self.inside = False
        self.select: str | None = None
        self.area: list[str] | None = None
        self.area_name = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "form" and a.get("class") == "run-form":
            self.inside = True
        if not self.inside or "disabled" in a:
            return
        name = a.get("name")
        if tag == "input" and name:
            if a.get("type") not in ("radio", "checkbox") or "checked" in a:
                self.sent.append((name, a.get("value") or ""))
        elif tag == "select":
            self.select = name
        elif tag == "option" and self.select and "selected" in a:
            self.sent.append((self.select, a.get("value") or ""))
        elif tag == "textarea" and name:
            self.area, self.area_name = [], name

    def handle_data(self, data: str) -> None:
        if self.area is not None:
            self.area.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self.inside = False
        elif tag == "select":
            self.select = None
        elif tag == "textarea" and self.area is not None:
            self.sent.append((self.area_name, "".join(self.area)))
            self.area = None


def submitted(page: str) -> Sent:
    parser = Fields()
    parser.feed(page)
    return parser.sent


def filled(sent: Sent) -> Sent:
    return sorted((k, v) for k, v in sent if v)


def refusals(page: str) -> dict[str, list[str]]:
    """The refusal texts shown under each field, by the field's name."""
    shown: dict[str, list[str]] = {}
    for field, body in re.findall(r'data-field="(\w+)"(.*?)(?=data-field="|</form>)', page, re.S):
        texts = re.findall(r'<p class="problem refusal">([^<]*)</p>', body)
        if texts:
            shown[field] = texts
    return shown


def summary(page: str) -> list[str]:
    found = re.search(r'<div class="summary".*?</div>', page, re.S)
    return re.findall(r'<a href="#f-(\w+)">', found[0]) if found else []


def start_panel(page: str) -> str:
    found = re.search(r'<section class="start".*?</section>', page, re.S)
    assert found is not None
    return found[0]


POLL: Sent = [
    ("panel", "ten"),
    ("seed_file", "main-street.md"),
    ("kind", "one-idea"),
    ("options", "Yes\nNo"),
    ("send", "batch"),
    ("models", "ollama-cloud:gemma4"),
    ("forecast_type", "yes-no"),
]


def test_a_reaction_test_plans_no_forecast_from_forecast_fields_filled_in_and_hidden(
    home: Path,
) -> None:
    ui = Ui(home)
    hidden: Sent = [
        ("resolves", "2030-01-01"),
        ("voices", "1"),
        ("reference", "0.4"),
        ("reference_source", "Kalshi"),
        ("reask", "nope"),
        ("variant_a", "A text"),
        ("variant_b", "B text"),
    ]
    run_id = ui.plan("/polls/new", [*POLL, *hidden])
    with closing(store.read_only(home)) as db:
        poll = Poll.from_params(runs.load(db, run_id).params)
        assert forecast.reference(db, run_id) is None
        with pytest.raises(KeyError):
            forecast.question_of(db, run_id)
    assert isinstance(poll.question, OneIdea)
    assert poll.question.options == ("Yes", "No")


def test_three_faults_show_three_refusals_under_their_fields_and_three_summary_links(
    home: Path,
) -> None:
    ui = Ui(home)
    form: Sent = [
        ("panel", "ten"),
        ("seed_file", "main-street-forecast.md"),
        ("kind", "forecast"),
        ("reference", "1.5"),
        ("reference_source", "Kalshi"),
        ("size", "0"),
    ]
    response = ui.request("POST", "/polls/new", form)
    assert response.status_code == 400
    shown = refusals(response.text)
    assert {field: len(texts) for field, texts in shown.items()} == {
        "resolves": 1,
        "reference": 1,
        "size": 1,
    }
    assert summary(response.text) == ["resolves", "reference", "size"]
    assert ui.run_ids() == []


def test_a_refused_form_keeps_what_was_typed(home: Path) -> None:
    ui = Ui(home)
    form: Sent = [*POLL, ("size", "-1")]
    response = ui.request("POST", "/polls/new", form)
    assert list(refusals(response.text)) == ["size"]
    assert filled(submitted(response.text)) == filled(form)


def test_discard_and_edit_deletes_the_planned_run_and_reopens_the_form_with_every_value(
    home: Path,
) -> None:
    ui = Ui(home)
    form: Sent = [
        ("panel", "ten"),
        ("seed_file", "main-street-forecast.md"),
        ("kind", "forecast"),
        ("forecast_type", "yes-no"),
        ("options", "Typed before switching"),
        ("resolves", "2030-01-01"),
        ("voices", "1"),
        ("reference", "0.42"),
        ("reference_source", "Kalshi, 19 Nov"),
        ("size", "7"),
        ("models", "ollama-cloud:gpt-oss:20b"),
        ("models", "ollama-cloud:gemma4"),
        ("models_local", "llama3.2"),
        ("send", "live"),
    ]
    run_id = ui.plan("/polls/new", form)
    page = ui.request("GET", f"/runs/{run_id}").text
    assert f'action="/runs/{run_id}/edit"' in start_panel(page)

    discarded = ui.request("POST", f"/runs/{run_id}/edit")
    assert discarded.status_code == 303
    assert ui.run_ids() == []
    for _reload in range(2):
        reopened = ui.request("GET", discarded.headers["location"])
        assert reopened.status_code == 200
        assert filled(submitted(reopened.text)) == filled(form)


def test_the_start_panel_says_a_small_panel_answers_with_every_persona(home: Path) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", [*POLL, ("size", "30")])
    panel = start_panel(ui.request("GET", f"/runs/{run_id}").text)
    assert "Panel ten has 10 Personas, so 10 answer, not 30." in panel


def test_an_ab_poll_stores_both_texts_and_its_command_names_two_files(home: Path) -> None:
    ui = Ui(home)
    form: Sent = [
        ("panel", "ten"),
        ("seed_file", "main-street.md"),
        ("kind", "ab"),
        ("variant_a", "Close it on weekends."),
        ("variant_b", "Close it every day."),
        ("send", "batch"),
    ]
    run_id = ui.plan("/polls/new", form)
    with closing(store.read_only(home)) as db:
        poll = Poll.from_params(runs.load(db, run_id).params)
    assert isinstance(poll.question, AB)
    assert poll.question.variants == ("Close it on weekends.", "Close it every day.")
    panel = start_panel(ui.request("GET", f"/runs/{run_id}").text)
    assert "--ab A.md B.md" in panel
    assert "stored both variant texts" in panel


def test_a_simulation_form_plans_a_run_with_controls(home: Path) -> None:
    ui = Ui(home)
    draw = ["panel", "draw", "twenty", "--audience", str(AUDIENCE), "--size", "20"]
    assert cli.main([*draw, "--seed", "7"]) == 0
    form: Sent = [
        ("panel", "twenty"),
        ("seed_file", "brookfield.md"),
        ("personas", "20"),
        ("rounds", "4"),
        ("replicates", "2"),
        ("models", "ollama-cloud:gemma4"),
    ]
    run_id = ui.plan("/simulations/new", form)
    with closing(store.read_only(home)) as db:
        controls = db.execute("SELECT COUNT(*) FROM controls WHERE run_id = ?", (run_id,))
        assert controls.fetchone()[0] == 2


def test_a_simulation_form_refuses_what_it_cannot_read_beside_the_cores_refusals(
    home: Path,
) -> None:
    ui = Ui(home)
    form: Sent = [("panel", "ten"), ("personas", "many"), ("rounds", "11"), ("replicates", "")]
    response = ui.request("POST", "/simulations/new", form)
    assert response.status_code == 400
    assert summary(response.text) == ["seed_file", "personas", "rounds"]
    assert ui.run_ids() == []


def test_a_seed_that_does_not_parse_cannot_be_picked_and_shows_its_error(home: Path) -> None:
    page = Ui(home).request("GET", "/polls/new").text
    row = re.search(r'<div class="seed-row[^"]*">\s*<label>[^\n]*broken\.md.*?</div>', page, re.S)
    assert row is not None
    assert "disabled" in row[0]
    assert "front matter is not valid YAML" in row[0]


@pytest.mark.parametrize("key", [None, "sk-test"])
def test_claude_models_say_they_need_a_key_only_while_it_is_unset(
    home: Path, monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    if key is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    page = Ui(home).request("GET", "/polls/new").text
    claude = re.findall(r"<tr>\s*<td><input[^>]*value=\"claude:\w+\".*?</tr>", page, re.S)
    assert len(claude) == 2
    assert all(("needs ANTHROPIC_API_KEY" in row) == (key is None) for row in claude)


def test_a_new_form_ticks_the_config_models_and_picks_the_linked_seed(home: Path) -> None:
    page = Ui(home).request("GET", "/polls/new?seed=main-street.md").text
    sent = submitted(page)
    assert ("seed_file", "main-street.md") in sent
    assert [v for k, v in sent if k == "models"] == [
        "ollama-cloud:gemma4",
        "ollama-cloud:gpt-oss:20b",
        "ollama-cloud:deepseek-v4.1-flash",
    ]


@pytest.mark.parametrize(
    ("button", "seed"), [("Poll this", "main-street.md"), ("Simulate this", "brookfield.md")]
)
def test_a_seeds_start_button_opens_its_form_with_that_seed_picked(
    home: Path, button: str, seed: str
) -> None:
    ui = Ui(home)
    seeds = ui.request("GET", "/seeds").text
    row = next(r for r in seeds.split("<tr>") if f"<code>{seed}</code>" in r)
    found = re.search(rf'<a class="button" href="([^"]+)">{button}</a>', row)
    assert found is not None
    page = ui.request("GET", html.unescape(found[1]))
    assert page.status_code == 200
    assert ("seed_file", seed) in submitted(page.text)


def never_opened(fifo: Path) -> bool:
    """Whether no one holds the FIFO open to read it: opening it to write without blocking
    fails with ENXIO then."""
    try:
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
    except OSError as e:
        return e.errno == errno.ENXIO
    return False


@pytest.mark.parametrize("path", ["/polls/new", "/simulations/new"])
@pytest.mark.parametrize("where", ["in seeds", "outside"])
def test_a_seed_that_is_a_fifo_or_outside_the_seeds_folder_is_refused_unopened(
    home: Path, tmp_path_factory: pytest.TempPathFactory, path: str, where: str
) -> None:
    folder = home / "seeds" if where == "in seeds" else tmp_path_factory.mktemp("outside")
    fifo = folder / "pipe.md"
    os.mkfifo(fifo)
    name = fifo.name if where == "in seeds" else str(fifo)
    ui = Ui(home)
    answers: list[httpx2.Response] = []
    form: Sent = [("panel", "ten"), ("seed_file", name), ("models", "ollama-cloud:gemma4")]
    asking = threading.Thread(target=lambda: answers.append(ui.request("POST", path, form)))
    asking.start()
    asking.join(10)
    opened = not never_opened(fifo)
    asking.join(10)
    assert not opened
    assert [a.status_code for a in answers] == [400]
    assert "seed_file" in refusals(answers[0].text)
    assert ui.run_ids() == []


def test_each_summary_link_lands_on_its_fields_input(home: Path) -> None:
    form: Sent = [("kind", "forecast"), ("reference", "2"), ("size", "x"), ("models", "nope:x")]
    page = Ui(home).request("POST", "/polls/new", form).text
    links = summary(page)
    assert links == ["panel", "resolves", "seed_file", "reference", "models", "size"]
    for field in links:
        target = re.search(rf'<(\w+)[^>]*\bid="f-{field}"', page)
        assert target is not None and target[1] in ("input", "select", "textarea"), field


@pytest.mark.parametrize(
    ("path", "seed", "kind"),
    [
        ("/simulations/new", "main-street-forecast.md", "Poll"),
        ("/polls/new", "brookfield.md", "Simulation"),
    ],
)
def test_a_seed_that_cannot_start_the_form_says_so_by_file_name(
    home: Path, path: str, seed: str, kind: str
) -> None:
    form: Sent = [("panel", "ten"), ("seed_file", seed), ("models", "ollama-cloud:gemma4")]
    [text] = refusals(Ui(home).request("POST", path, form).text)["seed_file"]
    assert text.startswith(f"{seed} has no ")
    assert f"start only a {kind}" in text
    assert str(home) not in text and "_question" not in text


def test_an_option_holding_a_bar_is_refused_and_other_options_keep_their_text(home: Path) -> None:
    ui = Ui(home)
    form: Sent = [*POLL[:3], ("options", "A|B\nC"), *POLL[4:]]
    response = ui.request("POST", "/polls/new", form)
    assert list(refusals(response.text)) == ["options"]
    assert ui.run_ids() == []

    run_id = ui.plan("/polls/new", [*POLL[:3], ("options", "Up\fdown\nLeft\u2028right"), *POLL[4:]])
    with closing(store.read_only(home)) as db:
        poll = Poll.from_params(runs.load(db, run_id).params)
    assert isinstance(poll.question, OneIdea)
    assert poll.question.options == ("Up\fdown", "Left\u2028right")
    command = re.search(
        r"one command: <code[^>]*>([^<]*)</code>", ui.request("GET", f"/runs/{run_id}").text
    )
    assert command is not None
    args = shlex.split(html.unescape(command[1]))
    assert tuple(args[args.index("--options") + 1].split("|")) == poll.question.options


def test_discard_and_edit_on_a_run_past_planned_says_it_cannot_be_discarded(home: Path) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", POLL)
    with closing(sqlite3.connect(home / "polloi.db")) as db:
        db.execute("UPDATE runs SET state = 'done' WHERE id = ?", (run_id,))
        db.commit()
    page = Ui(home).request("POST", f"/runs/{run_id}/edit").text
    assert f"run {run_id} is done, so it cannot be discarded" in page
    assert "Discard it" not in page
    assert ui.run_ids() == [run_id]


def test_a_reference_out_of_range_is_echoed_as_typed(home: Path) -> None:
    form: Sent = [*POLL[:2], ("kind", "forecast"), ("reference", "7"), ("reference_source", "X")]
    [text] = refusals(Ui(home).request("POST", "/polls/new", form).text)["reference"]
    assert text.endswith("not 7")


@pytest.mark.parametrize("edit", ["own", "<b>x</b>"])
def test_a_reopened_form_this_ui_no_longer_holds_says_its_values_are_gone(
    home: Path, edit: str
) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", POLL)
    location = ui.request("POST", f"/runs/{run_id}/edit").headers["location"]
    if edit != "own":
        location = f"/polls/new?edit={urllib.parse.quote(edit)}"
    restarted = Ui(home).request("GET", location)
    assert restarted.status_code == 200
    note = re.search(r'<p class="note" role="status">([^<]*)</p>', restarted.text)
    assert note is not None
    assert "gone" in note[1]
    assert (f"run {run_id}" in note[1]) == (edit == "own")
    assert "x</b>" not in restarted.text
    assert ("seed_file", "main-street.md") not in submitted(restarted.text)


@pytest.fixture
def audiences(home: Path) -> Path:
    (home / "audiences").mkdir(exist_ok=True)
    shutil.copy(AUDIENCE, home / "audiences")
    return home


def panel_names(home: Path) -> list[str]:
    with closing(store.read_only(home)) as db:
        return [p.name for p in panels.all_panels(db)]


def test_a_draw_with_hidden_records_fields_filled_in_draws_from_the_audience_only(
    audiences: Path,
) -> None:
    ui = Ui(audiences)
    form: Sent = [
        ("source", "audience"),
        ("audience", "cycling-commuters.md"),
        ("audience_size", "12"),
        ("records", "/no/such/records.csv"),
        ("experts", "/no/such/expert"),
        ("size", "3"),
        ("seed", "7"),
        ("name", "from-ui"),
        ("do", "save"),
    ]
    preview = ui.request("POST", "/panels/new", form[:-1])
    assert preview.status_code == 200, refusals(preview.text)
    saved = ui.request("POST", "/panels/new", [*submitted(preview.text), ("do", "save")])
    assert saved.status_code == 303, refusals(saved.text)
    assert saved.headers["location"] == "/panels/from-ui"
    draw = ["panel", "draw", "from-cli", "--audience", str(AUDIENCE), "--size", "12"]
    assert cli.main([*draw, "--seed", "7"]) == 0
    with closing(store.read_only(audiences)) as db:
        ui_panel, cli_panel = panels.load(db, "from-ui"), panels.load(db, "from-cli")
    assert ui_panel.seed == 7
    assert ui_panel.cards == cli_panel.cards


def test_save_panel_saves_the_panel_its_preview_drew_with_a_random_seed(audiences: Path) -> None:
    ui = Ui(audiences)
    form: Sent = [("source", "audience"), ("audience", "cycling-commuters.md")]
    preview = ui.request("POST", "/panels/new", [*form, ("audience_size", "9"), ("do", "draw")])
    sent = submitted(preview.text)
    assert ("name", "cycling-commuters") in sent
    seed = int(dict(sent)["drawn"])
    saved = ui.request("POST", "/panels/new", [*sent, ("do", "save")])
    assert saved.status_code == 303
    with closing(store.read_only(audiences)) as db:
        panel = panels.load(db, "cycling-commuters")
    assert panel.seed == seed
    assert f"seed {seed}" in html.unescape(preview.text)


def test_save_panel_refuses_a_name_taken_after_the_preview_under_the_name_field(
    audiences: Path,
) -> None:
    ui = Ui(audiences)
    form: Sent = [("source", "audience"), ("audience", "cycling-commuters.md")]
    preview = ui.request("POST", "/panels/new", [*form, ("audience_size", "9"), ("do", "draw")])
    sent = [(k, "ten" if k == "name" else v) for k, v in submitted(preview.text)]
    refused = ui.request("POST", "/panels/new", [*sent, ("do", "save")])
    assert refused.status_code == 400
    assert list(refusals(refused.text)) == ["name"]
    assert summary(refused.text) == ["name"]
    assert panel_names(audiences) == ["ten"]


@pytest.mark.parametrize("change", ["source", "no digest"])
def test_save_panel_refuses_when_the_audience_changed_since_the_preview(
    audiences: Path, change: str
) -> None:
    ui = Ui(audiences)
    form: Sent = [("source", "audience"), ("audience", "cycling-commuters.md")]
    drawn = [*form, ("audience_size", "20"), ("seed", "5"), ("do", "draw")]
    sent = submitted(ui.request("POST", "/panels/new", drawn).text)
    if change == "source":
        file = audiences / "audiences" / "cycling-commuters.md"
        file.write_text(file.read_text().replace("    Wales: 6\n", "    Wales: 100000\n"))
    else:
        sent = [(k, v) for k, v in sent if k != "digest"]
    refused = ui.request("POST", "/panels/new", [*sent, ("do", "save")])
    assert refused.status_code == 409
    assert list(refusals(refused.text)) == ["source"]
    assert "changed since the preview" in refused.text
    assert ("audience", "cycling-commuters.md") in submitted(refused.text)
    assert panel_names(audiences) == ["ten"]


def test_no_panel_can_be_named_new_and_one_the_cli_named_new_has_a_page(home: Path) -> None:
    ui = Ui(home)
    form: Sent = [("source", "records"), ("records", str(home / "seeds")), ("name", "new")]
    for action in ("draw", "save"):
        refused = ui.request("POST", "/panels/new", [*form, ("drawn", "1"), ("do", action)])
        assert refused.status_code == 400
        assert "name" in refusals(refused.text)
    assert panel_names(home) == ["ten"]
    draw = ["panel", "draw", "new", "--audience", str(AUDIENCE), "--size", "3", "--seed", "1"]
    assert cli.main(draw) == 0
    assert 'href="/panels/new/"' in ui.request("GET", "/panels").text
    page = ui.request("GET", "/panels/new/")
    assert page.status_code == 200
    assert "Poll this Panel" in page.text


@pytest.mark.parametrize("path", ["/polls/new", "/simulations/new"])
def test_a_run_form_with_no_panel_to_pick_links_the_draw_form(tmp_path: Path, path: str) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    store.open_db(empty).close()
    page = Ui(empty).request("GET", path)
    assert page.status_code == 200
    assert 'href="/panels/new"' in page.text


def test_another_request_is_served_while_a_panel_page_renders(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rendering, waited = threading.Event(), list[bool]()
    of = app.spreads.of

    def slow(panel: panels.Panel) -> object:
        waited.append(rendering.wait(5))
        return of(panel)

    monkeypatch.setattr(app.spreads, "of", slow)
    ui = Ui(home)

    async def both() -> tuple[int, int]:
        transport = httpx2.ASGITransport(app=ui.app)
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            page = asyncio.create_task(client.get("/panels/ten", headers=SAME_ORIGIN))
            await asyncio.sleep(0.2)
            other = await client.get("/panels", headers=SAME_ORIGIN)
            rendering.set()
            return (await page).status_code, other.status_code

    assert asyncio.run(both()) == (200, 200)
    assert waited == [True]


@pytest.mark.parametrize(
    ("source", "links"),
    [
        ("records", ["name", "size", "seed", "records"]),
        ("audience", ["name", "audience_size", "seed", "audience"]),
    ],
)
def test_each_draw_summary_link_lands_on_its_fields_input(
    audiences: Path, source: str, links: list[str]
) -> None:
    form: Sent = [
        ("source", source),
        ("audience_size", "x"),
        ("size", "x"),
        ("seed", "y"),
        ("name", "Not A Slug"),
        ("do", "draw"),
    ]
    page = Ui(audiences).request("POST", "/panels/new", form).text
    assert summary(page) == links
    for field in links:
        target = re.search(rf'<(\w+)[^>]*\bid="f-{field}"', page)
        assert target is not None and target[1] in ("input", "textarea"), field


def test_a_records_path_that_does_not_exist_is_refused_under_its_field(home: Path) -> None:
    form: Sent = [("source", "records"), ("records", str(home / "nope.csv")), ("do", "draw")]
    response = Ui(home).request("POST", "/panels/new", form)
    assert response.status_code == 400
    assert list(refusals(response.text)) == ["records"]
    assert str(home / "nope.csv") in refusals(response.text)["records"][0]


@pytest.mark.parametrize("source", ["records", "experts"])
def test_a_fifo_among_typed_paths_is_refused_without_being_opened(home: Path, source: str) -> None:
    expert = home / "expert"
    expert.mkdir()
    (expert / "OPINIONS.md").write_text("Opinions.\n")
    (expert / "VOICE.md").write_text("Voice.\n")
    fifo = home / "records.csv" if source == "records" else expert / "SKILL.md"
    os.mkfifo(fifo)
    typed = str(fifo) if source == "records" else str(expert)
    form: Sent = [("source", source), (source, typed), ("do", "draw")]
    answered: list[httpx2.Response] = []
    asking = threading.Thread(
        target=lambda: answered.append(Ui(home).request("POST", "/panels/new", form)), daemon=True
    )
    asking.start()
    asking.join(timeout=10)
    assert answered, "the draw hung opening a FIFO"
    assert answered[0].status_code == 400
    assert list(refusals(answered[0].text)) == [source]
    assert str(fifo) in refusals(answered[0].text)[source][0]


def test_a_panels_cards_show_a_hundred_to_a_page(home: Path) -> None:
    records = home / "people.csv"
    rows = "".join(f"{n},{'woman' if n % 2 else 'man'}\n" for n in range(250))
    records.write_text("age,gender\n" + rows)
    form: Sent = [("source", "records"), ("records", str(records)), ("name", "people")]
    ui = Ui(home)
    preview = ui.request("POST", "/panels/new", [*form, ("do", "draw")])
    assert (
        ui.request("POST", "/panels/new", [*submitted(preview.text), ("do", "save")]).status_code
        == 303
    )
    shown = [ui.request("GET", f"/panels/people?page={n}").text for n in (1, 3)]
    personas = [re.findall(r'<tr>\s*<td class="num">(\d+)</td>', page) for page in shown]
    assert personas == [[str(n) for n in range(1, 101)], [str(n) for n in range(201, 251)]]


def test_the_panels_list_flags_an_audience_edited_since_its_panel_was_drawn(
    audiences: Path,
) -> None:
    ui = Ui(audiences)
    row = next(r for r in ui.request("GET", "/panels").text.split("<tr>") if "/panels/ten" in r)
    assert 'href="/audiences/cycling-commuters.md"' in row
    assert "edited since" not in row
    file = audiences / "audiences" / "cycling-commuters.md"
    file.write_text(file.read_text().replace("Midlands: 12", "Midlands: 13"))
    row = next(r for r in ui.request("GET", "/panels").text.split("<tr>") if "/panels/ten" in r)
    assert "edited since" in row


@pytest.mark.parametrize("out", ["cycling-commuters", "Bike Commuters!"])
def test_a_draft_is_refused_for_an_existing_file_or_a_name_that_is_not_a_slug(
    audiences: Path, out: str
) -> None:
    ui = Ui(audiences)
    form: Sent = [("sentence", "UK adults who commute by bike"), ("out", out)]
    response = ui.request("POST", "/audiences/draft", form)
    assert response.status_code == 400
    assert list(refusals(response.text)) == ["out"]
    assert summary(response.text) == ["out"]
    assert filled(submitted(response.text)) == filled(form)
    assert ui.run_ids() == []


def test_a_draft_plans_a_draft_run_and_lands_on_its_start_panel(audiences: Path) -> None:
    ui = Ui(audiences)
    form: Sent = [("sentence", "UK adults who commute by bike"), ("out", "bike-commuters")]
    run_id = ui.plan("/audiences/draft", form)
    with closing(store.read_only(audiences)) as db:
        run = runs.load(db, run_id)
    assert run.kind == "draft"
    assert run.params["out"] == str((audiences / "audiences" / "bike-commuters.md").resolve())
    assert "/start" in start_panel(ui.request("GET", f"/runs/{run_id}").text)


FORECAST: Sent = [
    ("panel", "ten"),
    ("seed_file", "main-street-forecast.md"),
    ("kind", "forecast"),
    ("resolves", "2030-01-01"),
    ("send", "live"),
    ("models", "ollama-cloud:gemma4"),
]


def finished_forecast(ui: Ui) -> str:
    """A Forecast planned from the form, which the test fakes answer 70% yes."""
    run_id = ui.plan("/polls/new", FORECAST)
    assert cli.main(["resume", run_id, "--allow-over"], SentFake().transport) == 0
    return run_id


def make_overdue(home: Path, run_id: str) -> None:
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    with closing(store.connect(home)) as db:
        db.execute(
            "UPDATE runs SET params = json_set(params, '$.question.resolves', ?) WHERE id = ?",
            (yesterday, run_id),
        )


def page_text(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def test_a_note_holding_a_nul_is_refused_under_the_note_field_and_records_nothing(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = finished_forecast(ui)
    response = ui.request(
        "POST", f"/runs/{run_id}/resolve", [("outcome", "yes"), ("note", "a\x00b")]
    )
    assert response.status_code == 400
    assert list(refusals(response.text)) == ["note"]
    assert "\x00" not in response.text
    with closing(store.read_only(home)) as db:
        assert forecast.resolutions(db, run_id) == []


def test_the_header_counts_each_overdue_question_once_by_its_first_run(home: Path) -> None:
    yesterday, tomorrow = date.today() - timedelta(days=1), date.today() + timedelta(days=1)
    with closing(open_db(home)) as db:
        add(db, {GEMMA: [60]}, resolves=yesterday)
        reasked = add(db, {GEMMA: [60]}, resolves=yesterday)
        add(db, {GEMMA: [70]}, reask=reasked, resolves=tomorrow)
        later = add(db, {GEMMA: [60]}, resolves=tomorrow)
        add(db, {GEMMA: [70]}, reask=later, resolves=yesterday)
        add(db, {GEMMA: [60]}, outcome=forecast.Outcome.YES, resolves=yesterday)
        assert len(forecast.scorecard(db, date.today()).overdue) == 2
    assert "Forecasts · 2 overdue" in page_text(Ui(home).request("GET", "/").text)


@pytest.mark.parametrize(
    ("cause", "over"), [(runs.StopCause.NONE, False), (runs.StopCause.ALLOWANCE, True)]
)
def test_resolving_a_paused_forecast_shows_the_refusal_under_the_run_field_and_records_nothing(
    home: Path, cause: runs.StopCause, over: bool
) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", FORECAST)
    make_overdue(home, run_id)
    with closing(store.connect(home)) as db:
        db.execute("UPDATE runs SET state = 'paused', stop_cause = ? WHERE id = ?", (cause, run_id))
    form: Sent = [("back", "forecasts"), ("outcome", "yes")]
    response = ui.request("POST", f"/runs/{run_id}/resolve", form)
    assert response.status_code == 400
    shown = refusals(response.text)
    assert list(shown) == ["run"] and run_id in shown["run"][0]
    assert (f"polloi resume {run_id} --allow-over" in page_text(response.text)) is over
    assert f"polloi resume {run_id}" in page_text(response.text)
    with closing(store.read_only(home)) as db:
        assert forecast.resolutions(db, run_id) == []


def unfinished_forecast(
    ui: Ui, state: str, cause: runs.StopCause = runs.StopCause.ENGINE_DOWN
) -> str:
    """An overdue Forecast whose run stopped part way."""
    run_id = ui.plan("/polls/new", FORECAST)
    make_overdue(ui.home, run_id)
    with closing(store.connect(ui.home)) as db:
        db.execute("UPDATE runs SET state = ?, stop_cause = ? WHERE id = ?", (state, cause, run_id))
    return run_id


def refused_form(ui: Ui, run_id: str) -> httpx2.Response:
    form: Sent = [("back", "forecasts"), ("outcome", "yes")]
    response = ui.request("POST", f"/runs/{run_id}/resolve", form)
    assert response.status_code == 400
    return response


@pytest.mark.parametrize(
    ("state", "stands"),
    [
        ("paused", "is paused"),
        ("waiting_on_batch", "is waiting on its Batch"),
        ("planned", "is planned"),
        ("running", "stopped when its process ended without saving"),
    ],
)
def test_a_form_says_in_words_how_an_unfinished_forecast_stands(
    home: Path, state: str, stands: str
) -> None:
    ui = Ui(home)
    run_id = unfinished_forecast(ui, state)
    (shown,) = refusals(refused_form(ui, run_id).text)["run"]
    assert shown == (
        f"Run {run_id} {stands}, so it has no Forecast to resolve yet; resume it, then resolve it"
    )


def test_a_form_for_a_forecast_a_live_process_holds_says_to_wait_and_offers_no_resume(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = unfinished_forecast(ui, "running")
    with held_by_another_process(home, run_id) as holder:
        response = refused_form(ui, run_id)
    (shown,) = refusals(response.text)["run"]
    assert shown == (
        f"Run {run_id} is running in process {holder.pid}, so it has no Forecast to resolve yet;"
        " wait for it to finish, then resolve it"
    )
    assert "Resume it from" not in page_text(response.text) and "polloi resume" not in response.text


def test_a_form_for_a_forecast_whose_lock_polloi_cannot_read_says_so_and_offers_no_resume(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = unfinished_forecast(ui, "running")
    lock = home / "locks" / f"{run_id}.lock"
    lock.unlink(missing_ok=True)
    lock.mkdir(parents=True)
    response = refused_form(ui, run_id)
    (shown,) = refusals(response.text)["run"]
    assert "polloi ui cannot read its lock" in shown and "if no process holds it" in shown
    assert "Resume it from" not in page_text(response.text)


def test_resolving_the_first_run_of_a_reasked_question_words_the_unfinished_rerun_in_the_form(
    home: Path,
) -> None:
    ui = Ui(home)
    first = finished_forecast(ui)
    again = ui.plan("/polls/new", [*FORECAST, ("reask", first)])
    with closing(store.connect(home)) as db:
        db.execute("UPDATE runs SET state = 'waiting_on_batch' WHERE id = ?", (again,))
    response = ui.request("POST", f"/runs/{first}/resolve", [("outcome", "yes")])
    assert response.status_code == 303
    landed = page_text(ui.request("GET", response.headers["location"]).text)
    assert (
        f"Same question, run {again} · waiting on its Batch; its Report gets the outcome when it"
        " finishes; resume it"
    ) in landed
    assert "polloi resume" not in landed and "waiting_on_batch" not in landed


@pytest.mark.parametrize(
    ("cause", "over"), [(runs.StopCause.ENGINE_DOWN, False), (runs.StopCause.ALLOWANCE, True)]
)
def test_the_scorecard_page_gives_an_unfinished_run_the_advice_the_cli_gives(
    home: Path, cause: runs.StopCause, over: bool
) -> None:
    ui = Ui(home)
    run_id = unfinished_forecast(ui, "paused", cause)
    page = page_text(ui.request("GET", "/scorecard").text)
    assert f"run {run_id} is paused; finish it with: polloi resume {run_id}" in page
    assert (f"polloi resume {run_id} --allow-over" in page) is over


def test_the_scorecard_page_says_to_wait_for_a_run_a_live_process_holds(home: Path) -> None:
    ui = Ui(home)
    run_id = unfinished_forecast(ui, "running")
    with held_by_another_process(home, run_id) as holder:
        page = page_text(ui.request("GET", "/scorecard").text)
    assert f"run {run_id} is running in process {holder.pid}; wait for it to finish" in page
    assert "polloi resume" not in page


def test_a_second_outcome_from_the_run_page_shows_corrected_once_with_both_outcomes_and_notes(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = finished_forecast(ui)
    for outcome, note in (("yes", "first read"), ("no", "council minutes")):
        form: Sent = [("outcome", outcome), ("note", note)]
        response = ui.request("POST", f"/runs/{run_id}/resolve", form)
        assert response.status_code == 303
    landed = ui.request("GET", response.headers["location"]).text
    found = re.search(r'<section class="outcome".*?</section>', landed, re.S)
    assert found is not None
    box = page_text(found[0])
    assert "Corrected 1×" in box
    assert "first read" in box and "council minutes" in box
    assert "was yes" in box
    with closing(store.read_only(home)) as db:
        assert [r.outcome for r in forecast.resolutions(db, run_id)] == ["yes", "no"]


def test_resolving_an_overdue_forecast_from_its_card_shows_its_score_and_clears_the_count(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = finished_forecast(ui)
    make_overdue(home, run_id)
    assert "Forecasts · 1 overdue" in page_text(ui.request("GET", "/").text)
    assert f'action="/runs/{run_id}/resolve"' in ui.request("GET", "/forecasts").text
    form: Sent = [("back", "forecasts"), ("outcome", "yes")]
    response = ui.request("POST", f"/runs/{run_id}/resolve", form)
    assert response.status_code == 303
    landed = page_text(ui.request("GET", response.headers["location"]).text)
    assert "Forecasts · 0 overdue" in landed
    assert "Brier 0.09" in landed


def test_the_scorecard_page_draws_a_chart_after_each_table_and_writes_no_file(
    home: Path,
) -> None:
    ui = Ui(home)
    run_id = finished_forecast(ui)
    assert ui.request("POST", f"/runs/{run_id}/resolve", [("outcome", "yes")]).status_code == 303
    page = ui.request("GET", "/scorecard").text
    assert re.findall(r'<table>|class="vl vl-\w+"', page) == [
        "<table>",
        'class="vl vl-brier"',
        "<table>",
        'class="vl vl-calibration"',
    ]
    assert not (home / "scorecard.md").exists()


def test_a_multi_outcome_forecasts_run_forecasts_and_scorecard_pages_render(home: Path) -> None:
    seed = str(home / "seeds" / "main-street-forecast.md")
    args = ["poll", "--panel", "ten", "--seed-file", seed, "--forecast", "--resolves", "2099-03-01"]
    shares = ["--reference", "0.2|0.5|0.3", "--reference-source", "Odds", "--allow-over"]
    assert cli.main([*args, "--options", "Lions|Tigers|Bears", *shares], SentFake().transport) == 0
    (run_id,) = Ui(home).run_ids()
    make_overdue(home, run_id)
    ui = Ui(home)
    for path in (f"/runs/{run_id}", "/forecasts", "/scorecard", "/"):
        assert ui.request("GET", path).status_code == 200, path
    assert "Lions" in page_text(ui.request("GET", f"/runs/{run_id}").text)
    assert ui.request("POST", f"/runs/{run_id}/resolve", [("outcome", "void")]).status_code == 303
    for path in (f"/runs/{run_id}", "/forecasts", "/scorecard"):
        assert ui.request("GET", path).status_code == 200, path


def test_a_multi_outcome_forecast_shows_its_chances_refuses_yes_and_takes_an_option(
    home: Path,
) -> None:
    seed = str(home / "seeds" / "main-street-forecast.md")
    args = ["poll", "--panel", "ten", "--seed-file", seed, "--forecast", "--resolves", "2099-03-01"]
    teams = ["--options", "Lions|Tigers|Bears", "--allow-over"]
    shares = ["--reference", "0.2|0.5|0.3", "--reference-source", "Odds"]
    assert cli.main([*args, *teams, *shares], SentFake().transport) == 0
    (run_id,) = Ui(home).run_ids()
    make_overdue(home, run_id)
    ui = Ui(home)
    listed = page_text(ui.request("GET", "/forecasts").text)
    assert "headline Lions 33% · Tigers 33% · Bears 33%" in listed
    assert "Lions 20% · Tigers 50% · Bears 30% (Odds)" in listed
    form: Sent = [("back", "forecasts"), ("outcome", "yes")]
    response = ui.request("POST", f"/runs/{run_id}/resolve", form)
    assert response.status_code == 400
    shown = refusals(response.text)
    assert list(shown) == ["outcome"] and "Lions, Tigers, Bears, or void" in shown["outcome"][0]
    with closing(store.read_only(home)) as db:
        assert forecast.resolutions(db, run_id) == []
    assert cli.main(["resolve", run_id, "tigers"]) == 0
    pages = {path: ui.request("GET", path) for path in (f"/runs/{run_id}", "/forecasts", "/")}
    pages["/scorecard"] = ui.request("GET", "/scorecard")
    for path, page in pages.items():
        assert page.status_code == 200, path
        assert "no valid Estimates" not in page_text(page.text), path
    assert "Tigers" in page_text(pages["/forecasts"].text)


def test_a_yes_no_forecast_with_a_reference_leads_with_it_on_the_forecasts_page(
    home: Path,
) -> None:
    seed = str(home / "seeds" / "main-street-forecast.md")
    args = ["poll", "--panel", "ten", "--seed-file", seed, "--forecast", "--resolves", "2099-03-01"]
    reference = ["--reference", "0.42", "--reference-source", "Odds", "--allow-over"]
    assert cli.main([*args, *reference], SentFake().transport) == 0
    (run_id,) = Ui(home).run_ids()
    make_overdue(home, run_id)
    listed = page_text(Ui(home).request("GET", "/forecasts").text)
    assert "headline 42% chance of yes by the Reference · Panel's view 70%" in listed


def anchor_blocks() -> str:
    return (
        ANCHOR
        + "\n"
        + ANCHOR.replace("Is the economy getting better?", "Is the economy doing well?")
    )


def test_anchors_adding_up_to_89_are_refused_by_number_under_the_anchors_field(home: Path) -> None:
    ui = Ui(home)
    text = ANCHOR + "\n" + BAD["a sum outside the band"]
    response = ui.request("POST", "/polls/new", [*POLL, ("anchors", text)])
    assert response.status_code == 400
    shown = refusals(response.text)
    assert list(shown) == ["anchors"]
    assert [html.unescape(t) for t in shown["anchors"]] == [
        "Anchor 2's percentages add up to 89, not about 100"
    ]
    assert summary(response.text) == ["anchors"]
    assert ui.run_ids() == []


def test_anchors_pasted_in_the_form_are_the_anchors_the_file_gives(home: Path) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", [*POLL, ("anchors", anchor_blocks())])
    with closing(store.read_only(home)) as db:
        stored = Poll.from_params(runs.load(db, run_id).params).anchors
    assert stored == parse_anchors(anchor_blocks())
    panel = page_text(start_panel(ui.request("GET", f"/runs/{run_id}").text))
    assert "--anchors anchors.md" in panel and "stored the Anchors text" in panel


def test_anchors_typed_for_a_forecast_are_not_read(home: Path) -> None:
    ui = Ui(home)
    run_id = ui.plan("/polls/new", [*FORECAST, ("anchors", "not anchors")])
    with closing(store.read_only(home)) as db:
        assert Poll.from_params(runs.load(db, run_id).params).anchors == ()


RANGES = ("0 to 10", "10 to 20", "20 to 30", "30 to 40", "40 up")


def test_a_numeric_forecast_plans_its_ranges_in_order_and_resolves_by_them_lowest_first(
    home: Path,
) -> None:
    ui = Ui(home)
    form: Sent = [
        *FORECAST,
        ("forecast_type", "numeric"),
        ("forecast_options", "\n".join(RANGES)),
        ("shares", "0.1|0.2|0.4|0.2|0.1"),
        ("reference_source", "Odds"),
    ]
    run_id = ui.plan("/polls/new", form)
    with closing(store.read_only(home)) as db:
        question = Poll.from_params(runs.load(db, run_id).params).question
        assert isinstance(question, Forecast)
        assert (question.options, question.ordered) == (RANGES, True)
        reference = forecast.shares_reference(db, run_id)
        assert reference is not None and reference.shares == (0.1, 0.2, 0.4, 0.2, 0.1)
    page = ui.request("GET", f"/runs/{run_id}").text
    offered = [html.unescape(o) for o in re.findall(r'name="outcome" value="([^"]*)"', page)]
    assert offered == [*RANGES, "void"]
    panel = page_text(start_panel(page))
    assert "--forecast --options '0 to 10|10 to 20|20 to 30|30 to 40|40 up' --ordered" in panel


@pytest.mark.parametrize(
    ("extra", "field", "said"),
    [
        ([("forecast_options", "\n".join(map(str, range(13))))], "forecast_options", "at most 12"),
        ([("forecast_options", "Lions")], "forecast_options", "two or more"),
        ([], "forecast_options", "two or more"),
        ([("forecast_options", "A\nB\nC"), ("shares", "0.5|0.5")], "shares", "2 shares for 3"),
        ([("forecast_options", "A\nB"), ("shares", "half")], "shares", "from 0 to 1 per option"),
    ],
    ids=["13 options", "1 option", "no options", "short shares", "unreadable shares"],
)
def test_a_multi_outcome_form_refuses_under_the_field_that_holds_the_fault(
    home: Path, extra: Sent, field: str, said: str
) -> None:
    ui = Ui(home)
    response = ui.request("POST", "/polls/new", [*FORECAST, ("forecast_type", "multi"), *extra])
    assert response.status_code == 400
    shown = refusals(response.text)
    assert said in " ".join(shown[field])
    assert ui.run_ids() == []


LINKED: Sent = [
    ("panel", "ten"),
    ("seed_file", "main-street-forecast.md"),
    ("kind", "forecast"),
    ("forecast_type", "yes-no"),
    ("link", OPEN["slug"]),
    ("send", "live"),
    ("models", "ollama-cloud:gemma4"),
]


def test_a_linked_forecast_takes_the_markets_close_date_and_price_and_the_start_panel_says_so(
    home: Path,
) -> None:
    ui = Ui(home, LinkedFake(price=0.4321).transport)
    run_id = ui.plan("/polls/new", LINKED)
    panel = page_text(start_panel(ui.request("GET", f"/runs/{run_id}").text))
    assert "yes/no" in panel and str(CLOSES.astimezone().date()) in panel and "43% yes" in panel
    with closing(store.read_only(home)) as db:
        reference = forecast.reference(db, run_id)
        assert reference is not None and reference.p == 0.4321
        source = forecast.resolution_source(db, run_id)
        assert source is not None and source.url == OPEN["url"]


def test_a_link_with_options_is_refused_before_any_request_and_one_nobody_answers_under_the_link(
    home: Path,
) -> None:
    fake = LinkedFake()
    ui = Ui(home, fake.transport)
    multi: Sent = [("forecast_type", "multi"), ("forecast_options", "A\nB")]
    typed = [*(f for f in LINKED if f[0] != "forecast_type"), *multi]
    response = ui.request("POST", "/polls/new", typed)
    assert response.status_code == 400 and list(refusals(response.text)) == ["link"]
    assert fake.manifold == []
    down = Ui(home, LinkedFake(down_after=0).transport).request("POST", "/polls/new", LINKED)
    assert down.status_code == 400
    assert "cannot reach Manifold" in " ".join(refusals(down.text)["link"])
    assert ui.run_ids() == []


def two_linked_forecasts(ui_home: Path) -> list[str]:
    asked = LinkedFake()
    ui = Ui(ui_home, asked.transport)
    found = [ui.plan("/polls/new", LINKED) for _ in range(2)]
    for run_id in found:
        assert cli.main(["resume", run_id, "--allow-over"], asked.transport) == 0
    return found


def test_check_manifold_records_a_resolved_market_and_says_so_in_the_strip(home: Path) -> None:
    (run_id, _) = two_linked_forecasts(home)
    ui = Ui(home, LinkedFake(resolved_as="binary-resolved-yes").transport)
    assert "Check Manifold" in page_text(ui.request("GET", "/forecasts").text)
    response = ui.request("POST", "/forecasts/check")
    assert response.status_code == 303
    strip = page_text(ui.request("GET", response.headers["location"]).text)
    assert "Recorded yes" in strip and "from Manifold" in strip and "Brier 0.09" in strip
    with closing(store.read_only(home)) as db:
        assert [r.outcome for r in forecast.resolutions(db, run_id)] == ["yes"]


def test_check_manifold_keeps_what_it_recorded_and_says_it_could_not_reach_the_rest(
    home: Path,
) -> None:
    first, second = two_linked_forecasts(home)
    ui = Ui(home, LinkedFake(resolved_as="binary-resolved-yes", down_after=1).transport)
    response = ui.request("POST", "/forecasts/check")
    landed = ui.request("GET", response.headers["location"])
    assert landed.status_code == 200
    strip = page_text(landed.text)
    assert "Recorded yes" in strip and "couldn't reach Manifold" in strip
    assert "polloi resolve" not in strip
    with closing(store.read_only(home)) as db:
        assert [forecast.resolution(db, r) is not None for r in (first, second)] == [True, False]
    assert "Check Manifold" in strip


def test_check_manifold_says_which_linked_forecasts_manifold_has_not_resolved(home: Path) -> None:
    runs_linked = two_linked_forecasts(home)
    ui = Ui(home, LinkedFake().transport)
    response = ui.request("POST", "/forecasts/check")
    strip = page_text(ui.request("GET", response.headers["location"]).text)
    assert all(f"Run {r}: Manifold has not resolved" in strip for r in runs_linked)


def test_check_manifold_says_in_words_what_a_resolved_linked_forecast_that_has_not_finished_needs(
    home: Path,
) -> None:
    asked = Ui(home, LinkedFake().transport)
    waiting, held = asked.plan("/polls/new", LINKED), asked.plan("/polls/new", LINKED)
    ui = Ui(home, LinkedFake(resolved_as="binary-resolved-yes").transport)
    with closing(store.connect(home)) as db:
        db.execute("UPDATE runs SET state = 'running' WHERE id = ?", (held,))
    with held_by_another_process(home, held) as holder:
        response = ui.request("POST", "/forecasts/check")
    strip = page_text(ui.request("GET", response.headers["location"]).text)
    assert f"but run {waiting} is planned, so it has no Forecast to resolve yet; resume it" in strip
    assert (
        f"but run {held} is running in process {holder.pid}, so it has no Forecast to resolve yet;"
        " wait for it to finish, then resolve it"
    ) in strip
    assert "polloi resume" not in strip
    with closing(store.read_only(home)) as db:
        assert forecast.resolution(db, waiting) is None and forecast.resolution(db, held) is None


def test_a_resolved_numeric_forecast_scores_rps_and_charts_its_section_on_the_scorecard(
    home: Path,
) -> None:
    with closing(open_db(home)) as db:
        odds = forecast.SharesReference((0.1, 0.2, 0.4, 0.2, 0.1), "Odds")
        estimates = {GEMMA: [[10, 20, 40, 20, 10]]}
        add(db, estimates, options=RANGES, ordered=True, outcome="20 to 30", reference=odds)
    ui = Ui(home)
    assert "RPS" in page_text(ui.request("GET", "/forecasts").text)
    page = ui.request("GET", "/scorecard").text
    assert re.findall(r'class="vl vl-[\w-]+"', page) == [
        'class="vl vl-calibration"',
        'class="vl vl-section-score"',
        'class="vl vl-section-calibration"',
    ]
