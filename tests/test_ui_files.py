import asyncio
import html
import os
import re
import shutil
import threading
from pathlib import Path

import httpx2
import pytest
from test_ui_guard import HOSTS, OWN, PORT

from polloi.seed import parse_seed
from polloi.store import migrate
from polloi.ui import app

EXAMPLES = Path(__file__).parent.parent / "examples"
SAME_ORIGIN = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}


@pytest.fixture
def home(tmp_path: Path) -> Path:
    migrate(tmp_path)
    for folder in ("seeds", "audiences"):
        shutil.copytree(EXAMPLES / folder, tmp_path / folder)
    return tmp_path


def request(
    home: Path,
    method: str,
    path: str,
    form: dict[str, str] | None = None,
    upload: dict[str, tuple[str, bytes]] | None = None,
) -> httpx2.Response:
    async def go() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app.create(home, PORT))
        async with httpx2.AsyncClient(transport=transport, base_url=OWN) as client:
            return await client.request(method, path, headers=SAME_ORIGIN, data=form, files=upload)

    return asyncio.run(go())


def loaded(home: Path, name: str, folder: str = "seeds") -> str:
    page = request(home, "GET", f"/{folder}/{name}").text
    found = re.search(r'name="modified" value="(\d+)"', page)
    assert found is not None
    return found[1]


def editing(page: str) -> str:
    """The text in the editor's textarea, as the browser shows it."""
    found = re.search(r'<textarea name="text"[^>]*>\n(.*?)</textarea>', page, re.DOTALL)
    assert found is not None
    return html.unescape(found[1])


def problem(page: str) -> str:
    found = re.search(r'<p class="problem"[^>]*>(.*?)</p>', page, re.DOTALL)
    return html.unescape(found[1]) if found else ""


def row(page: str, name: str) -> str:
    return next(r for r in page.split("<tr>") if f"<code>{name}</code>" in r)


def test_the_seed_list_shows_each_seeds_question_runs_and_events(home: Path) -> None:
    page = html.unescape(request(home, "GET", "/seeds").text)
    main_street = parse_seed((EXAMPLES / "seeds" / "main-street.md").read_text())
    assert main_street.question is not None and main_street.question in page
    row = next(r for r in page.split("<tr>") if "brookfield.md" in r)
    assert "Simulation" in row and '<td class="num">1</td>' in row
    assert "Poll this</button>" in row and "needs question:" in row


def test_an_uncached_dataset_audience_shows_the_command_that_caches_it(home: Path) -> None:
    page = html.unescape(request(home, "GET", "/audiences").text)
    assert "polloi data import ess11 <file>" in page
    assert "polloi data fetch ces2024" in page


def test_a_save_writes_text_that_does_not_parse_and_shows_the_error_with_its_line(
    home: Path,
) -> None:
    text = "---\nquestion: Too fast?\nquestoin: typo\n---\n\nA town.\n"
    form = {"text": text.replace("\n", "\r\n"), "modified": loaded(home, "main-street.md")}
    saved = request(home, "POST", "/seeds/main-street.md", form)
    assert saved.status_code == 303
    assert (home / "seeds" / "main-street.md").read_text() == text
    shown = problem(request(home, "GET", saved.headers["location"]).text)
    assert "line 3: " in shown and "questoin" in shown


def test_a_save_after_the_file_changed_on_disk_writes_nothing_and_keeps_the_typed_text(
    home: Path,
) -> None:
    file = home / "seeds" / "main-street.md"
    modified = loaded(home, "main-street.md")
    with file.open("a") as f:
        f.write("changed outside\n")
    os.utime(file, ns=(int(modified) + 1, int(modified) + 1))
    outside = file.read_text()
    form = {"text": "typed in the editor", "modified": modified}
    refused = request(home, "POST", "/seeds/main-street.md", form)
    assert refused.status_code == 409
    assert file.read_text() == outside
    assert "typed in the editor" in refused.text and "changed outside" in refused.text


def test_new_writes_the_template_which_parses(home: Path) -> None:
    for folder in ("seeds", "audiences"):
        page = request(home, "GET", f"/{folder}/new").text
        found = re.search(r'aria-label="text">\n(.*?)</textarea>', page, re.DOTALL)
        assert found is not None
        form = {"name": "fresh", "text": html.unescape(found[1])}
        made = request(home, "POST", f"/{folder}/new", form)
        assert made.status_code == 303
        assert (home / folder / "fresh.md").read_text() == form["text"]
        assert problem(request(home, "GET", made.headers["location"]).text) == ""


@pytest.mark.parametrize("name", ["main-street", "Main Street", "../evil", "a--b", ""])
def test_a_new_name_that_exists_or_is_not_a_slug_writes_nothing(home: Path, name: str) -> None:
    before = {p: p.read_bytes() for p in home.rglob("*.md")}
    refused = request(home, "POST", "/seeds/new", {"name": name, "text": "new text"})
    assert refused.status_code == 400
    assert {p: p.read_bytes() for p in home.rglob("*.md")} == before


@pytest.mark.parametrize("path", ["/seeds/..%2Fevil.md", "/seeds/%2E%2E", "/seeds/.hidden.md"])
def test_a_save_to_a_name_outside_the_folder_writes_nothing(home: Path, path: str) -> None:
    before = {p: p.read_bytes() for p in home.rglob("*.md")}
    response = request(home, "POST", path, {"text": "evil", "modified": "0"})
    assert response.status_code in (400, 404)
    assert {p: p.read_bytes() for p in home.rglob("*.md")} == before
    assert not (home / "evil.md").exists()


def test_the_list_of_an_empty_or_missing_folder_says_how_to_copy_files_in(home: Path) -> None:
    shutil.rmtree(home / "seeds")
    page = request(home, "GET", "/seeds")
    assert page.status_code == 200
    assert f"cp examples/seeds/*.md {home / 'seeds'}/" in html.unescape(page.text)


def test_a_file_past_the_size_cap_lists_as_not_parsing(home: Path) -> None:
    (home / "seeds" / "big.md").write_text("---\nquestion: x\n---\n" + "a" * 1_000_000)
    page = request(home, "GET", "/seeds")
    assert page.status_code == 200
    assert 'class="problem"' in row(page.text, "big.md")


def test_an_unreadable_file_lists_with_its_error_beside_the_others(home: Path) -> None:
    locked = home / "seeds" / "locked.md"
    shutil.copy(home / "seeds" / "main-street.md", locked)
    locked.chmod(0)
    listed = request(home, "GET", "/seeds")
    opened = request(home, "GET", "/seeds/locked.md")
    assert listed.status_code == 200
    assert 'class="problem"' in row(listed.text, "locked.md")
    assert 'class="problem"' not in row(listed.text, "main-street.md")
    assert opened.status_code == 200 and problem(opened.text)
    assert '<textarea name="text"' not in opened.text


def test_files_deleted_while_the_list_loads_are_left_out(home: Path) -> None:
    seeds, stop = home / "seeds", threading.Event()

    def churn() -> None:
        while not stop.is_set():
            for i in range(20):
                (seeds / f"churn-{i}.md").write_text("---\nquestion: Gone soon?\n---\n")
            for i in range(20):
                (seeds / f"churn-{i}.md").unlink()

    thread = threading.Thread(target=churn)
    thread.start()
    try:
        statuses = [request(home, "GET", "/seeds").status_code for _ in range(30)]
    finally:
        stop.set()
        thread.join()
    assert statuses == [200] * 30


def test_a_save_or_new_file_in_a_read_only_folder_is_refused_beside_the_editor(
    home: Path,
) -> None:
    seeds, file = home / "seeds", home / "seeds" / "brookfield.md"
    before, modified = file.read_bytes(), loaded(home, "brookfield.md")
    file.chmod(0o444)
    seeds.chmod(0o555)
    try:
        form = {"text": "typed in the editor", "modified": modified}
        saved = request(home, "POST", "/seeds/brookfield.md", form)
        made = request(home, "POST", "/seeds/new", {"name": "fresh", "text": "typed anew"})
    finally:
        seeds.chmod(0o755)
        file.chmod(0o644)
    assert saved.status_code == 400 and problem(saved.text)
    assert editing(saved.text) == "typed in the editor"
    assert made.status_code == 400 and problem(made.text)
    assert "typed anew" in made.text
    assert file.read_bytes() == before and not (seeds / "fresh.md").exists()


def test_a_crlf_file_parses_as_the_cli_reads_it_and_saves_with_lf_endings(home: Path) -> None:
    for folder, name in (("seeds", "main-street.md"), ("audiences", "cycling-commuters.md")):
        file = home / folder / name
        lf = file.read_bytes()
        file.write_bytes(lf.replace(b"\n", b"\r\n"))
        listed = row(html.unescape(request(home, "GET", f"/{folder}").text), name)
        assert 'class="problem"' not in listed
        if folder == "seeds":
            cli = parse_seed(file.read_text(encoding="utf-8"))
            assert cli.question is not None and cli.question in listed
        page = request(home, "GET", f"/{folder}/{name}").text
        assert problem(page) == ""
        typed = editing(page).replace("\n", "\r\n")
        form = {"text": typed, "modified": loaded(home, name, folder)}
        assert request(home, "POST", f"/{folder}/{name}", form).status_code == 303
        assert file.read_bytes() == lf


def test_a_link_to_a_file_outside_the_folder_is_neither_read_nor_written(home: Path) -> None:
    outside = home / "outside.md"
    secret = "---\nquestion: Secret outside the folder?\n---\n"
    outside.write_text(secret)
    (home / "seeds" / "link.md").symlink_to(outside)
    listed = request(home, "GET", "/seeds")
    assert listed.status_code == 200 and 'class="problem"' in row(listed.text, "link.md")
    for path in ("/seeds", "/seeds/link.md", "/seeds/new?from=link.md"):
        assert "Secret outside" not in request(home, "GET", path).text
    form = {"text": "written through the link", "modified": str(outside.stat().st_mtime_ns)}
    assert request(home, "POST", "/seeds/link.md", form).status_code == 400
    assert outside.read_text() == secret


def test_a_folder_that_is_a_link_to_another_folder_lists_and_saves(home: Path) -> None:
    repo = home / "repo"
    repo.mkdir()
    (home / "seeds").rename(repo / "seeds")
    (home / "seeds").symlink_to(repo / "seeds")
    listed = request(home, "GET", "/seeds").text
    assert 'class="problem"' not in row(listed, "main-street.md")
    text = "---\nquestion: Saved through the folder link?\n---\n"
    form = {"text": text, "modified": loaded(home, "main-street.md")}
    assert request(home, "POST", "/seeds/main-street.md", form).status_code == 303
    assert (repo / "seeds" / "main-street.md").read_text() == text


def test_text_sent_as_a_file_upload_is_refused(home: Path) -> None:
    before = {p: p.read_bytes() for p in home.rglob("*.md")}
    upload = {"text": ("part.txt", b"uploaded")}
    made = request(home, "POST", "/seeds/new", {"name": "fresh"}, upload)
    form = {"modified": loaded(home, "main-street.md")}
    saved = request(home, "POST", "/seeds/main-street.md", form, upload)
    assert made.status_code == 400 and saved.status_code == 400
    assert {p: p.read_bytes() for p in home.rglob("*.md")} == before
