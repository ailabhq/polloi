import fcntl
import html
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest
from test_ui_guard import HOSTS, OWN, PORT, fetch

from polloi import config, runs
from polloi.config import ConfigError
from polloi.engines import ModelRef
from polloi.store import connect, migrate, now, open_db
from polloi.ui import app
from polloi.ui.launch import serve

SAME_ORIGIN: dict[str, str | None] = {"host": HOSTS["own"], "sec-fetch-site": "same-origin"}
POLLOI = [sys.executable, "-c", "import sys; from polloi.cli import main; sys.exit(main())"]


def _ctrl_c(home: Path, pauses: tuple[float, ...]) -> tuple[int, str, str]:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    ui = subprocess.Popen(
        [*POLLOI, "ui", "--no-browser", "--port", str(port)],
        env={**os.environ, "POLLOI_HOME": str(home)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert ui.stdout is not None
    for line in ui.stdout:
        if f"http://127.0.0.1:{port}/" in line:
            break
    for pause in pauses:
        time.sleep(pause)
        ui.send_signal(signal.SIGINT)
    after, err = ui.communicate(timeout=30)
    return ui.returncode, after, err


@pytest.mark.parametrize(
    "pauses",
    [(0,), (0.2, 0.02), (0.2, 0.02, 0.02)],
    ids=["once the moment the URL shows", "twice", "three times"],
)
def test_ctrl_c_pressed_any_number_of_times_exits_0_without_a_traceback(
    tmp_path: Path, pauses: tuple[float, ...]
) -> None:
    homes = [tmp_path / str(i) for i in range(12)]
    with ThreadPoolExecutor(len(homes)) as pool:
        stops = list(pool.map(partial(_ctrl_c, pauses=pauses), homes))
    assert stops == [(0, "", "")] * len(homes)


def test_ctrl_c_with_a_lock_the_ui_cannot_read_exits_0_without_a_traceback(tmp_path: Path) -> None:
    home = tmp_path / "home"
    db = open_db(home)
    run = runs.create(db, "check", runs.check_params([ModelRef.parse("ollama-cloud:gemma4")], 1))
    db.close()
    (home / "locks").mkdir()
    (home / "locks" / f"{run.id}.lock").mkdir()
    assert _ctrl_c(home, (0,)) == (0, "", "")


def test_a_second_launch_points_at_the_running_ui_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "locks").mkdir()
    with open(tmp_path / "locks" / "ui.lock", "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.write("4242 8650")
        held.flush()
        assert serve(tmp_path, 9000, open_browser=False) == 0
    assert "already running at http://127.0.0.1:8650/ (pid 4242)" in capsys.readouterr().out


@pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0"])
def test_a_port_another_program_serves_exits_2_without_moving(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], address: str
) -> None:
    with socket.socket() as other:
        other.bind((address, 0))
        other.listen()
        port = other.getsockname()[1]
        assert serve(tmp_path, port, open_browser=False) == 2
    assert f"port {port} is in use; pass --port" in capsys.readouterr().err


def test_a_broken_config_stops_the_launch_with_exit_2(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text("[engines\n")
    assert serve(tmp_path, PORT, open_browser=False) == 2


def test_an_unknown_migration_shows_the_restart_banner_and_refuses_every_post(
    tmp_path: Path,
) -> None:
    migrate(tmp_path)
    ui = app.create(tmp_path, PORT)
    assert fetch(ui, "POST", "/", SAME_ORIGIN).status_code != 409
    connect(tmp_path).execute("INSERT INTO migrations VALUES ('999_future.sql', ?)", (now(),))
    assert fetch(ui, "POST", "/", SAME_ORIGIN).status_code == 409
    assert app.RESTART in fetch(ui, "GET", "/", {"host": HOSTS["own"]}).text


def test_a_broken_config_shows_on_the_page_until_it_is_fixed(tmp_path: Path) -> None:
    migrate(tmp_path)
    ui = app.create(tmp_path, PORT)
    (tmp_path / "config.toml").write_text("[allowances]\ncash = -1\n")
    with pytest.raises(ConfigError) as broken:
        config.load(tmp_path)
    page = fetch(ui, "GET", "/", {"host": HOSTS["own"]})
    assert page.status_code == 200
    assert html.escape(str(broken.value)) in page.text
    (tmp_path / "config.toml").write_text("[allowances]\ncash = 1\n")
    fixed = fetch(ui, "GET", "/", {"host": HOSTS["own"]}).text
    assert html.escape(str(broken.value)) not in fixed


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a read-only folder anyway")
def test_a_store_the_ui_cannot_read_gets_a_plain_error_page(tmp_path: Path) -> None:
    home = tmp_path / "home"
    migrate(home)
    ui = app.create(home, PORT)
    home.chmod(0o555)
    try:
        page = fetch(ui, "GET", "/", {"host": HOSTS["own"]})
        post = fetch(ui, "POST", "/", {"host": HOSTS["own"], "origin": OWN})
    finally:
        home.chmod(0o755)
    assert page.status_code == post.status_code == 503
    assert "cannot read" in page.text
    assert "Traceback" not in page.text
