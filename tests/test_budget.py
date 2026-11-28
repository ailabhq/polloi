import signal
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from test_engines import FakeOllama

from polloi import budget, cli, config, runs
from polloi.engines import ENGINES
from polloi.store import now, open_db

NOV = datetime(2026, 11, 15, tzinfo=UTC)
ALLOWANCES = {"ollama-cloud": 60.0, "cash": 5.0}


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return open_db(tmp_path)


def spend(
    db: sqlite3.Connection, started_at: str, cost: float, engine: str = "ollama-cloud"
) -> None:
    """A settled call of another run, booked to the engine's own allowance."""
    run = runs.create(db, "check", {"models": [], "repeat": 1})
    db.execute(
        "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, allowance,"
        " tokens_in, tokens_out, cost, started_at, ended_at, status) VALUES (?, 'i', 0, ?, 'm',"
        " 'v', ?, 0, 0, ?, ?, ?, 'ok')",
        (run.id, engine, ENGINES[engine].allowance, cost, started_at, started_at),
    )


def test_month_spend_counts_only_calls_inside_the_month(db: sqlite3.Connection) -> None:
    spend(db, "2026-10-31T23:59:59.999999+00:00", 1)
    spend(db, "2026-11-01T00:00:00.000000+00:00", 2)
    spend(db, "2026-11-30T23:59:59.999999+00:00", 4)
    spend(db, "2026-12-01T00:00:00.000000+00:00", 8)
    spend(db, "2027-01-01T00:00:00.000000+00:00", 16)
    assert budget.month_spend(db, NOV) == {"ollama-cloud": 6}
    assert budget.month_spend(db, datetime(2026, 12, 31, 23, 59, tzinfo=UTC)) == {"ollama-cloud": 8}


def test_refuses_only_an_estimate_that_would_pass_the_allowance(db: sqlite3.Connection) -> None:
    spend(db, "2026-11-02T10:00:00.000000+00:00", 59.5)
    assert budget.overruns(db, ALLOWANCES, {"ollama-cloud": 0.5}, NOV) == []
    (over,) = budget.overruns(db, ALLOWANCES, {"ollama-cloud": 0.51}, NOV)
    assert str(over) == "ollama-cloud would pass its $60.00 allowance"


def test_last_month_spend_does_not_count_against_this_month(db: sqlite3.Connection) -> None:
    spend(db, "2026-10-30T10:00:00.000000+00:00", 59.9)
    assert budget.overruns(db, ALLOWANCES, {"ollama-cloud": 1.0}, NOV) == []


def test_local_engine_is_free_and_never_refused(db: sqlite3.Connection) -> None:
    assert budget.overruns(db, ALLOWANCES, {"ollama-local": 1000.0}, NOV) == []


def test_full_allowance_stops_the_next_call(db: sqlite3.Connection) -> None:
    spend(db, "2026-11-02T10:00:00.000000+00:00", 60.0)
    with pytest.raises(budget.AllowanceFull, match="ollama-cloud reached its"):
        budget.check_room(db, ALLOWANCES, "ollama-cloud", NOV)
    budget.check_room(db, ALLOWANCES, "ollama-local", NOV)


@pytest.mark.parametrize("value", ["nan", "inf", "-1", '"60"'])
def test_allowance_must_be_a_finite_dollar_amount(tmp_path: Path, value: str) -> None:
    (tmp_path / "config.toml").write_text(f"[allowances]\nollama-cloud = {value}\n")
    with pytest.raises(config.ConfigError, match="allowance ollama-cloud"):
        config.load(tmp_path, env={})


@pytest.fixture
def tiny_allowance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[allowances]\nollama-cloud = 0.000001\n")
    return tmp_path


def test_check_over_the_allowance_exits_3_before_any_call(
    tiny_allowance: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOllama()
    assert cli.main(["models", "check"], transport=fake.transport) == 3
    out = capsys.readouterr().out
    assert "estimate  ollama-cloud" in out
    assert "refused: ollama-cloud would pass its $0.000001 allowance (use --allow-over)" in out
    assert fake.chats == []
    db = open_db(tiny_allowance)
    assert db.execute("SELECT count(*) FROM calls").fetchone()[0] == 0
    (run,) = runs.all_runs(db)
    assert out.endswith(
        f"run {run.id} is saved; start it with: polloi resume {run.id} --allow-over\n"
    )
    assert run.stop_cause == runs.StopCause.ALLOWANCE


def test_allow_over_runs_and_marks_the_run(
    tiny_allowance: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOllama()
    assert cli.main(["models", "check", "--allow-over"], transport=fake.transport) == 0
    assert "3 of 3 models ok" in capsys.readouterr().out
    db = open_db(tiny_allowance)
    (run,) = runs.all_runs(db)
    assert (run.state, run.over_allowance) == (runs.RunState.DONE, "ollama-cloud")
    assert len(fake.chats) == 3


class CutOff(FakeOllama):
    """Ctrl-C lands while the first chat request is in flight."""

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/chat/completions"):
            raise KeyboardInterrupt
        return super().handle(request)


def test_a_call_cut_off_by_ctrl_c_still_counts_in_month_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    assert cli.main(["models", "check"], transport=CutOff().transport) == 128 + signal.SIGINT
    spent = budget.month_spend(open_db(tmp_path), datetime.now(UTC))
    assert spent.get("ollama-cloud", 0.0) > 0


def test_calls_cut_off_show_as_pending_until_a_live_process_runs_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    assert cli.main(["models", "check"], transport=CutOff().transport) == 128 + signal.SIGINT
    db = open_db(tmp_path)
    (run,) = runs.all_runs(db)
    (cut,) = db.execute("SELECT SUM(cost) FROM calls WHERE status = 'pending'").fetchone()
    pending = f"pending   {budget.money(cut)} from interrupted calls"
    capsys.readouterr()

    assert cli.main(["runs", "show", run.id]) == 0
    assert pending in capsys.readouterr().out
    assert cli.main(["models", "check"], transport=CutOff().transport) == 128 + signal.SIGINT
    assert f"{budget.money(cut)} of it pending from interrupted calls" in capsys.readouterr().out

    db.execute("UPDATE runs SET state = 'running' WHERE id = ?", (run.id,))
    assert cli.main(["runs", "show", run.id]) == 0
    assert pending in capsys.readouterr().out, "a process killed mid-call leaves them pending"
    with runs.hold(tmp_path, run.id):
        assert cli.main(["runs", "show", run.id]) == 0
    assert "pending" not in capsys.readouterr().out, "a live process's calls are in flight"


class SpendsWhileResolving(FakeOllama):
    """Another run books `amount` while this one pins its model version."""

    def __init__(self, home: Path, amount: float) -> None:
        super().__init__()
        self.home, self.amount = home, amount

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/show" and self.amount:
            spend(open_db(self.home), now(), self.amount)
            self.amount = 0.0
        return super().handle(request)


def test_a_live_call_that_would_pass_the_allowance_is_never_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[allowances]\nollama-cloud = 0.001\n")
    fake = SpendsWhileResolving(tmp_path, 0.001 - 1e-9)
    check = ["models", "check", "--models", "ollama-cloud:gemma4"]
    assert cli.main(check, transport=fake.transport) == cli.EXIT_PAUSED
    (run,) = [r for r in runs.all_runs(open_db(tmp_path)) if r.state == runs.RunState.PAUSED]
    out = capsys.readouterr().out
    assert "paused: ollama-cloud would pass its $0.0010 allowance" in out
    assert out.endswith(f" · resume with: polloi resume {run.id} --allow-over\n")
    assert run.stop_cause == runs.StopCause.ALLOWANCE
    assert fake.chats == []


def test_a_refusal_names_the_allowance_as_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text("[allowances]\nollama-cloud = 1.765\n")
    spend(open_db(tmp_path), now(), 1.765)
    assert cli.main(["models", "check"], transport=FakeOllama().transport) == cli.EXIT_REFUSED
    assert "ollama-cloud would pass its $1.765 allowance" in capsys.readouterr().out
