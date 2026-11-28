"""Synthetic finished Forecasts for scorecard tests and the perf probe.

`uv run python tests/fixtures/seed_forecasts.py [N]` seeds N resolved Forecasts (default 500)
into the store under $POLLOI_HOME.
"""

import random
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from datetime import date

from polloi import config, forecast, poll, runs
from polloi.engines import ModelRef
from polloi.store import now, open_db

GEMMA, GPT, DEEPSEEK, DEEPSEEK_PRO = (
    ModelRef.parse(f"ollama-cloud:{m}")
    for m in ("gemma4", "gpt-oss:20b", "deepseek-v4.1-flash", "deepseek-v4-pro")
)
QUESTION = "Will work to close Brookfield's Main Street start before 1 March 2027?"


def rendered(card: forecast.Scorecard) -> str:
    """The scorecard as `polloi scorecard` prints it, for a store whose runs are all finished."""

    def unexpected(a: forecast.Asked) -> str:
        raise AssertionError(f"run {a.run} is not done")

    return forecast.render(card, unexpected)


def add(
    db: sqlite3.Connection,
    estimates: Mapping[ModelRef, Sequence[int | Sequence[int] | None]],
    *,
    options: Sequence[str] = (),
    ordered: bool = False,
    outcome: forecast.Outcome | str | None = None,
    reference: forecast.Reference | forecast.SharesReference | None = None,
    reask: str | None = None,
    text: str = QUESTION,
    resolves: date = date(2027, 3, 1),
) -> str:
    """A finished Forecast run whose Estimates answer each model's whole percents, None being
    an Estimate with no valid answer, and one `calls` row per answer. With `options`, each
    Estimate gives a whole percent per option, in option order."""
    spec = poll.Poll(
        "seeded",
        poll.Forecast(date(2026, 11, 17), resolves, tuple(options), ordered),
        text,
        "A Seed.",
        7,
        tuple(estimates),
        batch=False,
    )
    run = runs.create(db, "poll", {**spec.params(), "report_model": "ollama-cloud:gemma4"})
    answers = [(m, p) for m, ps in estimates.items() for p in ps]
    asks = [
        poll.Ask(f"estimate:{m}#{i}", poll.ESTIMATE, m, None, tuple(options))
        for i, (m, _) in enumerate(answers)
    ]
    poll.save_asks(db, run.id, asks)
    for ask, (model, p) in zip(asks, answers, strict=True):
        poll.save_answer(db, run.id, ask.item, _answer(p, options))
        db.execute(
            "INSERT INTO calls (run_id, item, attempt, engine, model, model_version, tokens_in,"
            " tokens_out, cost, started_at, ended_at, status, content)"
            " VALUES (?, ?, 0, ?, ?, ?, 300, 60, 0.0001, ?, ?, ?, '{}')",
            (
                run.id,
                ask.item,
                model.engine,
                str(model),
                f"{model.model.served}@seeded",
                now(),
                now(),
                "missing" if p is None else "ok",
            ),
        )
    forecast.link(db, run.id, reask, reference)
    runs.advance(db, runs.advance(db, run, runs.RunState.RUNNING), runs.RunState.DONE)
    if outcome:
        forecast.record(db, run.id, outcome, None, resolves)
    return run.id


def _answer(p: int | Sequence[int] | None, options: Sequence[str]) -> poll.Answer | poll.Missing:
    if p is None:
        return poll.MISSING
    if isinstance(p, int):
        return {"probability": p / 100, "reasoning": "seeded"}
    shares = {o: s / sum(p) for o, s in zip(options, p, strict=True)}
    return {"shares": shares, "reasoning": "seeded"}


def main(n: int) -> None:
    home = config.home()
    db = open_db(home)
    rng = random.Random(7)
    db.execute("BEGIN IMMEDIATE")
    for i in range(n):
        p = rng.randint(1, 99)
        add(
            db,
            {
                m: [min(99, max(1, p + rng.randint(-10, 10))) for _ in range(3)]
                for m in (GEMMA, GPT, DEEPSEEK)
            },
            outcome=forecast.Outcome.YES if rng.random() < p / 100 else forecast.Outcome.NO,
            reference=forecast.Reference(rng.randint(1, 99) / 100, "seeded market")
            if i % 2
            else None,
            text=f"Seeded question {i}?",
        )
    db.execute("COMMIT")
    print(f"Seeded {n} resolved Forecasts into {home / 'polloi.db'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
