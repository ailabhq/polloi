"""A run's Report prose: the Report model's call, the Judge's call on its sentences, and for a
Report kind that opts in, a second summary and the Judge's call on it. Each call is made only
once the one before it has a final answer in `calls`, and each Report kind words what the
outcome leaves out."""

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from openai.types.chat import ChatCompletionMessageParam

from polloi.engines import Caller, Missing, ModelRef, prompt_tokens
from polloi.ledger import answered
from polloi.report import judge, report_model

if TYPE_CHECKING:
    from polloi.runs import Run

ITEM = "report"
AGAIN = "report:again"
"""The Report model's second summary, asked when the Judge passed no sentence of the first."""
UNJUDGED = "No judge passed the Report model's prose, so this Report leaves it out."

type Messages = list[ChatCompletionMessageParam]
type JudgeAsk = Callable[[Sequence[str]], Messages]
"""The Judge's messages for the sentences it checks, under the Report kind's rule."""


class NoReport(Exception):
    """Why a finished run's Report cannot be written, in one line for the user."""


class Unwritable(NoReport):
    """The Report file cannot be written, though the run could write one."""


@dataclass(frozen=True, kw_only=True)
class Tokens:
    """Estimated tokens of a call, for the cost estimate."""

    out: int
    """Reply tokens, also booked before the call is sent."""
    into: int | None = None
    """Prompt tokens; None counts the call's own messages."""


@dataclass(frozen=True)
class Again[P]:
    """A second summary, for a Report kind that asks for one when the Judge passes too little."""

    wanted: Callable[[P], bool]
    """Whether the kept prose needs a second summary."""
    messages: Callable[[P, judge.Verdicts], Messages]
    read: Callable[[Any], str]
    """The second summary; raises ValueError when the reply has no valid one."""


@dataclass(frozen=True)
class Request[P]:
    """One run's Report prose, as its Report kind asks for it and judges it."""

    messages: Messages
    read: Callable[[Any], P]
    """The prose; raises ValueError when the reply has no valid prose."""
    sentences: Callable[[Any], list[str]]
    """Every sentence the Judge checks, from the raw reply."""
    drop: Callable[[P, judge.Verdicts], P]
    """The prose without what the Judge flagged."""
    tokens: Tokens
    judge_tokens: Tokens
    judge: JudgeAsk = judge.messages
    again: Again[P] | None = None


@dataclass(frozen=True)
class Unasked:
    """Nothing to write, or the Report model has not answered yet."""


@dataclass(frozen=True)
class NoProse:
    """The Report model gave no valid prose."""


@dataclass(frozen=True)
class Unjudged:
    """The Judge has not answered yet, or gave no valid verdicts."""


@dataclass(frozen=True)
class Retry:
    """The second summary and the Judge's verdicts on it."""

    summary: str
    flagged: judge.Verdicts


@dataclass(frozen=True)
class Kept[P]:
    prose: P
    kept: P
    """`prose` without what the Judge flagged."""
    flagged: judge.Verdicts
    again: Retry | None = None
    """None unless the second summary and the Judge's verdicts on it are both answered."""


type Outcome[P] = Unasked | NoProse | Unjudged | Kept[P]


@dataclass(frozen=True)
class _Call:
    """A Report-model or Judge call the run has still to make."""

    item: str
    ref: ModelRef
    messages: Messages
    parse: Callable[[Any], object]
    tokens: Tokens


def _verdicts[P](
    db: sqlite3.Connection, run: "Run", item: str, said: list[str], request: Request[P]
) -> judge.Verdicts | Missing | _Call:
    """The Judge's verdicts on `said`, or its call still to make. No sentence needs no call."""
    if not said:
        return {}
    check = partial(judge.read, said)
    flagged = answered(db, run.id, item, check)
    if flagged is None:
        ref = judge.model(report_model.model(run))
        return _Call(item, ref, request.judge(said), check, request.judge_tokens)
    return flagged


def _state[P](
    db: sqlite3.Connection, run: "Run", request: Request[P] | None
) -> tuple[Outcome[P], _Call | None]:
    """The outcome as `calls` holds it, read against the run as it is now, and the call it
    makes next. An answer that passed an earlier version's checks and fails today's is no valid
    answer."""
    if request is None:
        return Unasked(), None
    read, sentences = request.read, request.sentences
    found = answered(db, run.id, ITEM, lambda reply: (read(reply), sentences(reply)))
    if found is None:
        ref = report_model.model(run)
        return Unasked(), _Call(ITEM, ref, request.messages, read, request.tokens)
    if isinstance(found, Missing):
        return NoProse(), None
    prose, said = found
    flagged = _verdicts(db, run, judge.ITEM, said, request)
    if not isinstance(flagged, Mapping):
        return Unjudged(), flagged if isinstance(flagged, _Call) else None
    kept = Kept(prose, request.drop(prose, flagged), flagged)
    again = request.again
    if again is None or not again.wanted(kept.kept):
        return kept, None
    summary = answered(db, run.id, AGAIN, again.read)
    if summary is None:
        sent = again.messages(prose, flagged)
        return kept, _Call(AGAIN, report_model.model(run), sent, again.read, request.tokens)
    if isinstance(summary, Missing):
        return kept, None
    reflagged = _verdicts(db, run, judge.AGAIN, judge.sentences(summary), request)
    if isinstance(reflagged, _Call):
        return kept, reflagged
    if isinstance(reflagged, Missing):
        return kept, None
    return Kept(prose, kept.kept, flagged, Retry(summary, reflagged)), None


def outcome[P](db: sqlite3.Connection, run: "Run", request: Request[P] | None) -> Outcome[P]:
    return _state(db, run, request)[0]


def _into(tokens: Tokens, messages: Sequence[ChatCompletionMessageParam]) -> int:
    return prompt_tokens(messages) if tokens.into is None else tokens.into


def _add(cost: dict[str, float], ref: ModelRef, tokens_in: int, tokens_out: int) -> None:
    cost[ref.engine] = cost.get(ref.engine, 0.0) + ref.model.cost(tokens_in, tokens_out)


def _written_and_judged(
    cost: dict[str, float],
    writer: ModelRef,
    tokens_in: int,
    tokens: Tokens,
    judge_tokens: Tokens,
    ask: JudgeAsk,
) -> dict[str, float]:
    _add(cost, writer, tokens_in, tokens.out)
    _add(cost, judge.model(writer), _into(judge_tokens, ask([])), judge_tokens.out)
    return cost


def ahead(
    run: "Run",
    tokens: Tokens,
    judge_tokens: Tokens,
    tokens_in: int,
    judge: JudgeAsk = judge.messages,
) -> dict[str, float]:
    """A Report-model call with `tokens_in` prompt tokens and the Judge's call after it."""
    return _written_and_judged({}, report_model.model(run), tokens_in, tokens, judge_tokens, judge)


def estimate(
    db: sqlite3.Connection,
    run: "Run",
    request: Request[Any] | None,
    cost: dict[str, float] | None = None,
) -> dict[str, float]:
    """`cost` plus the next call the run has still to make, and the Judge's call that follows
    a Report-model call."""
    cost = {} if cost is None else cost
    call = _state(db, run, request)[1]
    if call is None or request is None:
        return cost
    tokens_in = _into(call.tokens, call.messages)
    if call.item in (ITEM, AGAIN):
        return _written_and_judged(
            cost, call.ref, tokens_in, call.tokens, request.judge_tokens, request.judge
        )
    _add(cost, call.ref, tokens_in, call.tokens.out)
    return cost


async def work(caller: Caller, run: "Run", request: Request[Any] | None) -> None:
    """Each call in turn, each only if the run has no final answer to it."""
    while (call := _state(caller.db, run, request)[1]) is not None:
        if call.item == ITEM:
            caller.db.execute(
                "INSERT OR REPLACE INTO report_prompts (run_id, messages) VALUES (?, ?)",
                (run.id, json.dumps(call.messages, ensure_ascii=False)),
            )
        await caller.call_json(
            run.id, call.item, call.ref, call.messages, call.parse, tokens_out=call.tokens.out
        )
