"""A Follow-up's turns: the user's messages in `followup_turns`, and each reply as the run's
`calls` row for item `turn:<n>`, so no reply is stored twice. `runs` drives a turn's call
through the estimate, work and tally here, as it drives every run kind's."""

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from openai.types.chat import ChatCompletionMessageParam

from polloi import inputs, ledger
from polloi.engines import Caller, Missing, ModelRef, prompt_tokens

if TYPE_CHECKING:
    from polloi.runs import OnProgress, Run, Tally

KIND = "followup"
MAX_TURNS = 20
"""Replied turns a Follow-up may hold, to limit its context length and drift."""
TOKENS_OUT = 600
"""Reply tokens a turn's estimate books: about a reply of the longest a Voice may give."""
REPLY = 'Reply as JSON: {"reply": "<what you say back, in your own words>"}'


def parse_reply(reply: Any) -> str:
    text: object = cast(dict[str, Any], reply).get("reply") if isinstance(reply, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'expected {{"reply": "<text>"}}, got {reply!r}')
    text = text.strip()
    if len(text) > inputs.MAX_VOICE:
        raise ValueError(f"the reply is longer than {inputs.MAX_VOICE:,} characters")
    return text


@dataclass(frozen=True)
class Turn:
    number: int
    message: str
    reply: str | Missing | None
    """MISSING after every check failed; None while it has no reply, in flight or stopped."""
    version: str | None
    """The model version that replied."""


def load(db: sqlite3.Connection, run_id: str) -> list[Turn]:
    rows = db.execute(
        "SELECT t.turn, t.message, (SELECT c.model_version FROM calls c WHERE c.run_id = t.run_id"
        " AND c.item = 'turn:' || t.turn AND c.status IN ('ok', 'missing') ORDER BY c.id DESC"
        " LIMIT 1) FROM followup_turns t WHERE t.run_id = ? ORDER BY t.turn",
        (run_id,),
    ).fetchall()
    return [
        Turn(n, message, ledger.answered(db, run_id, item(n), parse_reply), version)
        for n, message, version in rows
    ]


def item(turn: int) -> str:
    return f"turn:{turn}"


def replied(turns: Sequence[Turn]) -> int:
    """The turns that count toward a Follow-up's cap: those with a reply."""
    return sum(isinstance(t.reply, str) for t in turns)


@dataclass(frozen=True)
class Ask:
    """The call that asks one turn's message, with the whole conversation before it."""

    turn: int
    model: ModelRef
    messages: list[ChatCompletionMessageParam]

    def cost(self) -> float:
        return self.model.model.cost(prompt_tokens(self.messages), TOKENS_OUT)


def ask(run: "Run", turns: Sequence[Turn], message: str) -> Ask:
    """`message` as the last turn again when that has no reply, else as the next turn."""
    before = turns[:-1] if turns and turns[-1].reply is None else turns
    said = [(t.message, t.reply) for t in before if isinstance(t.reply, str)]
    number = before[-1].number + 1 if before else 1
    return Ask(
        number, ModelRef.parse(run.params["model"]), messages(run.params["context"], said, message)
    )


def messages(
    context: Mapping[str, str], said: Sequence[tuple[str, str]], message: str
) -> list[ChatCompletionMessageParam]:
    """The run's system prompt; then the Persona's record and the framing line, which open the
    first message; then every replied turn so far, and the message with its reply format."""
    asked = [*(m for m, _ in said), message]
    asked[0] = f"{context['record']}\n\n{context['framing']}\n\n{asked[0]}"
    asked[-1] = f"{asked[-1]}\n\n{REPLY}"
    sent: list[ChatCompletionMessageParam] = [{"role": "system", "content": context["system"]}]
    for i, text in enumerate(asked):
        sent.append({"role": "user", "content": text})
        if i < len(said):
            reply = json.dumps({"reply": said[i][1]}, ensure_ascii=False)
            sent.append({"role": "assistant", "content": reply})
    return sent


def _open(db: sqlite3.Connection, run: "Run") -> Ask | None:
    """The stored last turn's call, while it has no reply."""
    turns = load(db, run.id)
    if not turns or turns[-1].reply is not None:
        return None
    return ask(run, turns, turns[-1].message)


def estimate(db: sqlite3.Connection, run: "Run") -> dict[str, float]:
    asked = _open(db, run)
    return {asked.model.engine: asked.cost()} if asked else {}


async def work(caller: Caller, run: "Run", progress: "OnProgress") -> None:
    asked = _open(caller.db, run)
    progress(0, 1)
    if asked:
        await caller.call_json(
            run.id,
            item(asked.turn),
            asked.model,
            asked.messages,
            parse_reply,
            tokens_out=TOKENS_OUT,
            lead="",
        )
    progress(1, 1)


def tally(db: sqlite3.Connection, run: "Run") -> "Tally":
    """The turn in hand: settled once the last turn has its final answer."""
    last = db.execute(
        "SELECT MAX(turn) FROM followup_turns WHERE run_id = ?", (run.id,)
    ).fetchone()[0]
    settled = last is not None and ledger.answered(db, run.id, item(last), parse_reply) is not None
    return int(settled), 1, None


def verdict(db: sqlite3.Connection, run: "Run") -> str | None:
    """Why the last turn has no reply, as `runs.stop` noted when it ended the turn; None once
    the turn has its final answer."""
    settled, _, _ = tally(db, run)
    return None if settled else run.note


def drop_unsent(db: sqlite3.Connection, run_id: str) -> bool:
    """Delete the last turn when no call of it went out, so the conversation keeps only what
    reached the engine. Returns whether any turn is left."""
    db.execute(
        "DELETE FROM followup_turns WHERE run_id = ?1"
        " AND turn = (SELECT MAX(turn) FROM followup_turns WHERE run_id = ?1)"
        " AND NOT EXISTS (SELECT 1 FROM calls WHERE run_id = ?1 AND item = 'turn:' || turn)",
        (run_id,),
    )
    return (
        db.execute("SELECT 1 FROM followup_turns WHERE run_id = ?", (run_id,)).fetchone()
        is not None
    )
