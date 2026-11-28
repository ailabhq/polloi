import contextlib
import json
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from openai.types.chat import ChatCompletionMessageParam

from polloi.engines import Caller, Missing, ModelRef
from polloi.panels.cards import Material, PersonaCard
from polloi.panels.persona import identity
from polloi.seed import Event
from polloi.sim.forum import Act, Vote, Write

WINDOW = 3
"""Rounds a Persona remembers, as chat turns."""
MAX_VOTES = 3
NO_REPLY = "no reply"
TOKENS_OUT = 80
"""Estimated reply tokens of a turn."""
Gate = Literal["read", "post", "post_or_reply"]
"""What a turn may write: nothing, only a new post, or a new post or a reply."""

STANCE = (
    "Also say privately where you stand now on: {question}\n"
    "0 means strongly against, 10 strongly for. Nobody else sees this number."
)
WORDS = 30
"""Each feed item costs its tokens four times over, once now and once in each remembered round;
at 40 words a gemma4 call reached 3,604 input tokens, past the 3,600 budget."""
CHARS = 240
"""Words alone let text without spaces through whole, such as a long URL or Chinese or Japanese.
The longest 30-word post in 741 from gemma4, gpt-oss, and deepseek runs was 189 characters."""
FIRST_WRITE = (
    f"You may write ONE new post of at most {WORDS} words to start the discussion, or nothing.\n"
    "{stance}\n"
    'Reply as JSON: {{"stance": <0-10>, "write": null or {{"reply_to": null, "text": "..."}}}}'
)
WRITE = (
    "You may write ONE new post, OR ONE reply to an item above by its [number], or nothing;"
    f" at most {WORDS} words. You may up- or down-vote up to 3 items above by [number].\n"
    "{stance}\n"
    'Reply as JSON: {{"stance": <0-10>, "write": null or {{"reply_to": <number or null>,'
    ' "text": "..."}}, "votes": [{{"id": <number>, "dir": "up" or "down"}}]}}'
)
POST = (
    f"You may write ONE new post of at most {WORDS} words, or nothing. You may up- or down-vote"
    " up to 3 items above by [number].\n"
    "{stance}\n"
    'Reply as JSON: {{"stance": <0-10>, "write": null or {{"reply_to": null, "text": "..."}},'
    ' "votes": [{{"id": <number>, "dir": "up" or "down"}}]}}'
)
READ = (
    "This round you only read, but you may up- or down-vote up to 3 items above by [number].\n"
    "{stance}\n"
    'Reply as JSON: {{"stance": <0-10>, "votes": [{{"id": <number>, "dir": "up" or "down"}}]}}'
)
FIRST_READ = 'This round you only read.\n{stance}\nReply as JSON: {{"stance": <0-10>}}'
SOLO = '{stance}\nReply as JSON: {{"stance": <0-10>}}'
ASKS: dict[Gate, str] = {"read": READ, "post": POST, "post_or_reply": WRITE}
FIRST_ASKS: dict[Gate, str] = {
    "read": FIRST_READ,
    "post": FIRST_WRITE,
    "post_or_reply": FIRST_WRITE,
}
"""Round 1's feed is empty, so its ask offers no vote and a write there can only be a post."""


def system_prompt(card: PersonaCard[Material], handle: str, situation: str) -> str:
    """The stable prefix: who the Persona is, then the Seed."""
    return (
        f"{identity(card, 'You are role-playing one specific person.')}\n\nYour username on the forum: {handle}.\n\nSituation:\n{situation}\n\n"
        f"Act exactly as this person would, from their own circumstances and views, in their own"
        f" voice, on the forum where people discuss this. Reply with JSON only."
    )


def instruction(round: int, gate: Gate, question: str) -> str:
    template = (FIRST_ASKS if round == 1 else ASKS)[gate]
    return template.format(stance=STANCE.format(question=question))


def solo_feed(round: int, pinned: Sequence[Event]) -> str:
    """A Solo's round: no forum, only the Events pinned in it."""
    events = "".join(f"\nPINNED · {e.source}: {e.text}" for e in pinned)
    return f"Round {round}. You see no forum this round.{events}"


def solo_instruction(question: str) -> str:
    """The forum turn's Stance line as it is, so the forum is a Solo's only difference."""
    return SOLO.format(stance=STANCE.format(question=question))


@dataclass(frozen=True)
class Remembered:
    feed: str
    """The feed the round showed, without what it asked."""
    act: Act | None
    """None when the round got no valid reply."""


def turn_messages(
    system: str, memory: Sequence[Remembered], feed: str, ask: str
) -> list[ChatCompletionMessageParam]:
    """Card and Seed, then the last WINDOW rounds' feeds and replies as chat turns, then this
    round's feed and what it asks."""
    messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
    for past in memory[-WINDOW:]:
        reply = json.dumps(past.act.to_json(), ensure_ascii=False) if past.act else NO_REPLY
        messages.append({"role": "user", "content": past.feed})
        messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": f"{feed}\n\n{ask}"})
    return messages


def parse_act(visible: Collection[int], gate: Gate) -> Callable[[Any], Act]:
    """The schema check. Only a missing or invalid Stance fails a reply. Stances are the data a
    Simulation measures, so a stray action must not cost one.

    These are dropped, and the Stance kept: a write from a Persona the gate kept from writing;
    a reply from a turn offered only a new post; a write not shaped as the prompt asks; a reply
    to an item outside this feed, which in round 1 is any reply; votes not in a list; a vote not
    shaped as the prompt asks, such as a bare number, "Up", or an id in non-ASCII digits; a vote
    on an item outside this feed; a second vote on one item; and votes past the third. gpt-oss
    votes on and answers items it remembers from earlier feeds.

    A kept write is cut to WORDS words with its line breaks flattened to spaces, so a verbose
    model cannot grow later prompts and no text can pose as another feed line.
    """
    targets = visible if gate == "post_or_reply" else ()

    def parse(reply: Any) -> Act:
        if not isinstance(reply, dict):
            raise ValueError(f"expected a JSON object, got {reply!r}")
        data = cast(dict[str, Any], reply)
        write = None if gate == "read" else _write(data.get("write"), targets)
        return Act(_stance(data.get("stance")), write, _votes(data.get("votes"), visible))

    return parse


def _stance(value: Any) -> float:
    if isinstance(value, str):
        with contextlib.suppress(ValueError):
            value = float(value)
    if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value <= 10:
        raise ValueError(f"stance must be a number from 0 to 10, got {value!r}")
    return float(value)


def _id(value: Any) -> int | None:
    if isinstance(value, str):
        digits = value.strip().lstrip("#")
        return int(digits) if digits.isascii() and digits.isdigit() else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _write(value: Any, visible: Collection[int]) -> Write | None:
    if not isinstance(value, dict):
        return None
    data = cast(dict[str, Any], value)
    text: Any = data.get("text")
    words = text.split()[:WORDS] if isinstance(text, str) else []
    target: Any = data.get("reply_to")
    reply_to = None if target is None else _id(target)
    if not words or (target is not None and reply_to not in visible):
        return None
    return Write(" ".join(words)[:CHARS], reply_to)


def _votes(value: Any, visible: Collection[int]) -> tuple[Vote, ...]:
    votes: dict[int, Vote] = {}
    for item in cast(list[Any], value) if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        vote = cast(dict[str, Any], item)
        target, direction = _id(vote.get("id")), vote.get("dir")
        if target is None or target not in visible or target in votes:
            continue
        if direction in ("up", "down"):
            votes[target] = Vote(target, direction == "up")
        if len(votes) == MAX_VOTES:
            break
    return tuple(votes.values())


async def persona_turn(
    caller: Caller,
    run_id: str,
    item: str,
    model: ModelRef,
    messages: Sequence[ChatCompletionMessageParam],
    visible: Collection[int],
    gate: Gate,
) -> Act | Missing:
    return await caller.call_json(
        run_id, item, model, messages, parse_act(visible, gate), tokens_out=TOKENS_OUT
    )
