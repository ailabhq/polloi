from dataclasses import dataclass
from typing import Any, cast

from polloi import inputs

KEYS = {"question", "stance_question", "events"}
EVENT_KEYS = {"label", "round", "source", "text"}


class SeedError(inputs.InputError):
    pass


@dataclass(frozen=True)
class Event:
    """Seed text pinned above every feed in its round of a Simulation, and in no other round."""

    label: str
    round: int
    source: str
    """The name Personas see the Event under."""
    text: str


@dataclass(frozen=True)
class Seed:
    question: str | None
    text: str
    """The situation, which goes into every prompt ahead of the question."""
    stance_question: str | None = None
    """What a Simulation's Personas give their private 0 to 10 Stance on."""
    events: tuple[Event, ...] = ()


def parse_seed(text: str, name: str | None = None) -> Seed:
    """`name` is the file's path, for the line a YAML error points to."""
    front, body = inputs.front_matter(text, "a Seed file", name)
    _only(front, KEYS, "front matter key(s)")
    if not body:
        raise SeedError("a Seed file needs the situation as text below its front matter")
    events: Any = front.get("events") or []
    if not isinstance(events, list):
        raise SeedError("events must be a list of Events, each with label, round, source, text")
    parsed = tuple(_event(e) for e in cast(list[Any], events))
    inputs.unique((e.label for e in parsed), "Event labels")
    return Seed(_text(front, "question"), body, _text(front, "stance_question"), parsed)


def _only(raw: dict[Any, Any], allowed: set[str], what: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise SeedError(
            f"unknown {what}: {', '.join(sorted(map(str, unknown)))};"
            f" valid: {', '.join(sorted(allowed))}"
        )


def _text(raw: dict[Any, Any], key: str) -> str | None:
    value: Any = raw.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise SeedError(f"{key} must be text, got {value!r}")
    return value.strip() if value else None


def _event(raw: Any) -> Event:
    if not isinstance(raw, dict):
        raise SeedError(f"an Event must be a mapping with label, round, source, text, got {raw!r}")
    event = cast(dict[Any, Any], raw)
    _only(event, EVENT_KEYS, "Event key(s)")
    missing = [key for key in sorted(EVENT_KEYS) if event.get(key) is None]
    if missing:
        raise SeedError(f"an Event needs {', '.join(missing)}")
    when: Any = event["round"]
    if not isinstance(when, int) or isinstance(when, bool) or when < 2:
        raise SeedError(
            f"Event round must be a whole number from 2, as round 1 shows only the Seed;"
            f" got {when!r}"
        )
    label, source, text = (_text(event, key) or "" for key in ("label", "source", "text"))
    return Event(label, when, source, text)
