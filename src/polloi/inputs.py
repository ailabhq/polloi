"""The boundary for text that a user's file or a model's reply hands polloi. Parsers of such text
read front matter, check names that must differ, and hold sizes to the caps here, so every
input meets the same rules."""

import re
import reprlib
from collections.abc import Callable, Iterable
from typing import Any, cast

import yaml

MAX_DEPTH = 100
"""The most mappings and lists front matter may nest, counting the top mapping as one."""
MAX_PANEL = 2_000
"""The most Personas one Panel holds, the size up to which a niche draw's refusals are
promised within 5 seconds. Past it a draw costs seconds and hundreds of MB for Personas no
Poll or Simulation asks."""
MAX_VOICE = 2_000
"""The most characters in a Voice's words. A Voice is asked for one or two sentences and an
Expert for 80 to 150 words, so a longer reply is a model running on; it counts as not valid,
and the Voice is asked again."""
FRONT_MATTER = re.compile(r"\A---[ \t]*\n(?:(.*?)\n)??---[ \t]*(?:\n(.*))?\Z", re.DOTALL)
FIRST_LINE = 2
"""The file line that front matter starts on, after the opening ---."""


class InputError(ValueError):
    """Text from a user's file or a model's reply that polloi refuses."""


def front_matter(text: str, kind: str, name: str | None) -> tuple[dict[Any, Any], str]:
    """The front matter mapping of a Markdown file and the text below it, stripped. `kind`
    names the file in a refusal, such as "a Seed file"; `name` is its path, for the line a
    YAML error points to."""
    match = FRONT_MATTER.match(text.removeprefix("\ufeff"))
    if match is None:
        raise InputError(f"{kind} starts with YAML front matter between --- lines")
    loader: Any = _Loader(match[1] or "")
    loader.kind, loader.name = kind, name
    try:
        loaded: Any = loader.get_single_data()
    except yaml.YAMLError as e:
        raise InputError(_syntax(e, name)) from None
    finally:
        loader.dispose()
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise InputError("the front matter must be a YAML mapping")
    return cast(dict[Any, Any], loaded), (match[2] or "").strip()


def clashes(values: Iterable[str], key: Callable[[str], str] | None = None) -> list[str]:
    """The values given more than once, as `key` reads them, one entry per thing named, such
    as `'a' and 'A'`."""
    same: dict[str, list[str]] = {}
    for value in values:
        same.setdefault(key(value) if key else value, []).append(value)
    return [" and ".join(dict.fromkeys(map(reprlib.repr, s))) for s in same.values() if len(s) > 1]


def unique(values: Iterable[str], what: str, key: Callable[[str], str] | None = None) -> None:
    """Refuses values that name one thing twice, as `key` reads them, such as two Events
    with one label."""
    if found := clashes(values, key):
        raise InputError(f"{what} must differ; {'; '.join(found)} given more than once")


def _at(name: str | None, line: int) -> str:
    return f"{name}:{line}" if name else f"line {line}"


def _syntax(error: yaml.YAMLError, name: str | None) -> str:
    """One line for a YAML error, where PyYAML's own runs to 8 with the text it quotes."""
    mark: Any = None
    problem = (str(error).splitlines() or [type(error).__name__])[0]
    if isinstance(error, yaml.MarkedYAMLError):
        mark = error.problem_mark or error.context_mark
        problem = error.problem or error.context or problem
    text = f"the front matter is not valid YAML: {problem}"
    if mark is not None:
        return f"{_at(name, mark.line + FIRST_LINE)}: {text}"
    return f"{name}: {text}" if name else text


class _Loader(yaml.SafeLoader):
    """Refuses a key given twice in one mapping, which YAML would quietly keep the last of;
    aliases, since a few nested ones expand into a value too big to show; and mappings and
    lists nested past MAX_DEPTH, since each costs the reader a stack frame."""

    depth = 0
    kind = ""
    name: str | None = None

    def compose_node(self, parent: Any, index: Any) -> Any:
        events: Any = self
        if events.check_event(yaml.AliasEvent):
            raise InputError(
                f"{self.kind} cannot use YAML aliases such as *{events.peek_event().anchor};"
                " write the value out"
            )
        if not events.check_event(yaml.CollectionStartEvent):
            return super().compose_node(parent, index)
        if self.depth == MAX_DEPTH:
            raise InputError(
                f"the front matter nests more than {MAX_DEPTH} levels deep; the most {self.kind}"
                f" may nest is {MAX_DEPTH}"
            )
        self.depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = super().construct_mapping(node, deep=deep)
        if len(mapping) < len(node.value):
            constructor: Any = self
            seen: set[Any] = set()
            for key_node, _ in node.value:
                key: Any = constructor.construct_object(key_node, deep=deep)
                if key in seen:
                    raise InputError(
                        f"{_at(self.name, key_node.start_mark.line + FIRST_LINE)}: the front"
                        f" matter gives {reprlib.repr(key)} twice in one mapping; keep one"
                    )
                seen.add(key)
        return mapping
