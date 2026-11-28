"""Text from the Seed, Personas, Experts, and the Report model, placed in a Report so that it
renders as the same words and cannot open a heading, list, quote, fence, rule, table, or HTML."""

import re
import textwrap
from collections.abc import Sequence

_MARKER = re.compile(r"^(\d*)((?<=\d)[.)]|(?<!\d)[#>*+=|~`_:\[-])")
_TICKS = re.compile(r"`+")
QUOTE_WIDTH = 72
"""glow wraps a longer quote line at its own width and drops the last word out of the quote bar;
a 72-character line stays inside the bar at a glow width of 80 columns or more."""


def _unmarked(text: str) -> str:
    return _MARKER.sub(r"\1\\\2", text, count=1)


def _line(text: str) -> str:
    return _unmarked(text.strip().replace("&", "&amp;").replace("<", "&lt;"))


def inline(text: str) -> str:
    """`text` on one line, for a heading, a bullet, a bold title, or an attribution."""
    return _line(" ".join(text.split()))


def block(text: str) -> list[str]:
    """`text` as lines of one or more paragraphs; a blank line stays a paragraph break."""
    return [_line(line) for line in text.splitlines()]


def quote(*lines: str) -> list[str]:
    """Markdown `lines`, such as `block` lines and an attribution, as one quote; "" is a blank
    quote line. Each line is hard-wrapped at QUOTE_WIDTH characters, and a wrapped piece cannot
    open a block. A word longer than QUOTE_WIDTH, such as a URL, stays whole: breaking it would
    change the words quoted and the link."""
    out: list[str] = []
    for line in lines:
        first, *rest = textwrap.wrap(
            line, QUOTE_WIDTH, break_long_words=False, break_on_hyphens=False
        ) or [""]
        out += [f"> {first}".rstrip(), *(f"> {_unmarked(piece)}" for piece in rest)]
    return out


def code(lines: Sequence[str], info: str) -> list[str]:
    """`lines` in a code block whose fence is longer than any run of backticks inside it."""
    fence = "`" * max([3, *(len(t) + 1 for line in lines for t in _TICKS.findall(line))])
    return [f"{fence}{info}", *lines, fence]
