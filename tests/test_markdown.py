import re

from polloi.report.markdown import QUOTE_WIDTH, block, quote

SAID = (
    "I ride this street every morning with my kid on the back, and the plan is the first thing"
    " the council has done in years that makes me feel seen. This looks good to me. Get the side"
    " streets sorted too, and the corner by the bakery - it floods"
)


def overlong_quote_lines(body: str) -> list[str]:
    """Quote lines that glow at 80 columns wraps out of the quote bar: longer than QUOTE_WIDTH
    with more than one word. One word longer than that, such as a URL, is kept whole."""
    return [
        line
        for line in body.splitlines()
        if line.startswith(">")
        and len(line) > len("> ") + QUOTE_WIDTH
        and " " in line.removeprefix("> ")
    ]


def test_a_long_quote_is_hard_wrapped_inside_the_quote_bar_and_keeps_every_word() -> None:
    lines = quote(*block(f"{SAID}\n\nSecond paragraph."))
    assert len(lines) > 3
    assert all(re.match(r"^> \S|^>$", line) for line in lines)
    assert all(len(line) <= len("> ") + QUOTE_WIDTH for line in lines)
    blank = lines.index(">")
    said = " ".join(line.removeprefix("> ") for line in lines[:blank])
    assert said.replace("\\-", "-") == SAID
    assert lines[blank + 1 :] == ["> Second paragraph."]


def test_a_wrapped_line_that_starts_with_a_marker_cannot_open_a_list() -> None:
    lines = quote(*block("x" * (QUOTE_WIDTH - 1) + " - not a list, 1. nor this"))
    assert lines[1] == "> \\- not a list, 1. nor this"
