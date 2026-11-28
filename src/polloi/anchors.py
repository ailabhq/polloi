"""Anchors: real survey questions with the split their population gave, read from the text a user
supplies, and the block a split Estimate's prompt shows them in.

The text holds one block per Anchor:

    - <question>
      <option> 41% · <option> 52% · <option> 7%
      source: <pollster, survey, field dates>
      population: <who answered>
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from polloi.inputs import clashes
from polloi.refusal import Refusal

MOST = 10
BAND = (90, 110)
"""What an Anchor's percentages may add up to: the band a split Estimate's own reply may."""
SHARE = re.compile(r"(.+?)\s+(\d+(?:\.\d+)?)\s*%")
EXAMPLE = "Yes 41% · No 59%"


@dataclass(frozen=True)
class Anchor:
    question: str
    split: tuple[tuple[str, float], ...]
    """Each option with the percent of the population that gave it, in the order given."""
    source: str
    """The pollster, survey, and field dates."""
    population: str
    """Who answered, as the source names them."""

    def json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "split": dict(self.split),
            "source": self.source,
            "population": self.population,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "Anchor":
        return cls(raw["question"], tuple(raw["split"].items()), raw["source"], raw["population"])


def prompt_block(anchors: Sequence[Anchor]) -> str:
    """The Anchors as a split Estimate reads them, worded as tested in #47: one heading per
    population, in the order the populations first appear."""
    groups: dict[str, list[Anchor]] = {}
    for anchor in anchors:
        groups.setdefault(anchor.population, []).append(anchor)
    return "\n\n".join(
        f"Other questions from the same survey, with how {population} answered:\n"
        + "\n".join(
            f"- {a.question}\n  " + " · ".join(f"{o} {p:g}%" for o, p in a.split) for a in group
        )
        for population, group in groups.items()
    )


def parse_anchors(text: str) -> tuple[Anchor, ...] | list[Refusal]:
    """The Anchors in `text`, or every refusal of it. Spacing, line endings, and a leading byte
    order mark do not matter, so a file and the same text pasted into a form give the same
    Anchors."""
    refused: list[Refusal] = []
    blocks: list[tuple[str, list[str]]] = []
    for n, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = " ".join(raw.split())
        if line.startswith("-"):
            blocks.append((line[1:].strip(), []))
        elif blocks:
            if line:
                blocks[-1][1].append(line)
        elif line:
            refused.append(
                Refusal(
                    "anchors",
                    '{anchors} line {n} comes before the first Anchor; start each Anchor with "- "'
                    " and its question",
                    {"n": n},
                )
            )
    if not blocks and not refused:
        refused.append(
            Refusal("anchors", '{anchors} has no Anchor; start each with "- " and its question')
        )
    if len(blocks) > MOST:
        refused.append(
            Refusal(
                "anchors",
                "{anchors} takes at most {most} Anchors, not {n}",
                {"most": MOST, "n": len(blocks)},
            )
        )
    parsed = [_anchor(n, question, lines, refused) for n, (question, lines) in enumerate(blocks, 1)]
    return refused or tuple(a for a in parsed if a is not None)


def _anchor(n: int, question: str, lines: list[str], refused: list[Refusal]) -> Anchor | None:
    """Anchor `n` from its question and the lines below it, which give its source, its
    population, and its split, on as many lines as it takes."""
    before = len(refused)

    def refuse(text: str, **args: object) -> None:
        refused.append(Refusal("anchors", text, {"n": n, "example": EXAMPLE, **args}))

    if not question:
        refuse('Anchor {n} needs its question after the "-"')
    named: dict[str, str] = {}
    shares: list[str] = []
    for line in lines:
        key, colon, value = line.partition(":")
        name = key.strip().casefold()
        if colon and name in ("source", "population"):
            if name in named:
                refuse("Anchor {n} gives its {name}: line twice; keep one", name=name)
            named[name] = value.strip()
        else:
            shares += [s.strip() for s in line.split("·") if s.strip()]
    if not named.get("source"):
        refuse("Anchor {n} needs a source: line with the pollster, survey and field dates")
    if not named.get("population"):
        refuse("Anchor {n} needs a population: line naming who answered")
    split: list[tuple[str, float]] = []
    for share in shares:
        if read := SHARE.fullmatch(share):
            split.append((read[1].strip(), float(read[2])))
        else:
            refuse(
                'Anchor {n}\'s split cannot be read at "{share}"; give each option its percent,'
                " such as {example}",
                share=share,
            )
    if not shares:
        refuse("Anchor {n} needs its split on the line below its question, such as {example}")
    elif len(split) == len(shares):
        options = [o for o, _ in split]
        total = sum(p for _, p in split)
        if len(split) < 2:
            refuse("Anchor {n}'s split needs two or more options, such as {example}")
        elif clash := clashes(options, str.casefold):
            refuse(
                "Anchor {n}'s options must differ; {given} given more than once",
                given="; ".join(clash),
            )
        elif over := [f"{o} {p:g}%" for o, p in split if p > 100]:
            refuse(
                "Anchor {n} gives {over}; each percent runs from 0 to 100", over=" · ".join(over)
            )
        elif not BAND[0] <= total <= BAND[1]:
            refuse("Anchor {n}'s percentages add up to {total}, not about 100", total=f"{total:g}")
    if len(refused) > before:
        return None
    return Anchor(question, tuple(split), named["source"], named["population"])
