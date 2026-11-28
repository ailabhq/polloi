"""Refusals as data: why the core refuses an input, tied to the field it is about, in words each
front end fills with its own names for the fields."""

import dataclasses
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, ClassVar, NamedTuple

if TYPE_CHECKING:
    from polloi.next_step import Stands


@dataclasses.dataclass(frozen=True)
class Pick:
    """A sentence tells the operator to say how a Forecast resolved. A front end fills
    `{resolve}`."""

    run: str
    choices: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Retry:
    """A sentence tells the operator to record an outcome again, or to write a Report again. A
    front end fills `{again}` and `{rerun}`."""

    run: str
    outcome: str
    note: str | None


@dataclasses.dataclass(frozen=True)
class Asks:
    """A sentence says what asks Manifold again. A front end fills `{asks}`."""


@dataclasses.dataclass(frozen=True)
class NewFollowup:
    """A sentence tells the operator to follow the same Persona up again. A front end fills
    `{again}`."""

    parent: str
    persona: int
    replicate: int | None


type Advice = Stands | Pick | Retry | Asks | NewFollowup
"""What a sentence tells the operator to do next, as data. Each front end words it, so the core
holds no advice. `Stands` fills `{status}`, `{how}` and `{state}`: how a run that is not `done`
stands, how it gets on, and its state."""

type Words = Callable[[Advice], Mapping[str, str]]
"""A front end's words for any Advice, as the placeholders it fills."""


class Field(NamedTuple):
    flag: str
    label: str


FIELDS: Mapping[str, Field] = {
    "panel": Field("--panel", "Panel"),
    "link": Field("--link", "Resolution source"),
    "resolves": Field("--resolves", "Resolves on"),
    "voices": Field("--voices", "Add Voices"),
    "forecast": Field("--forecast", "Forecast"),
    "ab": Field("--ab", "A/B"),
    "options": Field("--options", "Options"),
    "ordered": Field("--ordered", "Ranges, lowest first"),
    "anchors": Field("--anchors", "Anchors"),
    "seed_file": Field("--seed-file", "Seed"),
    "reference": Field("--reference", "Reference"),
    "reference_source": Field("--reference-source", "Reference source"),
    "reask": Field("--reask", "Re-ask"),
    "personas": Field("--personas", "Personas"),
    "rounds": Field("--rounds", "Rounds"),
    "replicates": Field("--replicates", "Replicates"),
    "solos": Field("--solos", "Solos"),
    "models": Field("--models", "Models"),
    "events": Field("events:", "Events"),
    "size": Field("--size", "Voices to ask"),
    "out": Field("-o", "Audience"),
}
"""Every field a Poll, Simulation, or draft refusal can name, in field order. The order is the one
`polloi` has always checked its flags in, so the first refusal in field order is the one it prints."""


def rank(field: str) -> int:
    return list(FIELDS).index(field)


@dataclasses.dataclass(frozen=True)
class Refusal:
    fields: ClassVar[Mapping[str, Field]] = FIELDS
    """The fields of the form this refusal is about. A form whose fields have other flags or
    labels, such as a Panel draw's Size, subclasses with its own table."""

    field: str
    text: str
    """The sentence, naming fields as `{field}` placeholders and other values as placeholders
    filled from `args`."""
    args: Mapping[str, object] = dataclasses.field(default_factory=dict[str, object])
    form: str | None = None
    """The sentence a form shows, in the same placeholders, where `text` speaks of flag syntax
    or files that a form does not have; None shows `text`."""
    advice: Advice | None = None
    """What the sentence tells the operator to do, in the placeholders its front end fills."""

    def cli(self, words: Words) -> str:
        """The sentence with flag names, as `polloi` prints it after `polloi: `."""
        return self._fill(self.text, lambda f: f.flag, words)

    def labelled(self, words: Words) -> str:
        """The sentence with form labels, as a summary of a form's refusals shows it."""
        return self._sentence(self.form or self.text, words)

    def beside(self, words: Words) -> str:
        """The sentence shown under its own field, which drops the field's name when that name
        alone is the subject: "Must be at least 1", but "Reference and Reference source go
        together"."""
        text = self.form or self.text
        own = f"{{{self.field}}} "
        alone = text.startswith(own) and not text.startswith(f"{own}and ")
        return self._sentence(text.removeprefix(own) if alone else text, words)

    def _sentence(self, text: str, words: Words) -> str:
        filled = self._fill(text, lambda f: f.label, words)
        # Only a sentence that opens with a word is capitalized, not one that opens with a path
        # or a model's name, such as an error's "a/s.md:2: the front matter is not valid YAML".
        return filled[:1].upper() + filled[1:] if re.match(r"[a-z]+ ", filled) else filled

    def _fill(self, text: str, name: Callable[[Field], str], words: Words) -> str:
        said: Mapping[str, str] = {} if self.advice is None else words(self.advice)
        return text.format_map(
            {**{k: name(f) for k, f in self.fields.items()}, **self.args, **said}
        )
