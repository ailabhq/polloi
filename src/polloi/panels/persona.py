"""A Persona's card, and who the card says the Persona is, as every Persona prompt opens."""

from collections.abc import Sequence
from typing import Protocol, overload

from polloi.panels.cards import ExpertDocs, Material, PersonaCard, Transcript
from polloi.panels.datasets import TRAITS


class HasCards[M: Material](Protocol):
    @property
    def cards(self) -> Sequence[PersonaCard[M]]: ...


def card_of[M: Material](panel: HasCards[M], persona: int | None) -> PersonaCard[M]:
    """The Panel's card of `persona`; StopIteration when it has none."""
    return next(c for c in panel.cards if c.persona == persona)


def _profile(card: PersonaCard[Material]) -> str:
    """The core then extra attributes, never the activity, then a Transcript; "" for none. A
    Trait reads as its score with the scale, which its raw label holds; a Records column of the
    same name keeps its cell as both, so it reads the same either way."""
    attrs = {**card.core, **card.extra}
    shown = (f"{n}: {a.raw if n in TRAITS else a.value}" for n, a in attrs.items())
    lines = ["Profile: " + "; ".join(shown)] if attrs else []
    if isinstance(card.material, Transcript):
        lines.append(f"In an interview, you said:\n{card.material.text}")
    return "\n".join(lines)


@overload
def identity(card: PersonaCard[ExpertDocs]) -> str: ...
@overload
def identity(card: PersonaCard[Material], lead: str) -> str: ...
def identity(card: PersonaCard[Material], lead: str | None = None) -> str:
    """Who the Persona is: an Expert's docs verbatim, or else `lead` then its profile. An Expert
    ignores `lead`. With an empty profile the result ends in the newline after `lead`."""
    if isinstance(card.material, ExpertDocs):
        docs = card.material
        return (
            f"You are {docs.name}. Everything below is distilled from your public work."
            f"\n\n{docs.opinions}\n\n{docs.voice}"
        )
    assert lead is not None
    return f"{lead}\n{_profile(card)}"
