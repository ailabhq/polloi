import hashlib
import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from polloi.seed import Event
from polloi.sim.forum import Forum, Post, Reply, hot_score

Rule = Literal["hot", "newest", "replies_to_you", "random"]
SlotKind = Literal[Rule, "fallback:newest", "fallback:replies_to_you", "fallback:random"]
FALLBACK: dict[Rule, SlotKind] = {
    "newest": "fallback:newest",
    "replies_to_you": "fallback:replies_to_you",
    "random": "fallback:random",
}
"""The kind of a slot whose rule found no post and took a random one. Hot never
falls back: it ranks posts that exist."""
HOT = 2
REPLIES_SHOWN = 2


@dataclass(frozen=True)
class FeedSlot:
    kind: SlotKind
    """The rule that filled the slot, or `fallback:` and the rule that found no post."""
    post: int


def draw_feed(
    forum: Forum, persona: int, seen: Collection[int], rng: random.Random
) -> tuple[FeedSlot, ...]:
    """Up to five posts: 2 hot, the newest unseen post from last round, one where someone
    answered this Persona last round, and one unseen post. A rule with no post left takes a
    random one, as its fallback kind. Only replies-to-you shows the Persona's own posts.

    A random pick is the candidate ranked first by a hash keyed with `rng`, never a position
    in a list, and hot-score ties break by the same rank. So a Control and its Replicate, which
    share keys, pick the same post wherever both hold it, and a post only one of them holds
    changes a pick only by ranking first.
    """
    salt = rng.getrandbits(64).to_bytes(8)

    def rank(post: int) -> bytes:
        return hashlib.blake2b(post.to_bytes(8), key=salt, digest_size=8).digest()

    def pick(ids: Sequence[int]) -> int | None:
        return min(ids, key=rank, default=None)

    mine = {p.id for p in forum.posts if p.persona == persona}
    others = [p.id for p in forum.posts if p.id not in mine]
    slots: list[FeedSlot] = []

    def free(ids: Sequence[int]) -> list[int]:
        return [i for i in ids if i not in {s.post for s in slots}]

    def fill(rule: Rule, picked: int | None) -> None:
        kind: SlotKind = rule
        if picked is None and free(others):
            kind, picked = FALLBACK[rule], pick(free(others))
        if picked is not None:
            slots.append(FeedSlot(kind, picked))

    by_heat = sorted(
        (p for p in forum.posts if p.id not in mine),
        key=lambda p: (-hot_score(p.up, p.down, p.round), rank(p.id)),
    )
    for post in by_heat[:HOT]:
        fill("hot", post.id)
    last = {p.id for p in forum.posts if p.round == forum.round - 1}
    fill("newest", max(free([i for i in others if i in last and i not in seen]), default=None))
    fill("replies_to_you", pick(free(_answered(forum, persona))))
    fill("random", pick(free([i for i in others if i not in seen])))
    return tuple(slots)


def _answered(forum: Forum, persona: int) -> list[int]:
    """Posts holding this Persona's post or reply that someone else answered last round."""
    authors = forum.authors()
    return [
        post.id
        for post in forum.posts
        if any(
            r.round == forum.round - 1 and r.persona != persona and authors[r.parent] == persona
            for r in post.replies
        )
    ]


def shown_replies(post: Post) -> tuple[Reply, ...]:
    return post.replies[-REPLIES_SHOWN:]


def visible(forum: Forum, slots: Sequence[FeedSlot]) -> frozenset[int]:
    """The ids a Persona may reply to or vote on: its feed's posts and their shown replies."""
    posts = {p.id: p for p in forum.posts}
    return frozenset(
        i for s in slots for i in (s.post, *(r.id for r in shown_replies(posts[s.post])))
    )


def render_feed(
    forum: Forum,
    slots: Sequence[FeedSlot],
    pinned: Sequence[Event],
    handles: Mapping[int, str],
    persona: int,
) -> str:
    """The feed as a Persona reads it: handles and text, never a vote count or a card."""
    if forum.round == 1:
        return "Round 1. The forum has just opened, so it has no posts yet."

    def who(author: int) -> str:
        return f"{handles[author]} (you)" if author == persona else handles[author]

    authors = forum.authors()
    posts = {p.id: p for p in forum.posts}
    lines = [f"Round {forum.round}. Your feed on the forum:"]
    lines += [f"\nPINNED · {e.source}: {e.text}" for e in pinned]
    for slot in slots:
        post = posts[slot.post]
        lines.append(f"\n[{post.id}] {who(post.persona)}: {post.text}")
        for r in shown_replies(post):
            to = "" if r.parent == post.id else f" to {who(authors[r.parent])}"
            lines.append(f"    [{r.id}] reply from {who(r.persona)}{to}: {r.text}")
    if not slots:
        lines.append("\n(no posts to show yet)")
    return "\n".join(lines)
