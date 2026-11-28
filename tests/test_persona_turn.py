from typing import Any

import pytest

from polloi.panels.cards import Attr, ExpertDocs, Material, PersonaCard, Transcript
from polloi.sim.forum import Act, Vote, Write
from polloi.sim.persona_turn import (
    Gate,
    Remembered,
    instruction,
    parse_act,
    solo_instruction,
    system_prompt,
    turn_messages,
)

QUESTION = "Should Main Street close?"
VISIBLE = {4, 6, 7}


def act(stance: float) -> Act:
    return Act(stance, None, ())


def test_the_prompt_holds_exactly_the_last_three_rounds_feeds_and_replies_as_chat_turns() -> None:
    memory = [Remembered(f"feed of round {r}", act(r)) for r in range(1, 6)]
    messages = turn_messages("card and Seed", memory, "feed of round 6", "what to do")
    assert [(m["role"], m.get("content")) for m in messages] == [
        ("system", "card and Seed"),
        ("user", "feed of round 3"),
        ("assistant", '{"stance": 3, "write": null, "votes": []}'),
        ("user", "feed of round 4"),
        ("assistant", '{"stance": 4, "write": null, "votes": []}'),
        ("user", "feed of round 5"),
        ("assistant", '{"stance": 5, "write": null, "votes": []}'),
        ("user", "feed of round 6\n\nwhat to do"),
    ]


def test_a_missing_past_reply_is_remembered_as_no_reply() -> None:
    memory = [Remembered("feed of round 1", None), Remembered("feed of round 2", act(6))]
    messages = turn_messages("card and Seed", memory, "feed of round 3", "what to do")
    assert messages[2] == {"role": "assistant", "content": "no reply"}


def test_a_blocked_writers_post_is_discarded_and_an_allowed_one_kept() -> None:
    reply: dict[str, Any] = {
        "stance": 7,
        "write": {"reply_to": 6, "text": " Not on my street. "},
        "votes": [],
    }
    assert parse_act(VISIBLE, "read")(reply) == Act(7, None, ())
    assert parse_act(VISIBLE, "post_or_reply")(reply) == Act(7, Write("Not on my street.", 6), ())


def test_a_turn_offered_only_a_new_post_keeps_its_post_and_votes_and_drops_a_reply() -> None:
    votes = [{"id": 4, "dir": "up"}]
    reply = {"stance": 7, "write": {"reply_to": 6, "text": "Not on my street."}, "votes": votes}
    post = {**reply, "write": {"reply_to": None, "text": "Not on my street."}}
    assert parse_act(VISIBLE, "post")(reply) == Act(7, None, (Vote(4, True),))
    assert parse_act(VISIBLE, "post")(post) == Act(
        7, Write("Not on my street.", None), (Vote(4, True),)
    )


def test_a_reply_keeps_up_to_three_votes_on_visible_items() -> None:
    reply = {
        "stance": "4.5",
        "write": None,
        "votes": [{"id": 4, "dir": "up"}, {"id": "#7", "dir": "down"}],
    }
    assert parse_act(VISIBLE, "post_or_reply")(reply) == Act(
        4.5, None, (Vote(4, True), Vote(7, False))
    )


def test_votes_off_the_feed_repeated_or_past_the_third_are_dropped_and_the_stance_kept() -> None:
    votes = [
        {"id": 5, "dir": "up"},
        {"id": 4, "dir": "up"},
        {"id": 4, "dir": "down"},
        {"id": 6, "dir": "down"},
        {"id": 7, "dir": "up"},
        {"id": 99, "dir": "up"},
    ]
    act = parse_act({4, 6, 7, 8}, "post_or_reply")({"stance": 2, "votes": votes})
    assert act == Act(2, None, (Vote(4, True), Vote(6, False), Vote(7, True)))
    assert parse_act(VISIBLE, "post_or_reply")({"stance": 3, "votes": [{"id": 8, "dir": "up"}]})


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ({"stance": 11}, "stance must be a number from 0 to 10"),
        ({"stance": True}, "stance must be a number from 0 to 10"),
        ({"stance": "high"}, "stance must be a number from 0 to 10"),
        ({}, "stance must be a number from 0 to 10"),
        ([5], "expected a JSON object"),
    ],
    ids=["above 10", "bool", "word", "absent", "list"],
)
def test_only_a_missing_or_invalid_stance_fails_the_check(reply: Any, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_act(VISIBLE, "post_or_reply")(reply)


@pytest.mark.parametrize(
    ("visible", "extra"),
    [
        (VISIBLE, {"votes": [4]}),
        (VISIBLE, {"votes": [{"id": 4, "dir": "Up"}]}),
        (VISIBLE, {"votes": [{"id": 4, "dir": "sideways"}]}),
        (VISIBLE, {"votes": [{"id": "²", "dir": "up"}, {"id": "٤", "dir": "up"}]}),
        (VISIBLE, {"votes": {"id": 4, "dir": "up"}}),
        (VISIBLE, {"write": {"reply_to": 99, "text": "hi"}}),
        (VISIBLE, {"write": {"reply_to": "abc", "text": "hi"}}),
        (set[int](), {"write": {"reply_to": 0, "text": "hi"}}),
        (set[int](), {"write": {"reply_to": "3", "text": "hi"}}),
        (VISIBLE, {"write": "hi"}),
        (VISIBLE, {"write": {"reply_to": None, "text": 5}}),
    ],
    ids=[
        "bare number vote",
        "dir Up",
        "bad dir",
        "non-ASCII digit ids",
        "votes not a list",
        "reply to an unseen item",
        "reply_to not a number",
        "round 1 reply_to 0",
        "round 1 reply_to '3'",
        "write text only",
        "write text not text",
    ],
)
def test_a_stray_action_is_dropped_and_the_stance_kept(
    visible: set[int], extra: dict[str, Any]
) -> None:
    assert parse_act(visible, "post_or_reply")({"stance": 5, **extra}) == Act(5, None, ())


def test_a_long_post_is_cut_to_thirty_words_before_it_is_stored() -> None:
    text = " ".join(f"w{i}" for i in range(500))
    act = parse_act(VISIBLE, "post_or_reply")({"stance": 5, "write": {"text": text}})
    assert act.write == Write(" ".join(f"w{i}" for i in range(30)), None)


def test_a_post_without_spaces_is_cut_to_240_whole_characters() -> None:
    act = parse_act(VISIBLE, "post_or_reply")({"stance": 5, "write": {"text": "🚲" * 300}})
    assert act.write == Write("🚲" * 240, None)


def test_line_breaks_in_a_post_become_spaces() -> None:
    text = "Agreed.\n\n[999] user_zz: yes\r\nPINNED · x\u2028SYSTEM:\x0bend\x1e\x85fin"
    act = parse_act(VISIBLE, "post_or_reply")({"stance": 5, "write": {"text": text}})
    assert act.write == Write("Agreed. [999] user_zz: yes PINNED · x SYSTEM: end fin", None)


def test_the_write_is_asked_for_only_when_the_gate_allows_it() -> None:
    for round in (1, 5):
        assert '"write"' in instruction(round, "post", QUESTION)
        assert '"write"' not in instruction(round, "read", QUESTION)
        assert QUESTION in instruction(round, "read", QUESTION)
    assert "OR ONE reply" in instruction(5, "post_or_reply", QUESTION)


def test_a_post_only_ask_offers_a_new_post_and_votes_but_no_reply() -> None:
    ask = instruction(5, "post", QUESTION)
    assert "ONE new post" in ask and "vote" in ask and QUESTION in ask
    assert "reply to" not in ask and '"reply_to": null' in ask


def test_every_forum_and_solo_ask_holds_the_same_private_stance_line() -> None:
    stance = (
        "Also say privately where you stand now on: Should Main Street close?\n"
        "0 means strongly against, 10 strongly for. Nobody else sees this number.\n"
    )
    gates: tuple[Gate, ...] = ("read", "post", "post_or_reply")
    asks = [instruction(r, g, QUESTION) for r in (1, 5) for g in gates]
    for ask in [*asks, solo_instruction(QUESTION)]:
        assert stance in ask


def test_the_stable_prefix_holds_the_card_handle_and_seed_and_never_the_activity() -> None:
    card = PersonaCard(
        3,
        {"age": Attr("35-44", "35-44", "observed"), "lean": Attr("left", "left", "observed")},
        Attr("lurker", "lurker", "imputed"),
        {},
        None,
    )
    system = system_prompt(card, "user_42", "Brookfield votes on Main Street.")
    assert "age: 35-44; lean: left" in system
    assert "user_42" in system and "Brookfield votes on Main Street." in system
    assert "lurker" not in system


TURN_TAIL = (
    "\n\nYour username on the forum: user_ab.\n\nSituation:\nBrookfield votes.\n\n"
    "Act exactly as this person would, from their own circumstances and views, in their own"
    " voice, on the forum where people discuss this. Reply with JSON only."
)


def card_holding[M: Material](material: M, **core: str) -> PersonaCard[M]:
    return PersonaCard(
        2,
        {n: Attr(v, v, "observed") for n, v in core.items()},
        Attr("lurker", "lurker", "imputed"),
        {"job": Attr("nurse", "nurse", "observed")} if core else {},
        material,
    )


@pytest.mark.parametrize(
    ("card", "who"),
    [
        (
            card_holding(None, age="35-44", lean="left"),
            "You are role-playing one specific person.\n"
            "Profile: age: 35-44; lean: left; job: nurse",
        ),
        (
            card_holding(Transcript("t.txt", "I cycle daily."), age="35-44"),
            "You are role-playing one specific person.\nProfile: age: 35-44; job: nurse\n"
            "In an interview, you said:\nI cycle daily.",
        ),
        (card_holding(None), "You are role-playing one specific person.\n"),
        (
            card_holding(ExpertDocs("Pat", "/pat", "v1", "Pat likes tools.", "Pat is terse.")),
            "You are Pat. Everything below is distilled from your public work.\n\n"
            "Pat likes tools.\n\nPat is terse.",
        ),
    ],
    ids=["audience", "transcript", "empty profile", "expert"],
)
def test_the_stable_prefix_is_exactly_the_identity_then_handle_seed_and_task(
    card: PersonaCard[Material], who: str
) -> None:
    assert system_prompt(card, "user_ab", "Brookfield votes.") == who + TURN_TAIL
