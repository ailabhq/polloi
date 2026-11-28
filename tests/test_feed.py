import random
from pathlib import Path

from polloi import runs
from polloi.seed import Event
from polloi.sim.feed import FeedSlot, draw_feed, render_feed, visible
from polloi.sim.forum import Act, Forum, Post, Reply, Write, apply_round
from polloi.sim.simulate import Simulation
from polloi.store import open_db

ME = 1
HANDLES = {1: "user_11", 2: "user_22", 3: "user_33", 4: "user_44"}
STUDY = Event("Traffic study", 4, "Brookfield Gazette", "The study says 6 minutes more.")


def post(id: int, round: int, persona: int, up: int = 0, down: int = 0, *replies: Reply) -> Post:
    return Post(id, round, persona, f"post {id}", up, down, replies)


def draw(forum: Forum, seen: set[int] | None = None, seed: int = 0) -> tuple[FeedSlot, ...]:
    return draw_feed(forum, ME, seen or set(), random.Random(seed))


def test_the_two_hot_slots_take_the_highest_hot_scores_of_other_personas_posts() -> None:
    forum = Forum(
        4,
        (
            post(1, 2, 2, up=30),
            post(2, 3, 3, up=5),
            post(3, 3, ME, up=50),
            post(4, 3, 4, up=1),
            post(5, 3, 2, down=4),
        ),
    )
    assert draw(forum)[:2] == (FeedSlot("hot", 2), FeedSlot("hot", 1))


def test_the_newest_slot_takes_the_newest_post_from_last_round_not_shown_before() -> None:
    forum = Forum(
        4,
        (
            post(1, 2, 2, up=30),
            post(2, 2, 3, up=30),
            post(3, 3, 2),
            post(4, 3, 4),
            post(5, 3, 3),
            post(6, 3, ME),
        ),
    )
    slots = draw(forum, seen={5})
    assert slots[2] == FeedSlot("newest", 4)


def test_replies_to_you_takes_a_post_where_someone_answered_this_persona_last_round() -> None:
    mine = post(1, 1, ME, 0, 0, Reply(5, 2, 2, 1, "no"))
    theirs = post(2, 1, 3, 0, 0, Reply(6, 2, ME, 2, "yes"), Reply(7, 3, 4, 6, "why?"))
    old = post(3, 1, 4, 0, 0, Reply(8, 2, ME, 3, "hm"), Reply(9, 2, 2, 8, "old news"))
    hot = (post(4, 3, 2, up=9), post(10, 3, 3, up=9), post(11, 3, 4))
    forum = Forum(4, (mine, theirs, old, *hot))
    assert FeedSlot("replies_to_you", 2) in draw(forum)


def test_replies_to_you_shows_this_personas_own_post_when_that_got_the_answer() -> None:
    mine = post(1, 2, ME, 0, 0, Reply(3, 3, 2, 1, "no"))
    forum = Forum(4, (mine, post(2, 3, 2, up=9), post(4, 3, 3, up=9), post(5, 3, 4)))
    assert FeedSlot("replies_to_you", 1) in draw(forum)


def test_replies_to_you_falls_back_to_a_random_post_stored_as_its_fallback() -> None:
    forum = Forum(4, tuple(post(i, 3, 2 + i % 3) for i in range(1, 9)))
    slots = draw(forum)
    assert [s.kind for s in slots] == ["hot", "hot", "newest", "fallback:replies_to_you", "random"]
    assert len({s.post for s in slots}) == 5


def test_newest_and_random_fall_back_to_a_shown_post_stored_as_their_fallback() -> None:
    forum = Forum(4, tuple(post(i, 2, 2 + i % 3) for i in range(1, 9)))
    slots = draw(forum, seen=set(range(1, 9)))
    assert [s.kind for s in slots] == [
        "hot",
        "hot",
        "fallback:newest",
        "fallback:replies_to_you",
        "fallback:random",
    ]
    assert len({s.post for s in slots}) == 5


def test_the_random_slot_takes_only_posts_never_shown_before() -> None:
    answered = post(13, 2, ME, 0, 0, Reply(14, 3, 2, 13, "no"))
    older = tuple(post(i, 1, 2 + i % 3) for i in range(4, 13))
    forum = Forum(4, (post(1, 3, 2, up=9), post(2, 3, 3, up=9), post(3, 3, 4), *older, answered))
    seen = set(range(4, 12))
    for seed in range(20):
        assert draw(forum, seen, seed)[-1] == FeedSlot("random", 12)


def test_a_feed_holds_at_most_five_posts_and_never_this_personas_own_except_answered() -> None:
    forum = Forum(4, tuple(post(i, 3, ME if i % 2 else 2) for i in range(1, 21)))
    slots = draw(forum)
    assert len(slots) == 5
    assert all(s.post % 2 == 0 for s in slots)


def test_a_feed_draw_repeats_for_the_same_key() -> None:
    forum = Forum(4, tuple(post(i, 1 + i % 3, 2 + i % 3) for i in range(1, 30)))
    assert draw(forum, seed=7) == draw(forum, seed=7)


def test_the_event_is_pinned_in_its_round_only() -> None:
    sim = Simulation("p", "Close it?", "Brookfield.", (STUDY,), 10, 1, (), 1)
    assert [r for r in range(1, 11) if sim.pinned(r)] == [4]
    forum = Forum(4, (post(1, 3, 2),))
    feed = render_feed(forum, [FeedSlot("hot", 1)], sim.pinned(4), HANDLES, ME)
    assert feed.splitlines()[:3] == [
        "Round 4. Your feed on the forum:",
        "",
        "PINNED · Brookfield Gazette: The study says 6 minutes more.",
    ]
    assert "PINNED" not in render_feed(forum, [FeedSlot("hot", 1)], sim.pinned(5), HANDLES, ME)


def test_round_one_shows_an_empty_feed() -> None:
    assert render_feed(Forum(1, ()), [], [], HANDLES, ME) == (
        "Round 1. The forum has just opened, so it has no posts yet."
    )


def test_a_feed_shows_handles_and_text_with_each_posts_two_latest_replies_and_no_counts() -> None:
    thread = post(
        4,
        2,
        2,
        12,
        3,
        Reply(5, 2, 3, 4, "first"),
        Reply(6, 3, ME, 5, "second"),
        Reply(7, 3, 4, 6, "third"),
    )
    forum = Forum(4, (thread,))
    slots = [FeedSlot("hot", 4)]
    assert render_feed(forum, slots, [], HANDLES, ME) == (
        "Round 4. Your feed on the forum:\n"
        "\n"
        "[4] user_22: post 4\n"
        "    [6] reply from user_11 (you) to user_33: second\n"
        "    [7] reply from user_44 to user_11 (you): third"
    )
    assert visible(forum, slots) == {4, 6, 7}


def test_a_reply_to_the_post_itself_names_no_one_it_answers() -> None:
    thread = post(4, 2, 2, 0, 0, Reply(5, 3, 3, 4, "direct"))
    feed = render_feed(Forum(4, (thread,)), [FeedSlot("hot", 4)], [], HANDLES, ME)
    assert feed.splitlines()[-1] == "    [5] reply from user_33: direct"


def test_a_feed_with_nothing_to_show_after_round_one_says_so_and_lists_no_item() -> None:
    feed = render_feed(Forum(2, ()), [], [], HANDLES, ME)
    assert feed.startswith("Round 2. ") and "no posts to show" in feed
    assert "[" not in feed


def test_a_post_written_in_round_r_first_appears_in_round_r_plus_one(tmp_path: Path) -> None:
    db = open_db(tmp_path)
    run = runs.create(db, "simulation", {})
    apply_round(db, run.id, 1, 1, {2: Act(5, Write("hello", None), ())})
    apply_round(db, run.id, 1, 2, {3: Act(5, Write("answer", 1), ())})
    assert Forum.load(db, run.id, 1, 2).posts == (Post(1, 1, 2, "hello", 0, 0, ()),)
    third = Forum.load(db, run.id, 1, 3)
    assert [r.text for r in third.replies()] == ["answer"]
    assert draw_feed(Forum.load(db, run.id, 1, 2), 3, set(), random.Random(0)) == (
        FeedSlot("hot", 1),
    )
    assert draw_feed(Forum.load(db, run.id, 1, 1), 3, set(), random.Random(0)) == ()
