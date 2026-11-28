import re
from pathlib import Path

import pytest

from polloi.inputs import InputError
from polloi.seed import Event, parse_seed


def test_front_matter_gives_the_question_and_the_body_gives_the_situation() -> None:
    seed = parse_seed("---\nquestion: Too fast?\n---\n\nThe council voted.\nWork starts soon.\n")
    assert seed.question == "Too fast?"
    assert seed.text == "The council voted.\nWork starts soon."


def test_a_seed_without_a_question_parses_with_none() -> None:
    assert parse_seed("---\n# no question yet\n---\nJust the situation.").question is None


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("---\nquestion: Too fast?\n---\n", "situation as text below"),
        ("---\nquestion: Too fast?\n---\n   \n\n", "situation as text below"),
        ("No front matter here.", "starts with YAML front matter"),
        ("---\nquestion: [unclosed\n---\nBody.", "not valid YAML"),
        ("---\n- a list\n---\nBody.", "must be a YAML mapping"),
        ("---\nquestoin: Typo?\n---\nBody.", "unknown front matter key(s): questoin"),
        ("---\nquestion: 7\n---\nBody.", "question must be text"),
    ],
    ids=["no body", "blank body", "no front matter", "bad yaml", "not a mapping", "typo", "number"],
)
def test_a_bad_seed_file_is_refused_with_the_reason(text: str, error: str) -> None:
    with pytest.raises(InputError, match=re.escape(error)):
        parse_seed(text)


@pytest.mark.parametrize(
    ("text", "body"),
    [
        ("\ufeff---\nquestion: Too fast?\n---\nThe council voted.\n", "The council voted."),
        ("---\n---\nThe council voted.\n", "The council voted."),
        ("---\n---\nThe council voted.\n---\nThen work began.\n", "voted.\n---\nThen work"),
    ],
    ids=["byte order mark", "empty front matter", "empty front matter, rule in body"],
)
def test_a_seed_with_a_byte_order_mark_or_empty_front_matter_parses(text: str, body: str) -> None:
    assert body in parse_seed(text).text


def test_a_front_matter_key_given_twice_is_refused_naming_its_line() -> None:
    with pytest.raises(InputError, match=r"^line 3: .*'question'"):
        parse_seed("---\nquestion: Too fast?\nquestion: Too slow?\n---\nBody.")


def test_a_yaml_error_is_one_line_naming_its_line() -> None:
    with pytest.raises(ValueError) as refused:
        parse_seed("---\nquestion: [unclosed\nevents: []\n---\nBody.")
    assert re.match(r"line \d+: ", str(refused.value))
    assert "\n" not in str(refused.value)


def test_a_simulation_seed_gives_its_stance_question_and_events() -> None:
    seed = parse_seed(
        "---\nstance_question: Close Main Street?\nevents:\n"
        "  - {label: Traffic study, round: 4, source: Gazette, text: Six minutes more.}\n"
        "---\nThe council voted.\n"
    )
    assert seed.question is None
    assert seed.stance_question == "Close Main Street?"
    assert seed.events == (Event("Traffic study", 4, "Gazette", "Six minutes more."),)


def test_the_brookfield_example_pins_the_traffic_study_at_round_four() -> None:
    path = Path(__file__).parent.parent / "examples" / "seeds" / "brookfield.md"
    seed = parse_seed(path.read_text(encoding="utf-8"))
    assert seed.stance_question
    assert [(e.label, e.round, e.source) for e in seed.events] == [
        ("Traffic study", 4, "Brookfield Gazette")
    ]


EVENT = "label: Study, round: 4, source: Gazette, text: Six minutes"


@pytest.mark.parametrize(
    ("events", "error"),
    [
        ("{label: Study}", "events must be a list of Events"),
        ("[Study]", "an Event must be a mapping"),
        ("[{label: Study, round: 4, text: Six minutes}]", "an Event needs source"),
        (f"[{{{EVENT}, when: 5}}]", "unknown Event key(s): when"),
        ("[{label: Study, round: 1, source: Gazette, text: Six}]", "a whole number from 2"),
        ("[{label: Study, round: four, source: Gazette, text: Six}]", "a whole number from 2"),
        ("[{label: '', round: 4, source: Gazette, text: Six}]", "label must be text"),
    ],
    ids=["not a list", "not a mapping", "no source", "typo", "round 1", "word round", "blank"],
)
def test_a_bad_event_is_refused_with_the_reason(events: str, error: str) -> None:
    with pytest.raises(InputError, match=re.escape(error)):
        parse_seed(f"---\nevents: {events}\n---\nBody.")


def test_events_that_share_a_label_are_refused_naming_it() -> None:
    later = EVENT.replace("round: 4", "round: 6")
    with pytest.raises(InputError, match="'Study'"):
        parse_seed(f"---\nevents: [{{{EVENT}}}, {{{later}}}]\n---\nBody.")
