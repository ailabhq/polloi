import pytest

from polloi.report import header

BODY = "\n# Will it open?\n\n---\n\nquestion: not a header field\n\n```text\nflag: x\n```\n"


def test_a_header_rewrite_leaves_the_body_byte_identical() -> None:
    text = header.dump({"run": "ab12", "resolves": "2027-03-01", "outcome": None}, BODY)
    rewritten = header.rewrite(text, {"outcome": "yes"})
    fields, body = header.load(rewritten)
    assert fields == {"run": "ab12", "resolves": "2027-03-01", "outcome": "yes"}
    assert body.encode() == BODY.encode()
    assert rewritten.endswith(BODY)


@pytest.mark.parametrize(
    "value",
    [
        'He said "stop": now',
        "key: value # not a comment",
        "'single' and \"double\"",
        "- looks like a list",
        "2027-03-01",
        "null",
        "yes",
        "Too fast 46% · About right 35%",
    ],
)
def test_header_values_with_quotes_and_colons_round_trip(value: str) -> None:
    fields = {"question": value, "voices_ok": "28 of 30"}
    assert header.load(header.dump(fields, BODY)) == (fields, BODY)


def test_text_without_front_matter_is_refused() -> None:
    with pytest.raises(ValueError, match="front matter"):
        header.load("# no header\n")
