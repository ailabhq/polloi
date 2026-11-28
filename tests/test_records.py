import re
from pathlib import Path

import pytest

from polloi import cli
from polloi.panels import records
from polloi.panels.cards import ExpertDocs, Transcript
from polloi.panels.experts import ExpertsError, draw_experts
from polloi.panels.records import CUT, RecordsError, cut, draw_records

INTERVIEWS = Path(__file__).parent.parent / "examples" / "records" / "interviews.csv"


def test_size_above_the_record_count_gives_a_smaller_panel() -> None:
    cards, source = draw_records(INTERVIEWS, 30, seed=1)
    assert len(cards) == 12
    assert source.records == 12
    assert [card.core["age"].value for card in cards][:2] == ["34", "52"]
    assert cards[0].core["age"].provenance == "observed"
    assert "temperament" not in cards[0].core
    assert cards[11].core.get("gender") is None
    assert cards[0].extra["occupation"].value == "nurse"


def test_size_below_the_record_count_samples_with_the_seed() -> None:
    first, _ = draw_records(INTERVIEWS, 5, seed=4)
    again, _ = draw_records(INTERVIEWS, 5, seed=4)
    assert len(first) == 5
    assert first == again
    assert [c.persona for c in first] == [1, 2, 3, 4, 5]


def test_a_long_transcript_is_cut_on_a_sentence_boundary(tmp_path: Path) -> None:
    sentence = "I ride along the canal most days, and the towpath is fine until it rains. "
    (tmp_path / "long.txt").write_text(sentence * 300)
    (tmp_path / "short.md").write_text("Short one. Kept whole")

    cards, _ = draw_records(tmp_path, None, seed=1)

    long, short = (card.material for card in cards)
    assert isinstance(long, Transcript) and isinstance(short, Transcript)
    assert long.file == "long.txt"
    assert CUT - len(sentence) < len(long.text) <= CUT
    assert long.text.endswith("rains.")
    assert short.text == "Short one. Kept whole"
    assert not cards[0].core


def test_cut_without_a_sentence_end_falls_back_to_a_word() -> None:
    text = "word " * 2000
    assert cut(text) == ("word " * 1200).strip()
    assert cut('He said "stop." Then more and more ' * 400).endswith('"stop."')


@pytest.mark.parametrize(
    "text", ["Hi. " + "word " * 4000, "x" * 20_000, "Hi. " + "x" * 20_000, "Hi. " + "word" * 5000]
)
def test_a_cut_never_passes_the_limit_and_keeps_most_of_it(text: str) -> None:
    assert CUT - 10 <= len(cut(text)) <= CUT


def test_a_folder_reads_only_visible_txt_and_md_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("I ride daily.")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\xff\xfe")
    (tmp_path / "._a.txt").write_bytes(b"\x00\x05\x16\x07\xff\xfe Mac OS X")
    (tmp_path / "dir.md").mkdir()
    cards, _ = draw_records(tmp_path, None, seed=1)
    assert [card.material for card in cards] == [Transcript("a.txt", "I ride daily.")]


def test_a_transcript_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("I ride daily.")
    (tmp_path / "b.txt").write_bytes(b"caf\xe9 au lait")
    with pytest.raises(RecordsError):
        draw_records(tmp_path, None, seed=1)


def test_a_csv_cell_longer_than_131072_characters_loads_cut(tmp_path: Path) -> None:
    path = tmp_path / "long.csv"
    path.write_text("age,note\n30," + "I ride. " * 25_000 + "\n")
    cards, _ = draw_records(path, None, seed=1)
    assert cards[0].core["age"].value == "30"
    assert CUT - 10 <= len(cards[0].extra["note"].value) <= CUT
    assert len(cards[0].extra["note"].raw) <= CUT


def test_csv_rows_of_only_commas_are_not_personas(tmp_path: Path) -> None:
    path = tmp_path / "gaps.csv"
    path.write_text("respondent,age,gender\nR1,34,woman\n,,\n , , \nR2,52,man\n")
    cards, source = draw_records(path, None, seed=1)
    assert [card.core["age"].value for card in cards] == ["34", "52"]
    assert source.records == 2


def test_a_csv_of_only_empty_rows_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("age,gender\n,\n,\n")
    with pytest.raises(RecordsError):
        draw_records(path, None, seed=1)


def test_a_panel_holds_at_most_2000_personas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    path = tmp_path / "many.csv"
    path.write_text("age\n" + "30\n" * 2001)
    assert cli.main(["panel", "draw", "all", "--records", str(path)]) == 2
    assert "--size" in capsys.readouterr().err
    assert cli.main(["panel", "draw", "over", "--records", str(path), "--size", "2001"]) == 2
    assert cli.main(["panel", "draw", "most", "--records", str(path), "--size", "2000"]) == 0
    assert "2000 Personas" in capsys.readouterr().out


def test_draw_and_show_cut_a_long_cell_and_a_long_column_name_in_the_spread_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    path = tmp_path / "long.csv"
    column = "what they said about the plan"
    path.write_text(f"age,{column}\n30,{'I ride. ' * 1000}\n41,Fine\n")
    assert cli.main(["panel", "draw", "r", "--records", str(path)]) == 0
    assert cli.main(["panel", "show", "r"]) == 0
    drawn, shown = capsys.readouterr().out.split("\nPanel r ")
    for out in (drawn, shown):
        table = out[out.index("attribute ") :].splitlines()
        assert max(map(len, table)) <= 80
        long = r"what they said… +I ride\. I ride\. I ride\.… +1 "
        assert any(re.match(long, line) for line in table)


def test_an_unreadable_csv_is_a_clean_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(records, "FIELD_LIMIT", 100_000, raising=False)
    path = tmp_path / "long.csv"
    path.write_text("age,note\n30," + "x" * 200_000 + "\n")
    assert cli.main(["panel", "draw", "r", "--records", str(path)]) == 2


def write_expert(folder: Path, skill: str | None = None) -> Path:
    folder.mkdir()
    (folder / "OPINIONS.md").write_text("Types first.")
    (folder / "VOICE.md").write_text("Short sentences.")
    if skill is not None:
        (folder / "SKILL.md").write_text(skill)
    return folder


def test_experts_record_the_skill_version_and_leave_core_blank(tmp_path: Path) -> None:
    versioned = write_expert(tmp_path / "ada", "---\nname: ada\nmetadata:\n  version: 1.4.0\n---\n")
    bare = write_expert(tmp_path / "bob")

    cards, source = draw_experts([versioned, bare, versioned], None, seed=1)

    assert len(source.folders) == 2
    ada, bob = (card.material for card in cards)
    assert isinstance(ada, ExpertDocs) and isinstance(bob, ExpertDocs)
    assert ada.version == "1.4.0"
    assert bob.version.startswith("sha256:")
    assert all(not card.core for card in cards)


def test_a_folder_without_distilled_docs_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ExpertsError, match="OPINIONS.md or VOICE.md"):
        draw_experts([tmp_path / "empty"], None, seed=1)
