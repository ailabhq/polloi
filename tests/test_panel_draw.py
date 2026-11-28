import itertools
from pathlib import Path

import pytest

from polloi import cli, panels
from polloi.panels.audience import draw_niche, parse_audience
from polloi.panels.cards import AudiencePanel, AudienceSource
from polloi.panels.datasets import Cached, Dataset
from polloi.panels.draw import FIELDS, DrawInput, Imputed, Rescaled, Short, draw, preview, save
from polloi.panels.spreads import Spreads, listed, of
from polloi.store import open_db
from polloi.ui import start

ROOT = Path(__file__).parent.parent
NICHE = ROOT / "examples" / "audiences" / "cycling-commuters.md"
INTERVIEWS = ROOT / "examples" / "records" / "interviews.csv"
FIXTURES = Path(__file__).parent / "fixtures"
MOD7 = "---\nattributes:\n{}\nrules:\n{}\n---\n".format(
    "  a: {a0: 109, a1: 308, a2: 175, a3: 85, a4: 98, a5: 283, a6: 942}\n"
    "  b: {b0: 82, b1: 161, b2: 378, b3: 231, b4: 149, b5: 306, b6: 693}\n"
    "  c: {c0: 642, c1: 77, c2: 183, c3: 321, c4: 520, c5: 138, c6: 119}",
    "\n".join(
        f"  - {{when: {{a: a{i}, b: b{j}}}, then: {{c: c{(i + j) % 7}}}}}"
        for i, j in itertools.product(range(7), repeat=2)
    ),
)
"""No Panel of 2,000 exists, and no check proves it before the draw's work runs out."""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def run(
    args: list[str], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> tuple[int, str, str]:
    code = cli.main(args)
    out, err = capsys.readouterr()
    return code, out.replace(str(tmp_path), "<tmp>"), err.replace(str(tmp_path), "<tmp>")


def experts(tmp_path: Path) -> list[str]:
    folders: list[str] = []
    for name, skill in (("ada", "---\nname: ada\nmetadata:\n  version: 1.4.0\n---\n"), ("bob", "")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "OPINIONS.md").write_text("Types first.")
        (folder / "VOICE.md").write_text("Short sentences.")
        if skill:
            (folder / "SKILL.md").write_text(skill)
        folders.append(str(folder))
    return folders


NICHE_OUT = """\
Saved Panel n · 20 Personas · Audience cycling-commuters.md · seed 7
Imputed, as the Audience file does not list them: openness, temperament, activity

attribute        value                     count   share  listed
age              18-24                         2   10.0%   12.0%
                 25-34                         6   30.0%   30.0%
                 35-44                         5   25.0%   26.0%
                 45-54                         4   20.0%   18.0%
                 55-64                         2   10.0%   10.0%
                 65+                           1    5.0%    4.0%
gender           man                          13   65.0%   62.0%
                 woman                         7   35.0%   36.0%
                 non-binary                    0    0.0%    2.0%
region           London                        7   35.0%   34.0%
                 South East                    3   15.0%   14.0%
                 South West                    2   10.0%   12.0%
                 North of England              3   15.0%   14.0%
                 Midlands                      2   10.0%   12.0%
                 Scotland                      2   10.0%    8.0%
                 Wales                         1    5.0%    6.0%
income           low                           4   20.0%   22.0%
                 middle                       10   50.0%   50.0%
                 high                          6   30.0%   28.0%
education        ISCED 0-2                     2   10.0%    8.0%
                 ISCED 3-4                     7   35.0%   34.0%
                 ISCED 5+                     11   55.0%   58.0%
lean             left                          8   40.0%   42.0%
                 centre                        7   35.0%   34.0%
                 right                         4   20.0%   18.0%
                 no stated lean                1    5.0%    6.0%
openness         low                           7   35.0%   33.3%
                 medium                        7   35.0%   33.3%
                 high                          6   30.0%   33.3%
temperament      easygoing                     3   15.0%   12.5%
                 skeptical                     3   15.0%   12.5%
                 anxious                       3   15.0%   12.5%
                 competitive                   3   15.0%   12.5%
                 practical                     2   10.0%   12.5%
                 idealistic                    2   10.0%   12.5%
                 impulsive                     2   10.0%   12.5%
                 cautious                      2   10.0%   12.5%
activity         lurker                       10   50.0%   50.0%
                 occasional                    6   30.0%   30.0%
                 active                        4   20.0%   20.0%
occupation       office worker                 9   45.0%   46.0%
                 trades                        2   10.0%   12.0%
                 healthcare                    2   10.0%   12.0%
                 teaching                      2   10.0%    8.0%
                 student                       2   10.0%   10.0%
                 retired                       1    5.0%    4.0%
                 other                         2   10.0%    8.0%
distance         under 3 km                    5   25.0%   28.0%
                 3 to 8 km                     9   45.0%   44.0%
                 8 to 15 km                    4   20.0%   20.0%
                 over 15 km                    2   10.0%    8.0%
"""

GENERAL_OUT = """\
Saved Panel g · 1 Persona · Audience de.md · seed 6
ESS11 (doi:10.21338/ess11e04_2) · weight dweight · 1 of 5 rows
version edition 4.2 · country DE · filters none · file ess11.csv
imputed  temperament 1 of 1, activity 1 of 1
blank    age 1 of 1, gender 1 of 1, education 1 of 1, openness 1 of 1 · refused, not answered, or not asked
weight   ESS11 pspwght misplaces regional shares in Germany (Rheinland-Pfalz 18.5% for about 5% of Germans), so this draw uses the design weight dweight, which corrects no nonresponse

attribute        value                     count   share  listed
region           DEXX                          1  100.0%        
income           high                          1  100.0%        
lean             right                         1  100.0%        
temperament      easygoing                     1  100.0%        
activity         lurker                        1  100.0%        
race/ethnicity   Albanian                      1  100.0%        
religion         Islam                         1  100.0%        
attends services Once a week                   1  100.0%        
marital status   Legally divorced/Civil…       1  100.0%        
employment       Unemployed, looking for…      1  100.0%        
citizenship      not a citizen                 1  100.0%        
"""

RECORDS_OUT = """\
Saved Panel r · 12 Personas · Records interviews.csv · seed 3
12 records, so the Panel has 12 Personas, not 30. No Personas were made up.

attribute        value                     count   share  listed
age              34                            1    8.3%        
                 52                            1    8.3%        
                 23                            1    8.3%        
                 41                            1    8.3%        
                 67                            1    8.3%        
                 29                            1    8.3%        
                 (6 other values)              6
gender           woman                         5   41.7%        
                 man                           5   41.7%        
                 non-binary                    1    8.3%        
                 (blank)                       1    8.3%        
region           London                        2   16.7%        
                 Leeds                         1    8.3%        
                 Glasgow                       1    8.3%        
                 Bristol                       1    8.3%        
                 Cardiff                       1    8.3%        
                 Manchester                    1    8.3%        
                 (5 other values)              5
income           middle                        6   50.0%        
                 high                          3   25.0%        
                 low                           3   25.0%        
education        ISCED 5+                      6   50.0%        
                 ISCED 3-4                     5   41.7%        
                 ISCED 0-2                     1    8.3%        
lean             left                          4   33.3%        
                 centre                        4   33.3%        
                 right                         2   16.7%        
                 (blank)                       1    8.3%        
                 no stated lean                1    8.3%        
activity         lurker                        6   50.0%        
                 occasional                    4   33.3%        
                 active                        2   16.7%        
respondent       R01                           1    8.3%        
                 R02                           1    8.3%        
                 R03                           1    8.3%        
                 R04                           1    8.3%        
                 R05                           1    8.3%        
                 R06                           1    8.3%        
                 (6 other values)              6
occupation       nurse                         1    8.3%        
                 engineer                      1    8.3%        
                 student                       1    8.3%        
                 teacher                       1    8.3%        
                 retired                       1    8.3%        
                 courier                       1    8.3%        
                 (6 other values)              6
commute          bike 6 km                     1    8.3%        
                 train then bike               1    8.3%        
                 bike 3 km                     1    8.3%        
                 bike 9 km                     1    8.3%        
                 (blank)                       1    8.3%        
                 bike all day                  1    8.3%        
                 (6 other values)              6
"""

TRANSCRIPTS_OUT = """\
Saved Panel t · 2 Personas · Records talks · seed 1
2 records, so the Panel has 2 Personas, not 3. No Personas were made up.

attribute        value                     count   share  listed
activity         occasional                    1   50.0%        
                 lurker                        1   50.0%        

2 transcripts · longest 25 characters after cutting
"""

EXPERTS_OUT = """\
Saved Panel e · 2 Personas · Experts ada, bob · seed 2
2 Expert folders, so the Panel has 2 Personas, not 5. No Personas were made up.

expert                   skill version          core attributes  folder
ada                      1.4.0                  blank            <tmp>/ada
bob                      sha256:6053eb0cc729    blank            <tmp>/bob
"""


def test_a_niche_audience_draw_prints_every_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["panel", "draw", "n", "--audience", str(NICHE), "--size", "20", "--seed", "7"]
    assert run(args, capsys, tmp_path) == (0, NICHE_OUT, "")


def test_a_general_audience_draw_prints_every_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    capsys.readouterr()
    audience = tmp_path / "de.md"
    audience.write_text("---\ndataset: ess11\ncountry: DE\n---\n\nInvented.\n")
    args = ["panel", "draw", "g", "--audience", str(audience), "--size", "1", "--seed", "6"]
    assert run(args, capsys, tmp_path) == (0, GENERAL_OUT, "")


def test_a_records_draw_prints_every_line_and_the_short_panel_notice(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["panel", "draw", "r", "--records", str(INTERVIEWS), "--size", "30", "--seed", "3"]
    assert run(args, capsys, tmp_path) == (0, RECORDS_OUT, "")


def test_a_transcripts_draw_prints_every_line_and_the_transcripts_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    talks = tmp_path / "talks"
    talks.mkdir()
    (talks / "a.txt").write_text("I ride to work. It rains.")
    (talks / "b.md").write_text("Hi.")
    args = ["panel", "draw", "t", "--records", str(talks), "--size", "3", "--seed", "1"]
    assert run(args, capsys, tmp_path) == (0, TRANSCRIPTS_OUT, "")


def test_an_experts_draw_prints_every_line_and_the_short_panel_notice(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["panel", "draw", "e", "--experts", *experts(tmp_path), "--size", "5", "--seed", "2"]
    assert run(args, capsys, tmp_path) == (0, EXPERTS_OUT, "")


def test_an_audience_that_lists_few_attributes_names_the_imputed_ones(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "a.md"
    path.write_text("---\nattributes:\n  region: {London: 1, Elsewhere: 3}\n---\n")
    code, out, _ = run(
        ["panel", "draw", "p", "--audience", str(path), "--size", "8"], capsys, tmp_path
    )
    assert code == 0
    assert [x for x in out.splitlines() if x.startswith("Imputed")] == [
        "Imputed, as the Audience file does not list them:"
        " age, gender, income, education, lean, openness, temperament, activity"
    ]


def test_panel_show_of_a_niche_panel_lists_its_shares_and_prints_no_notices(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    draw = ["panel", "draw", "n", "--audience", str(NICHE), "--size", "20", "--seed", "7"]
    assert cli.main(draw) == 0
    drawn = capsys.readouterr().out
    code, shown, err = run(["panel", "show", "n"], capsys, tmp_path)
    assert (code, err) == (0, "")
    assert shown == drawn.removeprefix("Saved ").replace(
        "\nImputed, as the Audience file does not list them: openness, temperament, activity\n",
        "\n",
    )


def test_panel_show_of_stored_text_now_refused_leaves_the_listed_column_blank(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cards = draw_niche(parse_audience("---\nattributes:\n  region: {a: 1, b: 1}\n---\n"), 4, 1)
    refused = "---\nattributes:\n  region: {a: 1}\n  region: {b: 1}\n---\n"
    with pytest.raises(ValueError):
        parse_audience(refused)
    panels.save(
        open_db(home), AudiencePanel("old", 1, AudienceSource("a.md", refused, "region"), cards)
    )
    code, out, err = run(["panel", "show", "old"], capsys, tmp_path)
    assert (code, err) == (0, "")
    region = [x for x in out.splitlines() if x.startswith("region")]
    assert region and all(x.endswith(("%", " ")) and x.count("%") == 1 for x in region)


@pytest.mark.parametrize(
    ("extra", "err"),
    [
        ([], "polloi: --audience needs --size\n"),
        (["--size", "0"], "polloi: --size must be from 1 to 2,000\n"),
        (["--size", "2001"], "polloi: --size must be from 1 to 2,000\n"),
    ],
)
def test_size_refusals_print_one_exact_line(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], err: str
) -> None:
    args = ["panel", "draw", "p", "--audience", str(NICHE), *extra]
    assert run(args, capsys, tmp_path) == (2, "", err)


def test_notices_come_as_data_in_print_order(tmp_path: Path) -> None:
    def no_cache(data: Dataset) -> Cached:
        raise AssertionError(data)

    path = tmp_path / "a.md"
    path.write_text("---\nattributes:\n  region: {London: 1, Elsewhere: 3}\n---\n")
    imputed = ("age", "gender", "income", "education", "lean", "openness", "temperament")
    drawn = draw("p", ("audience", path), 8, 1, no_cache)
    assert drawn.notices == (Imputed((*imputed, "activity")), Rescaled((("region", 4.0),)))
    folders = [Path(f) for f in experts(tmp_path)]
    assert draw("e", ("experts", folders), 5, 1, no_cache).notices == (Short("folders", 2, 5),)
    assert draw("r", ("records", INTERVIEWS), 30, 1, no_cache).notices == (
        Short("records", 12, 30),
    )
    assert draw("r", ("records", INTERVIEWS), None, 1, no_cache).notices == ()


def test_listed_is_empty_for_stored_text_now_refused() -> None:
    cards = draw_niche(parse_audience("---\nattributes:\n  region: {a: 1, b: 1}\n---\n"), 4, 1)
    refused = "---\nattributes:\n  region: {a: 1}\n  region: {b: 1}\n---\n"
    assert listed(AudiencePanel("old", 1, AudienceSource("a.md", refused, "region"), cards)) == {}


def test_a_preview_saves_nothing_and_saving_it_stores_the_panel_a_direct_draw_gives(
    home: Path,
) -> None:
    db = open_db(home)
    drawn = preview(db, home, DrawInput("n", audience=NICHE, size=20, seed=7))
    assert not isinstance(drawn, tuple)
    assert not panels.exists(db, "n")
    assert save(db, drawn) is None
    direct = draw("n", ("audience", NICHE), 20, 7, lambda data: Cached("", []))
    assert panels.load(db, "n").cards == direct.panel.cards


def test_a_preview_without_a_seed_picks_one_that_draws_the_same_panel_again(home: Path) -> None:
    db = open_db(home)
    first = preview(db, home, DrawInput("r", records=INTERVIEWS))
    assert not isinstance(first, tuple)
    again = preview(db, home, DrawInput("r", records=INTERVIEWS, seed=first.panel.seed))
    assert not isinstance(again, tuple)
    assert again.panel.cards == first.panel.cards


def test_a_preview_refuses_every_faulty_field_in_field_order(home: Path) -> None:
    given = DrawInput("Bad Name", audience=NICHE, records=INTERVIEWS, size=0)
    refused = preview(open_db(home), home, given)
    assert isinstance(refused, tuple)
    assert [r.field for r in refused] == ["source", "name", "size"]


def test_a_draw_refusal_names_the_size_by_its_flag_or_by_the_draw_forms_label(home: Path) -> None:
    refused = preview(open_db(home), home, DrawInput("p", audience=NICHE, size=0))
    assert isinstance(refused, tuple)
    [size] = refused
    assert size.cli(cli.words) == "--size must be from 1 to 2,000"
    assert size.labelled(start.words) == "Size must be from 1 to 2,000"
    assert size.beside(start.words) == "Must be from 1 to 2,000"


@pytest.mark.parametrize(
    ("given", "field"),
    [
        (DrawInput("p", audience=NICHE, experts=(INTERVIEWS,), size=5), "source"),
        (DrawInput("p"), "source"),
        (DrawInput("p", audience=NICHE), "size"),
        (DrawInput("p", records=INTERVIEWS, size=2001), "size"),
        (DrawInput("p", audience=Path("no-such.md"), size=5), "audience"),
        (DrawInput("p", records=Path("no-such.csv")), "records"),
    ],
)
def test_a_preview_ties_its_one_refusal_to_the_faulty_field(
    home: Path, given: DrawInput, field: str
) -> None:
    refused = preview(open_db(home), home, given)
    assert isinstance(refused, tuple)
    assert [r.field for r in refused] == [field]


def test_a_name_taken_after_the_preview_is_refused_at_save_and_the_stored_panel_stays(
    home: Path,
) -> None:
    db = open_db(home)
    mine = preview(db, home, DrawInput("p", records=INTERVIEWS, size=3, seed=1))
    theirs = preview(db, home, DrawInput("p", records=INTERVIEWS, size=5, seed=2))
    assert not isinstance(mine, tuple) and not isinstance(theirs, tuple)
    assert save(db, theirs) is None
    refusal = save(db, mine)
    assert refusal is not None and refusal.field == "name"
    assert panels.load(db, "p").cards == theirs.panel.cards
    refused = preview(db, home, DrawInput("p", records=INTERVIEWS))
    assert isinstance(refused, tuple) and [r.field for r in refused] == ["name"]


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("a", True),
        ("c7", True),
        ("uk-commuters-2026", True),
        ("a" * 64, True),
        ("a" * 65, False),
        ("", False),
        ("UPPER", False),
        ("a_b", False),
        ("bad name", False),
        ("café", False),
        ("a\n", False),
    ],
)
def test_the_slug_rule_takes_1_to_64_lowercase_letters_digits_and_hyphens(
    name: str, ok: bool
) -> None:
    assert panels.slug_ok(name) is ok


def test_a_name_off_the_slug_rule_is_refused_by_the_cli_and_nothing_is_saved(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["panel", "draw", "Bad Name", "--audience", str(NICHE), "--size", "10"]
    code, out, err = run(args, capsys, tmp_path)
    assert (code, out) == (2, "")
    assert '"Bad Name"' in err and err.count("\n") == 1
    assert panels.all_panels(open_db(home)) == []


def test_a_panel_drawn_before_the_slug_rule_keeps_its_name(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "---\nattributes:\n  region: {a: 1, b: 1}\n---\n"
    cards = draw_niche(parse_audience(text), 4, 1)
    old = AudiencePanel("Old_One", 1, AudienceSource("a.md", text, "region"), cards)
    panels.save(open_db(home), old)
    code, out, _ = run(["panel", "show", "Old_One"], capsys, tmp_path)
    assert code == 0 and out.startswith("Panel Old_One · 4 Personas")


def test_next_free_suggests_the_first_untaken_suffix_within_a_slugs_length(home: Path) -> None:
    db = open_db(home)
    assert panels.next_free(db, "p") == "p"
    for name in ("p", "p-2", "x" * 64):
        drawn = preview(db, home, DrawInput(name, records=INTERVIEWS, size=1, seed=1))
        assert not isinstance(drawn, tuple) and save(db, drawn) is None
    assert panels.next_free(db, "p") == "p-3"
    suggested = panels.next_free(db, "x" * 64)
    assert suggested == "x" * 62 + "-2" and panels.slug_ok(suggested)


def test_a_blank_cell_and_a_cell_that_reads_blank_show_as_one_value(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "blank.csv"
    path.write_text("city,note\n(blank),n0\n,n1\n(blank),n2\n,n3\nOslo,n4\n")
    assert cli.main(["panel", "draw", "b", "--records", str(path), "--seed", "3"]) == 0
    capsys.readouterr()
    code, out, _ = run(["panel", "show", "b"], capsys, tmp_path)
    assert code == 0
    assert [line.split() for line in out.splitlines() if "(blank)" in line] == [
        ["city", "(blank)", "4", "80.0%"]
    ]
    spreads = of(panels.load(open_db(home), "b"))
    assert isinstance(spreads, Spreads)
    [city] = [a for a in spreads.attributes if a.name == "city"]
    assert [(v.value, v.count) for v in city.values] == [("(blank)", 4), ("Oslo", 1)]


def test_a_size_the_source_cannot_meet_is_refused_on_size_and_the_cli_line_stays(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    many = tmp_path / "many.csv"
    many.write_text("note\n" + "".join(f"n{i}\n" for i in range(2001)))
    assert run(["panel", "draw", "m", "--records", str(many)], capsys, tmp_path) == (
        2,
        "",
        "polloi: 2,001 Personas is more than a Panel holds; the most is 2,000, so pass --size N to"
        " draw a sample\n",
    )
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    de = tmp_path / "de.md"
    de.write_text("---\ndataset: ess11\ncountry: DE\n---\n\nInvented.\n")
    db = open_db(home)
    for given in (DrawInput("m", records=many), DrawInput("g", audience=de, size=2000)):
        refused = preview(db, home, given)
        assert isinstance(refused, tuple) and [r.field for r in refused] == ["size"]


@pytest.mark.parametrize("seed", [2**63, -(2**63) - 1])
def test_a_seed_sqlite_cannot_store_is_refused_on_seed_and_saves_nothing(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], seed: int
) -> None:
    args = ["panel", "draw", "p", "--records", str(INTERVIEWS), "--seed", str(seed)]
    code, out, err = run(args, capsys, tmp_path)
    assert (code, out) == (2, "")
    assert err.startswith("polloi: --seed ") and err.count("\n") == 1
    db = open_db(home)
    assert panels.all_panels(db) == []
    refused = preview(db, home, DrawInput("p", records=INTERVIEWS, seed=seed))
    assert isinstance(refused, tuple) and [r.field for r in refused] == ["seed"]


@pytest.mark.parametrize("seed", [2**63 - 1, -(2**63)])
def test_a_seed_at_sqlites_limits_is_saved(home: Path, seed: int) -> None:
    db = open_db(home)
    drawn = preview(db, home, DrawInput("p", records=INTERVIEWS, size=3, seed=seed))
    assert not isinstance(drawn, tuple) and save(db, drawn) is None
    assert panels.load(db, "p").seed == seed


def test_every_draw_refusal_reads_on_a_form_without_flag_syntax(home: Path, tmp_path: Path) -> None:
    db = open_db(home)
    taken = preview(db, home, DrawInput("t", records=INTERVIEWS, size=1, seed=1))
    assert not isinstance(taken, tuple) and save(db, taken) is None
    many = tmp_path / "many.csv"
    many.write_text("note\n" + "".join(f"n{i}\n" for i in range(2001)))
    hard = tmp_path / "hard.md"
    hard.write_text(MOD7)
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    de = tmp_path / "de.md"
    de.write_text("---\ndataset: ess11\ncountry: DE\n---\n\nInvented.\n")
    givens = [
        DrawInput("Bad Name", audience=NICHE, records=INTERVIEWS, size=0, seed=2**63),
        DrawInput("t", audience=NICHE),
        DrawInput("p", records=many),
        DrawInput("p", audience=de, size=2000),
        DrawInput("p", audience=hard, size=2000, seed=1),
        DrawInput("p", records=tmp_path / "none.csv"),
        DrawInput("p", experts=(tmp_path / "none",)),
    ]
    results = [preview(db, home, given) for given in givens]
    refusals = [r for result in results if isinstance(result, tuple) for r in result]
    flagged = [
        (r.field, text)
        for r in refusals
        for text in (r.labelled(start.words), r.beside(start.words))
        if any(s in text for s in ("--", "|", "{", "NAME"))
    ]
    assert flagged == []
    assert {r.field for r in refusals} == set(FIELDS)
    [unsettled] = [r for r in refusals if r.field == "audience"]
    assert "Another --seed may draw it" in unsettled.cli(cli.words)
