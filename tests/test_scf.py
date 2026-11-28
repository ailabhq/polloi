import csv
import struct
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pytest
from test_poll_report import ONE_IDEA, NumbersFake, report

from polloi import cli, panels
from polloi.panels import spreads
from polloi.panels.audience import AudienceError, front_matter
from polloi.panels.cards import PersonaCard, subset
from polloi.panels.datasets import DATASETS, DatasetError, Sample, import_files, read_cache
from polloi.panels.microdata import draw_microdata, general_audience
from polloi.panels.persona import identity
from polloi.panels.stata import StataError, columns
from polloi.report import header
from polloi.store import open_db

SCF = DATASETS["scf2025"]
FAMILIES = 24
INT, LONG, BYTE = 65529, 65528, 65530
MISSING_INT = 32741
"""Stata's missing value `.` in an int column."""


def risk_code(score: int) -> int:
    return -1 if score == 0 else score


def family(n: int) -> dict[str, int]:
    """Family n's full-file answers on implicate 1: risk tolerance n % 11, and the Big Three
    right for families 1 to 8, wrong for 9 to 16, and don't know for the rest."""
    right = {"X7558": 5, "X7559": 1, "X7560": 5}
    wrong = {"X7558": 1, "X7559": 3, "X7560": 1}
    unknown = dict.fromkeys(right, -2)
    literacy = right if n <= 8 else wrong if n <= 16 else unknown
    return {"X7557": risk_code(n % 11), **literacy, "X101": 1 + n % 4}


def write_dta(
    path: Path, rows: Sequence[dict[str, int]], overrides: dict[tuple[int, str], int]
) -> None:
    """A release-118 file with Y1, YY1, the full-file items, and a text column polloi skips, one row
    per family and implicate. `overrides` sets (Y1, column) cells, such as a missing value."""
    names = ["Y1", "YY1", "NOTE", "X7557", "X7558", "X7559", "X7560", "X101"]
    types = [LONG, LONG, 6, INT, INT, INT, INT, BYTE]
    forms = {LONG: "<i", INT: "<h", BYTE: "<b", 6: "6s"}
    body = bytearray()
    for row in rows:
        cells = {"NOTE": b"family", **row}
        for name, kind in zip(names, types, strict=True):
            body += struct.pack(forms[kind], overrides.get((row["Y1"], name), cells[name]))
    head = (
        b"<stata_dta><header><release>118</release><byteorder>LSF</byteorder><K>"
        + struct.pack("<H", len(names))
        + b"</K><N>"
        + struct.pack("<Q", len(rows))
        + b"</N><label>"
        + struct.pack("<H", 0)
        + b"</label><timestamp>"
        + struct.pack("<B", 0)
        + b"</timestamp></header><map>"
    )
    after_map = (
        b"</map><variable_types>"
        + struct.pack(f"<{len(types)}H", *types)
        + b"</variable_types><varnames>"
        + b"".join(n.lower().encode().ljust(129, b"\0") for n in names)
        + b"</varnames><sortlist></sortlist>"
    )
    data_at = len(head) + 14 * 8 + len(after_map)
    offsets = [0] * 14
    offsets[9] = data_at
    path.write_bytes(
        head
        + struct.pack("<14Q", *offsets)
        + after_map
        + b"<data>"
        + bytes(body)
        + b"</data></stata_dta>"
    )


def extract_row(n: int, implicate: int) -> dict[str, str]:
    return {
        "YY1": str(n),
        "Y1": str(n * 10 + implicate),
        "WGT": f"{1000 + n}.25",
        "HHSEX": "1" if n % 2 else "2",
        "AGE": str(20 + 2 * n),
        "EDUC": "12" if n % 3 else "8",
        "MARRIED": "1",
        "RACE": "1",
        "OCCAT1": "1",
        "INCOME": f"{n * 10000}.25",
        "NETWORTH": str((n - 6) * 20000),
        "HSTOCKS": "1" if n == 1 else "0",
        "STMUTF": "5000" if n == 2 else "0",
        "COMUTF": "0",
        "HOUSECL": "1" if n % 2 else "2",
        "HRETQLIQ": "1" if n % 4 else "0",
        "KIDS": "0",
    }


def scf_files(
    tmp_path: Path,
    *,
    zipped: bool = False,
    overrides: dict[tuple[int, str], int] | None = None,
    families: int = FAMILIES,
) -> list[Path]:
    """SCF's two files for `families` families, five implicates each. Implicates 2 to 5 answer
    the risk question with a code no card reads, so a draw from them would leave it blank."""
    rows = [
        {"Y1": n * 10 + i, "YY1": n, **family(n), **({} if i == 1 else {"X7557": 0})}
        for n in range(1, families + 1)
        for i in range(1, 6)
    ]
    full = tmp_path / "p25i6.dta"
    write_dta(full, rows, overrides or {})
    extract = tmp_path / "SCFP2025.csv"
    with extract.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(extract_row(1, 1)))
        writer.writeheader()
        writer.writerows(extract_row(n, i) for n in range(1, FAMILIES + 1) for i in range(1, 6))
    if not zipped:
        return [full, extract]
    zips = [tmp_path / "scf2025s.zip", tmp_path / "scfp2025excel.zip"]
    for archive, member in zip(zips, (full, extract), strict=True):
        with zipfile.ZipFile(archive, "w") as z:
            z.write(member, member.name)
    return zips


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def audience(filters: str = "", top: str = "") -> str:
    return f"---\ndataset: scf2025\n{top}{filters}---\n\nUS families.\n"


def draw(
    home: Path, text: str, size: int = FAMILIES, seed: int = 1, files: list[Path] | None = None
) -> tuple[dict[str, PersonaCard[None]], Sample]:
    db = open_db(home)
    import_files(db, home, SCF, files or scf_files(home.parent))
    general = general_audience(*front_matter(text))
    cards, sample = draw_microdata(general, read_cache(db, home, SCF), size, seed)
    return dict(zip(sample.ids, cards, strict=True)), sample


def values(card: PersonaCard[None]) -> dict[str, str]:
    return {name: a.value for name, a in card.attrs.items()}


def test_import_joins_each_familys_first_implicate_from_both_files_as_downloaded(
    home: Path,
) -> None:
    db = open_db(home)
    assert import_files(db, home, SCF, scf_files(home.parent, zipped=True)) == FAMILIES
    cards, sample = draw(home, audience(), files=scf_files(home.parent, zipped=True))
    assert sample.file == "scf2025s.zip + scfp2025excel.zip"
    assert sorted(cards, key=int) == [str(n) for n in range(1, FAMILIES + 1)]
    assert all("risk tolerance" in card.extra for card in cards.values())


def test_scf_cards_carry_the_familys_circumstances_and_traits_after_its_demographics(
    home: Path,
) -> None:
    cards, _ = draw(home, audience())
    first = cards["1"]
    assert list(first.core) == ["age", "gender", "income", "education"]
    assert list(first.extra) == [
        "race/ethnicity",
        "marital status",
        "employment",
        "household size",
        "stocks",
        "home",
        "retirement account",
        "net worth",
        "risk tolerance",
        "financial literacy",
    ]
    expected = {
        "age": "18-24",
        "gender": "man",
        "education": "ISCED 5+",
        "household size": "2",
        "stocks": "yes",
        "home": "owns",
        "retirement account": "yes",
        "risk tolerance": "1",
        "financial literacy": "3",
    }
    assert {name: values(first)[name] for name in expected} == expected
    assert values(cards["2"])["stocks"] == "yes"
    assert values(cards["3"])["stocks"] == "no"
    assert cards["1"].core["income"].raw == "$10,000 family income in 2024, in 2025 dollars"
    assert cards["4"].extra["net worth"].raw == "-$40,000 family net worth, in 2025 dollars"
    assert {cards[n].extra["net worth"].value for n in ("1", "12", "24")} == {
        "low",
        "middle",
        "high",
    }


def test_not_at_all_willing_scores_0_and_dont_know_counts_as_wrong(home: Path) -> None:
    cards, _ = draw(home, audience())
    assert cards["11"].extra["risk tolerance"].value == "0"
    assert cards["10"].extra["risk tolerance"].value == "10"
    assert cards["12"].extra["financial literacy"].value == "0"
    assert cards["20"].extra["financial literacy"].value == "0"


def test_a_missing_risk_answer_leaves_the_trait_blank_and_the_family_in(
    home: Path, tmp_path: Path
) -> None:
    files = scf_files(tmp_path, overrides={(31, "X7557"): MISSING_INT})
    cards, _ = draw(home, audience(), files=files)
    assert "risk tolerance" not in cards["3"].extra
    assert cards["3"].extra["financial literacy"].value == "3"


def test_scf_cards_leave_out_what_scf_never_asks_and_count_none_of_it_as_blank(
    home: Path,
) -> None:
    db = open_db(home)
    import_files(db, home, SCF, scf_files(home.parent))
    text = home.parent / "families.md"
    text.write_text(audience())
    args = ["panel", "draw", "f", "--audience", str(text), "--size", "10", "--seed", "3"]
    assert cli.main(args) == 0
    panel = panels.load(open_db(home), "f")
    assert not {"region", "lean", "openness", "temperament"} & {
        name for card in panel.cards for name in card.core
    }
    block = spreads.sample(panel)
    assert block is not None and block.blank == ()
    assert block.imputed == (("activity", 10),)


def test_a_voice_reads_each_trait_as_its_score_on_its_scale(home: Path) -> None:
    cards, _ = draw(home, audience())
    profile = identity(cards["7"], "You are:").splitlines()[1]
    assert (
        "risk tolerance: 7 on 0–10 willingness to take financial risks (0 = not at all, 10 = very)"
        in profile
    )
    assert "financial literacy: 3 of 3 basic finance questions answered correctly" in profile
    assert "stocks: no" in profile and "net worth: " in profile


def test_trait_filters_keep_scores_within_their_bounds_and_the_sample_names_them(
    home: Path,
) -> None:
    text = audience("filters:\n  risk_tolerance: {min: 8}\n  financial_literacy: {max: 0}\n")
    cards, sample = draw(home, text, size=4)
    assert set(cards) <= {"9", "10", "19", "20", "21"}
    assert sample.rows == 5
    assert sample.filters == ("risk tolerance >= 8", "financial literacy <= 0")
    assert sample.traits == ("risk tolerance", "financial literacy")


def test_a_yaml_yes_filters_circumstances_as_a_card_reads_them(home: Path) -> None:
    cards, sample = draw(home, audience("filters:\n  stocks: yes\n"), size=2)
    assert sorted(cards) == ["1", "2"]
    assert sample.filters == ("stocks in yes",)
    assert sample.traits == ()


@pytest.mark.parametrize(
    ("filters", "refusal"),
    [
        ("lean: left", "filters take age, gender, income, education, stocks, home"),
        ("risk_tolerance: 8", "filter risk_tolerance takes {min: N, max: N}"),
        ("risk_tolerance: {min: 11}", "risk_tolerance scores run from 0 to 10"),
        ("financial_literacy: {min: 3, max: 1}", "min 3 above max 1"),
        ("risk_tolerance: {min: 7.5}", "whole scores from 0 to 10"),
    ],
)
def test_filters_refuse_what_scf_does_not_carry_and_scores_off_the_scale(
    filters: str, refusal: str
) -> None:
    with pytest.raises(AudienceError, match=refusal.replace("{", r"\{").replace("}", r"\}")):
        general_audience(*front_matter(audience(f"filters:\n  {filters}\n")))


def test_top_defaults_to_income_without_a_lean_and_may_name_a_trait(home: Path) -> None:
    assert general_audience(*front_matter(audience())).top == "income"
    with pytest.raises(AudienceError, match="top must be one of age, gender, income"):
        general_audience(*front_matter(audience(top="top: lean\n")))
    db = open_db(home)
    import_files(db, home, SCF, scf_files(home.parent))
    text = home.parent / "risky.md"
    text.write_text(audience(top="top: risk_tolerance\n"))
    args = ["panel", "draw", "r", "--audience", str(text), "--size", "24", "--seed", "3"]
    assert cli.main(args) == 0
    panel = panels.load(open_db(home), "r")
    scores = [c.extra["risk tolerance"].value for c in subset(panel, 11, seed=5)]
    assert sorted(scores, key=int) == [str(n) for n in range(11)]


def test_a_full_file_short_of_the_extracts_families_leaves_the_cache_unchanged(
    home: Path, tmp_path: Path
) -> None:
    db = open_db(home)
    import_files(db, home, SCF, scf_files(home.parent))
    before = (home / "cache" / "scf2025.csv").read_bytes()
    with pytest.raises(DatasetError, match="holds 20 of the 24 families"):
        import_files(db, home, SCF, scf_files(tmp_path, families=20))
    assert (home / "cache" / "scf2025.csv").read_bytes() == before


def test_importing_scf_names_both_files_it_takes(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full, _ = scf_files(home.parent)
    assert cli.main(["data", "import", "scf2025", str(full)]) == 2
    assert (
        "SCF 2025 takes 2 files: polloi data import scf2025 <full-file> <extract-file>"
        in capsys.readouterr().err
    )


def test_a_stata_file_of_another_release_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "old.dta"
    path.write_bytes(b"<stata_dta><header><release>117</release>")
    with path.open("rb") as f, pytest.raises(StataError, match="release 117"):
        next(columns(f, path.name, ["Y1"]))


def scf_panel(home: Path, filters: str) -> None:
    db = open_db(home)
    import_files(db, home, SCF, scf_files(home.parent))
    text = home.parent / "c1.md"
    text.write_text(audience(filters))
    args = ["panel", "draw", "c1", "--audience", str(text), "--size", "8", "--seed", "3"]
    assert cli.main(args) == 0


@pytest.mark.parametrize(
    ("filters", "warned"),
    [
        ("filters:\n  risk_tolerance: {min: 2}\n", True),
        ("filters:\n  stocks: no\n", False),
    ],
)
def test_a_polls_report_warns_only_on_an_audience_filtered_by_a_trait(
    home: Path, filters: str, warned: bool
) -> None:
    scf_panel(home, filters)
    assert cli.main(ONE_IDEA, NumbersFake().transport) == 0
    _, body = header.load(report(home))
    quoted = " ".join(line[2:] for line in body.splitlines() if line.startswith("> "))
    warning = (
        "This Panel's Audience is filtered by a Trait: risk tolerance. On held-out SCF 2025"
        " items, Estimates on Audiences filtered by a Trait showed no measured gain"
    )
    assert (warning in quoted) is warned
