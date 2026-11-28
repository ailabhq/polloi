import csv
import os
import random
import signal
import sqlite3
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from dta import from_csv

from polloi import cli
from polloi.panels.audience import STANDARD, front_matter
from polloi.panels.cards import Material, PersonaCard
from polloi.panels.datasets import DATASETS, DatasetError, Sample, import_files, read_cache
from polloi.panels.microdata import draw_microdata, general_audience, pps
from polloi.store import open_db

FIXTURES = Path(__file__).parent / "fixtures"


def invented(column: str, *codes: str) -> dict[str, str]:
    """An invented value label for each code, such as "Q171 2"."""
    return {code: f"{column} {code}" for code in codes}


def counted(column: str, first: int, last: int, *reserve: str) -> dict[str, str]:
    return invented(column, *map(str, range(first, last + 1)), *reserve)


LABELS = {
    "wvs7": {
        "Q260": counted("Q260", 1, 2, "-2"),
        "N_REGION_ISO": {
            "76001": "BR-01 Invented South",
            "76013": "BR-03 Invented East",
            "76025": "BR-02 Invented North",
            "-5": "Missing",
        },
        "Q288R": counted("Q288R", 1, 3, "-2"),
        "Q275": counted("Q275", 0, 8, "-1"),
        "Q240": counted("Q240", 1, 10, "-1", "-2"),
        "Q290": {
            "76001": "BR: Group one",
            "76002": "BR: Group two",
            "76003": "BR: Group three",
            "76005": "BR: Group five",
            "528002": "NL: Negro",
            "203001": "CZ: Gypsy",
            "203003": "CZ: Czech",
            "-2": "No answer",
        },
        "Q289": counted("Q289", 0, 9, "-2"),
        "Q171": counted("Q171", 1, 7, "-1", "-2"),
        "Q273": counted("Q273", 1, 6, "-2"),
        "Q279": counted("Q279", 1, 8, "-2"),
        "Q269": counted("Q269", 1, 3, "-2", "-4"),
    },
    "gss2024": {
        "SEX": counted("SEX", 1, 2, ".s"),
        "REGION": counted("REGION", 1, 4),
        "INCOME16": counted("INCOME16", 1, 26, ".d", ".r"),
        "DEGREE": counted("DEGREE", 0, 4, ".d"),
        "POLVIEWS": counted("POLVIEWS", 1, 7, ".d", ".n"),
        "PARTYID": counted("PARTYID", 0, 7, ".n"),
        "RACE": counted("RACE", 1, 3, ".i"),
        "RELIG": counted("RELIG", 1, 13, ".d"),
        "ATTEND": counted("ATTEND", 0, 8, ".s"),
        "MARITAL": counted("MARITAL", 1, 5, ".n"),
        "WRKSTAT": counted("WRKSTAT", 1, 8, ".d"),
        "USCITZN": counted("USCITZN", 1, 2, ".i"),
        "CITIZEN": counted("CITIZEN", 1, 2, ".i", ".s"),
    },
}
"""Invented value labels for the WVS and GSS fixtures, whose import reads labels from a Stata
file. The Q290 labels exercise the renaming of dated names."""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("POLLOI_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def general(key: str, country: str | None = None, filters: str = "") -> str:
    where = f"country: {country}\n" if country else ""
    return f"---\ndataset: {key}\n{where}{filters}---\n\nInvented.\n"


def importable(home: Path, key: str, source: Path | None = None) -> Path:
    """The fixture, or `source`, as `polloi data import` takes it: WVS and GSS as a Stata file
    with the invented value labels."""
    rows = source or FIXTURES / f"{key}.csv"
    if key not in LABELS:
        return rows
    return from_csv(home.parent / f"{key}.dta", rows, LABELS[key])


def draw(
    home: Path, key: str, text: str, size: int, seed: int = 1, source: Path | None = None
) -> tuple[dict[str, PersonaCard[None]], Sample]:
    db = open_db(home)
    import_files(db, home, DATASETS[key], [importable(home, key, source)])
    audience = general_audience(*front_matter(text))
    cards, sample = draw_microdata(audience, read_cache(db, home, DATASETS[key]), size, seed)
    return dict(zip(sample.ids, cards, strict=True)), sample


def fixture_with(tmp_path: Path, key: str, *rows: dict[str, str]) -> Path:
    """The dataset's fixture plus `rows`, each a change to its first row."""
    with (FIXTURES / f"{key}.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        fields, first = list(reader.fieldnames or ()), next(reader)
    path = tmp_path / f"{key}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows([first, *(first | row for row in rows)])
    return path


def core(card: PersonaCard[Material]) -> dict[str, tuple[str, str, str]]:
    return {name: (a.value, a.raw, a.provenance) for name, a in card.core.items()}


def imputed(card: PersonaCard[Material]) -> set[str]:
    return {name for name, a in card.core.items() if a.provenance == "imputed"}


def inclusion(weights: list[float], n: int) -> list[float]:
    """Expected inclusion: n * weight / total, with weights past 1 taken for certain."""
    certain: set[int] = set()
    while True:
        k = n - len(certain)
        total = sum(w for i, w in enumerate(weights) if i not in certain)
        big = {i for i, w in enumerate(weights) if i not in certain and w * k >= total}
        if not big:
            return [1.0 if i in certain else w * k / total for i, w in enumerate(weights)]
        certain |= big


def test_pps_inclusion_tracks_weight_and_never_repeats_a_row() -> None:
    weights = [5.0, 1.0, 1.0, 2.0, 3.0, 0.5, 8.0, 1.5, 2.0, 1.0]
    seen: Counter[int] = Counter()
    for seed in range(2000):
        picked = pps(weights, 4, random.Random(seed))
        assert len(picked) == len(set(picked)) == 4
        seen.update(picked)
    for i, want in enumerate(inclusion(weights, 4)):
        assert abs(seen[i] / 2000 - want) < 0.02, (i, seen[i] / 2000, want)


def test_pps_never_draws_a_row_without_weight() -> None:
    for seed in range(200):
        assert 2 not in pps([1.0, 1.0, 0.0, 1.0], 3, random.Random(seed))


def test_ess_recodes_bands_keep_raw_labels_and_derive_openness(home: Path) -> None:
    cards, sample = draw(home, "ess11", general("ess11", "DE"), 5)
    assert sample.rows == 5
    left = core(cards["DE:101"])
    assert left["age"] == ("25-34", "34", "observed")
    assert left["region"] == ("Bayern", "DE2", "observed")
    assert left["income"] == ("low", "household net income in the 2nd national decile", "observed")
    assert left["education"][0] == "ISCED 5+"
    assert left["lean"] == ("left", "2 on a 0 (left) to 10 (right) scale", "observed")
    assert left["openness"][0::2] == ("high", "derived")
    unsure = core(cards["DE:102"])
    assert unsure["lean"] == ("no stated lean", "Don't know", "observed")
    assert unsure["openness"][0] == "low"
    assert unsure["age"][0] == "under 18"
    refused = core(cards["DE:103"])
    assert "lean" not in refused and "income" not in refused
    assert refused["openness"][0] == "medium"
    assert refused["education"][0] == "ISCED 0-2"
    unlabelled = core(cards["DE:104"])
    assert unlabelled["region"] == ("DEXX", "DEXX", "observed")
    assert set(unlabelled) == {"region", "income", "lean", "temperament"}
    assert unlabelled["income"][0] == "high"


def test_ess_education_puts_isced_4_in_3_4_and_short_tertiary_in_5_plus(home: Path) -> None:
    cards, _ = draw(home, "ess11", general("ess11", "BE"), 2)
    assert core(cards["BE:302"])["education"] == (
        "ISCED 3-4",
        "General ISCED 4A/4B, access ISCED 5B/lower tier 5A",
        "observed",
    )
    assert core(cards["BE:301"])["education"][:2] == (
        "ISCED 5+",
        "ISCED 5B short, advanced vocational qualifications",
    )


def test_a_refusal_stays_blank_and_only_what_the_dataset_lacks_is_imputed(home: Path) -> None:
    blanks = {
        ("ess11", "DE:103"): {"income", "lean"},
        ("ces2024", "6"): {"income"},
        ("ces2024", "5"): {"lean"},
        ("wvs7", "BRA:3"): {"region"},
        ("gss2024", "4"): {"age", "income"},
    }
    for key, country, size in (
        ("ces2024", None, 6),
        ("wvs7", "BRA", 5),
        ("gss2024", None, 5),
        ("ess11", "DE", 5),
    ):
        cards, _ = draw(home, key, general(key, country), size)
        lacks = {"temperament"} if key == "ess11" else {"openness", "temperament"}
        for row, card in cards.items():
            assert imputed(card) == lacks, (key, row)
            assert all(card.core[name].value in STANDARD[name] for name in lacks)
            assert not blanks.get((key, row), set()) & set(card.core), (key, row)


def test_wvs_rows_keep_distinct_ids_when_interview_numbers_repeat(home: Path) -> None:
    _, sample = draw(home, "wvs7", general("wvs7", "BRA"), 5)
    assert sorted(sample.ids) == ["BRA:1", "BRA:2", "BRA:3", "BRA:4", "BRA:5"]


def test_germany_and_austria_draw_on_the_design_weight(home: Path) -> None:
    _, germany = draw(home, "ess11", general("ess11", "DE"), 5)
    assert germany.weight == "dweight"
    assert "DE:105" in germany.ids
    _, austria = draw(home, "ess11", general("ess11", "AT"), 1)
    assert austria.weight == "dweight"
    _, belgium = draw(home, "ess11", general("ess11", "BE"), 2)
    assert belgium.weight == "pspwght"


def test_ess_across_countries_uses_the_analysis_weight(home: Path) -> None:
    text = "---\ndataset: ess11\ncountry: [DE, AT]\n---\n"
    _, sample = draw(home, "ess11", text, 3)
    assert sample.weight == "anweight"
    assert sample.countries == ("DE", "AT")


def test_ces_cuts_income_at_weighted_terciles(home: Path) -> None:
    cards, sample = draw(home, "ces2024", general("ces2024"), 6)
    assert (sample.weight, sample.doi, sample.version) == (
        "commonweight",
        "10.7910/DVN/X11EP6",
        "V9",
    )
    by_income = {i: core(cards[i])["income"][0] for i in "12345"}
    assert by_income == {"1": "low", "2": "low", "3": "middle", "4": "middle", "5": "high"}
    assert "income" not in cards["6"].core
    assert core(cards["1"])["income"][1] == "Less than $10,000"
    assert [core(cards[i])["education"][0] for i in "123456"] == [
        "ISCED 0-2",
        "ISCED 3-4",
        "ISCED 3-4",
        "ISCED 5+",
        "ISCED 5+",
        "ISCED 5+",
    ]
    assert core(cards["1"])["lean"] == ("left", "Very liberal", "observed")
    assert core(cards["4"])["lean"] == ("no stated lean", "Not sure", "observed")
    assert "lean" not in cards["5"].core
    assert core(cards["3"])["age"][:2] == ("65+", "74")
    assert core(cards["4"])["region"] == ("99", "99", "observed")
    assert core(cards["2"])["region"][0] == "New York"
    assert all(core(c)["openness"][2] == "imputed" for c in cards.values())


def test_wvs_recodes_income_from_q288r(home: Path) -> None:
    cards, sample = draw(home, "wvs7", general("wvs7", "BRA"), 5)
    assert sample.weight == "W_WEIGHT"
    first = core(cards["BRA:1"])
    assert first["income"] == ("low", "Q288R 1", "observed")
    assert first["region"] == ("BR-02 Invented North", "76025", "observed")
    assert first["education"][0] == "ISCED 0-2"
    assert first["lean"][0] == "left"
    assert core(cards["BRA:3"])["income"][0] == "high"
    unsure = core(cards["BRA:4"])
    assert unsure["lean"] == ("no stated lean", "Q240 -1", "observed")
    assert not {"income", "education"} & set(unsure)
    no_answer = core(cards["BRA:5"])
    assert not {"lean", "gender"} & set(no_answer)
    assert no_answer["education"][0] == "ISCED 5+"


def test_gss_reads_upper_case_headers_and_reserve_codes(home: Path) -> None:
    cards, sample = draw(home, "gss2024", general("gss2024"), 5)
    assert sample.weight == "wtssnrps"
    assert [core(cards[i])["income"][0] for i in "123"] == ["low", "middle", "high"]
    assert "income" not in cards["4"].core and "income" not in cards["5"].core
    assert core(cards["4"])["lean"] == ("no stated lean", "POLVIEWS .d", "observed")
    assert "lean" not in cards["5"].core
    assert core(cards["3"])["region"][0] == "West"
    assert "age" not in cards["4"].core

    saved_as_floats = core(cards["2"])
    assert saved_as_floats["age"][:2] == ("45-54", "45")
    assert saved_as_floats["gender"][0] == "woman"
    assert saved_as_floats["education"][0] == "ISCED 3-4"
    assert saved_as_floats["lean"][0] == "centre"


def test_filters_keep_matching_rows_only(home: Path) -> None:
    text = general("wvs7", "BRA", "filters:\n  age: {min: 18}\n  income: [low, high]\n")
    cards, sample = draw(home, "wvs7", text, 2)
    assert set(cards) == {"BRA:1", "BRA:3"}
    assert sample.filters == ("age >= 18", "income in high, low")
    with pytest.raises(DatasetError, match="draw at most 2"):
        draw(home, "wvs7", text, 3)


def test_a_filter_value_no_row_has_lists_the_values(home: Path) -> None:
    text = general("wvs7", "BRA", "filters:\n  region: [Atlantis]\n")
    with pytest.raises(ValueError, match="BR-02 Invented North"):
        draw(home, "wvs7", text, 1)


def test_one_seed_gives_identical_cards(home: Path) -> None:
    first, _ = draw(home, "ces2024", general("ces2024"), 3, seed=9)
    second, _ = draw(home, "ces2024", general("ces2024"), 3, seed=9)
    assert first == second


def extra(card: PersonaCard[Material]) -> dict[str, tuple[str, str]]:
    assert all(a.provenance == "observed" for a in card.extra.values())
    return {name: (a.value, a.raw) for name, a in card.extra.items()}


def test_ces_cards_carry_the_rows_other_answers_as_observed(home: Path) -> None:
    cards, _ = draw(home, "ces2024", general("ces2024"), 6)
    assert extra(cards["1"]) == {
        "party": ("Strong Democrat", "Strong Democrat"),
        "race/ethnicity": ("White", "White"),
        "religion": ("Protestant", "Protestant"),
        "attends services": ("Once a week", "Once a week"),
        "marital status": ("Married", "Married"),
        "employment": ("Full-time", "Full-time"),
        "citizenship": ("citizen", "Yes"),
    }
    assert extra(cards["2"])["citizenship"] == ("not a citizen", "No")
    assert extra(cards["2"])["race/ethnicity"][0] == "Hispanic"
    dont_know = extra(cards["4"])
    assert dont_know["party"][0] == "Not sure"
    assert not {"attends services", "citizenship"} & set(dont_know)
    assert not {"attends services", "marital status"} & set(extra(cards["5"]))
    assert "household size" not in extra(cards["1"])


def test_gss_cards_read_either_half_samples_wording_and_leave_reserve_codes_blank(
    home: Path,
) -> None:
    cards, _ = draw(home, "gss2024", general("gss2024"), 5)
    assert extra(cards["1"]) == {
        "party": ("Strong Democrat", "PARTYID 0"),
        "race/ethnicity": ("White", "RACE 1"),
        "religion": ("none", "RELIG 4"),
        "attends services": ("Never", "ATTEND 0"),
        "marital status": ("Never married", "MARITAL 5"),
        "employment": ("In school", "WRKSTAT 6"),
        "household size": ("3", "3"),
        "citizenship": ("citizen", "CITIZEN 1"),
    }
    saved_as_floats = extra(cards["2"])
    assert saved_as_floats["party"] == ("Independent", "PARTYID 3")
    assert saved_as_floats["household size"] == ("14 or more", "14 or more")
    assert saved_as_floats["citizenship"] == ("not a citizen", "USCITZN 2")
    assert extra(cards["4"]) == {}
    stata = extra(cards["5"])
    assert stata["household size"] == ("2", "2")
    assert not {"party", "religion", "citizenship"} & set(stata)


def test_ess_cards_name_each_countrys_party_and_who_belongs_to_no_religion(home: Path) -> None:
    cards, _ = draw(home, "ess11", general("ess11", "DE"), 5)
    assert extra(cards["DE:101"]) == {
        "party": ("Social Democratic Party (SPD)", "Social Democratic Party (SPD)"),
        "race/ethnicity": ("German", "German nfs"),
        "religion": ("Protestant", "Protestant"),
        "attends services": ("Less often", "Less often"),
        "marital status": ("Legally married", "Legally married"),
        "employment": ("Paid work", "Paid work"),
        "household size": ("2", "2"),
        "citizenship": ("citizen", "Yes"),
    }
    none = extra(cards["DE:102"])
    assert none["party"] == ("no party", "No")
    assert none["religion"] == ("none", "No")
    assert none["marital status"] == (
        "Never married",
        "None of these (NEVER married or in legally registered civil union)",
    )
    assert extra(cards["DE:103"]) == {}
    refused_party = extra(cards["DE:104"])
    assert not {"party", "household size"} & set(refused_party)
    assert refused_party["citizenship"] == ("not a citizen", "No")
    austria, _ = draw(home, "ess11", general("ess11", "AT"), 1)
    assert extra(austria["AT:201"])["party"] == ("ÖVP", "ÖVP")
    assert extra(austria["AT:201"])["race/ethnicity"] == ("Austrian", "Austrian nfs")


def test_wvs_cards_carry_the_ethnic_group_annex_and_no_party(home: Path) -> None:
    cards, _ = draw(home, "wvs7", general("wvs7", "BRA"), 5)
    assert extra(cards["BRA:1"]) == {
        "race/ethnicity": ("Group one", "BR: Group one"),
        "religion": ("Q289 1", "Q289 1"),
        "attends services": ("Q171 2", "Q171 2"),
        "marital status": ("Q273 1", "Q273 1"),
        "employment": ("Q279 1", "Q279 1"),
        "household size": ("4", "4"),
        "citizenship": ("citizen", "Q269 1"),
    }
    big = extra(cards["BRA:2"])
    assert big["household size"] == ("7 or more", "7 persons or more")
    assert big["religion"] == ("none", "Q289 0")
    assert extra(cards["BRA:3"]) == {}
    assert "citizenship" not in extra(cards["BRA:5"])


def test_wvs_reads_its_release_115_stata_file_as_it_reads_release_118(tmp_path: Path) -> None:
    drawn: list[dict[str, tuple[object, dict[str, tuple[str, str]]]]] = []
    for release in (118, 115):
        home = tmp_path / str(release)
        db = open_db(home)
        source = FIXTURES / "wvs7.csv"
        dta = from_csv(tmp_path / f"wvs7-{release}.dta", source, LABELS["wvs7"], release)
        import_files(db, home, DATASETS["wvs7"], [dta])
        audience = general_audience(*front_matter(general("wvs7", "BRA")))
        cards, sample = draw_microdata(audience, read_cache(db, home, DATASETS["wvs7"]), 5, 1)
        drawn.append({i: (core(c), extra(c)) for i, c in zip(sample.ids, cards, strict=True)})
    assert drawn[1] == drawn[0]
    assert drawn[1]["BRA:1"][1]["race/ethnicity"] == ("Group one", "BR: Group one")


def test_ess_cards_keep_a_multi_line_party_whole_and_no_one_is_named_by_a_non_answer(
    home: Path, tmp_path: Path
) -> None:
    source = fixture_with(
        tmp_path,
        "ess11",
        {"cntry": "FI", "idno": "401", "region": "FI1B", "prtclgde": "", "prtclgfi": "9"},
        {
            "cntry": "BG",
            "idno": "501",
            "region": "BG41",
            "prtclgde": "",
            "prtclfbg": "10",
            "anctrya1": "444444",
        },
    )
    finland, _ = draw(home, "ess11", general("ess11", "FI"), 1, source=source)
    liberal = "The Liberal Party - Freedom to Choose"
    assert extra(finland["FI:401"])["party"] == (liberal, liberal)
    bulgaria, _ = draw(home, "ess11", general("ess11", "BG"), 1, source=source)
    supports_no_one = extra(bulgaria["BG:501"])
    assert supports_no_one["party"] == ("no party", "I do not support anyone")
    assert "race/ethnicity" not in supports_no_one


def test_wvs_cards_name_black_respondents_and_czechs_the_annex_leaves_out(
    home: Path, tmp_path: Path
) -> None:
    source = fixture_with(
        tmp_path,
        "wvs7",
        {"B_COUNTRY_ALPHA": "NLD", "S007": "7", "N_REGION_ISO": "528001", "Q290": "528002"},
        {"B_COUNTRY_ALPHA": "CZE", "S007": "8", "N_REGION_ISO": "203010", "Q290": "203003"},
        {"B_COUNTRY_ALPHA": "CZE", "S007": "9", "N_REGION_ISO": "203010", "Q290": "203001"},
    )
    netherlands, _ = draw(home, "wvs7", general("wvs7", "NLD"), 1, source=source)
    assert extra(netherlands["NLD:7"])["race/ethnicity"] == ("Black", "NL: Black")
    czechia, _ = draw(home, "wvs7", general("wvs7", "CZE"), 2, source=source)
    assert extra(czechia["CZE:8"])["race/ethnicity"] == ("Czech", "CZ: Czech")
    assert extra(czechia["CZE:9"])["race/ethnicity"] == ("Roma", "CZ: Roma")


@pytest.mark.parametrize(
    ("key", "country"), [("ces2024", None), ("gss2024", None), ("ess11", "DE"), ("wvs7", "BRA")]
)
def test_observed_attributes_change_neither_who_is_drawn_nor_what_is_dealt(
    home: Path, key: str, country: str | None
) -> None:
    db = open_db(home)
    import_files(db, home, DATASETS[key], [importable(home, key)])
    cached = read_cache(db, home, DATASETS[key])
    audience = general_audience(*front_matter(general(key, country)))
    bare = replace(audience, dataset=replace(audience.dataset, observed={}))
    for seed in range(20):
        cards, sample = draw_microdata(audience, cached, 3, seed)
        before, drawn_before = draw_microdata(bare, cached, 3, seed)
        assert sample == drawn_before
        assert [replace(c, extra={}) for c in cards] == list(before)
        assert any(c.extra for c in cards)


def test_imputed_openness_tilts_away_from_the_right(home: Path) -> None:
    db = open_db(home)
    import_files(db, home, DATASETS["ces2024"], [FIXTURES / "ces2024.csv"])
    audience = general_audience(*front_matter(general("ces2024")))
    cached = read_cache(db, home, DATASETS["ces2024"])
    high: Counter[str] = Counter()
    for seed in range(3000):
        cards, sample = draw_microdata(audience, cached, 6, seed)
        for row, card in zip(sample.ids, cards, strict=True):
            high[row] += card.core["openness"].value == "high"
    assert high["1"] > high["4"] > high["3"]


def test_import_trims_to_needed_columns(home: Path) -> None:
    db = open_db(home)
    assert import_files(db, home, DATASETS["ces2024"], [FIXTURES / "ces2024.csv"]) == 6
    with (home / "cache" / "ces2024.csv").open(newline="") as f:
        header = next(csv.reader(f))
    assert "commonpostweight" not in header
    assert {"pid7", "race", "religpew", "pew_churatd", "marstat", "employ", "cit1"} <= set(header)
    assert set(header) == set(DATASETS["ces2024"].columns)
    assert db.execute("SELECT dataset, file, rows FROM imports").fetchone()[:] == (
        "ces2024",
        "ces2024.csv",
        6,
    )


def test_import_refuses_a_file_without_the_needed_columns(home: Path) -> None:
    db = open_db(home)
    with pytest.raises(DatasetError, match="lacks"):
        import_files(db, home, DATASETS["ess11"], [FIXTURES / "ces2024.csv"])
    assert not (home / "cache" / "ess11.csv").exists()
    assert not (home / "cache" / "ess11.partial").exists()


def test_drawing_before_import_names_the_import_command(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audience = tmp_path / "de.md"
    audience.write_text(general("ess11", "DE"))
    code = cli.main(["panel", "draw", "de-1", "--audience", str(audience), "--size", "2"])
    assert code == 2
    err = capsys.readouterr().err
    assert "polloi data import ess11 <file>" in err
    assert "https://doi.org/10.21338/ess11e04_2" in err


def test_a_general_population_file_past_64_kib_is_refused_as_an_audience_file(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audience = tmp_path / "us.md"
    audience.write_text(general("ces2024") + "x" * 65_536 + "\n")
    size = audience.stat().st_size
    assert cli.main(["panel", "draw", "us", "--audience", str(audience), "--size", "2"]) == 2
    assert capsys.readouterr().err == (
        f"polloi: Audience file is {size:,} bytes; the most an Audience file may be is 65,536"
        " (64 KiB)\n"
    )


def test_cli_draw_warns_when_oversized_and_show_lists_provenance(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    audience = tmp_path / "de.md"
    audience.write_text(general("ess11", "DE", "filters:\n  age: {min: 18}\n"))
    draw_args = ["panel", "draw", "de-1", "--audience", str(audience), "--size", "1"]
    assert cli.main([*draw_args, "--seed", "6"]) == 0
    out = capsys.readouterr().out
    assert "ESS11 (doi:10.21338/ess11e04_2) · weight dweight · 1 of 3 rows" in out
    assert "warning: 1 Personas is 33.3% of the rows that match" in out
    assert "activity 1 of 1" in out.split("imputed  ")[1]
    assert cli.main(["panel", "show", "de-1", "--cards"]) == 0
    shown = capsys.readouterr().out
    for fact in ("doi:10.21338/ess11e04_2", "edition 4.2", "dweight", "age >= 18", "seed 6"):
        assert fact in shown
    assert "openness" in shown and "+ (" in shown


@pytest.mark.parametrize(
    ("country", "named", "not_named"),
    [("DE", "Germany (Rheinland-Pfalz", "Austria"), ("AT", "Austria (Salzburg", "Germany")],
)
def test_the_design_weight_line_names_the_drawn_countrys_own_distortion(
    home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    country: str,
    named: str,
    not_named: str,
) -> None:
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    audience = tmp_path / "ess.md"
    audience.write_text(general("ess11", country))
    assert cli.main(["panel", "draw", "p", "--audience", str(audience), "--size", "1"]) == 0
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("weight ")]
    assert named in line and not_named not in line


def test_a_niche_audience_still_draws_as_before(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    niche = Path(__file__).parent.parent / "examples" / "audiences" / "cycling-commuters.md"
    draw_args = ["panel", "draw", "c-1", "--audience", str(niche), "--size", "20", "--seed", "7"]
    assert cli.main(draw_args) == 0
    assert "weight" not in capsys.readouterr().out
    source = sqlite3.connect(home / "polloi.db").execute("SELECT source FROM panels").fetchone()[0]
    assert '"sample": null' in source


def test_a_cache_from_an_older_polloi_asks_for_a_fresh_import(home: Path) -> None:
    db = open_db(home)
    import_files(db, home, DATASETS["ess11"], [FIXTURES / "ess11.csv"])
    cache = home / "cache" / "ess11.csv"
    cache.write_text(cache.read_text().replace("edulvlb", "eisced", 1))
    with pytest.raises(DatasetError, match="polloi data import ess11"):
        read_cache(db, home, DATASETS["ess11"])


def test_a_cache_without_the_observed_columns_asks_for_a_fresh_fetch(home: Path) -> None:
    db = open_db(home)
    ces = DATASETS["ces2024"]
    import_files(db, home, ces, [FIXTURES / "ces2024.csv"])
    observed = {spec.column for specs in ces.observed.values() for spec in specs}
    cache = home / "cache" / "ces2024.csv"
    with cache.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with cache.open("w", newline="") as f:
        older = csv.DictWriter(
            f, [c for c in ces.columns if c not in observed], extrasaction="ignore"
        )
        older.writeheader()
        older.writerows(rows)
    with pytest.raises(DatasetError) as refused:
        read_cache(db, home, ces)
    assert str(refused.value) == (
        "CES 2024 is cached without columns this version of polloi reads; run: polloi data fetch ces2024"
    )


def test_import_warns_when_the_file_has_another_row_count_than_its_version(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data", "import", "ess11", str(FIXTURES / "ess11.csv")]) == 0
    err = capsys.readouterr().err
    assert "8 rows" in err and "50,116" in err
    assert cli.main(["data", "import", "gss2024", str(importable(home, "gss2024"))]) == 0
    assert capsys.readouterr().err == ""


def test_wvs_labels_come_from_the_users_stata_file_and_name_the_drawn_cards(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = LABELS["wvs7"] | {
        "Q288R": {"1": "Lower third, as this file says", "2": "Middle", "3": "Top"},
        "Q290": {"76001": "BR: Negro", "76003": "BR: Group three"},
    }
    dta = from_csv(tmp_path / "WVS_Wave_7_stata.dta", FIXTURES / "wvs7.csv", labels)
    with zipfile.ZipFile(tmp_path / "WVS_Wave_7_stata.zip", "w") as z:
        z.write(dta, dta.name)
    assert cli.main(["data", "import", "wvs7", str(tmp_path / "WVS_Wave_7_stata.zip")]) == 0
    capsys.readouterr()
    db = open_db(home)
    audience = general_audience(*front_matter(general("wvs7", "BRA")))
    cached = read_cache(db, home, DATASETS["wvs7"])
    cards, sample = draw_microdata(audience, cached, 5, 1)
    first = dict(zip(sample.ids, cards, strict=True))["BRA:1"]
    assert first.core["income"].raw == "Lower third, as this file says"
    assert (first.extra["race/ethnicity"].value, first.extra["race/ethnicity"].raw) == (
        "Black",
        "BR: Black",
    )
    assert first.core["region"].value == "BR-02 Invented North"


@pytest.mark.parametrize("key", ["wvs7", "gss2024"])
def test_wvs_and_gss_refuse_a_csv_or_a_stata_file_without_value_labels(
    home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    assert cli.main(["data", "import", key, str(FIXTURES / f"{key}.csv")]) == 2
    assert "polloi imports this dataset from its Stata (.dta) download" in capsys.readouterr().err
    bare = from_csv(tmp_path / f"{key}.dta", FIXTURES / f"{key}.csv", {})
    assert cli.main(["data", "import", key, str(bare)]) == 2
    assert "holds no value labels" in capsys.readouterr().err
    assert not (home / "cache" / f"{key}.csv").exists()


def test_a_wvs_cache_without_its_labels_asks_for_a_fresh_import(home: Path) -> None:
    db = open_db(home)
    import_files(db, home, DATASETS["wvs7"], [importable(home, "wvs7")])
    (home / "cache" / "wvs7.labels.tsv").unlink()
    with pytest.raises(DatasetError, match="cached without the code labels") as refused:
        read_cache(db, home, DATASETS["wvs7"])
    assert "polloi data import wvs7 <file>" in str(refused.value)


def test_an_unreadable_csv_is_refused_with_exit_2(home: Path, tmp_path: Path) -> None:
    header = (FIXTURES / "ess11.csv").read_text().splitlines()[0]
    broken = tmp_path / "ESS11-broken.csv"
    broken.write_text(f'{header}\nINVENTED,"{"x" * 200_000}\n')
    assert cli.main(["data", "import", "ess11", str(broken)]) == 2
    assert not (home / "cache" / "ess11.csv").exists()


@pytest.fixture
def dataverse(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """A local Dataverse whose `mode` is whole, short (Content-Length, cut at a line end),
    chunked (cut, no last chunk), or interrupt (Ctrl-C mid-download)."""
    body = (FIXTURES / "ces2024.csv").read_bytes()
    cut = body[: body.index(b"\n", len(body) // 2) + 1]
    serve = {"mode": "whole"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Disposition", "attachment; filename=CCES24_invented.csv")
            if serve["mode"] == "chunked":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(cut), cut))
            else:
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body if serve["mode"] == "whole" else cut)
            self.wfile.flush()
            if serve["mode"] == "interrupt":
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1)
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/access/datafile/1"
    monkeypatch.setitem(DATASETS, "ces2024", replace(DATASETS["ces2024"], get=url, rows=6))
    yield serve
    server.shutdown()


def test_fetch_downloads_trims_and_names_the_file(
    home: Path, dataverse: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data", "fetch", "ces2024"]) == 0
    assert "Cached CES 2024 · 6 rows" in capsys.readouterr().out
    row = open_db(home).execute("SELECT file FROM imports").fetchone()
    assert row["file"] == "CCES24_invented.csv"


@pytest.mark.parametrize("mode", ["short", "chunked", "interrupt"])
def test_a_download_that_ends_early_keeps_the_cached_copy(
    home: Path, dataverse: dict[str, str], mode: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data", "fetch", "ces2024"]) == 0
    dataverse["mode"] = mode
    assert cli.main(["data", "fetch", "ces2024"]) == (130 if mode == "interrupt" else 2)
    db = open_db(home)
    assert len(read_cache(db, home, DATASETS["ces2024"]).rows) == 6
    assert db.execute("SELECT COUNT(*) FROM imports").fetchone()[0] == 1
    assert not (home / "cache" / "ces2024.partial").exists()
    if mode == "chunked":
        assert "rows, not the 6 of CES 2024 V9; the cache is unchanged" in capsys.readouterr().err
