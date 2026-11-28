"""Regenerate the long code lists polloi reads from the surveys' own codebooks into
src/polloi/panels/labels/, one file per source: the region names and the country-specific lists
behind observed attributes (ESS party closeness and ancestry). WVS and GSS labels are not here:
`polloi data import` reads them from the user's own Stata file.

Usage: uv run python scripts/codebook-labels.py <ESS codebook.html>

Sources, all codebook metadata, never respondent rows:
- ESS11 integrated file edition 4.2 (doi:10.21338/ess11e04_2), the "ESS11e04_2 codebook.html" that
  ships in the data zip from https://doi.org/10.21338/ess11e04_2, variables `region`, `anctrya1`,
  and each country's `prtcl*`.
- CES 2024 codes `inputstate` as US Census state FIPS codes; their names come from
  https://www2.census.gov/geo/docs/reference/state.txt.
"""

import csv
import html
import re
import sys
import urllib.request
from pathlib import Path

from polloi.panels.datasets import current_name

LABELS = Path(__file__).resolve().parent.parent / "src" / "polloi" / "panels" / "labels"
CENSUS = "https://www2.census.gov/geo/docs/reference/state.txt"


def ess(page: str, variable: str) -> list[tuple[str, str]]:
    """Each code and its label, whitespace collapsed as a browser shows it: the codebook breaks
    long labels across lines."""
    start = page.index(f'<h3 id="{variable}">')
    body = page[start : page.index("</tbody>", start)]
    rows = re.findall(r'<td class="nowrap">(.*?)</td>\s*<td>(.*?)</td>', body, re.DOTALL)
    return [(html.unescape(c).strip(), " ".join(html.unescape(t).split())) for c, t in rows]


def ess_answers(page: str, variable: str) -> list[tuple[str, str]]:
    """The variable's answer codes; the codebook marks refusals and other reserve codes with *."""
    return [(code, label) for code, label in ess(page, variable) if not label.endswith("*")]


def ess_parties(page: str) -> list[str]:
    """Each country's party-closeness variable, such as `prtclgde` for Germany."""
    return re.findall(r'<h3 id="(prtcl[a-z]{3})">', page)


def ces() -> list[tuple[str, str]]:
    with urllib.request.urlopen(CENSUS) as response:
        rows = list(csv.DictReader(response.read().decode().splitlines(), delimiter="|"))
    return [(str(int(row["STATE"])), row["STATE_NAME"]) for row in rows]


def write(file: str, lists: list[tuple[str, str, list[tuple[str, str]]]]) -> None:
    with (LABELS / file).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["dataset", "column", "code", "label"])
        for dataset, column, rows in lists:
            labels = dict(rows)
            writer.writerows((dataset, column, code, label) for code, label in labels.items())
            print(f"{file}: {dataset} {column}, {len(labels)} labels")


def renamed(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(code, current_name(label)) for code, label in rows]


def main(ess_codebook: str) -> None:
    page = Path(ess_codebook).read_text(encoding="utf-8")
    write("census-states.tsv", [("ces2024", "inputstate", ces())])
    write(
        "ess11-lists.tsv",
        [
            ("ess11", "region", ess(page, "region")),
            *(
                ("ess11", v, renamed(ess_answers(page, v)))
                for v in ("anctrya1", *ess_parties(page))
            ),
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
