"""Small Stata .dta files, release 118 or 115, with value labels, for tests."""

import csv
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

DOUBLE, LONG = 65526, 65528
DOT_LONG = 2_147_483_621
DOT_DOUBLE = 0x7FE0_0000_0000_0000
OLD_TYPES = {DOUBLE: 255, LONG: 253}
"""Release 115's codes for the numeric types, whose cells it writes as 118 does."""


def _missing(cell: str) -> int:
    """How far past `.` a missing cell is: 0 for "" and 1 to 26 for ".a" to ".z"."""
    return 0 if cell == "" else ord(cell[1]) - ord("a") + 1


def _kind(cells: Sequence[str]) -> int:
    """str<width> for text, double when a cell has a decimal point, else long."""
    numbers = [c for c in cells if c and not c.startswith(".")]
    try:
        [float(c) for c in numbers]
    except ValueError:
        return max(len(c.encode()) for c in cells) or 1
    return DOUBLE if any("." in c for c in numbers) else LONG


def _cell(kind: int, cell: str) -> bytes:
    if kind == LONG:
        if cell == "" or cell.startswith("."):
            return struct.pack("<i", DOT_LONG + _missing(cell))
        return struct.pack("<i", int(cell))
    if kind == DOUBLE:
        if cell == "" or cell.startswith("."):
            return struct.pack("<Q", DOT_DOUBLE + (_missing(cell) << 40))
        return struct.pack("<d", float(cell))
    return cell.encode().ljust(kind, b"\0")


def _code(code: str) -> int:
    return DOT_LONG + _missing(code) if code.startswith(".") else int(code)


def _table(labels: Mapping[str, str]) -> bytes:
    texts = [label.encode() + b"\0" for label in labels.values()]
    starts = [sum(len(t) for t in texts[:i]) for i in range(len(texts))]
    return (
        struct.pack("<ii", len(texts), sum(len(t) for t in texts))
        + struct.pack(f"<{len(texts)}i", *starts)
        + struct.pack(f"<{len(texts)}i", *(_code(c) for c in labels))
        + b"".join(texts)
    )


def _lbl(name: str, labels: Mapping[str, str]) -> bytes:
    body = _table(labels)
    return (
        b"<lbl>"
        + struct.pack("<i", len(body))
        + name.encode().ljust(129, b"\0")
        + b"\0\0\0"
        + body
        + b"</lbl>"
    )


def _release_115(
    header: Sequence[str],
    kinds: Sequence[int],
    named: Sequence[str],
    rows: int,
    data: bytes,
    labels: Mapping[str, Mapping[str, str]],
) -> bytes:
    """Release 115's sections, untagged, with one expansion field before the data."""
    k = len(header)
    tables = [(c, _table(labels[c])) for c in header if c in labels]
    return (
        bytes([115, 2, 1, 0])
        + struct.pack("<HI", k, rows)
        + b"\0" * (81 + 18)
        + bytes(OLD_TYPES.get(kind, kind) for kind in kinds)
        + b"".join(c.encode().ljust(33, b"\0") for c in header)
        + b"\0" * 2 * (k + 1)
        + b"%9.0g".ljust(49, b"\0") * k
        + b"".join(c.encode().ljust(33, b"\0") for c in named)
        + b"\0" * 81 * k
        + b"\x01"
        + struct.pack("<i", 4)
        + b"note"
        + b"\0" * 5
        + data
        + b"".join(
            struct.pack("<i", len(body)) + c.encode().ljust(33, b"\0") + b"\0\0\0" + body
            for c, body in tables
        )
    )


def write_dta(
    path: Path,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    labels: Mapping[str, Mapping[str, str]],
    release: int = 118,
) -> None:
    """A file holding `rows` under `header`, each column typed from its cells, and each column
    in `labels` with a value label set of its own name."""
    k = len(header)
    kinds = [_kind([row[i] for row in rows]) for i in range(k)]
    named = [c if c in labels else "" for c in header]
    data = b"".join(
        _cell(kind, cell) for row in rows for kind, cell in zip(kinds, row, strict=True)
    )
    if release == 115:
        path.write_bytes(_release_115(header, kinds, named, len(rows), data, labels))
        return
    head = (
        b"<stata_dta><header><release>118</release><byteorder>LSF</byteorder><K>"
        + struct.pack("<H", k)
        + b"</K><N>"
        + struct.pack("<Q", len(rows))
        + b"</N><label>"
        + struct.pack("<H", 0)
        + b"</label><timestamp>"
        + struct.pack("<B", 0)
        + b"</timestamp></header>"
    )
    sections = [
        b"<variable_types>" + struct.pack(f"<{k}H", *kinds) + b"</variable_types>",
        b"<varnames>" + b"".join(c.encode().ljust(129, b"\0") for c in header) + b"</varnames>",
        b"<sortlist>" + b"\0" * 2 * (k + 1) + b"</sortlist>",
        b"<formats>" + b"%9.0g".ljust(57, b"\0") * k + b"</formats>",
        b"<value_label_names>"
        + b"".join(c.encode().ljust(129, b"\0") for c in named)
        + b"</value_label_names>",
        b"<variable_labels>" + b"\0" * 321 * k + b"</variable_labels>",
        b"<characteristics></characteristics>",
        b"<data>" + data + b"</data>",
        b"<strls></strls>",
        b"<value_labels>"
        + b"".join(_lbl(c, labels[c]) for c in header if c in labels)
        + b"</value_labels>",
        b"</stata_dta>",
    ]
    offsets = [0, len(head)]
    at = len(head) + len(b"<map>") + 14 * 8 + len(b"</map>")
    for section in sections:
        offsets.append(at)
        at += len(section)
    offsets.append(at)
    path.write_bytes(
        head + b"<map>" + struct.pack("<14Q", *offsets) + b"</map>" + b"".join(sections)
    )


def from_csv(
    path: Path, source: Path, labels: Mapping[str, Mapping[str, str]], release: int = 118
) -> Path:
    """The CSV file `source` as a .dta file of `release` at `path`, with `labels`."""
    with source.open(newline="") as f:
        header, *rows = list(csv.reader(f))
    write_dta(path, header, rows, labels, release)
    return path
