"""Columns of a Stata .dta file, release 118 or 119, as the text a CSV would hold, and their value
labels, read without a Stata library."""

import math
import struct
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from typing import IO

NUMBERS = {
    65530: ("b", 100, "b", 101, 0),
    65529: ("h", 32_740, "h", 32_741, 0),
    65528: ("i", 2_147_483_620, "i", 2_147_483_621, 0),
    65527: ("f", 1.701e38, "I", 0x7F00_0000, 11),
    65526: ("d", 8.988e307, "Q", 0x7FE0_0000_0000_0000, 40),
}
"""Each numeric type code's struct format, the largest value that is not a Stata missing value,
and how its bits name the missing value: the struct format of the bits, the bits of `.`, and the
shift that steps from `.` to `.a` and on to `.z`."""
STRL = 32768
LONG_MISSING = NUMBERS[65528][3]
"""A value label's value at or above this is a missing value (., .a to .z)."""


class StataError(ValueError):
    pass


def columns(
    file: IO[bytes],
    name: str,
    wanted: Sequence[str],
    labels: MutableMapping[str, dict[str, str]] | None = None,
) -> Iterator[list[str]]:
    """The `wanted` columns, matched without case, as a header row then one row per
    observation. A missing value reads as "" for `.` and as ".a" to ".z" for the others, a whole
    number reads without a decimal point, and text reads as it is. When `labels` is given, it
    gets each wanted column's value labels after the last row, keyed as the cells read. Refuses
    a file that is not release 118 or 119 or lacks a column."""
    read = _Reader(file, name)
    read.tag(b"<stata_dta><header><release>")
    release = read.take(3)
    if release not in (b"118", b"119"):
        raise StataError(
            f"{name} is Stata release {release.decode(errors='replace')}; polloi reads 118 and 119"
        )
    read.tag(b"</release><byteorder>")
    order = {b"LSF": "<", b"MSF": ">"}.get(read.take(3))
    if order is None:
        raise StataError(f"{name} names no byte order polloi reads")
    read.tag(b"</byteorder><K>")
    k = read.number(order + ("H" if release == b"118" else "I"))
    read.tag(b"</K><N>")
    n = read.number(order + "Q")
    read.tag(b"</N><label>")
    read.take(read.number(order + "H"))
    read.tag(b"</label><timestamp>")
    read.take(read.number(order + "B"))
    read.tag(b"</timestamp></header><map>")
    offsets = struct.unpack(order + "14Q", read.take(14 * 8))
    read.tag(b"</map><variable_types>")
    types = struct.unpack(order + f"{k}H", read.take(2 * k))
    read.tag(b"</variable_types><varnames>")
    names = [_text(read.take(129)).lower() for _ in range(k)]
    where = {column: i for i, column in enumerate(names)}
    if missing := [c for c in wanted if c.lower() not in where]:
        raise StataError(f"{name} lacks {', '.join(missing)}")
    widths = [_width(t, name) for t in types]
    starts = [sum(widths[:i]) for i in range(k)]
    cells = [
        _cell_reader(types[where[c.lower()]], starts[where[c.lower()]], order, name, c)
        for c in wanted
    ]
    sets: dict[str, str] = {}
    if labels is not None:
        read.skip_to(offsets[6])
        read.tag(b"<value_label_names>")
        set_names = [_text(read.take(129)) for _ in range(k)]
        sets = {c: set_names[where[c.lower()]] for c in wanted if set_names[where[c.lower()]]}
    read.skip_to(offsets[9])
    read.tag(b"<data>")
    yield list(wanted)
    width = sum(widths)
    for _ in range(n):
        row = read.take(width)
        yield [cell(row) for cell in cells]
    read.tag(b"</data>")
    if labels is None:
        return
    read.skip_to(offsets[11])
    read.tag(b"<value_labels>")
    tables: dict[str, dict[str, str]] = {}
    while (opened := read.take(5)) == b"<lbl>":
        size = read.number(order + "i")
        set_name = _text(read.take(129))
        read.take(3)
        tables[set_name] = _table(read.take(size), order, name)
        read.tag(b"</lbl>")
    if opened != b"</val":
        raise StataError(f"{name} holds value labels polloi cannot read")
    for column, set_name in sets.items():
        if set_name in tables:
            labels[column] = tables[set_name]


def _cell_reader(code: int, at: int, order: str, name: str, column: str) -> Callable[[bytes], str]:
    """How to read the column's cell from a row's bytes."""
    if code in NUMBERS:
        form, most, bits, dot, shift = NUMBERS[code]

        def number(row: bytes) -> str:
            value = struct.unpack_from(order + form, row, at)[0]
            if not (math.isnan(value) or value > most):
                return _whole(value)
            return _missing((struct.unpack_from(order + bits, row, at)[0] - dot) >> shift)

        return number
    if code == STRL:
        raise StataError(
            f"{name} holds {column} as a long string (strL); polloi reads numbers and short text"
        )
    return lambda row: _text(row[at : at + code])


def _whole(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def _missing(step: int) -> str:
    """`.` as "", and .a to .z as themselves."""
    return f".{chr(ord('a') + step - 1)}" if 1 <= step <= 26 else ""


def _table(table: bytes, order: str, name: str) -> dict[str, str]:
    n, size = struct.unpack_from(order + "ii", table)
    starts = struct.unpack_from(order + f"{n}i", table, 8)
    values = struct.unpack_from(order + f"{n}i", table, 8 + 4 * n)
    text = table[8 + 8 * n : 8 + 8 * n + size]
    if len(text) != size:
        raise StataError(f"{name} holds a value label table that ends early")
    return {
        _missing(v - LONG_MISSING) if v >= LONG_MISSING else str(v): _text(text[s:])
        for s, v in zip(starts, values, strict=True)
    }


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def _width(code: int, name: str) -> int:
    if code in NUMBERS:
        return struct.calcsize(NUMBERS[code][0])
    if code == STRL:
        return 8
    if 1 <= code <= 2045:
        return code
    raise StataError(f"{name} holds a column of unknown Stata type {code}")


class _Reader:
    def __init__(self, file: IO[bytes], name: str) -> None:
        self._file = file
        self._name = name
        self._at = 0

    def take(self, size: int) -> bytes:
        data = self._file.read(size)
        if len(data) != size:
            raise StataError(f"{self._name} ends early; download it again")
        self._at += size
        return data

    def tag(self, expected: bytes) -> None:
        if self.take(len(expected)) != expected:
            raise StataError(f"{self._name} is not a Stata .dta file of release 118 or 119")

    def number(self, form: str) -> int:
        return struct.unpack(form, self.take(struct.calcsize(form)))[0]

    def skip_to(self, offset: int) -> None:
        while self._at < offset:
            self.take(min(offset - self._at, 1 << 20))
