"""The reference's command list and exit-code table, checked against the real parser and the codes
cli.py can return, so a command, flag, or exit code that changes without the docs fails here; and
the README's Quick start, run as written."""

import argparse
import ast
import re
import shlex
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from test_engines import FakeOllama
from test_poll import PollFake

from polloi import cli

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
REFERENCE = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
CLI = ROOT / "src" / "polloi" / "cli.py"


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subs = cast("argparse._SubParsersAction[argparse.ArgumentParser]", action)
            return dict(subs.choices)
    return {}


def _commands(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> Iterator[tuple[str, ...]]:
    subs = _subcommands(parser)
    if not subs:
        yield path
    for name, sub in subs.items():
        yield from _commands(sub, (*path, name))


def test_the_intro_names_every_command_and_the_reference_shows_every_command_path() -> None:
    intro = next(p for p in REFERENCE.split("\n\n") if p.startswith("This version has"))
    parser = cli._parser()
    for path in _commands(parser):
        assert f"`polloi {path[0]}" in intro, f"the intro does not name polloi {path[0]}"
        assert f"`polloi {' '.join(path)}" in REFERENCE, (
            f"the reference never shows polloi {' '.join(path)}"
        )


@pytest.mark.parametrize("doc", [README, REFERENCE], ids=["README", "reference"])
def test_every_polloi_command_the_docs_show_parses_with_its_flags(doc: str) -> None:
    spans = re.findall(r"`(polloi [^`]*)`", doc)
    assert spans
    for span in spans:
        words = span.split()[1:]
        parser, path = cli._parser(), list[str]()
        while (subs := _subcommands(parser)) and words and words[0] in subs:
            path.append(words.pop(0))
            parser = subs[path[-1]]
        assert path, f"{span!r} names no polloi command"
        flags = re.findall(r"(?<![\w-])(--?[a-z][\w-]*)", " ".join(words))
        for flag in flags:
            assert flag in parser._option_string_actions, f"{span!r}: no option {flag}"


def _returned(node: ast.expr, signals: set[int]) -> set[int]:
    match node:
        case ast.Constant(value=int() as value):
            return {value}
        case ast.Name(id=name) if isinstance(getattr(cli, name, None), int):
            return {getattr(cli, name)}
        case ast.IfExp(body=body, orelse=orelse):
            return _returned(body, signals) | _returned(orelse, signals)
        case ast.BinOp(left=ast.Constant(value=128), op=ast.Add(), right=right):
            if isinstance(right, ast.Attribute):
                return {128 + getattr(signal, right.attr)}
            return {128 + s for s in signals}
        case _:
            return set()


def test_the_exit_code_table_lists_exactly_the_codes_polloi_exits_with() -> None:
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    signals = {
        int(getattr(signal, n.attr))
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "signal"
        and n.attr.startswith("SIG")
        and not n.attr.startswith("SIG_")
    }
    returned = {1}  # an uncaught exception: polloi crashed on a bug and printed a traceback
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            returned |= _returned(node.value, signals)
    table = REFERENCE.split("Exit codes:", 1)[1].split("\n\n", 2)[1]
    documented = {int(code) for code in re.findall(r"^\| (\d+) \|", table, re.M)}
    assert documented == returned


def test_the_readme_quick_start_runs_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("POLLOI_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    quick_start = README.split("\n## Quick start\n", 1)[1].split("\n## ", 1)[0]
    script = "".join(re.findall(r"^```sh\n(.*?)^```$", quick_start, re.S | re.M))
    files = re.findall(r"^cat > (\S+) <<'EOF'\n(.*?)^EOF$", script, re.S | re.M)
    assert [name for name, _ in files] == ["commuters.md", "main-street.md"]
    for name, body in files:
        (tmp_path / name).write_text(body, encoding="utf-8")
    commands = [
        shlex.split(line, comments=True)[1:]
        for line in script.splitlines()
        if line.startswith("polloi ")
    ]
    assert [args[0] for args in commands] == ["models", "panel", "poll"]
    for args in commands:
        fake = PollFake() if args[0] == "poll" else FakeOllama()
        assert cli.main(args, fake.transport) == 0, args
    assert list((home / "reports").glob("*.md"))
