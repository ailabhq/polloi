import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any, cast

import yaml

from polloi.panels.cards import ACTIVITY, ExpertDocs, ExpertsSource, PersonaCard, impute, take

DOCS = ("OPINIONS.md", "VOICE.md")


class ExpertsError(ValueError):
    pass


def read_expert(folder: Path) -> ExpertDocs:
    missing = [doc for doc in DOCS if not (folder / doc).is_file()]
    if missing:
        raise ExpertsError(
            f"{folder} is not a distilled skill folder: it has no {' or '.join(missing)}"
        )
    opinions, voice = ((folder / doc).read_text(encoding="utf-8") for doc in DOCS)
    return ExpertDocs(
        name=_name(folder),
        folder=str(folder),
        version=_version(folder, opinions, voice),
        opinions=opinions,
        voice=voice,
    )


def _name(folder: Path) -> str:
    try:
        meta: Any = json.loads((folder / "distill.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return folder.name
    name = cast(dict[str, Any], meta).get("name") if isinstance(meta, dict) else None
    return name if isinstance(name, str) and name else folder.name


def _version(folder: Path, opinions: str, voice: str) -> str:
    """The SKILL.md version field, else the folder's last git commit, else a hash of the docs."""
    version = _skill_version(folder / "SKILL.md")
    if version:
        return version
    try:
        git = subprocess.run(
            ["git", "-C", str(folder), "log", "-1", "--format=%H", "--", "."],
            capture_output=True,
            text=True,
        )
    except OSError:
        git = None
    if git and git.returncode == 0 and git.stdout.strip():
        return f"git:{git.stdout.strip()[:12]}"
    digest = hashlib.sha256((opinions + "\0" + voice).encode()).hexdigest()
    return f"sha256:{digest[:12]}"


def _skill_version(skill: Path) -> str | None:
    try:
        text = skill.read_text(encoding="utf-8")
    except OSError:
        return None
    if not text.startswith("---"):
        return None
    try:
        front: Any = yaml.safe_load(text.split("---", 2)[1])
    except yaml.YAMLError:
        return None
    if not isinstance(front, dict):
        return None
    fields = cast(dict[str, Any], front)
    meta: Any = fields.get("metadata")
    version: Any = fields.get("version") or (
        cast(dict[str, Any], meta).get("version") if isinstance(meta, dict) else None
    )
    return str(version) if version else None


def draw_experts(
    folders: list[Path], size: int | None, seed: int
) -> tuple[tuple[PersonaCard[ExpertDocs], ...], ExpertsSource]:
    resolved = list(dict.fromkeys(f.expanduser().resolve() for f in folders))
    experts = [read_expert(f) for f in resolved]
    rng = random.Random(seed)
    chosen = take(experts, size, rng)
    activity = impute(rng, ACTIVITY, len(chosen))
    cards = tuple(
        PersonaCard(i, {}, act, {}, expert)
        for i, (expert, act) in enumerate(zip(chosen, activity, strict=True), 1)
    )
    return cards, ExpertsSource(tuple(str(f) for f in resolved))
