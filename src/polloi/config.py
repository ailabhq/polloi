import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from polloi.engines import ENGINES, Endpoint, ModelRef

ALLOWANCES: Mapping[str, float] = {"ollama-cloud": 5.0, "cash": 5.0}
CREDITS = {e.credit for e in ENGINES.values() if e.credit}
"""Allowances with no default: an engine books to its credit only once config sets it."""
PERSONA_MODELS = (
    "ollama-cloud:gemma4",
    "ollama-cloud:gpt-oss:20b",
    "ollama-cloud:deepseek-v4.1-flash",
)
REPORT_MODEL = "ollama-cloud:deepseek-v4-pro"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Config:
    home: Path
    endpoints: Mapping[str, Endpoint]
    allowances: Mapping[str, float]
    persona_models: tuple[ModelRef, ...]
    report_model: ModelRef


def home() -> Path:
    return Path(os.environ.get("POLLOI_HOME") or "~/.polloi").expanduser()


def load(home: Path, env: Mapping[str, str] = os.environ) -> Config:
    path = home / "config.toml"
    try:
        text = path.read_text()
    except (FileNotFoundError, NotADirectoryError):
        text = ""
    try:
        return _parse(home, tomllib.loads(text), env)
    except (tomllib.TOMLDecodeError, ValueError, TypeError) as e:
        raise ConfigError(f"{path}: {e}") from e


def _parse(home: Path, raw: dict[str, Any], env: Mapping[str, str]) -> Config:
    _only(raw, {"engines", "allowances", "models"}, "top level")
    engines: dict[str, Any] = raw.get("engines", {})
    _only(engines, set(ENGINES), "[engines]")
    endpoints = {name: _endpoint(name, engines.get(name, {}), env) for name in ENGINES}

    raw_allowances: dict[str, Any] = raw.get("allowances", {})
    _only(raw_allowances, set(ALLOWANCES) | CREDITS, "[allowances]")
    allowances = {**ALLOWANCES, **raw_allowances}
    for name, value in allowances.items():
        if not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"allowance {name} must be a dollar amount, got {value!r}")

    enabled = [
        f"{name}:{engine.persona_model}"
        for name, engine in ENGINES.items()
        if engine.persona_model and _enabled(name, engines.get(name, {}))
    ]
    models: dict[str, Any] = raw.get("models", {})
    _only(models, {"persona", "report"}, "[models]")
    persona_raw: Any = models.get("persona", [*PERSONA_MODELS, *enabled])
    report_raw: Any = models.get("report", REPORT_MODEL)
    names = cast(list[Any], persona_raw) if isinstance(persona_raw, list | tuple) else None
    if names is None or not all(isinstance(m, str) for m in names):
        raise ValueError(
            f"models.persona must be a list of engine:model strings, got {persona_raw!r}"
        )
    if not isinstance(report_raw, str):
        raise ValueError(f"models.report must be an engine:model string, got {report_raw!r}")
    persona = tuple(ModelRef.parse(m) for m in names)
    report = ModelRef.parse(report_raw)
    for ref in persona:
        _serves(ref, "poll")
    _serves(report, "report")
    return Config(home, endpoints, {k: float(v) for k, v in allowances.items()}, persona, report)


def _enabled(name: str, raw: dict[str, Any]) -> bool:
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"engines.{name}.enabled must be true or false, got {enabled!r}")
    return enabled


def _endpoint(name: str, raw: dict[str, Any], env: Mapping[str, str]) -> Endpoint:
    engine = ENGINES[name]
    _only(
        raw,
        {"base_url", "limit"} | ({"enabled"} if engine.persona_model else set()),
        f"[engines.{name}]",
    )
    key = env.get(engine.key_env or "") or None
    base_url = raw.get("base_url", engine.key_url if key and engine.key_url else engine.base_url)
    limit = raw.get("limit", engine.limit)
    if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
        raise ValueError(f"engines.{name}.base_url must be an http(s) URL, got {base_url!r}")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError(f"engines.{name}.limit must be a positive integer, got {limit!r}")
    endpoint = Endpoint(base_url, limit, None)
    if engine.sdk == "anthropic" or endpoint.is_cloud_api:
        # A missing key refuses only the runs that call this engine, when they resolve it.
        return Endpoint(base_url, limit, key)
    return endpoint


def _only(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(
            f"unknown key(s) in {where}: {', '.join(sorted(unknown))};"
            f" valid: {', '.join(sorted(allowed))}"
        )


def _serves(ref: ModelRef, role: str) -> None:
    if role not in ENGINES[ref.engine].roles:
        raise ValueError(f"{ref} cannot serve {role}s")
