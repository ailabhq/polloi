from pathlib import Path

import pytest

from polloi import config


def load(tmp_path: Path, toml: str, env: dict[str, str] | None = None) -> config.Config:
    (tmp_path / "config.toml").write_text(toml)
    return config.load(tmp_path, env=env or {})


@pytest.mark.parametrize(
    ("toml", "named"),
    [
        ("[allowances]\nollama_cloud = 1\n", "cash, claude_credit, ollama-cloud"),
        (
            '[engines.ollama_cloud]\nbase_url = "https://ollama.com/v1"\n',
            "ollama-cloud, ollama-local",
        ),
    ],
)
def test_unknown_allowance_or_engine_names_the_valid_ones(
    tmp_path: Path, toml: str, named: str
) -> None:
    with pytest.raises(config.ConfigError, match=f"ollama_cloud.*{named}"):
        load(tmp_path, toml)


def test_a_known_allowance_overrides_its_default(tmp_path: Path) -> None:
    assert load(tmp_path, "[allowances]\nollama-cloud = 1\n").allowances["ollama-cloud"] == 1


def test_a_home_that_cannot_be_searched_refuses_instead_of_using_the_defaults(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.toml").write_text("[allowances]\nollama-cloud = 60\n")
    tmp_path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            config.load(tmp_path, env={})
    finally:
        tmp_path.chmod(0o700)


def test_a_key_is_never_configured_to_travel_over_plain_http(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="https"):
        load(
            tmp_path,
            '[engines.ollama-cloud]\nbase_url = "http://ollama.com/v1"\n',
            {"OLLAMA_API_KEY": "test-key"},
        )


def test_a_key_goes_to_the_https_cloud_api(tmp_path: Path) -> None:
    cfg = load(
        tmp_path,
        '[engines.ollama-cloud]\nbase_url = "https://ollama.com/v1"\n',
        {"OLLAMA_API_KEY": "test-key"},
    )
    assert cfg.endpoints["ollama-cloud"].api_key == "test-key"


def test_ollama_cloud_goes_through_the_app_without_a_key_and_direct_with_one(
    tmp_path: Path,
) -> None:
    app = load(tmp_path, "").endpoints["ollama-cloud"]
    assert (app.base_url, app.api_key) == ("http://localhost:11434/v1", None)
    direct = load(tmp_path, "", {"OLLAMA_API_KEY": "test-key"}).endpoints["ollama-cloud"]
    assert (direct.base_url, direct.api_key) == ("https://ollama.com/v1", "test-key")


def test_a_configured_base_url_wins_over_the_key_and_keeps_it_home(tmp_path: Path) -> None:
    cfg = load(
        tmp_path,
        '[engines.ollama-cloud]\nbase_url = "http://localhost:11434/v1"\n',
        {"OLLAMA_API_KEY": "test-key"},
    )
    daemon = cfg.endpoints["ollama-cloud"]
    assert (daemon.base_url, daemon.api_key) == ("http://localhost:11434/v1", None)


def test_the_cloud_api_without_its_key_still_loads(tmp_path: Path) -> None:
    cfg = load(tmp_path, '[engines.ollama-cloud]\nbase_url = "https://ollama.com/v1"\n')
    assert cfg.endpoints["ollama-cloud"].api_key is None


def test_every_allowance_defaults_to_five_dollars(tmp_path: Path) -> None:
    assert load(tmp_path, "").allowances == {"ollama-cloud": 5.0, "cash": 5.0}
