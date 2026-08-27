from __future__ import annotations

import pytest

from open_codex.config import (
    BUILTIN_PROVIDERS,
    home_dir,
    load_config,
    parse_override,
    write_default_config,
)
from open_codex.errors import ConfigError


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_CODEX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def write_config(text: str, *, bom: bool = False) -> None:
    path = home_dir() / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    path.write_bytes(b"\xef\xbb\xbf" + data if bom else data)


# ------------------------------------------------------------------- defaults


def test_defaults_without_a_config_file(tmp_path):
    config = load_config(cwd=tmp_path)
    assert config.provider.name == "openai"
    assert config.approval_policy == "on-request"
    assert config.sandbox_mode == "workspace-write"
    assert config.cwd == tmp_path.resolve()


def test_starter_config_is_valid_toml(tmp_path):
    write_default_config()
    config = load_config(cwd=tmp_path)
    assert config.model


def test_starter_config_does_not_clobber(tmp_path):
    write_config('model = "keep-me"\n')
    write_default_config()
    assert load_config(cwd=tmp_path).model == "keep-me"


# ------------------------------------------------------------------ BOM & IO


def test_utf8_bom_is_tolerated(tmp_path):
    """Notepad and `Out-File -Encoding utf8` both write a BOM; tomllib rejects it."""
    write_config('model = "from-bom-file"\nmodel_provider = "ollama"\n', bom=True)
    config = load_config(cwd=tmp_path)
    assert config.model == "from-bom-file"
    assert config.provider.name == "ollama"


def test_malformed_toml_reports_the_path(tmp_path):
    write_config("this is not = = toml\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(cwd=tmp_path)


def test_invalid_utf8_is_reported_clearly(tmp_path):
    path = home_dir() / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'model = "\xff\xfe broken"\n')
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        load_config(cwd=tmp_path)


# ----------------------------------------------------------------- providers


def test_custom_provider(tmp_path):
    write_config(
        """
model_provider = "mine"
model = "my-model"

[model_providers.mine]
base_url = "https://example.test/v1"
env_key = "MY_KEY"
wire_api = "chat"
"""
    )
    config = load_config(cwd=tmp_path)
    assert config.provider.base_url == "https://example.test/v1"
    assert config.provider.env_key == "MY_KEY"
    assert config.model == "my-model"


def test_custom_provider_overrides_a_builtin(tmp_path):
    write_config(
        """
model_provider = "ollama"

[model_providers.ollama]
base_url = "http://192.168.1.50:11434/v1"
"""
    )
    assert load_config(cwd=tmp_path).provider.base_url == "http://192.168.1.50:11434/v1"


def test_trailing_slash_is_stripped(tmp_path):
    write_config(
        """
model_provider = "mine"

[model_providers.mine]
base_url = "https://example.test/v1/"
"""
    )
    assert load_config(cwd=tmp_path).provider.base_url == "https://example.test/v1"


def test_provider_requires_base_url(tmp_path):
    write_config("[model_providers.broken]\nenv_key = 'X'\n")
    with pytest.raises(ConfigError, match="base_url"):
        load_config(cwd=tmp_path)


def test_invalid_wire_api(tmp_path):
    write_config(
        "[model_providers.broken]\nbase_url = 'https://x'\nwire_api = 'grpc'\n"
    )
    with pytest.raises(ConfigError, match="wire_api"):
        load_config(cwd=tmp_path)


def test_unknown_provider_lists_the_known_ones(tmp_path):
    with pytest.raises(ConfigError, match="Known providers"):
        load_config(cwd=tmp_path, provider_name="nope")


def test_default_model_per_provider(tmp_path):
    for name in BUILTIN_PROVIDERS:
        config = load_config(cwd=tmp_path, provider_name=name)
        assert config.model, f"{name} has no default model"


def test_api_key_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-value")
    write_config(
        "[model_providers.mine]\nbase_url = 'https://x'\nenv_key = 'MY_KEY'\n"
    )
    config = load_config(cwd=tmp_path, provider_name="mine")
    assert config.provider.resolve_api_key() == "secret-value"


def test_local_providers_need_no_credentials(tmp_path):
    for name in ("ollama", "lmstudio"):
        config = load_config(cwd=tmp_path, provider_name=name)
        assert not config.provider.requires_auth()


# ------------------------------------------------------------------ profiles


def test_profile_overlays_top_level(tmp_path):
    write_config(
        """
model = "base-model"
approval_policy = "on-request"

[profiles.fast]
model = "fast-model"
approval_policy = "never"
"""
    )
    base = load_config(cwd=tmp_path)
    assert base.model == "base-model"

    fast = load_config(cwd=tmp_path, profile="fast")
    assert fast.model == "fast-model"
    assert fast.approval_policy == "never"


def test_unknown_profile_is_an_error(tmp_path):
    write_config('model = "x"\n')
    with pytest.raises(ConfigError, match="not defined"):
        load_config(cwd=tmp_path, profile="ghost")


# ----------------------------------------------------------------- precedence


def test_cli_argument_beats_profile_and_file(tmp_path):
    write_config('model = "from-file"\n\n[profiles.p]\nmodel = "from-profile"\n')
    config = load_config(cwd=tmp_path, profile="p", model="from-cli")
    assert config.model == "from-cli"


def test_override_beats_file(tmp_path):
    write_config('model = "from-file"\n')
    config = load_config(cwd=tmp_path, overrides={"model": "from-override"})
    assert config.model == "from-override"


def test_parse_override_types():
    assert parse_override("model=gpt-4") == ("model", "gpt-4")
    assert parse_override('model="gpt-4"') == ("model", "gpt-4")
    assert parse_override("network_access=true") == ("network_access", True)
    assert parse_override("model_context_window=200000") == ("model_context_window", 200000)
    assert parse_override("compact_threshold=0.5") == ("compact_threshold", 0.5)


def test_parse_override_requires_equals():
    with pytest.raises(ConfigError, match="key=value"):
        parse_override("nonsense")


# ---------------------------------------------------------------------- mcp


def test_mcp_servers_are_parsed(tmp_path):
    write_config(
        """
[mcp_servers.files]
command = "npx"
args = ["-y", "server-filesystem", "."]

[mcp_servers.disabled_one]
command = "foo"
enabled = false
"""
    )
    config = load_config(cwd=tmp_path)
    assert len(config.mcp_servers) == 2
    by_name = {s.name: s for s in config.mcp_servers}
    assert by_name["files"].args == ["-y", "server-filesystem", "."]
    assert by_name["disabled_one"].enabled is False


def test_mcp_server_requires_a_command(tmp_path):
    write_config("[mcp_servers.broken]\nargs = ['x']\n")
    with pytest.raises(ConfigError, match="command"):
        load_config(cwd=tmp_path)


# -------------------------------------------------------------- validation


def test_invalid_approval_policy(tmp_path):
    with pytest.raises(ConfigError, match="approval_policy"):
        load_config(cwd=tmp_path, approval_policy="whenever")  # type: ignore[arg-type]


def test_invalid_sandbox_mode(tmp_path):
    with pytest.raises(ConfigError, match="sandbox_mode"):
        load_config(cwd=tmp_path, sandbox_mode="anything-goes")  # type: ignore[arg-type]
