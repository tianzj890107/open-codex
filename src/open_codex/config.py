"""Configuration: `~/.open-codex/config.toml`, providers, and profiles.

The provider model mirrors `codex-rs`'s `ModelProviderInfo`: a provider is
identified by a `base_url`, the environment variable holding its key
(`env_key`), and the `wire_api` dialect its endpoint speaks. That one
abstraction is what lets the same agent talk to OpenAI, any OpenAI-compatible
vendor, a local Ollama, or Anthropic.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

from .errors import ConfigError

WireApi = Literal["chat", "responses", "anthropic"]
ApprovalPolicy = Literal["untrusted", "on-request", "on-failure", "never"]
SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]

DEFAULT_HOME_ENV = "OPEN_CODEX_HOME"


def home_dir() -> Path:
    """Root for config, sessions, and logs. Override with `$OPEN_CODEX_HOME`."""
    override = os.environ.get(DEFAULT_HOME_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".open-codex"


def config_path() -> Path:
    return home_dir() / "config.toml"


def sessions_dir() -> Path:
    return home_dir() / "sessions"


@dataclass(frozen=True)
class ModelProvider:
    """How to reach one model endpoint.

    `wire_api` selects the request/response dialect:
      - ``chat``      OpenAI Chat Completions (the lingua franca; DeepSeek,
                      Qwen, Moonshot, OpenRouter, Ollama, LM Studio all speak it)
      - ``responses`` OpenAI Responses API (reasoning summaries, richer items)
      - ``anthropic`` Anthropic Messages API
    """

    name: str
    base_url: str
    wire_api: WireApi = "chat"
    env_key: str | None = None
    """Environment variable holding the API key. None means no auth needed."""
    api_key: str | None = None
    """Literal key from config. Discouraged; `env_key` is preferred."""
    query_params: dict[str, str] = field(default_factory=dict)
    http_headers: dict[str, str] = field(default_factory=dict)
    request_max_retries: int = 4
    stream_idle_timeout_ms: int = 300_000

    def resolve_api_key(self) -> str | None:
        """Literal key wins, then the environment variable."""
        if self.api_key:
            return self.api_key
        if self.env_key:
            return os.environ.get(self.env_key)
        return None

    def requires_auth(self) -> bool:
        return self.env_key is not None or self.api_key is not None


# Built-in providers. `create_oss_provider` in codex-rs plays the same role for
# Ollama/LM Studio; the local ones intentionally need no credentials.
BUILTIN_PROVIDERS: dict[str, ModelProvider] = {
    "openai": ModelProvider(
        name="openai",
        base_url="https://api.openai.com/v1",
        wire_api="responses",
        env_key="OPENAI_API_KEY",
    ),
    "openai-chat": ModelProvider(
        name="openai-chat",
        base_url="https://api.openai.com/v1",
        wire_api="chat",
        env_key="OPENAI_API_KEY",
    ),
    "anthropic": ModelProvider(
        name="anthropic",
        base_url="https://api.anthropic.com/v1",
        wire_api="anthropic",
        env_key="ANTHROPIC_API_KEY",
    ),
    "ollama": ModelProvider(
        name="ollama",
        base_url="http://localhost:11434/v1",
        wire_api="chat",
        env_key=None,
    ),
    "lmstudio": ModelProvider(
        name="lmstudio",
        base_url="http://localhost:1234/v1",
        wire_api="chat",
        env_key=None,
    ),
    "deepseek": ModelProvider(
        name="deepseek",
        base_url="https://api.deepseek.com/v1",
        wire_api="chat",
        env_key="DEEPSEEK_API_KEY",
    ),
    "openrouter": ModelProvider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        wire_api="chat",
        env_key="OPENROUTER_API_KEY",
    ),
}

DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    "openai": "gpt-5.2-codex",
    "openai-chat": "gpt-4.1",
    "anthropic": "claude-opus-5",
    "ollama": "qwen2.5-coder:7b",
    "lmstudio": "qwen2.5-coder-7b-instruct",
    "deepseek": "deepseek-chat",
    "openrouter": "anthropic/claude-opus-5",
}


@dataclass(frozen=True)
class McpServerConfig:
    """An external MCP server launched over stdio."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    startup_timeout_ms: int = 20_000


@dataclass(frozen=True)
class Config:
    """Fully resolved runtime configuration for one session."""

    model: str
    provider: ModelProvider
    cwd: Path
    approval_policy: ApprovalPolicy = "on-request"
    sandbox_mode: SandboxMode = "workspace-write"
    # Extra directories the agent may write to beyond `cwd`.
    writable_roots: tuple[Path, ...] = ()
    network_access: bool = False
    model_context_window: int = 128_000
    model_max_output_tokens: int = 16_000
    """Fraction of the context window at which history is auto-compacted."""
    compact_threshold: float = 0.75
    instructions: str | None = None
    """Extra developer instructions appended to the base prompt."""
    include_agents_md: bool = True
    mcp_servers: tuple[McpServerConfig, ...] = ()
    show_reasoning: bool = True
    temperature: float | None = None

    def with_overrides(self, **kwargs: Any) -> Config:
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc

    # Notepad and PowerShell's `Out-File -Encoding utf8` both prepend a UTF-8
    # BOM, which tomllib rejects with a baffling "Invalid statement at line 1".
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    try:
        return tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not valid UTF-8: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc


def _parse_providers(raw: dict[str, Any]) -> dict[str, ModelProvider]:
    """User-declared providers override built-ins of the same name."""
    providers = dict(BUILTIN_PROVIDERS)
    section = raw.get("model_providers")
    if section is None:
        return providers
    if not isinstance(section, dict):
        raise ConfigError("`model_providers` must be a table.")

    for name, body in section.items():
        if not isinstance(body, dict):
            raise ConfigError(f"`model_providers.{name}` must be a table.")
        base_url = body.get("base_url")
        if not isinstance(base_url, str) or not base_url:
            raise ConfigError(f"`model_providers.{name}.base_url` is required.")
        wire = body.get("wire_api", "chat")
        if wire not in ("chat", "responses", "anthropic"):
            raise ConfigError(
                f"`model_providers.{name}.wire_api` must be one of "
                f"'chat', 'responses', 'anthropic' (got {wire!r})."
            )
        providers[name] = ModelProvider(
            name=name,
            base_url=base_url.rstrip("/"),
            wire_api=wire,
            env_key=body.get("env_key"),
            api_key=body.get("api_key"),
            query_params=dict(body.get("query_params", {})),
            http_headers=dict(body.get("http_headers", {})),
            request_max_retries=int(body.get("request_max_retries", 4)),
            stream_idle_timeout_ms=int(body.get("stream_idle_timeout_ms", 300_000)),
        )
    return providers


def _parse_mcp(raw: dict[str, Any]) -> tuple[McpServerConfig, ...]:
    section = raw.get("mcp_servers")
    if not isinstance(section, dict):
        return ()
    servers: list[McpServerConfig] = []
    for name, body in section.items():
        if not isinstance(body, dict):
            raise ConfigError(f"`mcp_servers.{name}` must be a table.")
        command = body.get("command")
        if not isinstance(command, str) or not command:
            raise ConfigError(f"`mcp_servers.{name}.command` is required.")
        servers.append(
            McpServerConfig(
                name=name,
                command=command,
                args=[str(a) for a in body.get("args", [])],
                env={str(k): str(v) for k, v in body.get("env", {}).items()},
                enabled=bool(body.get("enabled", True)),
                startup_timeout_ms=int(body.get("startup_timeout_ms", 20_000)),
            )
        )
    return tuple(servers)


def _apply_profile(raw: dict[str, Any], profile: str | None) -> dict[str, Any]:
    """Profiles are shallow overlays on the top-level table, as in codex."""
    merged = {k: v for k, v in raw.items() if k not in ("profiles",)}
    name = profile or raw.get("profile")
    if not name:
        return merged
    profiles = raw.get("profiles", {})
    if not isinstance(profiles, dict) or name not in profiles:
        raise ConfigError(f"Profile {name!r} is not defined in the config file.")
    overlay = profiles[name]
    if not isinstance(overlay, dict):
        raise ConfigError(f"`profiles.{name}` must be a table.")
    merged.update(overlay)
    return merged


def load_config(
    *,
    cwd: Path | None = None,
    profile: str | None = None,
    provider_name: str | None = None,
    model: str | None = None,
    approval_policy: ApprovalPolicy | None = None,
    sandbox_mode: SandboxMode | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Resolves config from file, profile, then explicit CLI arguments.

    Precedence, lowest to highest: built-in defaults, config file, selected
    profile, `overrides` (from `-c key=value`), then named arguments.
    """
    raw = _read_toml(config_path())
    providers = _parse_providers(raw)
    settings = _apply_profile(raw, profile)
    if overrides:
        settings.update(overrides)

    chosen = provider_name or settings.get("model_provider") or "openai"
    if chosen not in providers:
        known = ", ".join(sorted(providers))
        raise ConfigError(f"Unknown model provider {chosen!r}. Known providers: {known}.")
    provider = providers[chosen]

    chosen_model = (
        model
        or settings.get("model")
        or DEFAULT_MODEL_BY_PROVIDER.get(chosen)
        or "gpt-4.1"
    )

    resolved_cwd = (cwd or Path.cwd()).resolve()

    raw_roots = settings.get("writable_roots", [])
    writable = tuple(Path(str(p)).expanduser().resolve() for p in raw_roots)

    policy = approval_policy or settings.get("approval_policy", "on-request")
    if policy not in ("untrusted", "on-request", "on-failure", "never"):
        raise ConfigError(f"Invalid approval_policy: {policy!r}")

    sandbox = sandbox_mode or settings.get("sandbox_mode", "workspace-write")
    if sandbox not in ("read-only", "workspace-write", "danger-full-access"):
        raise ConfigError(f"Invalid sandbox_mode: {sandbox!r}")

    return Config(
        model=str(chosen_model),
        provider=provider,
        cwd=resolved_cwd,
        approval_policy=policy,  # type: ignore[arg-type]
        sandbox_mode=sandbox,  # type: ignore[arg-type]
        writable_roots=writable,
        network_access=bool(settings.get("network_access", False)),
        model_context_window=int(settings.get("model_context_window", 128_000)),
        model_max_output_tokens=int(settings.get("model_max_output_tokens", 16_000)),
        compact_threshold=float(settings.get("compact_threshold", 0.75)),
        instructions=settings.get("instructions"),
        include_agents_md=bool(settings.get("include_agents_md", True)),
        mcp_servers=_parse_mcp(raw),
        show_reasoning=bool(settings.get("show_reasoning", True)),
        temperature=settings.get("temperature"),
    )


def parse_override(item: str) -> tuple[str, Any]:
    """Parses one `-c key=value` pair. Values are TOML-typed, else literal strings."""
    if "=" not in item:
        raise ConfigError(f"Override must be key=value, got {item!r}")
    key, _, value = item.partition("=")
    key = key.strip()
    try:
        parsed = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        parsed = value
    return key, parsed


def write_default_config() -> Path:
    """Writes a commented starter config, never clobbering an existing one."""
    path = config_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_STARTER_CONFIG, encoding="utf-8")
    return path


_STARTER_CONFIG = '''\
# open-codex configuration
#
# Precedence: built-in defaults < this file < [profiles.<name>] < CLI flags.

# Which provider block below to use. Built-ins: openai, openai-chat,
# anthropic, ollama, lmstudio, deepseek, openrouter.
model_provider = "openai"
model = "gpt-5.2-codex"

# untrusted   ask before every command
# on-request  the model asks when it wants to escalate  (default)
# on-failure  auto-run, ask only after a sandboxed failure
# never       never ask (use only with a trusted workspace)
approval_policy = "on-request"

# read-only | workspace-write | danger-full-access
sandbox_mode = "workspace-write"

# Let commands reach the network. Off by default.
network_access = false

model_context_window = 128000
model_max_output_tokens = 16000

# Auto-compact history at this fraction of the context window.
compact_threshold = 0.75

show_reasoning = true

# Any OpenAI-compatible endpoint works. Only base_url and env_key are needed.
# [model_providers.qwen]
# base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# env_key = "DASHSCOPE_API_KEY"
# wire_api = "chat"

# [model_providers.my-local]
# base_url = "http://192.168.1.50:8000/v1"
# wire_api = "chat"

# Profiles overlay the settings above.
# [profiles.local]
# model_provider = "ollama"
# model = "qwen2.5-coder:7b"
# approval_policy = "never"

# External MCP servers, launched over stdio.
# [mcp_servers.filesystem]
# command = "npx"
# args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
'''
