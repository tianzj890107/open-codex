# open-codex

An open-source coding agent for the terminal, written in Python, architected after OpenAI's [`codex-rs`](https://github.com/openai/codex).

It is a re-implementation, not a wrapper: there is no dependency on the `codex` binary. The design follows codex's — a provider-agnostic model client feeds a turn loop that dispatches tool calls, gated by an approval policy, with every event appended to a JSONL rollout so sessions can be resumed.

```
open-codex
› find why the retry loop drops the last error and fix it
```

## Why this exists

`codex-rs` is ~760k lines of production Rust that is hard to modify without deep context, and it does not accept external contributions. This is a much smaller Python codebase that keeps the parts of that architecture worth keeping and stays hackable.

## What it does

- **Any model.** OpenAI-compatible endpoints (DeepSeek, Qwen, Moonshot, OpenRouter, vLLM), local models via Ollama or LM Studio, the OpenAI Responses API, and the Anthropic Messages API — one adapter per wire dialect behind one interface.
- **Real editing.** A full implementation of codex's `apply_patch` format, including its four-pass fuzzy context matching, so a patch still applies when the model reproduces context with slightly different whitespace or typographic punctuation.
- **Approvals that mean something.** Every command is statically classified before it runs, and anything uncertain goes to you.
- **Resumable sessions.** Append-only JSONL rollouts under `~/.open-codex/sessions/`, listable and resumable.
- **AGENTS.md.** Discovered from the repo root down to the working directory, with deeper files taking precedence.
- **Automatic compaction.** When history approaches the context budget, the model summarises itself and the session continues.
- **MCP.** External Model Context Protocol servers over stdio, in codex's config format.

## Install

Requires Python 3.10+.

```bash
git clone <this repo> && cd open-codex
python -m venv .venv && .venv/bin/pip install -e .   # Windows: .venv\Scripts\pip
```

## Quick start

Pick a backend and go.

```bash
# A hosted OpenAI-compatible endpoint
export DEEPSEEK_API_KEY=sk-...
open-codex --provider deepseek

# Fully local, no API key, no network
ollama serve
open-codex --provider ollama --model qwen2.5-coder:7b

# OpenAI
export OPENAI_API_KEY=sk-...
open-codex

# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...
open-codex --provider anthropic
```

Check the setup at any time:

```bash
open-codex doctor
open-codex providers
```

## Commands

```
open-codex                       interactive session
open-codex "fix the flaky test"  one-shot, then exit
open-codex exec "..." --json     non-interactive, JSONL events (for CI)
open-codex resume                continue the most recent session
open-codex sessions list         browse saved sessions
open-codex config init           write a starter config file
open-codex doctor                check credentials, git, ripgrep
```

Inside a session: `/help`, `/plan`, `/status`, `/diff`, `/compact`, `/approval <mode>`, `/sandbox <mode>`, `/clear`, `/quit`. Ctrl-C interrupts a running turn; Ctrl-D exits.

## Configuration

`~/.open-codex/config.toml` (override the directory with `$OPEN_CODEX_HOME`). Precedence: built-in defaults < config file < `[profiles.<name>]` < CLI flags.

```toml
model_provider = "deepseek"
model = "deepseek-chat"
approval_policy = "on-request"
sandbox_mode = "workspace-write"

# Any OpenAI-compatible endpoint. base_url and env_key are all you need.
[model_providers.qwen]
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
env_key = "DASHSCOPE_API_KEY"
wire_api = "chat"        # chat | responses | anthropic

[profiles.local]
model_provider = "ollama"
model = "qwen2.5-coder:7b"
approval_policy = "never"

[mcp_servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
```

Then `open-codex --profile local`.

## Security model — read this

**This does not sandbox anything.** `codex-rs` enforces its sandbox with platform primitives — Seatbelt on macOS, Landlock/bubblewrap on Linux, restricted tokens on Windows — so a command that escapes policy is stopped by the kernel. Pure Python has no equivalent, and pretending otherwise would be worse than useless.

What this provides instead is defence in depth at the decision point:

1. a static classifier that recognises known read-only commands,
2. detection of the shell metacharacters that make static analysis unsound,
3. workspace path boundaries checked before any write,
4. an approval matrix that routes anything uncertain to a human.

**The security boundary is your approval, not the OS.** Concretely: a command that clears static analysis still runs with your full user privileges, and `apply_patch` path checks do not stop a shell command from writing wherever it likes.

| `approval_policy` | Behaviour |
|---|---|
| `untrusted` | Ask before every command |
| `on-request` | Ask for anything not recognised as read-only (default) |
| `on-failure` | Run optimistically, ask after a failure. Destructive commands still ask |
| `never` | Never ask |

| `sandbox_mode` | Behaviour |
|---|---|
| `read-only` | `apply_patch` is not offered; writes are refused |
| `workspace-write` | Writes allowed under `cwd`, `writable_roots`, and temp dirs (default) |
| `danger-full-access` | No path checks |

Use `approval_policy = "never"` only in a workspace you would hand to a stranger — a container, a scratch clone, a VM.

## Architecture

```
cli.py                 argument parsing, subcommands
  ui/repl.py           Rich streaming REPL, approval prompts
  agent.py             the turn loop  ← the whole agent is here
    context.py         system prompt, AGENTS.md, token budget, compaction
    providers/         one adapter per wire dialect
      base.py            neutral Message / ToolSpec / stream events
      chat_completions.py, responses.py, anthropic.py
    tools/
      registry.py        tool schemas + dispatch
      apply_patch.py     the patch format
      shell.py           command execution
      plan.py            update_plan
      mcp.py             MCP stdio client
    safety.py          risk classification, approval matrix
    rollout.py         JSONL session persistence
```

The turn loop is the whole agent: send history, stream the reply, run the tools it asked for, feed results back, repeat until it answers without asking for a tool. Everything else exists to serve that loop.

### What was ported, and what was not

| codex-rs | Here |
|---|---|
| `ModelProviderInfo` (`base_url`/`env_key`/`wire_api`) | Ported as-is — this is what makes any backend work |
| `apply_patch` format + `seek_sequence` fuzzy matching | Ported faithfully, including all four matching passes |
| `AskForApproval` × `SandboxMode` matrix | Ported; enforcement is approval-based, not kernel-based |
| AGENTS.md discovery and precedence | Ported |
| JSONL rollouts, resume | Ported (own schema, not wire-compatible) |
| `update_plan` | Ported |
| MCP client | Ported (stdio; tools only) |
| Seatbelt / Landlock / restricted-token sandboxing | **Not ported** — not achievable in Python |
| `app-server` JSON-RPC, TUI crate, cloud tasks, plugins | Not ported |

## Development

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src
```

The test suite runs without network: `test_agent_loop.py` drives the turn loop
against a scripted stub client, and `test_wire_protocol.py` starts a real local
socket server speaking each provider's SSE dialect.

## Known issues

**Windows: `still has pending operation at deallocation` on stderr.** A CPython
3.10 Proactor-loop artifact, not an open-codex bug — a bare `asyncio.run()` on
an unmodified interpreter prints it too. It is noise; the work completes.

Left unhandled it could escalate into a `0xC0000005` exit code at interpreter
shutdown when a run had both HTTP traffic and a subprocess, which would make a
successful `open-codex exec` look like a CI failure. The CLI therefore lets the
loop settle before exiting (`run_async` in `cli.py`). If you embed the library
and call `asyncio.run()` yourself, do the same.

## License

Apache-2.0. The `apply_patch` format and the overall architecture derive from [openai/codex](https://github.com/openai/codex), also Apache-2.0.
