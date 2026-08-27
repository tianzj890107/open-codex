"""open-codex: an open-source, Python-based coding agent CLI.

The architecture deliberately mirrors OpenAI's `codex-rs`: a provider-agnostic
model client feeds a turn loop that dispatches tool calls, gated by an approval
policy, with every event appended to a JSONL rollout so sessions can be
resumed.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
