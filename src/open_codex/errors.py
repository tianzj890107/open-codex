"""Exception hierarchy.

Every error the user can plausibly cause carries a message written to be shown
directly in the terminal, so the CLI layer never has to translate.
"""

from __future__ import annotations


class OpenCodexError(Exception):
    """Base class for all errors raised by open-codex."""


class ConfigError(OpenCodexError):
    """The configuration file is missing, malformed, or internally inconsistent."""


class ProviderError(OpenCodexError):
    """A model provider rejected a request or returned something unusable."""


class AuthError(ProviderError):
    """Credentials are missing or were refused by the provider."""


class ToolError(OpenCodexError):
    """A tool failed in a way the model should see and can react to."""


class PatchError(ToolError):
    """An `apply_patch` payload could not be parsed or applied."""


class SafetyError(OpenCodexError):
    """An action was blocked by the sandbox or approval policy."""


class InterruptedTurn(OpenCodexError):
    """The user interrupted the turn in progress."""
