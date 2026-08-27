"""The `update_plan` tool.

Ported from codex's planning tool: the model maintains a short checklist that
the UI renders, which keeps multi-step work legible to the user and gives the
model an explicit place to track progress. Exactly one step may be in progress
at a time — that invariant is what makes the rendered plan readable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass
class PlanStep:
    step: str
    status: StepStatus = StepStatus.PENDING


@dataclass
class Plan:
    steps: list[PlanStep] = field(default_factory=list)
    explanation: str | None = None

    def is_empty(self) -> bool:
        return not self.steps

    def progress(self) -> tuple[int, int]:
        done = sum(1 for s in self.steps if s.status is StepStatus.COMPLETED)
        return done, len(self.steps)


def parse_plan(arguments: dict[str, Any]) -> tuple[Plan, str | None]:
    """Validates the model's `update_plan` payload.

    Returns the plan and an optional warning. A malformed plan is corrected
    rather than rejected: refusing the call would cost a turn without helping.
    """
    raw_steps = arguments.get("plan") or arguments.get("steps") or []
    if not isinstance(raw_steps, list):
        return Plan(), "`plan` must be a list of steps."

    steps: list[PlanStep] = []
    for entry in raw_steps:
        if isinstance(entry, str):
            steps.append(PlanStep(step=entry))
            continue
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("step") or entry.get("description") or "").strip()
        if not text:
            continue
        raw_status = str(entry.get("status", "pending")).lower()
        try:
            status = StepStatus(raw_status)
        except ValueError:
            status = StepStatus.PENDING
        steps.append(PlanStep(step=text, status=status))

    warning: str | None = None
    active = [s for s in steps if s.status is StepStatus.IN_PROGRESS]
    if len(active) > 1:
        for extra in active[1:]:
            extra.status = StepStatus.PENDING
        warning = "Only one step may be in_progress; later ones were reset to pending."

    explanation = arguments.get("explanation")
    return Plan(steps=steps, explanation=explanation if isinstance(explanation, str) else None), warning


PLAN_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {
            "type": "string",
            "description": "Why the plan changed. Include when revising an existing plan.",
        },
        "plan": {
            "type": "array",
            "description": "The complete list of steps, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "step": {
                        "type": "string",
                        "description": "One short step, 5-7 words.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                    },
                },
                "required": ["step", "status"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["plan"],
    "additionalProperties": False,
}

PLAN_TOOL_DESCRIPTION = (
    "Track progress on a multi-step task by maintaining a short checklist that "
    "is rendered to the user. Send the complete list every time, not a diff. "
    "Keep exactly one step in_progress until everything is done. "
    "Skip this tool for simple or single-step work."
)
