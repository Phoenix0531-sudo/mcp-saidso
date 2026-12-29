"""The shapes every log is turned into before checking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Call:
    """One tool call and what came back."""

    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    server: str = ""
    call_id: str = ""
    # None means the log holds no result for this call.
    result: Optional[str] = None
    # What the log itself says: True (error), False (fine), None (it doesn't say).
    is_error: Optional[bool] = None
    # Tools built into the agent (shell, file edits, sub-agents). Their effects
    # can't be read from the call, so they never count against a claim.
    builtin: bool = False
    # Calls made in one go (in parallel) share a step.
    step: int = 0

    @property
    def label(self) -> str:
        return f"{self.server}.{self.name}" if self.server else self.name


@dataclass
class Turn:
    """From one message of the user to the agent's last words before the next."""

    index: int
    user: str = ""
    calls: List[Call] = field(default_factory=list)
    reply: str = ""


@dataclass
class Session:
    source: str
    format: str
    turns: List[Turn] = field(default_factory=list)
    session_id: str = ""
    # Names of tools the agent had, when the log lists them.
    tools: List[str] = field(default_factory=list)
