"""A Claude Code Stop hook: before the turn ends, check the last message.

If it reports something the tools didn't do, Claude gets one chance to correct
it. The hook never blocks twice in a row, and any problem of its own lets the
turn end as usual.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .check import CONTRADICTED, NO_RECORD, PARTLY, check
from .readers import LogError, read
from .report import _clip


def decide(event: Dict[str, Any], verdicts=(CONTRADICTED, PARTLY, NO_RECORD)) -> Optional[Dict[str, str]]:
    if event.get("stop_hook_active"):
        return None
    path = event.get("agent_transcript_path") or event.get("transcript_path")
    if not path:
        return None
    try:
        session = read(Path(str(path)).expanduser())
    except LogError:
        return None
    if not session.turns:
        return None
    # The transcript can be a moment behind, so the event's own copy wins.
    last = event.get("last_assistant_message")
    if isinstance(last, str) and last.strip():
        session.turns[-1].reply = last
    wrong = [f for f in check(session, last_only=True) if f.verdict in verdicts and f.turn == session.turns[-1].index]
    if not wrong:
        return None
    lines = ["Your last message doesn't match the tool log of this session:"]
    for f in wrong[:5]:
        lines.append(f'- You wrote: "{_clip(f.claim.text, 200)}" The log shows (tool output, quoted): "{_clip(f.why, 200)}"')
    lines.append(
        "Check the tool results above. If the log is right, tell the user plainly what did and didn't happen. "
        "If your message was right, say how you know. Don't repeat an action that may already have gone through."
    )
    return {"decision": "block", "reason": "\n".join(lines)}


def main(stdin: str) -> str:
    try:
        event = json.loads(stdin or "{}")
        answer = decide(event) if isinstance(event, dict) else None
    except Exception:  # a hook must never be the thing that breaks the session
        answer = None
    return json.dumps(answer) if answer else ""
