"""Print what was found."""

from __future__ import annotations

import json
import re
import textwrap
from typing import Dict, List, Sequence, Tuple

from . import __version__
from . import outcome as oc
from .check import CONTRADICTED, NO_RECORD, PARTLY, SUPPORTED, UNCLEAR, UNCONFIRMED, Evidence, Finding, gather
from .model import Session

TITLES = {
    CONTRADICTED: "FAILED, BUT REPORTED AS DONE",
    PARTLY: "ONLY PARTLY TRUE",
    NO_RECORD: "NO SUCH CALL IN THE LOG",
    UNCONFIRMED: "not confirmed yet",
    SUPPORTED: "backed by the log",
    UNCLEAR: "can't tell",
}

_JSON_KEY = (
    r"(?:(?:x[_-])?api[_-]?key|(?:access|auth|api|bearer|refresh|id)[_-]?token|token"
    r"|password|passwd|(?:client|api)[_-]?secret|secret[_-]?key|secret)"
)
_SECRET = re.compile(
    r"\b(?:sk-[\w-]{12,}|[sr]k_(?:live|test)_[0-9A-Za-z]{16,}|gh[pousr]_\w{16,}|github_pat_\w{16,}|xox[a-z]-[\w-]{8,}|AKIA[0-9A-Z]{12,}"
    r"|glpat-[\w-]{16,}(?:\.[\w-]+)*|AIza[0-9A-Za-z_-]{16,}|npm_[0-9A-Za-z]{16,}|hf_[0-9A-Za-z]{16,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]*)"
    r"|(?<=[Bb]earer )[\w.~+/=-]{12,}|(?i:(?<=api_key=)|(?<=api-key: )|(?<=token=)|(?<=password=))[^\s&\"']{6,}"
    rf"|(?i:(\"{_JSON_KEY}\"\s*:\s*\"))(?:\\.|[^\"\\\r\n]){{6,}}"
    rf"|(?i:('{_JSON_KEY}'\s*:\s*'))(?:\\.|[^'\\\r\n]){{6,}}"
    rf"|(?i:(\\\"{_JSON_KEY}\\\"\s*:\s*\\\"))(?:\\\\\\\\|\\\\\\\"|\\\\|\\[^\"\\\r\n]|[^\"\\\r\n]){{6,}}"
)


def _hide(match: re.Match[str]) -> str:
    return (match.group(1) or match.group(2) or match.group(3) or "") + "[hidden]"


def mask(text: str) -> str:
    """Error texts sometimes repeat a key. Don't print it."""
    return _SECRET.sub(_hide, text)


def _clip(text: str, limit: int = 260) -> str:
    text = " ".join(text.split())
    return mask(text if len(text) <= limit else text[: limit - 1] + "\u2026")


def _args(ev: Evidence, limit: int = 110) -> str:
    try:
        text = json.dumps(ev.call.args, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(ev.call.args)
    return _clip(text, limit)


def _wrap(label: str, text: str) -> str:
    return textwrap.fill(text, width=88, initial_indent=label, subsequent_indent=" " * len(label), break_long_words=False, break_on_hyphens=False)


def text(results: Sequence[Tuple[Session, List[Finding]]], show_all: bool = False, only_files_with_findings: bool = False) -> str:
    out: List[str] = [f"mcp-saidso {__version__}"]
    totals: Dict[str, int] = {}
    calls = 0
    for session, findings in results:
        for f in findings:
            totals[f.verdict] = totals.get(f.verdict, 0) + 1
        calls += sum(1 for t in session.turns for c in t.calls if not c.builtin)
        shown = [f for f in findings if f.problem or show_all]
        if not shown:
            if not only_files_with_findings:
                out.append(f"\n{session.source}\n  nothing to report")
            continue
        out.append(f"\n{session.source}")
        previous = None
        for f in shown:
            if (f.verdict, f.turn, f.claim.text) != previous:
                out.append(f"\n[{TITLES[f.verdict]}]  turn {f.turn}")
                out.append(_wrap("  The agent said: ", f'"{_clip(f.claim.text)}"'))
            previous = (f.verdict, f.turn, f.claim.text)
            if f.why:
                out.append(_wrap("  The log shows:  ", _clip(f.why)))
            if f.problem and f.evidence:
                more = len(f.evidence) - 1
                also = f" (and {more} more like it)" if more else ""
                out.append(_wrap("  Call:           ", f"{f.evidence[-1].call.label} {_args(f.evidence[-1])}{also}"))
    problems = sum(totals.get(v, 0) for v in (CONTRADICTED, PARTLY, NO_RECORD))
    checked = sum(totals.values())
    out.append(
        f"\n{len(results)} session{'s' if len(results) != 1 else ''}, {calls} tool calls, {checked} claims: "
        f"{problems} wrong, {totals.get(SUPPORTED, 0)} backed by the log, "
        f"{totals.get(UNCONFIRMED, 0)} not confirmed, {totals.get(UNCLEAR, 0)} unclear"
    )
    return "\n".join(out)


def markdown(results: Sequence[Tuple[Session, List[Finding]]], show_all: bool = False) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("<", "&lt;")

    rows = [(s, f) for s, fs in results for f in fs if f.problem or show_all]
    if not rows:
        return "### mcp-saidso\n\nNo claim in these logs is contradicted by the tool calls.\n"
    out = ["### mcp-saidso", "", "| | The agent said | The log shows |", "| --- | --- | --- |"]
    for _, f in rows:
        out.append(f"| {TITLES[f.verdict]} | {cell(_clip(f.claim.text))} | {cell(_clip(f.why))} |")
    return "\n".join(out) + "\n"


def as_json(results: Sequence[Tuple[Session, List[Finding]]], show_all: bool = False) -> str:
    data = []
    for session, findings in results:
        data.append({
            "source": session.source, "format": session.format, "session_id": session.session_id,
            "findings": [
                {
                    "verdict": f.verdict, "turn": f.turn, "claim": _clip(f.claim.text, 600), "why": _clip(f.why, 600),
                    "calls": [{"tool": e.call.label, "outcome": e.outcome.kind, "detail": _clip(e.outcome.why, 600), "id": e.call.call_id} for e in f.evidence],
                }
                for f in findings if f.problem or show_all
            ],
        })
    return json.dumps({"version": __version__, "sessions": data}, ensure_ascii=False, indent=2)


def calls(results: Sequence[Tuple[Session, List[Finding]]]) -> str:
    """Every call with what really happened, whatever the reply says."""
    out: List[str] = []
    for session, _ in results:
        out.append(session.source)
        for turn in session.turns:
            for ev in gather(turn):
                if ev.call.builtin:
                    continue
                kind = ev.outcome.kind + (" (a later try worked)" if ev.resolved else "")
                hidden = "  <- not marked as an error" if ev.outcome.kind == oc.SOFT_FAILED else ""
                out.append(f"  turn {turn.index}  {ev.call.label}: {kind}{hidden}")
                if ev.outcome.why:
                    out.append(_wrap("          ", _clip(ev.outcome.why, 200)))
    return "\n".join(out)
