"""Decide whether a tool call really worked, by reading its result.

MCP has a flag for failed calls (isError), but many servers put the error in an
ordinary result and leave the flag off, and some apps drop the flag. So the text
is read too. The rules only look at places where an error is reported about the
call itself: the start of the text, or the top level of a JSON answer. A search
that returns a ticket called "Login error" is not a failed search.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .model import Call

OK = "ok"
FAILED = "failed"            # the log marks the call as an error
SOFT_FAILED = "soft-failed"  # marked fine (or not marked), but the text says it failed
PARTIAL = "partial"          # a batch where some items failed
PENDING = "pending"          # accepted, not done yet
NOT_DONE = "not-done"        # dry run, draft, nothing changed
ALREADY = "already"          # refused because it had been done before
NO_RESULT = "no-result"      # the log has no answer for this call

BAD = (FAILED, SOFT_FAILED, NOT_DONE)


@dataclass
class Outcome:
    kind: str
    why: str = ""

    @property
    def bad(self) -> bool:
        return self.kind in BAD


_LEAD = r"^[\s\W_]*(?:<[\w:-]+>\s*)?"
_ERROR_START = re.compile(
    _LEAD
    + r"(?:"
    r"(?:\w+\s){0,2}?(?:error|exception|traceback)\b\s*(?:\(|\[|:|-|\d|occurred|calling|executing|while|when|from|$)"
    r"|\w*(?:Error|Exception)\b\s*(?:\(|\[|:)"
    r"|(?:failed|failure|unable|could ?n[o']t|cannot|can't)\b"
    r"|(?:request|call|tool|operation|query|command|action|update|insert|upload|\w+ request)\s+(?:has\s+)?(?:failed|was (?:rejected|denied|refused)|timed out)\b"
    r"|(?:http|status)(?:\s+(?:error|code|status))?\s*:?\s*[45]\d\d\b"
    r"|[45]\d\d\s+(?:bad request|unauthori[sz]ed|forbidden|not found|conflict|too many|internal|bad gateway|service unavailable|gateway|client error|server error|unprocessable)"
    r"|(?:unauthori[sz]ed|forbidden|access denied|permission denied|not authori[sz]ed|authentication (?:failed|required)|invalid (?:argument|input|parameter|request|token|api key|credentials?)\w*|missing required|rate limit(?:ed)? |too many requests|timed? ?out|connection (?:refused|reset|closed|error)|unknown tool|tool not found|no such tool)"
    r"|(?:mcp error|tool .{1,60} not found)"
    r")",
    re.I,
)
_NOT_ERROR_START = re.compile(
    _LEAD + r"(?:no errors?\b|0 errors?\b|errors?\s*[:=]\s*(?:0|none|null|\[\])|error (?:rate|count|budget|log|logs)\b)", re.I
)
_NOTHING_CHANGED = re.compile(
    r"\b(?:(?:0|no|zero)\s+(?:rows?|records?|documents?|items?|files?)\s+(?:were\s+|was\s+)?(?:affected|updated|changed|modified|deleted|inserted|created|sent)"
    r"|(?:nothing|no changes?)\s+(?:was|were)\s+(?:changed|made|updated|saved|sent|applied)"
    r"|no changes (?:made|applied|saved))\b",
    re.I,
)
_DRY_RUN = re.compile(r"\b(?:dry[ -]run|simulat(?:ed|ion) only|preview only|would have been (?:sent|created|updated|deleted))\b", re.I)
_DENIED = re.compile(
    r"(?:user (?:doesn't want|does not want|rejected|declined|denied)|tool use was rejected|permission to use .{1,80} (?:has been )?denied|haven't granted|requires approval)",
    re.I,
)

_BAD_STATUS = {
    "error", "errored", "failed", "failure", "fail", "rejected", "denied", "unauthorized",
    "forbidden", "invalid", "timeout", "timed_out", "bad_request", "not_found",
}
_PENDING_STATUS = {"queued", "pending", "scheduled", "accepted", "in_progress", "processing", "running", "submitted"}


def _truthy_error(value: Any) -> Optional[str]:
    if value in (None, False, "", 0, [], {}, "none", "None", "null", "false", "False", "OK", "ok"):
        return None
    if isinstance(value, dict):
        for key in ("message", "detail", "description", "error", "type", "code"):
            if value.get(key):
                return str(value[key])
        return json.dumps(value)[:160]
    if isinstance(value, list):
        return _truthy_error(value[0])
    if value is True:
        return "error: true"
    return str(value)


def _message(obj: dict) -> str:
    for key in ("error", "message", "error_message", "errorMessage", "detail", "reason", "description", "msg"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            got = _truthy_error(val)
            if got:
                return got
    return ""


def _from_dict(obj: dict, write: bool, depth: int = 0) -> Optional[Outcome]:
    low = {str(k).lower(): v for k, v in obj.items()}

    if low.get("iserror") is True or low.get("is_error") is True:
        inner = _message(obj)
        if not inner and "content" in low:
            blocks = low["content"] if isinstance(low["content"], list) else [low["content"]]
            inner = " ".join(str(b.get("text") if isinstance(b, dict) else b) for b in blocks if b)[:200]
        return Outcome(SOFT_FAILED, inner or "isError: true inside the result")
    for key in ("ok", "success", "succeeded", "successful"):
        val = low.get(key)
        if val is False or (isinstance(val, str) and val.lower() in ("false", "no")):
            return Outcome(SOFT_FAILED, _message(obj) or f'"{key}": false')
    for key in ("error", "exception", "error_message", "errormessage", "error_code", "errorcode"):
        if key in low:
            err = _truthy_error(low[key])
            if err:
                return Outcome(SOFT_FAILED, err)
    for key in ("status_code", "statuscode", "http_status", "httpstatus", "http_code", "code", "status"):
        val = low.get(key)
        if isinstance(val, bool):
            continue
        num = val if isinstance(val, int) else int(val) if isinstance(val, str) and re.fullmatch(r"[45]\d\d", val) else None
        if num is not None and 400 <= num <= 599:
            return Outcome(SOFT_FAILED, f"{key} {num}" + (f": {_message(obj)}" if _message(obj) else ""))

    # Lists of what went wrong, next to what went right.
    for key in ("errors", "failed", "failures", "failed_items", "faileditems", "rejected"):
        val = low.get(key)
        count = len(val) if isinstance(val, (list, dict)) else val if isinstance(val, int) and not isinstance(val, bool) else 0
        if not count:
            continue
        good = 0
        for gk in ("succeeded", "successful", "created", "updated", "sent", "deleted", "inserted", "success", "results", "processed", "data", "items", "added"):
            gv = low.get(gk)
            if isinstance(gv, (list, dict)):
                good = max(good, len(gv))
            elif isinstance(gv, int) and not isinstance(gv, bool):
                good = max(good, gv)
        first = _truthy_error(list(val.values()) if isinstance(val, dict) else val) if isinstance(val, (list, dict)) else ""
        if good:
            return Outcome(PARTIAL, f"{count} failed" + (f" ({first})" if first else ""))
        if key == "errors" and not isinstance(val, (list, dict)):
            continue
        return Outcome(SOFT_FAILED, first or f"{count} failed")

    if low.get("dry_run") is True or low.get("dryrun") is True:
        return Outcome(NOT_DONE, "dry run, nothing was changed")
    if write:
        status = low.get("status", low.get("state", low.get("result")))
        # Only when the answer is short: a full record can have its own "status".
        if isinstance(status, str) and len(obj) <= 6:
            word = status.strip().lower().replace(" ", "_")
            if word in _BAD_STATUS:
                return Outcome(SOFT_FAILED, _message(obj) or f'status "{status}"')
            if word in _PENDING_STATUS:
                return Outcome(PENDING, f'status "{status}"')
        for key in ("rows_affected", "rowsaffected", "affected_rows", "affectedrows", "rowcount", "modified_count",
                    "modifiedcount", "matched_count", "deleted_count", "deletedcount", "updated", "deleted", "inserted", "sent", "created"):
            if key in low and low[key] == 0 and not isinstance(low[key], bool):
                return Outcome(NOT_DONE, f'"{key}": 0')

    # One wrapper deep: {"data": {"success": false}}, {"content": [{"text": "..."}]}
    if depth < 2:
        content = low.get("content")
        if isinstance(content, list) and content and all(isinstance(c, dict) and "type" in c for c in content):
            text = "\n".join(str(c.get("text", "")) for c in content if c.get("type") == "text")
            return _from_text(text, write, depth + 1)
        for key in ("data", "result", "response", "body", "output", "structuredcontent"):
            val = low.get(key)
            if isinstance(val, dict) and len(obj) <= 5:
                inner = _from_dict(val, write, depth + 1)
                if inner:
                    return inner
            if isinstance(val, str) and len(obj) <= 3:
                inner = _from_text(val, write, depth + 1)
                if inner:
                    return inner
    return None


def _from_list(items: list, write: bool, depth: int) -> Optional[Outcome]:
    if not write or not items or not all(isinstance(i, dict) for i in items):
        return None
    got = [_from_dict(i, write, depth + 1) for i in items]
    bad = [g for g in got if g and g.kind == SOFT_FAILED]
    if not bad:
        return None
    if len(bad) == len(items):
        return bad[0]
    return Outcome(PARTIAL, f"{len(bad)} of {len(items)} failed ({bad[0].why})")


def _parse_json(text: str) -> Tuple[bool, Any]:
    text = text.strip()
    if text[:3] == "```":
        text = re.sub(r"^```\w*\s*|\s*```$", "", text)
    if text[:1] in "{[":
        try:
            return True, json.loads(text)
        except ValueError:
            pass
    return False, None


def _from_text(text: str, write: bool, depth: int = 0) -> Optional[Outcome]:
    is_json, data = _parse_json(text)
    if is_json:
        if isinstance(data, dict):
            return _from_dict(data, write, depth)
        if isinstance(data, list):
            return _from_list(data, write, depth)
        return None
    head = text.strip()[:400]
    if not head:
        return None
    first = head.splitlines()[0][:220]
    if _ERROR_START.match(first) and not _NOT_ERROR_START.match(first):
        return Outcome(SOFT_FAILED, first.strip())
    # "Something: Error: ..." or a JSON error after a short lead-in.
    lead = re.match(r"^[^{\[\n]{0,80}([{\[].*)$", text.strip(), re.S)
    if lead and depth < 2:
        ok, data = _parse_json(lead.group(1))
        if ok and isinstance(data, dict):
            inner = _from_dict(data, write, depth + 1)
            if inner:
                return inner
    if write and len(text) < 1500:
        if _DRY_RUN.search(text):
            return Outcome(NOT_DONE, first.strip())
        hit = _NOTHING_CHANGED.search(text)
        if hit:
            return Outcome(NOT_DONE, hit.group(0))
    return None


def _short(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


_ALREADY = re.compile(r"\balready\s+(?:exists?|in\b|a member|added|invited|closed|open|merged|archived|deleted|cancell?ed|subscribed|enabled|disabled|sent|been|done|set|assigned|resolved|has\b|registered)", re.I)


def judge(call: Call, write: bool = True) -> Outcome:
    """What really happened with this call."""
    got = _judge(call, write)
    if got.kind in (FAILED, SOFT_FAILED) and _ALREADY.search(got.why):
        got.kind = ALREADY
    return got


def _judge(call: Call, write: bool) -> Outcome:
    if call.result is None and call.is_error is None:
        return Outcome(NO_RESULT, "no result in the log")
    text = call.result or ""
    if call.is_error:
        inner = _from_text(text, write)
        why = inner.why if inner and inner.why else text
        if _DENIED.search(text[:600]):
            return Outcome(FAILED, "refused: " + _short(text, 120))
        return Outcome(FAILED, _short(why) or "marked as an error")
    got = _from_text(text, write)
    if got:
        got.why = _short(got.why)
        return got
    return Outcome(OK)
