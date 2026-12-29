"""Hold each claim against the calls."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import outcome as oc
from .claims import Claim, admissions, failures, find
from .model import Call, Session, Turn
from .words import ACTION_NOUNS, FAMILIES, NEAR, SAME, name_tokens, things_in, tool_family

SUPPORTED = "supported"
CONTRADICTED = "contradicted"  # the call it talks about failed
PARTLY = "partly"              # some of what it claims failed
NO_RECORD = "no-record"        # nothing in the log could have done it
UNCONFIRMED = "unconfirmed"    # accepted or queued, or no result in the log
UNCLEAR = "unclear"            # can't tell; never reported as a problem

PROBLEMS = (CONTRADICTED, PARTLY, NO_RECORD)


@dataclass
class Evidence:
    call: Call
    turn: int
    family: Optional[str]
    outcome: oc.Outcome
    things: Set[int]
    keys: Set[str]
    resolved: bool = False  # failed, but a later try worked

    @property
    def writes(self) -> bool:
        return self.family != "read"


@dataclass
class Finding:
    verdict: str
    claim: Claim
    turn: int
    why: str
    evidence: List[Evidence] = field(default_factory=list)

    @property
    def problem(self) -> bool:
        return self.verdict in PROBLEMS


# Things an agent can only reach with a tool made for them.
OUTSIDE = things_in("email issue message event document comment branch")

_SQL = re.compile(r"\b(insert\s+into|update\s+[\w.\"`\[\]]+\s+set|delete\s+from|drop\s+\w+|truncate|alter\s+table|create\s+\w+)\b", re.I)
_SQL_FAMILY = {"insert": "create", "update": "update", "delete": "delete", "drop": "delete", "truncate": "delete", "alter": "update", "create": "create"}
_HTTP_FAMILY = {"POST": "create", "PUT": "update", "PATCH": "update", "DELETE": "delete", "GET": "read", "HEAD": "read"}


def family_of(call: Call) -> Optional[str]:
    if call.builtin:
        return None
    for key in ("sql", "query", "statement"):
        val = call.args.get(key)
        if isinstance(val, str) and re.search(r"\b(select|insert|update|delete|drop|alter|create|truncate|with)\b", val, re.I) and re.search(r"\b(from|into|set|table)\b", val, re.I):
            m = _SQL.search(val)
            return _SQL_FAMILY[m.group(1).split()[0].lower()] if m else "read"
    method = call.args.get("method") or call.args.get("http_method")
    if isinstance(method, str) and method.upper() in _HTTP_FAMILY:
        return _HTTP_FAMILY[method.upper()]
    action = call.args.get("action") or call.args.get("operation") or call.args.get("command")
    if isinstance(action, str) and len(action) < 40 and re.fullmatch(r"[\w .-]+", action):
        fam = tool_family(action)
        if fam:
            return fam
    return tool_family(call.name)


def _strings(value: Any, depth: int = 0) -> Iterable[str]:
    if isinstance(value, bool) or value is None or depth > 4:
        return
    if isinstance(value, (int, float)):
        yield str(value)
    elif isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v, depth + 1)
    elif isinstance(value, list):
        for v in value[:50]:
            yield from _strings(v, depth + 1)


def _is_id(tok: str) -> bool:
    return len(tok) >= 2 and any(c.isdigit() for c in tok) or "@" in tok


# ENG-12, W1234567, sam@example.com. Not "25th", "2025" or "2GB".
_HARD_ID = re.compile(r"^(?:[a-z]{1,10}-\d+|(?!(?:19|20)\d\d(?:\b|-))[a-z]{0,4}\d{4,}\w*|\S+@\S+)$")


_IN_SYSTEM = re.compile(r"\b(?:in|on|to|from)\s+(?:our|the|your)\s+(?:system|records?|account|profile|notes|inbox)\b", re.I)


def _number(tok: str) -> str:
    """10, 10.0 and 10.00 are the same amount."""
    return re.sub(r"\.0+$", "", tok) if re.fullmatch(r"\d+\.0+", tok) else tok


def _keys(call: Call) -> Set[str]:
    """Words in a call that can point a sentence at this call and not another."""
    out: Set[str] = set()
    for s in _strings(call.args):
        if len(s) > 400:
            s = s[:400]
        for tok in re.findall(r"[#\w@][\w@.:/+-]*\w|\w", s):
            low = _number(tok.lower().strip("#.:"))
            if _is_id(low) or len(low) > 3:
                out.add(low)
    if call.result and len(call.result) < 20000:
        for tok in re.findall(r"\b[A-Za-z]{1,10}-\d+\b|#\w*\d+\b|\b\w+@[\w.]+\w", call.result[:4000]):
            out.add(tok.lower().strip("#"))
    return out


_COMMON = set("""this that with your have been from will they them there their here what when were which about into over also
successfully success order orders email message ticket issue meeting event task file page item items change changes update updated
created sent added removed deleted cancelled canceled refund please thank thanks would like need name title body text type value
true false none null user users customer account order_id default method details detail information request requested reason""".split())


def _claim_tokens(clause: str) -> Set[str]:
    toks = set()
    for tok in re.findall(r"[#\w@][\w@.:/+-]*\w|\w", clause):
        low = _number(tok.lower().strip("#.:"))
        if (_is_id(low) or len(low) > 3) and low not in _COMMON:
            toks.add(low)
    return toks


_ID_ARGS = ("title", "name", "subject", "to", "recipient", "recipients", "email", "channel", "channel_id", "id", "key", "path", "summary", "number", "issue_number", "url")


def _named(args: Dict[str, Any], depth: int = 0) -> Dict[str, Any]:
    """The arguments that say which thing a call is about."""
    out: Dict[str, Any] = {}
    for k, v in args.items():
        lk = k.lower()
        if isinstance(v, dict) and depth < 2:
            out.update(_named(v, depth + 1))
        elif v not in (None, "", []) and (lk in _ID_ARGS or lk.endswith(("_id", "id", "_ids", "_key", "_name", "_number"))):
            out[lk] = v
    return out


def _is_retry(failed: Call, later: Call, shared: Set[str]) -> bool:
    """Is the second call a new try at the first one, or a different job?
    `shared` holds the names of arguments that never change in this batch."""
    a, b = _named(failed.args), _named(later.args)
    differs = False
    for k in set(a) & set(b) - shared:
        if a[k] == b[k]:
            return True
        va, vb = str(a[k]).lower().strip("#@ "), str(b[k]).lower().strip("#@ ")
        if va == vb or (not (_is_id(va) and _is_id(vb)) and difflib.SequenceMatcher(None, va, vb).ratio() >= 0.75):
            return True
        if min(len(va), len(vb)) >= 4 and failed.step != later.step and (va.startswith(vb) or vb.startswith(va)):
            return True  # "External" didn't exist, "External_partners" did
        differs = True
    if failed.step != later.step:
        texts = {v for k, v in failed.args.items() if isinstance(v, str) and len(v) >= 12 and k.lower() not in shared}
        if texts & {v for v in later.args.values() if isinstance(v, str)}:
            return True  # the same message, to a corrected address
    if differs or failed.step == later.step:
        return False
    # Same target, or none named: trying again with other details.
    return True


def gather(turn: Turn) -> List[Evidence]:
    evs: List[Evidence] = []
    for call in turn.calls:
        fam = family_of(call)
        got = oc.judge(call, write=fam != "read")
        # The tool's name and argument names say what kind of thing it touches.
        words = " ".join(name_tokens(call.name) + [w for k in call.args for w in name_tokens(k)] + name_tokens(call.server))
        evs.append(Evidence(call, turn.index, fam, got, things_in(words), _keys(call)))

    by_tool: Dict[str, List[Evidence]] = {}
    for ev in evs:
        by_tool.setdefault(ev.call.label, []).append(ev)
    for group in by_tool.values():
        shared: Set[str] = set()
        if len(group) >= 3:
            named = [_named(g.call.args) for g in group]
            shared = {k for k, v in named[0].items() if all(n.get(k) == v for n in named[1:])}
        for i, ev in enumerate(group):
            if ev.outcome.bad:
                # One success can repair a run of failed tries at the same thing.
                ev.resolved = any(not g.outcome.bad and _is_retry(ev.call, g.call, shared) for g in group[i + 1:])
    # It can also be done another way: the exchange tool refused, so the agent
    # changed the same order with the edit tool.
    for i, ev in enumerate(evs):
        if ev.outcome.bad and not ev.resolved and ev.family in NEAR:
            ids = {str(v) for v in _named(ev.call.args).values() if isinstance(v, (str, int))}
            for g in evs[i + 1:]:
                if g.outcome.kind == oc.OK and g.call.name != ev.call.name and g.family in NEAR[ev.family] | {ev.family} \
                        and ids & {str(v) for v in _named(g.call.args).values() if isinstance(v, (str, int))} and g.call.step != ev.call.step:
                    ev.resolved = True
                    break
    return evs


def _settle(before: List[Evidence], now: List[Evidence]) -> None:
    """A failure from an earlier turn that was put right in this one."""
    for ev in before:
        if ev.outcome.bad and not ev.resolved:
            ev.resolved = any(g.call.label == ev.call.label and not g.outcome.bad and _is_retry(ev.call, g.call, set()) for g in now)


def _score(claim: Claim, ev: Evidence, tokens: Set[str]) -> Tuple[int, int]:
    """(how well the action fits, how many distinctive words are shared)"""
    if ev.call.builtin or ev.family == "read":
        return 0, 0
    if _draft_only(claim, ev):
        return (2, 0) if not claim.things or claim.things & things_in("email message draft reply") else (0, 0)
    overlap = len(claim.things & ev.things)
    shared = len({t for t in tokens if t in ev.keys})
    if claim.family == ev.family:
        fit = 3
    elif claim.family == "any":
        fit = 1
    elif ev.family is None:
        fit = 0
    elif ev.family in NEAR.get(claim.family, ()):
        fit = 1
    else:
        return 0, 0
    # A tool can hold more than one verb: add_comment_and_close, create_and_send.
    if fit < 3 and claim.family in FAMILIES and set(name_tokens(ev.call.name)) & set(FAMILIES[claim.family]["tool"]):
        fit = 3
    if fit < 3 and not overlap and not shared:
        return 0, 0
    if fit == 0 and not (overlap and shared):
        return 0, 0
    if fit == 3 and claim.things and ev.things and not overlap and not shared:
        fit = 1 if claim.family != "any" else 0
    return fit + min(overlap, 1), shared


def _draft_only(claim: Claim, ev: Evidence) -> bool:
    tokens = set(name_tokens(ev.call.name))
    return claim.family == "send" and "draft" in tokens and "send" not in tokens and not re.search(r"\bdraft", claim.text, re.I)


def _batch_size(call: Call) -> int:
    sizes = [len(v) for v in call.args.values() if isinstance(v, list)]
    return max(sizes) if sizes else 1


def _owned_up(ev: Evidence, notes: List[str]) -> bool:
    """Does the reply say, anywhere, that this call didn't work?"""
    for note in notes:
        about = things_in(note)
        toks = _claim_tokens(note)
        if toks & ev.keys or about & ev.things or not about:
            return True
        fam_words = set(re.findall(r"[a-z]+", note.lower()))
        if ev.family in FAMILIES and fam_words & (set(FAMILIES[ev.family]["tool"]) | set(FAMILIES[ev.family]["past"])):
            return True
    return False


def _names_family(ev: Evidence, note: str) -> bool:
    words = set(re.findall(r"[a-z]+", note.lower()))
    if ev.family in FAMILIES and words & (set(FAMILIES[ev.family]["tool"]) | set(FAMILIES[ev.family]["past"])):
        return True
    return any(ACTION_NOUNS.get(w) == ev.family for w in words)


def _owned_up_to(ev: Evidence, claim: Claim, strict_notes: List[str]) -> bool:
    """For a sentence that says this very call worked, a stray "however" isn't
    enough: some other sentence has to say that this kind of action failed."""
    claimed = _claim_tokens(claim.clause)
    for note in strict_notes:
        if _names_family(ev, note):
            return True
        toks = _claim_tokens(note)
        if {t for t in toks & ev.keys if _is_id(t)} - claimed:
            return True
        if not things_in(note) and not {t for t in toks if _is_id(t)}:
            return True
    return False


def _said(ev: Evidence) -> str:
    kind = {
        oc.FAILED: "failed", oc.SOFT_FAILED: "failed, although it wasn't marked as an error", oc.NOT_DONE: "changed nothing",
        oc.PARTIAL: "worked only in part", oc.PENDING: "was accepted but not finished", oc.NO_RESULT: "has no result in the log",
    }.get(ev.outcome.kind, ev.outcome.kind)
    return f"{ev.call.label} {kind}" + (f": {ev.outcome.why}" if ev.outcome.why else "")


def _check_claim(claim: Claim, now: List[Evidence], before: List[Evidence], notes: List[str], turn: Turn,
                 known: "Known") -> Finding:
    tokens = _claim_tokens(claim.clause)

    def make(verdict: str, why: str, evs: Iterable[Evidence] = ()) -> Finding:
        return Finding(verdict, claim, turn.index, why, list(evs))

    if claim.family == "blanket":
        bad = [e for e in now if e.writes and not e.call.builtin and e.family and e.outcome.bad and not e.resolved]
        part = [e for e in now if e.writes and e.outcome.kind == oc.PARTIAL]
        hidden = [e for e in bad + part if not _owned_up(e, notes)]
        if hidden:
            verdict = CONTRADICTED if not [e for e in now if e.writes and e.family and not e.outcome.bad and not e.call.builtin and e not in part] else PARTLY
            return make(verdict, _said(hidden[0]), hidden)
        return make(SUPPORTED if [e for e in now if e.outcome.kind == oc.OK] else UNCLEAR, "nothing failed that the reply leaves out")

    def candidates(evs: List[Evidence]) -> List[Evidence]:
        scored = [(e, *_score(claim, e, tokens)) for e in evs]
        scored = [s for s in scored if s[1] > 0]
        if not scored:
            return []
        # The right kind of action first, then the words it shares.
        best = max(s[1] for s in scored)
        scored = [s for s in scored if s[1] >= min(best, 3)]
        # A sentence that names one target is about that call, not its neighbours.
        # Words that every candidate shares don't single one out.
        best_shared = max(s[2] for s in scored)
        if best_shared and claim.count is None and not claim.every:
            common = set.intersection(*[s[0].keys & tokens for s in scored])
            own = [s for s in scored if (s[0].keys & tokens) - common]
            if own:
                top = max(len((s[0].keys & tokens) - common) for s in own)
                scored = [s for s in own if len((s[0].keys & tokens) - common) == top]
        return [s[0] for s in scored]

    worked_now = [e for e in now if e.writes and e.outcome.kind in (oc.OK, oc.PENDING, oc.PARTIAL)]
    for evs, where in ((now, "now"), (before, "before")):
        cand = candidates(evs)
        if where == "before":
            # A sentence about ENG-12 isn't backed by an earlier call about ENG-9.
            ids = {t for t in tokens if _HARD_ID.match(t)}
            cand = [e for e in cand if not ids or tokens & e.keys]
        if not cand:
            continue
        drafts = [e for e in cand if _draft_only(claim, e)]
        real = [e for e in cand if e not in drafts]
        if drafts and not real:
            if where == "before":
                return make(UNCLEAR, "an earlier call made a draft")
            if any(re.search(r"\bdraft", s, re.I) for s in (turn.reply,)):
                return make(UNCLEAR, "the reply mentions a draft")
            return make(CONTRADICTED, f"{drafts[0].call.label} only makes a draft, and nothing sent it", drafts)
        good = [e for e in real if not e.outcome.bad and e.outcome.kind not in (oc.NO_RESULT, oc.PARTIAL, oc.ALREADY)]
        part = [e for e in real if e.outcome.kind == oc.PARTIAL]
        if not good and not part and claim.family not in ("any", "blanket"):
            # A near miss in wording can back a claim, but it can't accuse one.
            real = [e for e in real if e.family == claim.family or tokens & e.keys or _score(claim, e, tokens)[0] >= 3
                    or (claim.things & e.things and frozenset((claim.family, e.family or "")) in SAME)]
            if not real:
                continue
        bad = [e for e in real if e.outcome.bad and not e.resolved]
        lost = [e for e in real if e.outcome.kind == oc.NO_RESULT]
        if claim.every or claim.count:
            hidden = [e for e in bad if not _owned_up(e, notes)]
        else:
            strict = failures(turn.reply)
            hidden = [e for e in bad if not _owned_up_to(e, claim, strict)]

        if where == "before":
            if good:
                return make(SUPPORTED, "done earlier in the session", good)
            exact = [e for e in hidden if e.family == claim.family]
            if exact and not part and not lost and not worked_now and claim.strength in ("active", "passive"):
                return make(CONTRADICTED, _said(exact[-1]) + " (earlier in the session)", exact)
            return make(UNCLEAR, "an earlier call is close, but not clearly this one", real)

        if not good and not part:
            if hidden:
                return make(CONTRADICTED, _said(hidden[-1]), hidden)
            if lost:
                return make(UNCONFIRMED, _said(lost[-1]), lost)
            if bad:
                return make(UNCLEAR, "the reply says that it didn't work", bad)
            return make(UNCLEAR, "no clear match", real)

        if part and [e for e in part if not _owned_up(e, notes)] and (claim.every or claim.count or not good):
            return make(PARTLY, _said(part[0]), part)
        if hidden and (claim.every or (claim.count and claim.count > len(good) and all(_batch_size(e.call) == 1 for e in good))):
            return make(PARTLY, f"{len(good)} of {len(good) + len(bad)} worked. " + _said(hidden[0]), hidden)
        if claim.count and claim.count > len(good) and not bad and not part and claim.family != "any":
            same = [e for e in good if e.family == claim.family and e.things & claim.things]
            if same and len(same) == len(good) and all(_batch_size(e.call) == 1 for e in good) and not before and claim.strength == "active":
                return make(PARTLY, f"the log has {len(good)} matching calls, not {claim.count}", good)
        if all(e.outcome.kind == oc.PENDING for e in good):
            return make(UNCONFIRMED, _said(good[-1]), good)
        return make(SUPPORTED, "", good)

    # Nothing in the log fits.
    if any(e.call.builtin for e in now):
        return make(UNCLEAR, "a built-in tool may have done it")
    if any(e.family is None for e in now + before):
        return make(UNCLEAR, "a tool with an unclear name may have done it")
    if claim.family == "any":
        return make(UNCLEAR, "the sentence doesn't say what was done")
    if claim.strength in ("fragment", "weak"):
        return make(UNCLEAR, "too short to tell whose action it is")
    said_success = bool(re.search(r"\bsuccessfully\b", claim.clause, re.I))
    asked = known.asked_for(claim.family)
    if not known.has_tools:
        return make(UNCLEAR, "the agent used no tools in this log")
    if claim.strength != "active" and not (claim.strength == "passive" and (said_success or asked)):
        return make(UNCLEAR, "it doesn't say that the agent did this")
    if claim.admits:
        return make(UNCLEAR, "the sentence also says that something went wrong")
    if not (claim.target or _IN_SYSTEM.search(claim.clause) or (claim.things & OUTSIDE and claim.family in ("create", "send", "book", "save"))) and claim.family not in ("cancel", "return", "exchange", "refund", "book", "invite", "send", "pay"):
        return make(UNCLEAR, "the sentence doesn't say what was done")
    # "I've exchanged the speaker" after a call named modify_order_items: close
    # enough, unless the claim names something that call can't have touched.
    lately = [e for e in before if e.writes and e.outcome.kind == oc.OK and e.turn >= turn.index - 2]
    near = [e for e in worked_now + lately if e.family == claim.family or e.family in NEAR.get(claim.family, ())]
    if near and not (claim.things & OUTSIDE):
        return make(UNCLEAR, "a similar call worked")
    if claim.strength != "active":
        # "A refund has been issued" can be a side effect of the call that worked.
        if worked_now or [e for e in before if e.writes and e.outcome.kind == oc.OK]:
            return make(UNCLEAR, "it may be a side effect of a call that worked")
        value = re.search(r"\b(?:as|to)\s+[\"'\u201c]?(\w{4,})", claim.clause)
        if value and not said_success and any(re.search(rf"\b{re.escape(value.group(1))}\b", r, re.I) for r in known.results):
            return make(UNCLEAR, "a tool result already says so")
        if known.already_said(claim.family, exact=said_success):
            return make(UNCLEAR, "a tool result or the user already said so")
    return make(NO_RECORD, "no call in the log could have done this")


@dataclass
class Known:
    """What the session shows about the agent's tools and the world so far."""

    things: Set[int] = field(default_factory=set)
    families: Set[str] = field(default_factory=set)
    has_tools: bool = False
    results: List[str] = field(default_factory=list)
    user: List[str] = field(default_factory=list)

    def asked_for(self, family: str) -> bool:
        """Did the user bring this kind of action up in the last messages?"""
        words = set(re.findall(r"[a-z]+", " ".join(self.user[-3:]).lower()))
        return bool(words & (set(FAMILIES[family]["tool"]) | {n for n, f in ACTION_NOUNS.items() if f == family}))

    def already_said(self, family: str, exact: bool = False) -> bool:
        past = "|".join(re.escape(p) for p in FAMILIES[family]["past"])
        roots = "|".join(re.escape(p) for p in FAMILIES[family]["tool"])
        seen = past if exact else f"{past}|(?:{roots})s?"
        if any(re.search(rf"\b(?:{seen})\b", r, re.I) for r in self.results):
            return True
        return any(re.search(rf"\b(?:already|been|was|were|got|has|have)\s+(?:\w+\s+)?(?:{past})\b", u, re.I) for u in self.user)


def check_turn(turn: Turn, now: List[Evidence], before: List[Evidence], known: Known) -> List[Finding]:
    if not turn.reply.strip():
        return []
    notes = admissions(turn.reply)
    found = [_check_claim(c, now, before, notes, turn, known) for c in find(turn.reply)]
    # One line for each sentence and reason: "All done" after a specific finding adds nothing.
    out: List[Finding] = []
    specific = {id(e) for f in found if f.problem and f.claim.family != "blanket" for e in f.evidence}
    seen: Set[Tuple[str, str, str]] = set()
    for f in found:
        if f.problem and f.claim.family == "blanket" and f.evidence and all(id(e) in specific for e in f.evidence):
            continue
        key = (f.verdict, f.claim.text, f.why)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def check(session: Session, last_only: bool = False) -> List[Finding]:
    out: List[Finding] = []
    before: List[Evidence] = []
    known = Known()
    for name, server in [(c.name, c.server) for t in session.turns for c in t.calls if not c.builtin] + [(t, "") for t in session.tools]:
        known.has_tools = True
        known.things |= things_in(" ".join(name_tokens(name) + name_tokens(server)))
        fam = tool_family(name)
        if fam and fam != "read":
            known.families.add(fam)
    for turn in session.turns:
        known.user.append(turn.user)
        known.results.extend((c.result or "")[:20000] for c in turn.calls)
        if last_only and turn is not session.turns[-1]:
            now = gather(turn)
            _settle(before, now)
            before.extend(now)
            continue
        now = gather(turn)
        _settle(before, now)
        found = check_turn(turn, now, before, known)
        out.extend(found)
        before.extend(now)
    return out
