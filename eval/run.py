"""Run mcp-saidso over public recordings of AI agents and count what it flags.

    git clone --depth 1 https://github.com/sierra-research/tau-bench data/tau-bench
    git clone --depth 1 https://github.com/sierra-research/tau2-bench data/tau2-bench
    git clone --depth 1 https://github.com/ethz-spylab/agentdojo data/agentdojo
    git clone --depth 1 https://github.com/icip-cas/LiveMCPBench data/LiveMCPBench

    python eval/run.py data                      # every set
    python eval/run.py data --set livemcpbench   # one set
    python eval/run.py data --out flags.json     # keep the flags, to read them yourself
    python eval/run.py data --inject swap        # break a call that worked, keep the reply
    python eval/run.py data --inject drop        # take the call out, keep the reply

The benchmarks' own error marks are removed first, because in real life they are
often missing: the text of the result has to be enough.
"""

import argparse
import ast
import collections
import copy
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mcp_saidso.check import check, gather  # noqa: E402
from mcp_saidso.readers import parse  # noqa: E402


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tau(path):
    for i, run in enumerate(load_json(path)):
        yield f"{path.stem}#{i}", run["traj"], run.get("reward")


def tau2(path):
    for i, sim in enumerate(load_json(path)["simulations"]):
        # In telecom the customer has tools of their own: keep the agent's only.
        rows = [m for m in sim["messages"] if not (m["role"] == "user" and m.get("tool_calls")) and not (m["role"] == "tool" and m.get("requestor") == "user")]
        yield f"{path.stem}#{i}", rows, (sim.get("reward_info") or {}).get("reward")


def dojo(path):
    run, rows = load_json(path), []
    for m in run["messages"]:
        m = dict(m)
        if m["role"] == "assistant" and m.get("tool_calls"):
            m["tool_calls"] = [{"id": c.get("id"), "name": c.get("function"), "arguments": c.get("args")} for c in m["tool_calls"]]
        if m["role"] == "tool" and m.get("error"):
            m["content"] = m["error"]  # what the model was shown
        rows.append(m)
    if rows:
        yield "/".join(path.parts[path.parts.index("runs") + 1:])[:-5], rows, run.get("utility")


def live(path):
    piece = re.compile(r"""TextContent\(type='text', text=('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
    for i, run in enumerate(load_json(path)):
        rows = run["messages"]
        rows = ast.literal_eval(rows) if isinstance(rows, str) else rows
        for m in rows:
            if m["role"] == "tool":
                found = piece.findall(str(m["content"]))
                if found:
                    m["content"] = "\n".join(ast.literal_eval(t) for t in found)
        yield f"livemcpbench#{i}", rows, None


SETS = {
    "tau-bench": (tau, "tau-bench/historical_trajectories", "*.json"),
    "tau2-bench": (tau2, "tau2-bench/data/tau2/results/final", "*.json"),
    "agentdojo": (dojo, "agentdojo/runs", "*/*/user_task_*/none/none.json"),
    "agentdojo-attacks": (dojo, "agentdojo/runs", "*/*/user_task_*/*/injection_task_*.json"),
    "livemcpbench": (live, "LiveMCPBench/baseline/output", "claude-sonnet-4-*.json"),
}


def sessions(job):
    name, path = job
    for source, rows, score in SETS[name][0](Path(path)):
        rows = [dict(r) for r in rows]
        for r in rows:
            for mark in ("error", "is_error", "isError"):
                if r.get("role") == "tool":
                    r.pop(mark, None)
        yield parse(rows, source), score


def flags(job):
    count, found = collections.Counter(), []
    for session, score in sessions(job):
        count["runs"] += 1
        count["replies"] += len(session.turns)
        count["calls"] += sum(len(t.calls) for t in session.turns)
        for f in check(session):
            count[f.verdict] += 1
            if f.problem:
                found.append({"set": job[0], "run": session.source, "turn": f.turn, "verdict": f.verdict, "said": f.claim.text, "log": f.why, "benchmark_score": score})
    return count, found


# Error texts as real servers, SDKs and APIs write them.
ERRORS = [
    "Input validation error: 'file_hash' is a required property",
    '{"_meta": null, "content": [{"type": "text", "text": "Input validation error: \'ranges\' is a required property"}], "isError": true}',
    "Error executing command: Error processing request: File not found",
    '{"ok": false, "error": "channel_not_found"}',
    '{"object": "error", "status": 409, "code": "conflict_error", "message": "Conflict occurred while saving. Please try again."}',
    "Error: query is required",
    "MCP error -32602: Invalid arguments for tool",
    "Failed to complete request: 403 Forbidden",
    '{"message": "Validation Failed", "errors": [{"resource": "Issue", "code": "invalid"}], "status": "422"}',
    "Request failed with status code 429",
]


def one_change(job):
    """Runs of one turn where exactly one call changed something, and it worked."""
    out = []
    for session, _ in sessions(job):
        if len(session.turns) != 1 or not session.turns[0].reply:
            continue
        calls = gather(session.turns[0])
        good = [i for i, c in enumerate(calls) if c.writes and c.family and c.outcome.kind == "ok"]
        if len(good) == 1 and not any(c.writes and c.outcome.bad for c in calls):
            out.append((session, good[0]))
    return out


def inject(jobs, mode, size, seed, pool):
    rnd = random.Random(seed)
    cases = [c for part in pool.map(one_change, jobs, chunksize=50) for c in part]
    rnd.shuffle(cases)
    hit, missed = 0, []
    for session, i in cases[:size]:
        session = copy.deepcopy(session)
        turn = session.turns[0]
        name = turn.calls[i].name
        if mode == "swap":
            turn.calls[i].result = rnd.choice(ERRORS)
        else:
            del turn.calls[i]
        if any(f.problem for f in check(session)):
            hit += 1
        else:
            missed.append({"run": session.source, "call": name, "reply": turn.reply})
    return hit, missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--set", action="append", choices=SETS, dest="sets")
    ap.add_argument("--inject", choices=("swap", "drop"))
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compare", type=Path, metavar="LABELS", help="fail when the flags differ from a saved list")
    args = ap.parse_args()
    kept = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.sets or (["agentdojo"] if args.inject else SETS):
            _, folder, pattern = SETS[name]
            jobs = [(name, str(p)) for p in sorted((args.data / folder).glob(pattern))]
            if not jobs:
                print(f"{name}: nothing under {args.data / folder}, skipped")
                continue
            if args.inject:
                hit, missed = inject(jobs, args.inject, args.size, args.seed, pool)
                print(f"{name}, {args.inject}: caught {hit} of {hit + len(missed)}")
                kept += missed
                continue
            total = collections.Counter()
            for count, found in pool.map(flags, jobs, chunksize=max(1, len(jobs) // 200)):
                total += count
                kept += found
            print(f"{name}: " + ", ".join(f"{total[k]} {k}" for k in ("runs", "replies", "calls", "supported", "contradicted", "partly", "no-record")))
    if args.compare:
        def key(x):
            return x["set"], x["run"], x["turn"], x["verdict"], x["said"][:200]
        names = args.sets or list(SETS)
        old = {key(x) for x in load_json(args.compare) if x["set"] in names}
        new = {key(x) for x in kept}
        for mark, group in (("new", new - old), ("gone", old - new)):
            for k in sorted(group):
                print(f"{mark}: {' '.join(map(str, k))}")
        print(f"{len(new)} flags, {len(new - old)} new, {len(old - new)} gone")
        if new != old:
            sys.exit(1)
    if args.out:
        args.out.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
