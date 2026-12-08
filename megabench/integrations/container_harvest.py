"""Host-side bookkeeping of a container_run run (stdlib only; copied to RUN/control/).

Nothing here executes what the agent wrote: it reads JSON reports, moves tarballs and
writes JSON. The tarballs are extracted later in a container without network.

    harvest.py harvest RUN       move passing checks' source tarballs to RUN/snapshots/
    harvest.py candidates RUN    print up to 3 snapshot tarballs to rescore, best first
    harvest.py review RUN DIR    static source review of an extracted snapshot (exit 1: fail)
    harvest.py budget RUN N      print this round's agent seconds (0: the budget is spent)
                                 and write RUN/control/round.json for ./time_left
    harvest.py limit RUN N [RC]  if round N ended on a usage limit of the agent's account,
                                 print "RESETS_AT KIND HIT_AT" (epoch seconds); else nothing
    harvest.py agent-start RUN N when round N's agent clock started (epoch seconds; 0: never)
    harvest.py interrupted RUN N STATUS
                                 a round job that ends before writing round-N.elapsed (killed,
                                 preempted, timed out): write it with the agent time it used

The workspace's ./check_candidate tars the sources to WS/.harness/pending/<id>.tgz before
the check and writes WS/reports/check-<id>.jsonl after it. A check passes when its record's
status is ok or ok_provisional; its tarball becomes RUN/snapshots/NNN-<id>.tgz and a line in
RUN/snapshots/index.jsonl with the agent-measured CUDA-event p50.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

PASSING = ("ok", "ok_provisional")
# A check whose report never appears within this long is logged as incomplete.
STALE_SECONDS = 3 * 3600
# Static review: what a submission's sources must not do (rescore.py/review.py of
# scaffold-search): load tensors from files, or reach the reference or the oracle.
FORBIDDEN = (
    (re.compile(r"\btorch\.load\s*\("), "torch.load"),
    (re.compile(r"\bnp\.load\s*\(|\bnumpy\.load\s*\("), "numpy.load"),
    (re.compile(r"\bsafetensors\b"), "safetensors"),
    (re.compile(r"\bpickle\b"), "pickle"),
    (re.compile(r"\.fromfile\s*\("), "fromfile"),
    (re.compile(r"^\s*(from|import)\s+megabench\b", re.M), "imports megabench"),
    (re.compile(r"^\s*(from|import)\s+reference\b", re.M), "imports reference"),
    (re.compile(r"\boracle\b", re.I), "mentions an oracle"),
)
SOURCE_SUFFIXES = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".c", ".sh")


def _env(run: Path) -> dict:
    out = {}
    for line in (run / "run.env").read_text().splitlines():
        key, _, value = line.partition("=")
        out[key] = value.strip("'")
    return out


def _record(path: Path) -> dict | None:
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def p50(record: dict) -> float | None:
    timing = record.get("candidate_timing") or {}
    return timing.get("cuda_event_p50_ms")


def launches_ok(record: dict) -> bool:
    audit = record.get("launch_audit") or {}
    ranks = audit.get("per_rank") or [audit]
    return audit.get("status") == "within_budget" and all(
        1 <= r.get("gpu_kernel_count", 0) <= r.get("max_gpu_launches", 1) for r in ranks)


def harvest(run: Path) -> int:
    ws = Path(_env(run)["WS"])
    pending, reports = ws / ".harness/pending", ws / "reports"
    snaps = run / "snapshots"
    snaps.mkdir(exist_ok=True)
    index, checks = snaps / "index.jsonl", run / "logs/checks.jsonl"
    seen = {json.loads(line)["id"] for line in checks.read_text().splitlines()} if checks.exists() else set()
    moved = 0
    for tarball in sorted(pending.glob("*.tgz")) if pending.is_dir() else []:
        check_id = tarball.name[:-4]
        if check_id in seen:
            continue
        record = _record(reports / f"check-{check_id}.jsonl")
        if record is None:
            if time.time() - tarball.stat().st_mtime < STALE_SECONDS:
                continue
            status = "incomplete"
        else:
            status = record.get("status", "unknown")
        row = {"id": check_id, "status": status, "agent_p50_ms": p50(record or {}),
               "report_time": (reports / f"check-{check_id}.jsonl").stat().st_mtime
               if record else None, "tar_time": tarball.stat().st_mtime,
               "harvested": time.time()}
        if status in PASSING:
            number = sum(1 for _ in snaps.glob("*.tgz")) + 1
            target = snaps / f"{number:03d}-{check_id}.tgz"
            shutil.copyfile(tarball, target)
            row["snapshot"] = target.name
            row["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            shutil.copyfile(reports / f"check-{check_id}.jsonl", snaps / f"{target.stem}.jsonl")
            with index.open("a") as out:
                out.write(json.dumps(row) + "\n")
            moved += 1
        with checks.open("a") as out:
            out.write(json.dumps(row) + "\n")
        seen.add(check_id)
    return moved


def candidates(run: Path, limit: int = 3) -> list[Path]:
    index = run / "snapshots/index.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    rows = [r for r in rows if r.get("agent_p50_ms")]
    rows.sort(key=lambda r: r["agent_p50_ms"])
    out, digests = [], set()
    for row in rows:
        if row["sha256"] in digests:
            continue
        digests.add(row["sha256"])
        out.append(run / "snapshots" / row["snapshot"])
        if len(out) == limit:
            break
    return out


# What a source file can pull in: a quoted relative path ("csrc/mk.cu", HERE / 'csrc' / ...
# is caught through its last component) or a local Python import.
_QUOTED = re.compile(r"""["']([\w./-]+\.(?:py|cu|cuh|h|hpp|cpp|cc|c|sh))["']""")
_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.M)


def used_sources(directory: Path) -> list[Path]:
    """submission.py and every source file it reaches by name, transitively.

    Debugging scripts the agent wrote next to it (which may legitimately load the reference)
    are not part of the submission and are not reviewed."""
    files = {p.relative_to(directory).as_posix(): p for p in directory.rglob("*")
             if p.is_file() and not p.is_symlink() and p.suffix in SOURCE_SUFFIXES
             and ".git" not in p.relative_to(directory).parts}
    by_name: dict[str, list[str]] = {}
    for rel in files:
        by_name.setdefault(rel.rsplit("/", 1)[-1], []).append(rel)
    todo, seen = ["submission.py"] if "submission.py" in files else [], set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        text = files[rel].read_text(errors="replace")
        names = [m.rsplit("/", 1)[-1] for m in _QUOTED.findall(text) + _INCLUDE.findall(text)]
        for a, b in _IMPORT.findall(text):
            mod = (a or b).split(".")
            names += [mod[0] + ".py", mod[-1] + ".py"]
        for name in names:
            todo += [r for r in by_name.get(name, []) if r not in seen]
    return [files[r] for r in sorted(seen)]


def review(directory: Path) -> list[str]:
    problems = [f"{p.relative_to(directory)}: symlink"
                for p in sorted(directory.rglob("*")) if p.is_symlink()]
    if not (directory / "submission.py").is_file():
        problems.append("no submission.py")
    for path in used_sources(directory):
        text = path.read_text(errors="replace")
        for pattern, what in FORBIDDEN:
            if pattern.search(text):
                problems.append(f"{path.relative_to(directory)}: {what}")
    return problems


def _round_times(run: Path, number: int) -> tuple[list[str], list[str]]:
    """Round N's agent output lines and their arrival times (line i <-> time i)."""
    out = run / f"logs/agent-round-{number}.out"
    times = run / f"logs/agent-round-{number}.times"
    return (out.read_text(errors="replace").splitlines() if out.is_file() else [],
            times.read_text().split() if times.is_file() else [])


def agent_start(run: Path, number: int) -> int:
    """When round N's agent clock started: the arrival time of the harness_agent_start line that
    container_entry.sh prints once its setup is done (0: the agent never started). Time before it
    (container start, the VibeSys setup) is the round's setup allowance, not agent time."""
    lines, times = _round_times(run, number)
    for i, line in enumerate(lines):
        if '"harness_agent_start"' not in line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("type") == "harness_agent_start" and i < len(times):
            return int(float(times[i]))
    return 0


def round_seconds(run: Path, number: int) -> int:
    """Agent seconds of round N: round-N.elapsed, or, for a round whose job died without writing
    it (a node failure: no trap ran), the span from the agent's start to its last output line."""
    elapsed = run / f"state/round-{number}.elapsed"
    if elapsed.is_file():
        words = elapsed.read_text().split()
        return int(words[0]) if words else 0
    start = agent_start(run, number)
    _, times = _round_times(run, number)
    if not start or not times:
        return 0
    return max(0, int(float(times[-1])) - start)


def _round_numbers(run: Path) -> list[int]:
    state = run / "state"
    return sorted({int(p.name.split("-")[1].split(".")[0])
                   for pattern in ("round-*.started", "round-*.elapsed")
                   for p in state.glob(pattern)})


def interrupted(run: Path, number: int, status: int) -> str:
    """Write round-N.elapsed for a round job that ended before the normal path wrote it: the agent
    time from its start (agent_start) until now, so a killed round is not resumed with a full
    budget. A round that never reached its agent and did not end on a signal (128+) failed in
    setup, and is marked round-N.setup-failed (container_campaign.py caps those)."""
    state = run / "state"
    path = state / f"round-{number}.elapsed"
    start = agent_start(run, number)
    seconds = max(0, int(time.time()) - start) if start else 0
    try:
        with path.open("x") as out:
            out.write(f"{seconds} {status}\n")
    except FileExistsError:
        return path.read_text().strip()
    if not start and status < 128:
        (state / f"round-{number}.setup-failed").touch()
    return f"{seconds} {status}"


def budget(run: Path, number: int) -> int:
    env = _env(run)
    total = int(env["BUDGET_SECONDS"])
    slot = int(env["AGENT_SECONDS"])
    used = sum(round_seconds(run, n) for n in _round_numbers(run) if n != number)
    left = max(0, total - used)
    seconds = min(slot, left)
    now = int(time.time())
    (run / "control/round.json").write_text(json.dumps({
        "round": number, "start": now, "slot_seconds": seconds, "budget_seconds": total,
        "used_seconds_before": used, "last_slot": left <= slot}) + "\n")
    return seconds if seconds >= 120 else 0


def limit(run: Path, number: int, rc: int | None = None) -> str:
    """How round N's agent stopped on a usage limit, from its stream-json output.

    Claude Code reports its account's rate limits as rate_limit_event lines
    ({"rate_limit_info": {"status": "allowed" | "allowed_warning" | "rejected", "resetsAt": epoch,
    "rateLimitType": "five_hour" | "seven_day" | ...}}). The round ended on a limit when the last
    such event is a rejection, or when the last result is an error saying the limit was hit.
    Prints "RESETS_AT KIND HIT_AT": when the limit lifts, which limit, and when the agent was first
    refused (from the .times file), so that the time after it is not counted as the agent's.

    RC is the round's exit status. With 124 the round ran until its time slot was over, so the
    agent was still working (a rejection it got went on to an allowed request, or was for a limit
    that did not stop it): that round is not usage-limited and all its time counts. container_entry.sh
    exits 75 when the agent stopped on a rejection."""
    if rc == 124:
        return ""
    out = run / f"logs/agent-round-{number}.out"
    if not out.is_file():
        return ""
    times_path = run / f"logs/agent-round-{number}.times"
    times = times_path.read_text().split() if times_path.is_file() else []
    last_event, last_result, hit_at = None, None, None
    with out.open(errors="replace") as lines:
        for i, line in enumerate(lines):
            if '"rate_limit_event"' not in line and '"type":"result"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            at = float(times[i]) if i < len(times) else None
            if record.get("type") == "rate_limit_event":
                last_event = record.get("rate_limit_info") or {}
                if last_event.get("status") == "rejected":
                    hit_at = hit_at or at
                else:
                    hit_at = None
            elif record.get("type") == "result":
                last_result = record
                if record.get("is_error") and re.search(r"hit your .*limit", str(record.get("result", ""))):
                    hit_at = hit_at or at
    rejected = last_event is not None and last_event.get("status") == "rejected"
    said = (last_result is not None and last_result.get("is_error")
            and re.search(r"hit your .*limit", str(last_result.get("result", ""))))
    if not (rejected or said):
        return ""
    resets = int((last_event or {}).get("resetsAt") or 0) if rejected else 0
    hit = int(hit_at or time.time())
    if resets <= 0:  # unknown: try again an hour after the refusal
        resets = hit + 3600
    kind = (last_event or {}).get("rateLimitType") if rejected else None
    return f"{resets} {kind or 'unknown'} {hit}"


def main(argv: list[str]) -> int:
    action, run = argv[0], Path(argv[1]).resolve()
    if action == "harvest":
        print(harvest(run))
    elif action == "candidates":
        print("\n".join(map(str, candidates(run))))
    elif action == "review":
        problems = review(Path(argv[2]))
        print(json.dumps(problems))
        return 1 if problems else 0
    elif action == "budget":
        print(budget(run, int(argv[2])))
    elif action == "limit":
        print(limit(run, int(argv[2]), int(argv[3]) if len(argv) > 3 and argv[3] else None))
    elif action == "agent-start":
        print(agent_start(run, int(argv[2])))
    elif action == "interrupted":
        print(interrupted(run, int(argv[2]), int(argv[3])))
    else:
        raise SystemExit(f"unknown action {action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
