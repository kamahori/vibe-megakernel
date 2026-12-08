"""Host-side bookkeeping of a container_run run (stdlib only; copied to RUN/control/).

Nothing here executes what the agent wrote: it reads JSON reports, moves tarballs and
writes JSON. The tarballs are extracted later in a container without network.

    harvest.py harvest RUN       move passing checks' source tarballs to RUN/snapshots/
    harvest.py candidates RUN    print up to 3 snapshot tarballs to rescore, best first
    harvest.py review RUN DIR    static source review of an extracted snapshot (exit 1: fail)
    harvest.py budget RUN N      print this round's agent seconds (0: the budget is spent)
                                 and write RUN/control/round.json for ./time_left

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


# The keys of a harness_usage_limit_wait line as container_entry.sh writes it (jq -c).
USAGE_LIMIT_WAIT_KEYS = {"type", "time", "wake", "waited_s", "extended_by_s", "extended_total_s"}


def usage_limit_extension(run: Path, number: int) -> int:
    """Seconds round NUMBER's deadline moved out for usage-limit waits (container_entry.sh).

    Only lines in entry.sh's own format count, and the total is capped at the run's
    USAGE_LIMIT_EXTENSION_SECONDS, so nothing else printed to the log can buy budget.
    """
    log = run / "logs" / f"agent-round-{number}.out"
    if not (log.exists() and (run / "run.env").exists()):
        return 0
    cap = int(_env(run).get("USAGE_LIMIT_EXTENSION_SECONDS") or 0)
    if cap <= 0:
        return 0
    total = 0
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith('{"type":"harness_usage_limit_wait",'):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not (isinstance(event, dict) and event.get("type") == "harness_usage_limit_wait"
                and USAGE_LIMIT_WAIT_KEYS <= event.keys() <= USAGE_LIMIT_WAIT_KEYS | {"gave_up"}):
            continue
        value = event["extended_total_s"]
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            total = max(total, value)
    return min(total, cap)


def budget(run: Path, number: int) -> int:
    env = _env(run)
    total = int(env["BUDGET_SECONDS"])
    slot = int(env["AGENT_SECONDS"])
    # Time that moved a round's deadline out for a usage-limit wait was not agent time.
    used = extended = 0
    for path in (run / "state").glob("round-*.elapsed"):
        done = int(path.name.split("-")[1].split(".")[0])
        extension = usage_limit_extension(run, done)
        extended += extension
        used += max(0, int(path.read_text().split()[0]) - extension)
    left = max(0, total - used)
    seconds = min(slot, left)
    now = int(time.time())
    (run / "control/round.json").write_text(json.dumps({
        "round": number, "start": now, "slot_seconds": seconds, "budget_seconds": total,
        "used_seconds_before": used, "last_slot": left <= slot,
        # Earlier rounds' usage-limit extensions: entry.sh adds this round's to it for the
        # lead's `budget: time` steering note.
        "usage_limit_extension_before_s": extended}) + "\n")
    return seconds if seconds >= 120 else 0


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
    else:
        raise SystemExit(f"unknown action {action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
