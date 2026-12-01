#!/usr/bin/env python3
"""Instruction-level stall report for one warmed megakernel dispatch from a rocprofv3 thread trace (ATT).

Runs `./profile_candidate --att` (the full grid runs normally; one CU is traced per run), decodes the trace
with rocprof-trace-decoder, and attributes every traced cycle to YOUR source:

  * line: the innermost line of your source that the instruction came from (inside a helper such as
    dot_row(), that is the helper's line);
  * call site: the line of the kernel body that reached it (the outermost frame of the inline chain), so
    a helper shared by several phases is split by the phase that called it;
  * an instruction-class breakdown (s_waitcnt, s_barrier, sleep, VMEM, LDS, VALU/MFMA, scalar);
  * an optional phase table (--ranges) over kernel-body lines (call sites);
  * the most-stalled single instructions with their ISA.

Inline chains come from llvm-symbolizer on the traced code object. Without it (or without debug info)
the report falls back to the decoder's file:line and charges header code to the preceding line of yours.

Build for line info with -gline-tables-only, NOT -g. -gline-tables-only keeps the ISA identical to the
-O3 build and still records inline call sites; -g changes register allocation and scheduling, so you
would be profiling a different kernel. This script exports MEGABENCH_LINE_TABLES=1 to the profiled
process; a candidate that honors it adds -gline-tables-only only then (see the skill, section 9).

Usage (from the workspace root):
  python3 megakernel_skills/megakernel-phase-profiling/scripts/att_report.py --kernel mk_step
  ... --cu auto --want 2              # default: try CUs 0-8 until 2 of them ran waves of the kernel
  ... --cu 0,5 --se-mask 0x1          # explicit CUs, one run each
  ... --ranges barrier:270-285,qkv:440-470,attn:480-560
  ... --source mk.cu --line-offset 37 # source compiled from a string with a prefix (hiprtc)
  ... --from-dir reports/att-XXXX/cu0 # re-analyze an earlier trace without a GPU

Reading the numbers: cycles are summed over the waves resident on the traced CU. A wave's cycles add up
to its lifetime, so a line's share is the share of those waves' time spent issuing or waiting at it. It is
one CU out of all of them: a CU that arrives early at a grid barrier waits longer than the last arriver.
Trace two or three CUs before trusting barrier-wait shares, and cross-check phases with
./timeline_candidate.  Parser of code.json follows Linex (AMD IntelliKit, MIT).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

DECODER_DIRS = [os.environ.get("MEGABENCH_ATT_DECODER_DIR", ""),
                "/opt/rocm/lib", "/opt/rocm/lib/rocprofiler-sdk"]
# Code inlined from toolchain headers. hiprtc places the user's source under /tmp/comgr-*/ itself and its
# headers under /tmp/comgr-*/include/, so match include dirs and header names, not the comgr dir.
TOOLCHAIN = re.compile(r"/opt/rocm|/include/|hiprtc_runtime|__clang_|amd_detail|/lib/clang/")
AUTO_CUS = range(0, 9)  # CU ids that exist in every shader engine of MI300X (some SEs lack CU 9+)
FULL_G_TAGS = ("DW_TAG_variable", "DW_TAG_formal_parameter", "DW_TAG_base_type", "DW_TAG_lexical_block")
BUILD_NOTE = {
    "full-g": "WARNING: the traced code object was built with full -g, which changes the ISA. Profile a "
              "-gline-tables-only build instead (identical ISA to -O3).",
    "none": "WARNING: the traced code object has no line info. Add -gline-tables-only to the build when "
            "MEGABENCH_LINE_TABLES=1 is set (not -g, which changes the ISA).",
    "line-tables": None,
    "unknown": None,
}


def llvm_tool(name: str) -> str | None:
    for c in [shutil.which(name), *sorted(glob.glob(f"/opt/rocm*/llvm/bin/{name}"), reverse=True),
              *sorted(glob.glob(f"/opt/rocm*/lib/llvm/bin/{name}"), reverse=True)]:
        if c and os.access(c, os.X_OK):
            return c
    return None


def find_decoder(arg: str | None) -> str:
    for d in ([arg] if arg else []) + DECODER_DIRS:
        if d and Path(d, "librocprof-trace-decoder.so").exists():
            return d
    sys.exit("librocprof-trace-decoder.so not found; pass --decoder DIR or set MEGABENCH_ATT_DECODER_DIR")


def run_trace(args, cu: int, out: Path) -> int:
    dec = find_decoder(args.decoder)
    extra = ["--att-library-path", dec, "--att-target-cu", str(cu),
             "--att-shader-engine-mask", args.se_mask, "--att-activity", "8"]
    if args.buffer_size:
        extra += ["--att-buffer-size", args.buffer_size]
    cmd = ["./profile_candidate", "--kernel", args.kernel, "--att", "--output", str(out), "--", *extra]
    print("+ MEGABENCH_LINE_TABLES=1", " ".join(cmd), flush=True)
    log = out.parent / f"{out.name}.log"
    env = dict(os.environ, MEGABENCH_LINE_TABLES="1")
    with open(log, "w") as fh:
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=args.timeout,
                                env=env).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    if rc:
        tail = log.read_text().splitlines()[-15:]
        print(f"profile_candidate exited {rc}; last lines of {log}:\n" + "\n".join(tail))
    return rc


def kernel_us(d: Path, kernel: str) -> list[float]:
    import csv
    us = []
    for f in d.rglob("*kernel_trace.csv"):
        for r in csv.DictReader(open(f)):
            if re.search(kernel, r.get("Kernel_Name", "")):
                us.append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3)
    return us


def find_code_json(d: Path):
    """The ui_output dir with the most traced cycles: (dir, rows, total) or None."""
    best = None
    for cj in d.rglob("code.json"):
        rows = json.loads(cj.read_text())["code"] or []
        tot = sum(r[7] for r in rows)
        if best is None or tot > best[2]:
            best = (cj.parent, rows, tot)
    return best


def load_dispatch(d: Path):
    """Return (ui_dir, rows, waves, cycles_per_us)."""
    best = find_code_json(d)
    if best is None:
        sys.exit(f"no code.json under {d}: decoding failed (see the .log) or no wave ran on the traced CU")
    ui, rows, _ = best
    waves, cpu = [], None
    try:
        fn = json.loads((ui / "filenames.json").read_text())["wave_filenames"]

        def walk(x):
            if isinstance(x, list) and x and isinstance(x[0], str):
                yield x
            elif isinstance(x, dict):
                for v in x.values():
                    yield from walk(v)
        for name, b, e in walk(fn):
            waves.append(e - b)
        rt = json.loads((ui / "realtime.json").read_text())
        pts = next(v for k, v in rt.items() if k != "metadata")
        (g0, t0), (g1, t1) = pts[0], pts[-1]
        cpu = (g1 - g0) / ((t1 - t0) / 100.0)  # realtime clock is 100 MHz -> gfx cycles per us
    except Exception:  # noqa: BLE001
        pass
    return ui, rows, waves, cpu


def code_object(d: Path, oid: int) -> Path | None:
    hits = sorted(d.rglob(f"*_code_object_id_{oid}.out"))
    return hits[0] if hits else None


def build_kind(obj: Path | None) -> str:
    """line-tables | full-g | none | unknown, from the DWARF tags of the traced code object."""
    tool = llvm_tool("llvm-dwarfdump")
    if obj is None or tool is None:
        return "unknown"
    try:
        out = subprocess.run([tool, "--debug-info", str(obj)], capture_output=True, text=True,
                             timeout=120).stdout
    except Exception:  # noqa: BLE001
        return "unknown"
    if "DW_TAG_compile_unit" not in out:
        return "none"
    return "full-g" if any(t in out for t in FULL_G_TAGS) else "line-tables"


def symbolize(obj: Path, addrs: list[int]) -> dict[int, list[tuple[str, int, str]]]:
    """vaddr -> inline chain [(file, line, function)], innermost first. Empty dict if unavailable."""
    tool = llvm_tool("llvm-symbolizer")
    if tool is None or not addrs:
        return {}
    try:
        res = subprocess.run([tool, f"--obj={obj}", "--inlining", "--functions=short", "--output-style=JSON"],
                             input="\n".join(hex(a) for a in addrs) + "\n", capture_output=True, text=True,
                             timeout=300)
    except Exception:  # noqa: BLE001
        return {}
    chains = {}
    for line in res.stdout.splitlines():
        try:
            e = json.loads(line)
            a = int(e["Address"], 16)
        except (ValueError, KeyError, TypeError):
            continue
        ch = [(s.get("FileName", ""), int(s.get("Line", 0)), s.get("FunctionName", ""))
              for s in e.get("Symbol", [])]
        if ch and ch[0][1]:
            chains[a] = ch
    return chains


def iclass(isa: str) -> str:
    op = isa.split()[0] if isa else "?"
    if op.startswith("s_waitcnt"):
        return "s_waitcnt"
    if op.startswith("s_barrier"):
        return "s_barrier"
    if op.startswith("s_sleep"):
        return "s_sleep"
    if op.startswith(("global_", "flat_", "buffer_", "scratch_")):
        return "vmem"
    if op.startswith("ds_"):
        return "lds"
    if "mfma" in op or "smfmac" in op:
        return "mfma"
    if op.startswith("s_"):
        return "scalar"
    return "valu"


def split_loc(loc: str) -> tuple[str, int]:
    if ":" in loc:
        f, ln = loc.rsplit(":", 1)
        if ln.isdigit():
            return f, int(ln)
    return loc, 0


def own(f: str) -> bool:
    return bool(f) and not TOOLCHAIN.search(f)


def attribute(rows, chains, line_offset: int):
    """Per row: (line, call_site, via). line/call_site are (file name, line in your numbering) or None.

    With an inline chain: line = innermost own frame, call site = outermost own frame (the kernel body),
    via = the innermost toolchain frame when the instruction itself comes from a header.
    Without one: the decoder's file:line; header code is charged to the preceding own line in program order
    (both as line and call site)."""
    out = []
    last = None
    pending = []
    for r in rows:
        ch = chains.get((r[4], r[5]))
        if ch:
            mine = [(Path(f).name, ln - line_offset) for f, ln, _ in ch if own(f) and ln]
            via = None if own(ch[0][0]) else (Path(ch[0][0]).name, ch[0][1])
            if mine:
                out.append((mine[0], mine[-1], via))
                last = mine[-1]
                continue
        f, ln = split_loc(r[3])
        if own(f) and ln:
            site, via = (Path(f).name, ln - line_offset), None
            for i in pending:
                out[i] = (site, site, out[i][2])
            pending = []
            last = site
            out.append((site, site, via))
        else:
            via = (Path(f).name, ln) if f else None
            if last is None:
                pending.append(len(out))
            out.append((last, last, via))
    return out


def analyze(d: Path, args, cu: int | None) -> dict:
    ui, rows, waves, cpu = load_dispatch(d)
    # rows: [ISA, _, index, "file:line", codeobj, vaddr, hits, latency, stall, idle]
    rows = sorted((r for r in rows if not str(r[0]).startswith(";")), key=lambda r: (r[4], r[5]))
    oids = sorted({r[4] for r in rows})
    chains, kinds = {}, []
    for oid in oids:
        obj = code_object(d, oid) or code_object(ui, oid)
        kinds.append(build_kind(obj))
        if obj is not None:  # key by (code object, vaddr): vaddrs of different objects may collide
            sub = symbolize(obj, sorted({r[5] for r in rows if r[4] == oid}))
            chains.update({(oid, a): ch for a, ch in sub.items()})
    kind = next((k for k in kinds if k != "unknown"), "unknown")

    src_text: dict[str, list[str]] = {}

    def text(f: str, ln: int) -> str:
        if f not in src_text:
            cands = [Path(args.source)] if args.source else []
            cands += [Path(f), Path.cwd() / f, Path.cwd() / "dev" / Path(f).name]
            p = next((c for c in cands if c.is_file()), None)
            src_text[f] = p.read_text(errors="replace").splitlines() if p else []
        lines = src_text[f]
        return lines[ln - 1].strip() if 0 < ln <= len(lines) else ""

    attrs = attribute(rows, chains, args.line_offset)
    total = sum(r[7] for r in rows) or 1
    stall_tot = sum(r[8] for r in rows)
    mapped = sum(1 for a in attrs if a[0] is not None)
    inlined = sum(1 for r in rows if len(chains.get((r[4], r[5]), ())) > 1)
    per_line = defaultdict(lambda: [0, 0, 0, set(), defaultdict(int)])  # cyc, stall, hits, via, callers
    per_site = defaultdict(lambda: [0, 0, 0, defaultdict(int)])           # cyc, stall, hits, lines
    per_class = defaultdict(lambda: [0, 0])
    insts = []
    for r, (line, site, via) in zip(rows, attrs):
        isa, hits, lat, stall = r[0], r[6], r[7], r[8]
        c = iclass(isa)
        per_class[c][0] += lat
        per_class[c][1] += stall
        if line is not None:
            e = per_line[line]
            e[0] += lat
            e[1] += stall
            e[2] += hits
            if via and via[0]:
                e[3].add(via)
            if site != line:
                e[4][site] += lat
            s = per_site[site]
            s[0] += lat
            s[1] += stall
            s[2] += hits
            s[3][line] += lat
        insts.append((stall, lat, hits, isa, line, site, via))

    ranges = []
    for spec in filter(None, (args.ranges or "").split(",")):
        name, span = spec.split(":")
        a, b = (int(x) for x in span.split("-"))
        ranges.append([name, a, b, 0, 0])
    for (f, ln), (cy, st, _, _) in per_site.items():
        for rg in ranges:
            if rg[1] <= ln <= rg[2]:
                rg[3] += cy
                rg[4] += st
    in_ranges = sum(rg[3] for rg in ranges)

    def fmt(site, width=90):
        f, ln = site
        return f"{f}:{ln}  {text(f, ln)[:width]}"

    out = []
    us = kernel_us(d, args.kernel)
    out.append(f"# ATT report{'' if cu is None else f' (CU {cu}, SE mask {args.se_mask})'}: {ui}")
    out.append(f"kernel dispatches traced={len(us)} durations_us={[round(x, 1) for x in us]}")
    if waves:
        w = sorted(waves)
        to_us = (lambda c: f"{c / cpu:.0f} us") if cpu else (lambda c: f"{c} cyc")
        out.append(f"waves on traced CU={len(waves)} lifetime min/median/max = "
                   f"{to_us(w[0])} / {to_us(w[len(w) // 2])} / {to_us(w[-1])}"
                   + (f"  (gfx clock {cpu / 1e3:.2f} GHz)" if cpu else ""))
    out.append(f"instructions={len(rows)} with source line={mapped} inlined={inlined}  "
               f"cycles={total:,} stall={stall_tot:,} ({100 * stall_tot / total:.1f}%)")
    out.append(f"build: {kind}" + (f"  attribution: inline chains (llvm-symbolizer)" if chains
                                   else "  attribution: decoder file:line (no inline chains)"))
    if not rows:
        out.append("WARNING: no waves of this kernel ran on the traced CU. Some CU ids do not exist in every "
                   "shader engine (harvested CUs). Use --cu auto, a lower --cu (0-8) or another --se-mask.")
    note = BUILD_NOTE.get(kind)
    if note:
        out.append(note)
    elif rows and mapped < 0.5 * len(rows):
        out.append("WARNING: most instructions have no source line. Build with -gline-tables-only when "
                   "MEGABENCH_LINE_TABLES=1 is set (not -g, which changes the ISA).")
    out.append("\n## By instruction class (share of traced wave-cycles)")
    for c, (cy, st) in sorted(per_class.items(), key=lambda kv: -kv[1][0]):
        out.append(f"  {c:<10} {100 * cy / total:5.1f}%   stall {100 * st / total:5.1f}%")
    if ranges:
        out.append("\n## Phases (--ranges over kernel-body lines, i.e. call sites)")
        for name, a, b, cy, st in ranges:
            out.append(f"  {name:<16} lines {a}-{b}: {100 * cy / total:5.1f}%  (stall {100 * st / total:5.1f}%)")
        out.append(f"  {'(other)':<16} {100 * (total - in_ranges) / total:5.1f}%")
    out.append(f"\n## Hottest lines (top {args.top}; share, stall share of the line, hits; <- callers in the kernel)")
    for line, (cy, st, hits, via, callers) in sorted(per_line.items(), key=lambda kv: -kv[1][0])[:args.top]:
        v = (" [via " + ", ".join(sorted(f"{f}:{ln}" for f, ln in via)[:3]) + "]") if via else ""
        cl = ""
        if callers:
            top = sorted(callers.items(), key=lambda kv: -kv[1])[:3]
            cl = "  <- " + ", ".join(f"{s[1]} ({100 * c / max(cy, 1):.0f}%)" for s, c in top)
        out.append(f"  {100 * cy / total:5.1f}%  {100 * st / max(cy, 1):5.1f}%st {hits:>8,}  {fmt(line)}{v}{cl}")
    if chains:
        out.append(f"\n## Hottest call sites in the kernel body (top {args.top}; inlined helper code included)")
        for site, (cy, st, hits, lines) in sorted(per_site.items(), key=lambda kv: -kv[1][0])[:args.top]:
            inner = [(ln, c) for ln, c in sorted(lines.items(), key=lambda kv: -kv[1]) if ln != site][:3]
            il = ("  -> " + ", ".join(f"{ln[1]} ({100 * c / max(cy, 1):.0f}%)" for ln, c in inner)) if inner else ""
            out.append(f"  {100 * cy / total:5.1f}%  {100 * st / max(cy, 1):5.1f}%st {hits:>8,}  {fmt(site)}{il}")
    out.append(f"\n## Most-stalled instructions (top {args.top})")
    for st, lat, hits, isa, line, site, via in sorted(insts, key=lambda x: -x[0])[:args.top]:
        v = f" [via {via[0]}:{via[1]}]" if via else ""
        c = f" <- {site[1]}" if site and site != line else ""
        out.append(f"  {100 * st / total:5.1f}%  hits={hits:<6} {isa[:46]:<46} "
                   f"{fmt(line, 70) if line else '?'}{v}{c}")
    report = "\n".join(out)
    data = {"cu": cu, "ui_output": str(ui), "kernel_us": us, "waves": waves, "gfx_cycles_per_us": cpu,
            "build": kind, "inline_chains": bool(chains),
            "total_cycles": total, "stall_cycles": stall_tot,
            "classes": {k: v for k, v in per_class.items()},
            "ranges": [{"name": n, "first": a, "last": b, "cycles": cy, "stall": st} for n, a, b, cy, st in ranges],
            "lines": [{"file": f, "line": ln, "cycles": cy, "stall": st, "hits": h,
                       "via": sorted(f"{x}:{y}" for x, y in via),
                       "callers": {f"{s[0]}:{s[1]}": c for s, c in callers.items()}}
                      for (f, ln), (cy, st, h, via, callers) in sorted(per_line.items(), key=lambda kv: -kv[1][0])],
            "call_sites": [{"file": f, "line": ln, "cycles": cy, "stall": st, "hits": h}
                           for (f, ln), (cy, st, h, _) in sorted(per_site.items(), key=lambda kv: -kv[1][0])]}
    return {"report": report, "data": data}


def has_waves(d: Path) -> bool:
    best = find_code_json(d)
    return best is not None and best[2] > 0


def cleanup(d: Path) -> None:
    """Drop raw streams and per-wave decodes; keep code.json and the traced kernel's code object."""
    best = find_code_json(d)
    keep = {r[4] for r in (best[1] if best else []) if not str(r[0]).startswith(";")}
    for pat in ("*.att", "se*_wv*.json", "wstates*.json"):
        for f in d.rglob(pat):
            f.unlink()
    for f in d.rglob("*_code_object_id_*.out"):
        m = re.search(r"_code_object_id_(\d+)\.out$", f.name)
        if not m or int(m.group(1)) not in keep:
            f.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", required=True, help="regex of the candidate kernel name")
    ap.add_argument("--cu", default="auto",
                    help="'auto' (default: try CUs 0-8 until --want traces have waves) or a comma list")
    ap.add_argument("--want", type=int, default=2, help="with --cu auto: number of non-empty CU traces")
    ap.add_argument("--se-mask", default="0x1", help="shader-engine mask (default 0x1)")
    ap.add_argument("--buffer-size", default=None, help="ATT buffer bytes, e.g. 0x40000000 if the trace is cut")
    ap.add_argument("--decoder", default=None, help="dir holding librocprof-trace-decoder.so")
    ap.add_argument("--source", default=None, help="source file for line text (default: path in debug info)")
    ap.add_argument("--line-offset", type=int, default=0,
                    help="lines before your file in the compiled string (hiprtc prefix); subtracted")
    ap.add_argument("--ranges", default=None, help="phase table: name:first-last,... (kernel-body lines)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", type=Path, default=None, help="output dir (default reports/att-<time>)")
    ap.add_argument("--from-dir", type=Path, default=None, help="analyze an existing trace dir, no GPU run")
    args = ap.parse_args()

    if args.from_dir:
        print(analyze(args.from_dir, args, None)["report"])
        return 0
    out = args.out or Path("reports") / f"att-{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    auto = args.cu == "auto"
    cus = list(AUTO_CUS) if auto else [int(x) for x in args.cu.split(",")]
    rc_all, done, tried = 0, [], []
    for cu in cus:
        if auto and len(done) >= args.want:
            break
        d = out / f"cu{cu}"
        tried.append(cu)
        rc = run_trace(args, cu, d)
        if rc:
            rc_all = rc
            if auto:
                break
            continue
        if not has_waves(d):
            print(f"CU {cu}: no waves of the kernel on this CU (harvested or idle CU)"
                  + ("; trying the next one" if auto else ""))
            if auto:
                shutil.rmtree(d, ignore_errors=True)
            continue
        res = analyze(d, args, cu)
        (out / f"cu{cu}.md").write_text(res["report"] + "\n")
        (out / f"cu{cu}.json").write_text(json.dumps(res["data"]))
        cleanup(d)
        done.append(cu)
        print(res["report"] + "\n")
    print(f"CUs tried: {tried}; with waves: {done}")
    print(f"reports: {out}/cu*.md (and .json); re-analyze with --from-dir {out}/cu<N>")
    return rc_all if not done else 0


if __name__ == "__main__":
    raise SystemExit(main())
