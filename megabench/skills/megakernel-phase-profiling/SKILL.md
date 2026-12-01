---
name: megakernel-phase-profiling
description: Use before choosing an optimization for a megakernel, and whenever it is unclear which phase of the kernel is the bottleneck.
---

# Megakernel phase profiling

A megakernel hides its structure from whole-kernel counters. NCU averages over the grid.
It cannot say which phase, or which CTA, sets the critical path.
Do not tune blindly. Split the kernel into phases, time each one inside the kernel,
and attack the phase with the most time or the most recoverable gap.

This skill builds on the workspace tools. It does not replace them:
`./timeline_candidate` with `timeline_probe.cuh`, `./profile_candidate` (NCU),
`./sol_info` and `./check_candidate`.

## 1. Split into phases

- Cut the kernel at its natural sync points: grid or group barriers, flag or mbarrier waits,
  role hand-offs between warps, and the stages of a loop-carried pipeline.
- Name each phase after what it does. You choose the split.
- Start coarse. Add finer splits only where they will change a decision.
- A phase that repeats (per layer, per iteration) keeps one name. Record every occurrence.

## 2. Pick the timer for the question

`%globaltimer` through `timeline_probe.cuh` and `./timeline_candidate`:
- Use it for per-block and per-group phases across the whole grid.
- Its clock is shared, so CTAs can be aligned. You get begin skew and imbalance.
- Its resolution is coarse. Do not read differences below one tick of the timer.
  Check the tick size on your device before trusting short phases.
- Sum many occurrences before judging a short phase.

`clock64` (SM-local cycles):
- Use it for fine intervals inside one CTA, or inside one warp role.
- Cycles from different SMs are not aligned. Never subtract stamps from two SMs.
- Let one lane stamp. Keep the stamps in registers or shared memory.
  Write them to global memory once, at kernel end, or into extra timeline events.
- Resolution is one cycle, but the stamp itself costs cycles and can reorder issue.
  Do not read differences near that cost.

For each sync point, separate three numbers:
- work time: the CTA is doing the phase;
- wait time: from arrive to release;
- imbalance: the last arriver compared with a typical arriver.
A long wait can mean that another CTA is late. Find which one, not just how long.

## 3. Do not disturb production (non-intrusive rule)

Profiling must not change what the production kernel does.

- Put all instrumentation behind one compile-time switch (for example `MEGABENCH_TIMELINE`).
- Switch off: the build must be identical to production. Gate check 1.
- Switch on: keep probes minimal.
  One lane stamps. Few stamps. No extra syncs.
  No new shared memory that changes occupancy.
- Switch on: resource use must not drift from production. Gate check 2.
  Compare registers, spills, stack, local memory, shared memory, occupancy and launch geometry.
- If the resources drift, the timeline does not show production. Do not trust it.
  Reduce the probes or move them.

## 4. Codegen gate

Run `scripts/codegen_gate.py` (next to this file). It needs only Python 3 and `cuobjdump`.
Inputs may be `.cubin`, `.o`, `.so`, or an executable with a fatbin.

```
# check 1: profiling OFF build equals production
python3 scripts/codegen_gate.py identical --production prod.cubin --candidate off.cubin [--kernel REGEX]

# check 2: profiling ON build does not grow resources
python3 scripts/codegen_gate.py resources --production prod.cubin --candidate on.cubin \
    [--kernel REGEX] [--allow reg,stack,smem,spill] [--json]
```

- `identical` compares normalized SASS per kernel and prints a diff excerpt on mismatch.
- `resources` prints REG, STACK, SHARED and LOCAL for both builds.
  Growth in spills (LOCAL), stack or shared memory fails.
- Register growth is reported as WARN. It fails when it lowers occupancy.
  Pass `--threads-per-cta` (and `--smem-per-cta` for dynamic shared memory) to enable that check.
  It also fails if it exceeds the launch's register cap (`--max-regs`).
  `--strict-regs` fails on any register growth.
- Use `--allow` only for a growth you can explain, and say so in your notes.
- `resources` accepts `--production-log` and `--candidate-log` (`ptxas -v` text) for spill detail.
- Exit codes: 0 pass, 1 mismatch, 2 usage or tool error.

Run the gate before you trust any timeline, and again before you submit.
Build the production, off and on variants from the same source and flags
except the profiling define.

## 5. Staged profiling

1. Coarse pass. All CTAs, every phase, `./timeline_candidate`.
   Read wall, slowest, mean, begin_skew and imbalance per phase.
2. Narrow. Keep stamps only for the problem phase and the problem CTA(s).
   Use the `is_writer` argument of `MB_TIMELINE_INIT`, or a compile-time CTA or phase mask.
3. Go deeper in that CTA. Add per-warp or per-role stamps with `clock64`.
4. Watch the cost of depth. If more stamps cause spills, register growth,
   or timing shifts that production would not show, back off.
   Use fewer stamps, or split the question across several builds.
5. Run the codegen gate after every change to the instrumentation.

## 6. Choose the target

- Take the per-phase timeline before a whole-kernel NCU capture. NCU adds all phases of one
  launch together. Use it on the phase that the timeline ranks first, to find why it is slow.
- When a checked time misses its forecast, find the phases that missed, from the timeline,
  before you choose the next change.
- Reduce per phase across CTAs and across repeated occurrences.
- Find the critical path. A phase that is long but overlapped with others may not matter.
- Rank phases twice: by time, and by gap to a floor.
  - Floor from data: bytes over bandwidth, and FLOPs over peak. Use `./sol_info`.
  - Floor from a null-work variant: keep the phase's sync and memory movement and skip the math,
    or keep the math and skip the memory movement.
    The null variant is a measurement tool. It is not a candidate.
- Prefer the phase with the largest recoverable gap, not only the slowest one.
- Re-profile after each accepted change. The bottleneck moves.

## 7. Per-phase resource signals (supplement)

Collect these per phase. They are signals for forming hypotheses, not proof.
- Registers and live-register pressure.
  Use `nvdisasm -lrm count` or `--print-life-ranges`.
  Map the result to source with `-lineinfo`.
- Active threads, active warps and warp roles.
- Shared memory and TMEM or smem buffers in use.
- Units of work per CTA, to see balance.
- Bytes moved and FLOPs.
- NCU source-level counters from `./profile_candidate` with source correlation,
  attributed to the phase's code region. On AMD: per-line stall cycles from
  `scripts/att_report.py` (section 9).

Example hypotheses these can suggest: high live registers with spills; few active warps;
uneven work per CTA. Test each one with a measurement before acting on it.

## 8. Keep a per-phase table

Keep a short table in the workspace notes. Update it every round.

| phase | time | share | floor / gap | resource signals | hypothesis |
|-------|------|-------|-------------|------------------|------------|

Later rounds reuse it. Record what you tried and what moved.

## 9. AMD: where the waves stall (thread trace)

The timeline says which phase is long. It does not say what the waves wait on inside it.
On AMD, use a thread trace (ATT) of the warmed call for that. It records every instruction of
the waves on one CU, with issue cycles and stall cycles, mapped to your source lines.
The whole grid runs as usual, so grid barriers and dataflow waits behave as in production.

Build for it:
- `att_report.py` runs the candidate with `MEGABENCH_LINE_TABLES=1` in the environment. Make your
  build add `-gline-tables-only` (hipcc flag, or a hiprtc option) only when it is set, and put the
  flag in the build cache key so the traced build is not reused for timing:
  ```
  flags = ["-O3", "--offload-arch=gfx942", ...]
  if os.environ.get("MEGABENCH_LINE_TABLES") == "1":
      flags.append("-gline-tables-only")
  ```
- Do not use `-g`. It changes instruction scheduling and register assignment, so you would be
  tracing a different kernel. The report prints the build kind it found (`line-tables`, `full-g`
  or `none`) and warns on the last two.
- To confirm: `codegen_gate_amd.py identical --production <prod build> --candidate <line-table build>`
  must pass. Then the trace describes the production code.

Run it (from the workspace root):
```
python3 megakernel_skills/megakernel-phase-profiling/scripts/att_report.py --kernel REGEX \
    [--cu auto --want 2 | --cu 0,5] [--se-mask 0x1] [--ranges barrier:103-140,gemv:48-100,...] \
    [--source mk.cu --line-offset N]
```
- `--cu auto` (the default) traces CUs 0, 1, 2, ... one run each until `--want` of them ran waves
  of the kernel. Some CU ids do not exist in every shader engine; empty traces are skipped.
  Each run takes seconds and writes `reports/att-*/cuN.md` and `.json`.
- `--ranges` sums kernel-body lines (call sites, see below) into named phases.
- If you compile a string with a prefix in front of your file (hiprtc), pass `--line-offset`
  with the number of prefix lines, and `--source` with your file.
- `--from-dir reports/att-*/cuN` re-analyzes an earlier trace without a GPU.

What you get:
- the dispatch time, and the lifetime of each traced wave (it should match the kernel time);
- the share of traced wave-cycles per instruction class:
  `s_waitcnt`, `s_barrier`, `s_sleep`, vmem, lds, valu, mfma, scalar;
- hottest lines: the innermost line of your source each instruction came from (inside a helper,
  the helper's line), with `<-` the kernel-body lines that called it and their shares. Code from
  ROCm or hiprtc headers (`__syncthreads`, atomics, math) is listed under the line of yours that
  used it, with the header in `[via ...]`;
- hottest call sites: the same cycles grouped by the kernel-body line that reached them, with
  `->` the helper lines they went to. A grid barrier or block reduction called from six phases
  appears six times here, once per caller;
- the most-stalled single instructions, with their ISA and caller.

Call sites come from the inline records of the line tables (llvm-symbolizer on the traced code
object). Without them the report says `attribution: decoder file:line` and charges header code to
the preceding line of yours in program order.

How to read it:
- The shares are wave-cycles on the traced CU. Each wave's cycles add up to its lifetime.
  A share is the part of those waves' time spent at that line. It is not grid wall time.
- Barrier waits depend on the CU. A CU that arrives early waits longer than the last one.
  Compare the traced CUs (and another `--se-mask`) before you trust a barrier-wait share.
- Cross-check with `./timeline_candidate`. If the trace and the timeline disagree about the
  biggest phase, find out why before you act.

Typical signatures. Each one is a hypothesis to test with a build of the full kernel, not a verdict:
- `s_waitcnt vmcnt(0)` (or `s_waitcnt 0`) just before a barrier arrival or a flag store:
  the cost of waiting for your own stores to be acknowledged (a release).
- A hot agent-scope fence (`buffer_wbl2`, `buffer_inv`, or the fence line itself) at a barrier:
  L2 writeback or invalidate on every arrival. See `cdna-sync-and-memory` for cheaper hand-offs.
- `s_barrier` inside the grid-barrier helper: the other waves of the block wait while one
  wave spins. Its size is the grid barrier's latency plus the CU's imbalance.
- Spin loads and `s_sleep` at a poll loop: waiting on another CU (a dataflow flag or a barrier counter).
- `s_waitcnt vmcnt(N)` on weight loads in a GEMV: memory-bound. Compare bytes in flight and
  prefetch depth with the HBM floor from `./sol_info`.

Add a "stall source" column to your per-phase table (§8) with the class and line that dominate each phase.

## Companion skills

- `megakernel-microbench`: isolate the chosen phase in a small harness and iterate on it.
- `blackwell-tensor-core-design`: design options for matrix-shaped phases.

Confirm every accepted change with `./check_candidate` on the production build.
