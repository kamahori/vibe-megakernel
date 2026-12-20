"""Time library/compiler baselines and candidate submissions on the same inputs, per regime.

For each shape (a case, or one regime of it) this builds one set of inputs, then times
every candidate submission and every baseline configuration on them. Baselines are the
capture-safe steps of ``megabench.baselines`` with builder options (for the MoE step:
``experts`` = grouped | cutlass, ``pdl``, ``one_token`` = 0 to time the batched path
at one sequence), in a CUDA graph, plain or through
torch.compile (Inductor PDL follows the option). Each output is checked like a candidate
against the BF16 reference and the FP32 oracle before it is timed. With ``--profile``,
the fastest baseline's kernels are grouped by kind from one profiled replay.

    python -m megabench.integrations.compare_baselines --case CASE --regimes R.json \\
        --regime b1-kv129-256 --candidate round2=/path/submission.py \\
        --option experts=grouped,pdl=0 --option experts=cutlass,pdl=1 --output out.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import secrets
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from .. import baselines
from ..cases import load_regimes, select_cases
from ..harness.benchmark import _measure
from ..harness.correctness import _compare
from ..harness.runner import _load_submission
from ..sol import estimate_case
from ..workloads import make_inputs, oracle, reference

KINDS = (("attention", ("BatchDecode", "Decode", "flashinfer::", "merge")),
         ("moe", ("moe", "Moe", "MoE", "grouped", "Grouped", "cutlass", "expandInput",
                  "finalize", "sm100_", "Sm100")),
         ("gemm", ("gemm", "Gemm", "gemv", "Gemv", "nvjet", "cublas", "cutlass_", "mm_")),
         ("triton", ("triton_",)))


def _option(text: str) -> dict:
    out = {}
    for item in filter(None, text.split(",")):
        name, value = item.split("=", 1)
        out[name] = bool(int(value)) if name in ("pdl", "one_token") else value
    return out


def _label(options: dict) -> str:
    return ",".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in options.items())


def _kind(name: str) -> str:
    for kind, marks in KINDS:
        if any(mark in name for mark in marks):
            return kind
    return "other"


def _profile(fn, inputs, device) -> dict:
    """GPU time per kernel kind over 3 replays (ms per step)."""
    from torch.profiler import ProfilerActivity, profile

    fn(inputs)
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            fn(inputs)
        torch.cuda.synchronize(device)
    per_kind, per_kernel, launches = defaultdict(float), defaultdict(float), 0
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        ms = event.device_time / 1000 / 3
        per_kind[_kind(event.name)] += ms
        per_kernel[event.name] += ms
        launches += 1
    top = sorted(per_kernel.items(), key=lambda item: -item[1])[:15]
    return {"ms_by_kind": dict(per_kind), "kernels_per_step": launches / 3,
            "top_kernels": [{"name": name[:160], "ms": ms} for name, ms in top]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", required=True)
    parser.add_argument("--regimes", type=Path, help="regime set (JSON, as for evaluate --regimes)")
    parser.add_argument("--regime", action="append", default=[],
                        help="regime ids to run (default: all, or the case itself)")
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--option", action="append", default=[], type=_option,
                        help="builder options for one baseline configuration, e.g. "
                             "experts=cutlass,pdl=1")
    parser.add_argument("--variant", action="append", default=[],
                        help="baseline variants (default: capture_safe_graph, "
                             "torch_compile_graph)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    case = select_cases("all", [args.case])[0]
    if args.regimes:
        case = replace(case, regimes=load_regimes(args.regimes))
    shapes = case.regime_cases() if case.regimes else [({"id": case.id}, case)]
    if args.regime:
        shapes = [(r, sub) for r, sub in shapes if r["id"] in args.regime]
    variants = tuple(args.variant) or ("capture_safe_graph", "torch_compile_graph")
    options = args.option or [{}]
    device = args.device
    out = args.output.open("x")

    import torch._inductor.config as inductor

    for regime, sub in shapes:
        print(f"== {regime['id']}", file=sys.stderr, flush=True)
        row: dict = {"regime": regime["id"], "case": sub.to_dict(),
                     "sol": estimate_case(sub), "gpu": torch.cuda.get_device_name(device),
                     "torch": torch.__version__}
        try:
            import flashinfer
            row["flashinfer"] = flashinfer.__version__
        except ImportError:
            row["flashinfer"] = None
        with torch.inference_mode():
            inputs = make_inputs(sub, secrets.randbits(32), device)
            expected = reference(sub, inputs)
            exact = oracle(sub, inputs)
            row["eager_reference"] = _measure(lambda v: reference(sub, v), inputs, device,
                                              2, 5)
            row["candidates"] = {}
            for spec in args.candidate:
                name, path = spec.split("=", 1)
                entry: dict = {"path": path}
                try:
                    start = time.perf_counter()
                    fn = _load_submission(Path(path), sub)
                    entry["correctness"] = _compare(expected, fn(inputs), sub, device, exact)
                    entry["build_and_first_call_ms"] = (time.perf_counter() - start) * 1000
                    entry["timing"] = _measure(fn, inputs, device, args.warmup, args.reps)
                    del fn
                except Exception as exc:
                    entry["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
                row["candidates"][name] = entry
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  candidate {name}: "
                      f"{entry.get('timing', {}).get('cuda_event_p50_ms', entry.get('error'))}",
                      file=sys.stderr, flush=True)
            row["baselines"] = {}
            best = (None, math.inf)
            for opts in options:
                inductor.triton.enable_pdl = bool(opts.get("pdl", False))
                torch._dynamo.reset()
                label = _label(opts) or "default"
                start = time.perf_counter()
                result = baselines.timing_baselines(sub, inputs, device, args.warmup, args.reps,
                                                    expected=expected, exact=exact,
                                                    variants=variants, options=opts)
                result["wall_s"] = time.perf_counter() - start
                row["baselines"][label] = result
                for variant, entry in result["variants"].items():
                    p50 = entry.get("timing", {}).get("cuda_event_p50_ms")
                    print(f"  {label} {variant}: {p50 or entry.get('unavailable', '')[:300]}",
                          file=sys.stderr, flush=True)
                    if p50 is not None and p50 < best[1]:
                        best = ((opts, variant), p50)
                gc.collect()
                torch.cuda.empty_cache()
                # A cumulative row after every configuration: a job that runs out of
                # time keeps what it measured (readers take the last row per regime).
                out.write(json.dumps(row | {"partial": True}, default=str) + "\n")
                out.flush()
            if best[0] is not None:
                (opts, variant), p50 = best
                row["best_baseline"] = {"options": opts, "variant": variant,
                                        "cuda_event_p50_ms": p50}
                if args.profile:
                    inductor.triton.enable_pdl = bool(opts.get("pdl", False))
                    torch._dynamo.reset()
                    step = baselines.build(sub, device, **opts)
                    if variant.startswith("torch_compile"):
                        step = torch.compile(step, mode=baselines.COMPILE_MODE,
                                             fullgraph=True, dynamic=False)
                    if variant.endswith("graph"):
                        step, _ = baselines._capture(step, inputs, device)
                    row["best_baseline"]["profile"] = _profile(step, inputs, device)
                    del step
        out.write(json.dumps(row, default=str) + "\n")
        out.flush()
        del inputs, expected, exact
        baselines._PACKED.clear()
        gc.collect()
        torch.cuda.empty_cache()
    out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
