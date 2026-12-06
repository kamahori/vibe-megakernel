# FLUX 3 Action chunk step on one Trainium2 NeuronCore

A bespoke NKI megakernel for `wam-chunk-step-flux3-action-7b-droid-trn2-nc1`. One `nki.jit`
call per `run()` computes the whole action chunk: 4 UniPC steps x 2 CFG passes, 5 mode blocks per
stream and 28 joint blocks, on one logical NeuronCore (LNC=2: two core programs with barriers on
their shared HBM scratch).

Written by a vibesys campaign (Claude Opus 5.5, `/vibesys:optimize --megakernel-divide-and-conquer`)
on 2026-12-05/06. This is commit `1170ed0` of the run's `vibesys/integration-2` branch (plans 1, 4,
5, 6, 8, 12, 13, 18 and 20 on the judged bootstrap). The run was stopped during round 3, before
vibesys measured and promoted this commit, so it was graded by hand afterwards.

## Grade (trusted evaluator, trn2.3xlarge, NeuronCore 0, `--network none`, 20 reps)

| | |
|---|---|
| status | `ok_provisional` |
| correctness | pass, 3 fresh seeds (actions rel. error 0.0063-0.0080 vs the BF16 reference's 0.0073-0.0090; video latent 0.0227-0.0237 vs 0.0252-0.0263) |
| launch audit | within budget: 1 NKI kernel call, 0 other device ops |
| step latency | **1748.8 ms** p50 (p95 1748.9 ms); first call incl. compile 148 s |
| eager PyTorch reference on the same core | 9790.9 ms p50 (round 2's grade) -> **5.60x** |

Full record: `grade-trn2-nc1.json` (the baseline was not re-timed in this grade, so its
`reference_timing` is empty).

Earlier official grades in the same run: round 2 graded the bootstrap `ab019f5` at 2623 ms
(3.73x). The agent's FLOPs-based speed limit for this core is about 1365 ms.

## Run

    python -m megabench evaluate --case wam-chunk-step-flux3-action-7b-droid-trn2-nc1 \
        --submission megabench/submissions/flux3_action_trn2_nc1/submission.py

`selftest_flux3.py` is the agent's on-device self-test at shrunk depths against the CPU reference.
