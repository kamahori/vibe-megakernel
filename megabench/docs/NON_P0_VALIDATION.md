# Non-P0 synthetic tier

These tasks use seeded synthetic weights at the catalog's full model geometry,
matching the P0 tier. They do not claim checkpoint accuracy. Immutable model
revisions, configuration hashes, source hashes, and sampled native checkpoint
tensor layouts are recorded in [`model_specs.json`](../tasks/model_specs.json).
The current scoring gate is `Case.ready` in [`cases.py`](../cases.py).
Full Kimi-K3 decode is deferred at the user's request; it remains visible and
disabled. Two single-layer Kimi-K3 EP8 cases are enabled instead, as are the
two MegaMoE EP8 layer cases and their two single-GPU counterparts.

| Case | Implementation and timed boundary | Validation and current gate |
| --- | --- | --- |
| GPT-OSS-20B | All 24 layers, native MXFP4 experts, YaRN, sinks, alternating sliding/full attention, logits and KV writes | Independent upstream decoder and native-format tests; full B200 geometry passed three seeds; enabled |
| Qwen3.5-0.8B | All 24 layers, 18 GatedDeltaNet and six GQA layers, convolution/recurrent/KV state | Independent upstream recurrence and three-step decoder rollout; full B200 geometry passed three seeds; enabled |
| Gemma 3 4B vision-conditioned decode | Synthetic full SigLIP encoder, projector and multimodal prefill build the fixture; all 34 text layers are timed | Upstream vision/projector/prefill checks and image dependence; full B200 geometry passed three seeds; enabled |
| Llama 3.1 8B + EAGLE3 full iteration | Actual draft head, proposal tree, full target verification, greedy acceptance, both KV commits/rollback and next-draft features | Upstream target ancestor-mask/features tests, K=2/4/8 and partial/full/reject acceptance; full B200 K=4 run passed; enabled |
| Gemma 3 27B TP2 | All 62 layers with vocabulary/head/intermediate shards and live TP reductions | CPU and full two-B200 outputs match the independent serial decoder for both seeds; enabled |
| Qwen3-30B-A3B TP2/EP2 | All 48 layers, contiguous EP expert ownership, TP attention/FFN and distributed greedy token | CPU and full four-B200 logits, KV and global expert IDs match the independent serial decoder for both seeds; enabled |
| DeepSeek-V3.2 TP8 (contexts 128, 4K, 32K) | Real FP8 checkpoint and prefilled prompt caches; TileRT-style cosine/relative-L2 gate. All 61 layers in TileRT 0.1.6 decode numerics: block FP8 weights, FP8 activations only for q_a/kv_a/indexer-wk, BF16 latent/rope/index-key caches, BF16 Hadamard indexer, grouped routing and shared expert, FP32 logits | Independent expanded MLA, upstream indexer (exact selection and key writes), YaRN, routing and quantization tests; CPU TP rollouts and candidate harness pass; eight-B200 verification of the TileRT numerics pending; enabled |
| GLM-5.2-FP8 TP8 | All 78 layers, block FP8 weights, MLA, scheduled full/shared indexers and MoE | Independent expanded MLA, FP8 and routing tests; CPU TP and candidate harness pass; full eight-B200 three-step rollouts pass both seeds with exact replicated-state agreement; enabled |
| GLM-5.3-Flash TP4 | All 45 layers: mHC (4 streams, 20 Sinkhorn iterations), 34 KDA and 11 NoPE MLA/DSA layers, block FP8 weights, 288-expert MoE | Pinned transformers 5.17.0 `Glm5NextTextModel` decode matches every output for three seeds; CPU TP2/TP4 rollouts and candidate harness pass; full four-B200 three-step rollout passes with exact replicated-state agreement; enabled |
| Kimi-K3 layer EP8 (KDA layer 61, MLA layer 63) | One mid-block layer per attention variant: attention residuals, DP attention over 8 sequences per rank, EP8 MXFP4 experts with all-to-all dispatch/combine, latent norm/up and shared experts | Matches the whole-model Kimi reference's layer slice; CPU 2/8-rank all-to-all equals the serial 64-sequence batch; candidate harness passes; full eight-B200 EP8 outputs equal the serial run bit for bit for both seeds; enabled |
| Kimi-K3 TP16 | All 93 layers, 69 KDA/24 gated MLA, attention residuals, BF16 latent/shared paths and native MXFP4 routed experts | Official pinned decoder/FLA oracle, eight-step independent KDA recurrence and 16-rank CPU protocol pass; deferred by request; disabled |
| CSM-1B audio frame | Previous-frame code embedding, all 16 backbone layers with KV append, codebook 0, then 31 sequential depth-decoder steps with per-codebook heads | Pinned transformers `CsmForConditionalGeneration` matches greedy codes and teacher-forced logits on CPU; teacher-forced grading accepts at most four near-greedy departures; full B200 upstream comparison and candidate harness pass; enabled |
| π0.5 action chunk | Untimed SigLIP/PaliGemma prefix fixture; ten timed Euler steps of the 18-layer action expert with adaRMS time conditioning | Pinned LeRobot `PI05Pytorch` matches end to end on CPU (relative L2 0.0013 at reduced geometry); full B200 candidate harness passes; enabled |
| Waypoint-1.5-1B latent frame | Four denoise passes and the σ=0 cache-commit pass over 512 tokens, local and dilated global rolling KV, controller fusion layers | Clean-room reference; pinned upstream `model.py`/`modular_blocks.py` match in FP32 (relative K/V write error 2.5e-7) and BF16 on CPU; full B200 candidate harness passes; enabled |
| MegaMoE DeepSeek-V4-Pro EP8 (512, 4,096 tokens per rank) | Routed experts only: FP8 dispatch, FP8×MXFP4 gate/up, clamped SwiGLU, weighted per-32 FP8 requantization, down projection, combine | Pinned DeepGEMM quantizers and Transformers `DeepseekV4Experts` agree with the unquantized path to 7e-5; CPU and full eight-B200 EP8 outputs equal the serial run bit for bit for both seeds and both sizes; candidate harness passes; enabled |
| MegaMoE DeepSeek-V4-Pro single GPU (48 experts, 512 and 4,096 tokens) | Same routed-expert math as EP8 without dispatch/combine communication; weights and shapes of one EP8 rank's local experts, statistically equivalent load (fresh top-6-of-48 routing, exactly 6T rows) | Runs the EP8 cases' serial reference path with no process group; CPU harness passes; one-B200 harness with the reference submission passes correctness; enabled |

The full EAGLE iteration consumes target features entering layers 2, 16 and
29, matching the pinned EAGLE implementation. The corrected taps agree with
upstream hidden states on CPU. A fresh full-B200 run also passed all three
seeded/full/one-token acceptance scenarios with these feature taps.

## Reference contracts

Conventional KV writes contain this step's writes, without mutating input
caches. Compressed MLA KV/position and DSA index state are replicated across
TP ranks. Vocabulary logits are rank-local; `next_token` is the global greedy
token. Kimi convolution and V-first FP32 recurrent state are head-sharded.
Reset fixtures clear both conventional/compressed and recurrent history.

Frontier FP8 payloads and FP32 block/activation scales remain separate runtime
inputs; the reference performs activation quantization and dequantization
inside the timed call. DeepSeek caches are BF16 without scales, and its outputs
omit `kv_scale_write`/`index_scale_write`; GLM keeps native FP8 caches. GPT-OSS uses its native input/output expert orientation;
Kimi uses native row-major MXFP4/E8M0 groups of 32. No dequantized expert weights
or precomputed timed decoder activations are supplied to candidates.

Distributed evaluation initializes one process per device and supplies live
TP/EP handles in `case['execution']` before calling `build`. Every trial uses
a shared fresh seed, validates all output keys/dtypes/devices and input
preservation, propagates rank-local failures, and reports the slowest rank
for each timed repetition. Worker timeouts terminate the owned process group.
The one-launch budget applies per rank and includes communication kernels.
Eager references use many launches and serve as correctness/timing baselines;
passing their correctness checks does not produce a fused-candidate score.

## DeepSeek-V3.2 real weights and TileRT-style gate

The DeepSeek cases read the real FP8 checkpoint
(`deepseek-ai/DeepSeek-V3.2` at revision `a7e62ac0`, recorded in
`Case.checkpoint`) instead of seeded synthetic weights. With synthetic
weights at full depth the step was numerically chaotic: a one-ulp change
flipped expert routing or a sparse selection somewhere in 61 layers, so only
a bit-exact copy of the reference passed. Real weights are well conditioned.

The cache prefix is real as well. Each case has four prompts: fixed windows
of the checkpoint's own chat-encoded transcripts (`encoding/test_output*.txt`),
each starting with BOS. Their latent, rope and index-key caches come from a
one-time eight-GPU prefill (causal MLA with the indexer's top-2,048 mask, as in
DeepSeek's `inference/model.py`). A trial seed selects the prompt, and the decode
token is the prompt's next token. Weights are loaded once per worker process
and shared by all trials.

The checkpoint resolves from `$MEGABENCH_DEEPSEEK_V32_CHECKPOINT` (a snapshot
directory) or the Hugging Face cache (`HF_HUB_CACHE`) at the pinned revision.
Caches go to `$MEGABENCH_CACHE_DIR/deepseek-v32/<revision>/` (default
`~/.cache/megabench`). Build them once inside an eight-GPU allocation. One
pass over the weights prefills every prompt of the listed cases:

```bash
hf download deepseek-ai/DeepSeek-V3.2 --revision a7e62ac04ecb2c0a54d736dc46601c5606cf10a6
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m megabench.prepare_deepseek_v32 --case deepseek-v32-step \
  --case deepseek-v32-step-ctx4k --case deepseek-v32-step-ctx32k
```

The prepare log reports each prompt's teacher-forced next-token accuracy and
mean NLL as a sanity check on the weights.

With `evaluate --docker-image`, the runner mounts the checkpoint's repository
and the case's cache directory read-only and points both variables at them.

Their gate (`Case.gate = "tilert"`, `harness.correctness.tilert_metrics`)
uses TileRT's accuracy metrics, cosine similarity and relative L2 error
(`tilert/utils.py`). TileRT applies them per operator against golden
forwards and publishes no thresholds or end-to-end gate. Applying them to a
whole decode step, and the rules below, are MegaBench's choice. They replace
the element-wise BF16 band:

- A floating output passes if its cosine similarity is at least
  `TILERT_MIN_COSINE` (0.98) and its relative L2 error at most
  `TILERT_MAX_RELATIVE_L2` (0.20), measured against either the FP32 oracle or
  the BF16 reference. Logit sums are reduced over the vocabulary shards.
  TileRT 0.1.6 passes all 12 prompt windows. Its worst logits are cosine
  0.990 / relative L2 0.148 (`-ctx32k`, seed 0), and the reference's own
  worst drift from the oracle is 0.985 / 0.175 (`-ctx4k`, seed 0).
- Cache writes (`kv_write`, `pe_write`, `index_k_write`) are graded over the
  first `TILERT_GRADED_LAYERS` (4) layers: the three dense layers and the
  first MoE layer. Metrics over all 61 layers are reported, not graded.
  Near-tie sparse-selection and routing flips compound with depth. On one 4K
  prompt the BF16 reference itself reaches cosine 0.87 / relative L2 0.52
  against the oracle over all layers, and 0.986 / 0.16 in its logits. Over
  the first four layers it stays within 2.3% relative L2 on every prompt.
  The logits still check the whole step.
- `next_token` passes if it equals the BF16 reference's or the oracle's token,
  or if its oracle logit is within the near-tie margin of the oracle's maximum.
- `sparse_indices` and `expert_ids` are reported as recall against the
  reference, not graded. So sparse attention, other summation orders and
  FP8 GEMMs that legitimately flip a near-tie selection can pass.

Shapes, dtypes, devices and input preservation are still enforced.

## TileRT comparison (DeepSeek-V3.2)

The DeepSeek cases follow [TileRT](https://github.com/tile-ai/TileRT) 0.1.6's
non-MTP B=1 decode numerics so that TileRT can be graded and timed on the same
task. TileRT drives eight GPUs from one host process and cannot run as a
per-rank submission. [`probes/tilert_dsv32_probe.py`](../probes/tilert_dsv32_probe.py)
instead feeds it the case's weights (converted in memory by TileRT's own
checkpoint transforms), the cache prefix and the token. It runs one step at
position `context` and grades it with the case's gate, as a candidate's
outputs are. It times host latency with
all devices synchronized. Compare its `host_p50_ms` with a candidate's
`candidate_timing.host_p50_ms` (slowest rank per repetition).

Two numerics differ from TileRT and are covered by the gate: TileRT
re-quantizes q_a/kv_a weights per K block on its seven attention devices, and
rounds each weighted routed expert's rank-local partial to BF16, which is not
TP-invariant. TileRT keeps sparse indices and expert IDs only for the last
layer, so the probe reports those rather than grading them. The comparison
excludes TileRT's MTP speculation (its headline tokens/s), sampling and prefill.

TileRT needs its own environment (`torch==2.11.0+cu130`; the wheel targets
CUDA 13.2 SASS for sm_100). Inside an eight-GPU allocation:

```bash
uv venv --python 3.12 reproductions/TileRT/.venv
uv pip install --python reproductions/TileRT/.venv/bin/python torch==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install --python reproductions/TileRT/.venv/bin/python tilert==0.1.6.post3
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m megabench.probes.tilert_dsv32_probe reference --case deepseek-v32-step-ctx4k \
  --output /path/run/reference
reproductions/TileRT/.venv/bin/python -m megabench.probes.tilert_dsv32_probe tilert \
  --case deepseek-v32-step-ctx4k --reference /path/run/reference \
  --output /path/run/tilert.json
```

The `tilert` step checks a digest of the rebuilt inputs against the reference
run, so any input drift between the two environments fails loudly. Both
environments need the checkpoint and the prepared caches.

The new families do not yet have speed-of-light traffic models. Their SOL
output explicitly reports unavailable rather than borrowing a P0 formula.

## Reproduce the checks

Use the repository environment (PyTorch 2.13.0+cu130 and Transformers 5.17.0
for the recorded checks). CPU multi-process tests need permission to
create local process-group sockets and do not require CUDA:

```bash
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s megabench/tests -t . -v
.venv/bin/python -m megabench.verify_storage --output /tmp/frontier-storage.json
```

`verify_storage` counts input tensors using meta shapes; it does not measure
GPU allocation or transient execution peaks. Current native input storage
per rank is 86,026,008,968 bytes for DeepSeek TP8, 94,925,899,592 for GLM TP8,
and 108,308,019,073 for Kimi TP16. Kimi TP8 needs 205,114,366,457 bytes before
temporary allocations, exceeding a 192 GB B200's capacity.
The full unsharded native inputs also total 1,560,403,229,833 bytes, exceeding
the eight GPUs' aggregate 1,538,126,774,272 bytes before runtime buffers.
Reducing replicated storage alone therefore cannot fit this model entirely
in GPU memory here.

Download the three official files at the exact URLs recorded under Kimi's
`source_files` in `model_specs.json`, then run:

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m megabench.verify_kimi_primary \
  --model-source /path/modeling_kimi_linear.py \
  --config-source /path/configuration_kimi_k3.py \
  --fla-source /path/naive.py --output /tmp/kimi-primary.json
```

The script checks every source hash before extracting the official decoder
math. CPU adapters replace GPU convolution and dispatch with PyTorch and
FLA's pinned naive KDA recurrence. The original MLA, router, latent MoE,
SiTU and attention residual blocks execute unchanged at development geometry.
Seeds 17/18 cover continuing/reset state; maximum logit errors are
3.0398369e-6 and 1.2069941e-6 in the single-step report. The newer three-step
rollouts validate greedy IDs, routing sets, native MLA writes, both KDA state
types and cache lengths after each commit; the maximum logit error across
both trajectories is 6.3478947e-6. Frontier protocol checks also default to
three committed steps. Development-geometry TP2 rollouts pass for DeepSeek,
GLM and Kimi, and Kimi's 16-rank CPU rollout passes both seeded histories.
DeepSeek and GLM also pass eight-rank CPU rollouts with development dimensions
that retain full native 128-channel FP8 blocks in every TP slice.
Every rollout also checks exact agreement on raw bytes of the replicated
native state across ranks, including paired FP8 payloads and scales.
DeepSeek and GLM also match their upstream DSA indexer implementations with
native activation quantization and partial-context selection; selected IDs
and emitted FP8 key/scale payloads agree exactly. This checks actual sparse
selection rather than relying on the short full-model context, where every
cached token fits inside the default indexer top-k budget.

Run full CUDA work inside a scheduler allocation with the required cards.
These are commands for the batch script, not direct interactive GPU runs:

```bash
.venv/bin/python -m megabench.verify_non_p0 \
  --case gptoss-step-20b-b1-s128 --case hybrid-step-qwen35-08b-b1-s128 \
  --device cuda:0 --trials 3 --output /path/single-gpu.json
.venv/bin/python -m megabench.verify_non_p0 \
  --case vl-decode-step-gemma3-4b-b1-s128 \
  --case spec-full-iteration-llama31-8b-k4 \
  --device cuda:0 --trials 3 --output /path/vision-spec.json
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m megabench.tests.distributed_probe --case distributed-step-gemma3-27b-tp2 \
  --device cuda --full --trials 2 --output /path/gemma-tp
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m megabench.tests.distributed_probe --case distributed-step-qwen3-30b-a3b-tp2-ep2 \
  --device cuda --full --trials 2 --output /path/qwen-tp-ep
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m megabench.verify_frontier --case deepseek-v32-step \
  --device cuda --full --trials 2 --output /path/deepseek
```

Use `--case glm52-step` with eight ranks, `--case glm53-flash-step` with four,
or `--case kimi-k3-step` with sixteen ranks for the other full frontier checks.
The Kimi layer cases use their own verifier, which compares the EP all-to-all
result with a serial single-rank run of all 64 sequences, at full geometry too:

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m megabench.verify_kimi_layer --case kimi-k3-kda-layer-ep8 \
  --device cuda --full --trials 2 --output /path/kimi-kda-layer
```

MegaMoE uses the same pattern: every rank's EP8 output must equal its slice of
a serial run holding all 8×`tokens` tokens and every expert. The single-GPU
multimodal cases check their primary sources with their own probes and their
full geometry through the harness:

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m megabench.verify_megamoe --case megamoe-layer-deepseek-v4-pro-ep8-t4096 \
  --device cuda --full --trials 2 --output /path/megamoe-t4096
.venv/bin/python -m megabench.verify_csm_primary --full --device cuda
.venv/bin/python -m megabench.verify_pi05_primary --src /path/lerobot --output /path/pi05.json
.venv/bin/python -m megabench.verify_waypoint_primary --src /path/Waypoint-1.5-1B
.venv/bin/python -m megabench.verify_megamoe_primary --src /path/DeepGEMM \
  --output /path/megamoe-primary.json
```

The π0.5, Waypoint and MegaMoE probes take local checkouts of the pinned
upstream sources and check every file's sha256 against `model_specs.json`
before using it.
 Omit `--full` and use `--device cpu`
for development protocol checks. A one-GPU allocation can separately run
`python -m megabench.verify_kimi_shard --output /path/kimi-shard.json`; its
report explicitly sets `full_distributed_decode_verified` to false.
Reports use exclusive creation to preserve previous experiment data.

## Recorded hardware evidence

The local campaign is
`experiments/2026-10-06/22-39-46-nonp0-readiness/` (ignored run artifacts).
B200 jobs 4141/4144 completed successfully on PyTorch 2.13/CUDA 13.0.
Three-seed eager CUDA-event medians were 84.949–85.555 ms for GPT-OSS,
13.299–13.326 ms for Qwen3.5 and 27.218–27.351 ms for conditioned Gemma.
The earlier EAGLE run measured 61.135–61.333 ms before correcting feature taps.
Fresh job 4168 passed the corrected contract and measured 60.987–61.440 ms
across the seeded/full/one-token acceptance scenarios.
These are synthetic eager reference timings,
not optimized serving baselines or megakernel speedups.

Initial full P2 jobs 4153/4154 rejected only FP32 accumulation roundoff
(maximum logit errors 2.15e-5/5.79e-5) because the new cases inherited zero
tolerances. Their explicit tolerances now match the MoE/Gemma P0 tier
(atol=rtol=0.003; BF16 rtol=0.008). Corrected full B200 jobs 4157/4158 passed
both seeds on every rank against the independent serial decoder, including
global expert IDs for Qwen. Worst-rank CUDA-event medians were
78.633–78.943 ms for Gemma TP2 and 61.536–75.282 ms for Qwen TP2/EP2.
Maximum logit errors were 2.15173e-5 and 5.93066e-5 respectively.
Non-oracle ranks peaked at 29.903 GB allocated for Gemma and 16.714 GB for
Qwen; rank zero also held the full serial oracle and peaked at 86.810 GB and
78.439 GB respectively. Profiler traces include collectives and 7,350
device events per Gemma rank and 6,766–6,926 per Qwen rank. These eager
references fail the one-launch budget, as expected; correctness readiness
does not certify a fused candidate.

Eight-B200 frontier jobs 4160/4161 completed successfully in 17:25 and 18:31.
Each rank passed both seeds and all three committed steps at contexts 128,
129 and 130, including deterministic outputs, finite values, input preservation,
runtime-token dependence and exact raw-byte agreement on replicated native
KV/index payloads and scales. The full reports retain the catalog geometry
and the timing context of 128. Independent mathematical/source oracles and
serial comparisons run at development geometry; the full GPU runs validate
execution and protocol rather than comparing against a full unsharded model.

Worst-rank eager CUDA-event medians were 490.730–663.316 ms for DeepSeek
and 435.918–572.605 ms for GLM. Native inputs occupied 86.026 GB and
94.926 GB per rank; measured allocated peaks were 86.579 GB and 95.526 GB,
with reserved peaks of 87.294 GB and 95.798 GB. Reference launch audits
recorded 63,541 and 57,579 device events per rank respectively, including
communication, so these eager baselines fail the one-launch candidate budget.
Input construction took 99.5–155.2 seconds per rank/seed and remains outside
the timed decoder step. All eight requested non-P0 tasks are now enabled;
Kimi remains deferred.

Kimi shard job 4163 was canceled after the user deferred that task.

### GLM-5.3-Flash and Kimi-K3 layers

Campaign `experiments/2026-10-08/16-36-37-glm53-flash-gpu-validation/`.
Four-B200 job 4784 passed the full GLM-5.3-Flash three-step rollout (contexts
128–130) on every rank in 12:18. Inputs occupy 80.34 GB per rank and build in
48 s; allocated peaks were 80.76 GB. The eager reference took 260.9 ms
(CUDA-event median) and recorded 42,158 device events per rank. Harness job
4785 ran the reference submission: correctness passed and the launch gate
failed, as expected, with a 310 GiB host peak.

At full depth the BF16 reference is far from the FP32 oracle: relative L2
errors are 0.79 for logits, 0.56 for MLA latents, 0.74 for index scores and
0.22–0.27 for KDA state. FP8 activation quantization amplifies BF16 rounding
differences layer by layer. Since the band is `noise_factor` times this error,
it is loose for this case; review candidate outputs rather than relying on
the band alone.

Campaign `experiments/2026-10-08/16-56-00-kimi-k3-layer-gpu-validation/`.
Eight-B200 job 4795 ran `verify_kimi_layer --full` for both layer cases with
two seeds. On every rank, the EP8 all-to-all outputs (residual prefix, state
writes and expert IDs) were bitwise equal to rank 0's serial run of all 64
sequences with all 896 experts. The reference was deterministic, preserved
its inputs and depended on the expert weights. Inputs occupy 3.29 GB (KDA) and
2.81 GB (MLA) per rank. Eager reference CUDA-event medians were 47.1–57.2 ms
and 46.0–59.4 ms. The reference submission passed harness correctness on all
ranks and failed the launch gate with 3,640–4,746 device events per rank.

An earlier job 4787 used batched projections. GPU BF16 GEMMs round
differently for 8 and 64 rows, so the EP and serial results differed. The
reference now computes dense projections one token at a time, as the whole-model
Kimi reference does. Expert GEMMs see the same rows in both layouts.

### MegaMoE EP8 layers

Campaign `experiments/2026-10-08/22-30-00-multimodal-megamoe-gpu-validation/`.
Eight-B200 job 4889 (commit 125d175 with the two cases set ready) ran
`verify_megamoe --full` and the harness with the reference submission for
both sizes. For both seeds, every rank's EP output equaled its slice of the
serial run bit for bit, at 3,072 and 24,576 routed rows per rank. The BF16
reference differed from the FP32 oracle by 1.32% relative L2 (max absolute
error 0.98–1.11 against peaks of 62–66). Rank 0, which also holds the serial
oracle, peaked at 16.5 GB (t512) and 25.5 GB (t4096) allocated; other ranks at
3.1 GB and 4.7 GB. The harness passed correctness on all ranks for two
seeds. The slowest rank's eager CUDA-event median was 67.8 ms (t512) and
75.2 ms (t4096), with 3,293–3,307 kernels per rank, so the
reference is `non_megakernel`, as expected. Each verify step took about a
minute and each harness run about 45 s; the job took 3 min 35 s.

### MegaMoE single-GPU layers

The single-GPU cases use the serial reference path that the EP8 validation
above checked against the EP run. On one B200 the harness ran the reference submission
on both cases. Correctness passed in 3 of 3 trials for each, with 1.32%
relative error against the oracle (as on EP8). The CUDA-event median was
62.5 ms (t512) and 68.9 ms (t4096), with 3,281 and 3,287 kernels, so the
reference is `non_megakernel`, as expected. The CUDA Graph baseline is
unavailable because the reference synchronizes with the host.

### DeepSeek-V4.1-Flash DSpark iteration

Eight B300 SXM6 GPUs (sm_103, PyTorch 2.14.1/CUDA 13.0), 2026-11-16. Inputs
take about 66 GB per rank, including the two full-size Engram tables (384M
rows each, split by rows), and generate in about 5 s; the eager reference runs
in about 5 s warm and the FP32 oracle in about 3 s, peaking at 68 GB per rank.
The harness with `examples/reference_submission.py` passed correctness on all
ranks for the three trial scenarios (natural rejection, full acceptance, a
two-token prefix). Its CUDA-event median was 747 ms with about 66,000 kernels
per rank, so the reference is `non_megakernel`, as expected. Gate calibration
is described in [REFERENCE_PRECISION.md](REFERENCE_PRECISION.md#deepseek-v41-flash-dspark-iteration).

The B=8 case (`-b8`, 48 verify rows; same machine, 2026-11-17) generates eight
independent caches from the same weights. Its batch-1 slice equals the B=1 case
bit for bit, and a batch of three equals three single-sequence runs in every
integer output. Over six eight-GPU seeds (two per trial scenario, with ragged
prefixes 2, 3, 4, 5, 0, 1, 2, 3), the reference, the FP32 oracle and the
alternative schedule passed every trial, and the same broken variants failed
as at B=1. Selection recall is computed per verify row; pooling a sequence's
six rows let an inverted indexer keep 0.88 recall, and per row it scores 0.

### CSM-1B, π0.5 and Waypoint-1.5

Same campaign. One-B200 job 4888 (commit 125d175 with the cases set ready) ran
the harness with the reference submission on each case. Correctness passed for
two seeds, and each BF16 reference was within the FP32 oracle band. Relative L2
against the oracle was 2.7–2.9% for CSM logits (1.7–1.9% for its KV writes),
0.29–0.31% for π0.5 actions, and 0.56–0.58% for the Waypoint latent
(0.9–1.1% for its KV writes). Eager CUDA-event medians were 100.7 ms (CSM),
118.1 ms (π0.5) and 242.0 ms (Waypoint), with 10,280, 14,246 and 11,652
kernels respectively, so each reference is `non_megakernel`.

The same job's full-geometry CSM upstream comparison failed seed 17. Its only
code difference was codebook 31, where upstream's top two logits are an exact
tie. Our logits differed from upstream's by at most 0.039, a few BF16 ULPs.
Upstream's own incremental and teacher-forced passes differ from each other
by the same amount (0.047 max, 0.9% relative L2). Diagnostic jobs 4906/4907
confirmed this and showed that both implementations are deterministic; KV
writes match exactly. `verify_csm_primary` now scales its logit band by that
upstream self-disagreement instead of an elementwise tolerance. With that
change, job 4908 passed both seeds at full geometry; seed 18 matches upstream
bit for bit.
