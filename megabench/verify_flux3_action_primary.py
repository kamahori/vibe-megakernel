"""Check ``tasks.flux3_action`` against Black Forest Labs' own flux-action code.

Builds flux-action's ``JointSingleSeq`` at a tiny geometry, loads this task's
synthetic weights into it, and runs ``policy._sample``'s reference path (ids from
``packing``/``positional``, ``sampling.cfg_two_pass``, ``sampling.cosmos_unipc_order2``)
on the same inputs. In FP32 both must agree to float rounding; in BF16 they differ
only by rounding (this task uses MegaBench's eager attention, flux-action SDPA).

    python -m megabench.verify_flux3_action_primary --src /path/flux-action/src

Only ``models/transformer.py``, ``models/positional.py``, ``processing/packing.py`` and
``inference/sampling.py`` are imported (needs ``einops``); package ``__init__`` files are
skipped, so the text encoder, VAE and policy dependencies are not needed.
"""
import argparse
import sys
import types
from dataclasses import replace
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=Path, required=True, help="flux-action's src/ directory")
parser.add_argument("--fp32-rtol", type=float, default=1e-5)
args = parser.parse_args()
for name in ("flux_action", "flux_action.models", "flux_action.processing", "flux_action.inference"):
    package = types.ModuleType(name)
    package.__path__ = [str(args.src.joinpath(*name.split(".")))]
    sys.modules[name] = package

from flux_action.inference import sampling  # noqa: E402
from flux_action.models.positional import batched_prc_action, batched_prc_vid, times_to_ids  # noqa: E402
from flux_action.models.transformer import JointSingleSeq, JointSingleSeqParams  # noqa: E402
from flux_action.processing import packing  # noqa: E402

from .cases import select_cases  # noqa: E402
from .tasks import flux3_action as fa  # noqa: E402
from .tasks.oracle import fp32_reference  # noqa: E402

base = select_cases("all", ["wam-chunk-step-flux3-action-7b-droid"])[0]
case = replace(base, params=base.params | {
    "hidden": 64, "heads": 2, "head_dim": 32, "mode_depth": 2, "single_depth": 2, "mlp_hidden": 96,
    "context_dim": 40, "text_tokens": 6, "null_text_tokens": 4, "latent_channels": 5,
    "latent_height": 3, "latent_width": 4, "pred_frames": 2, "action_dim": 3, "chunk": 4})
p = case.params
values = fa.make_inputs(case, 11, "cpu")

# ---- BFL model with MegaBench weights -----------------------------------------------------------
chans = fa.channels(case)
params = JointSingleSeqParams(
    in_channels=dict(chans), sequence={f"x_{m}": m for m in fa.CONTENT}, context_in_dim=p["context_dim"],
    hidden_size=p["hidden"], num_heads=p["heads"], depth=p["mode_depth"], depth_single_blocks=p["single_depth"],
    axes_dim=[p["head_dim"] // 4] * 4, mlp_ratio=p["mlp_hidden"] / p["hidden"], attn_mode="torch")
torch.manual_seed(0)
dit = JointSingleSeq(params).eval()
sd = dit.state_dict()
new = {}
for m in fa.CONTENT:
    new[f"emb_in.{m}.weight"] = values[f"emb_{m}"]
new["txt_in.weight"] = values["txt_in"]
new["time_in.in_layer.weight"] = values["time_in1"]
new["time_in.out_layer.weight"] = values["time_in2"]
for i, m in enumerate(fa.STREAMS):
    new[f"early_stream_modulations.{m}.lin.weight"] = values["early_mod"][i]
    new[f"single_stream_modulations.{m}.lin.weight"] = values["single_mod"][i]
    for d in range(p["mode_depth"]):
        pre = f"txt_mode_blocks.{d}" if m == "txt" else f"content_mode_blocks.{m}.{d}"
        for ours, theirs in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "attn_out"),
                             ("mlp_in", "mlp_in"), ("mlp_out", "mlp_out")):
            new[f"{pre}.{theirs}.weight"] = values[f"mode_{ours}"][i, d]
        new[f"{pre}.norm.query_norm.scale"] = values["mode_q_norm"][i, d]
        new[f"{pre}.norm.key_norm.scale"] = values["mode_k_norm"][i, d]
for l in range(p["single_depth"]):
    for ours, theirs in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "attn_out"),
                         ("mlp_in", "mlp_in"), ("mlp_out", "mlp_out")):
        new[f"single_blocks.{l}.{theirs}.weight"] = values[f"single_{ours}"][l]
    new[f"single_blocks.{l}.norm.query_norm.scale"] = values["single_q_norm"][l]
    new[f"single_blocks.{l}.norm.key_norm.scale"] = values["single_k_norm"][l]
for m in ("video", "action"):
    new[f"final_layer.{m}.adaLN_modulation.1.weight"] = values[f"final_mod_{m}"]
    new[f"final_layer.{m}.linear.weight"] = values[f"final_{m}"]
unknown = set(new) - set(sd)
assert not unknown, unknown
untouched = [k for k in sd if k not in new]
# Only the zero-input vector_in and the discarded conditioning-stream heads keep their own init.
assert all(k.startswith(("vector_in.", "final_layer.video_cond", "final_layer.action_cond")) for k in untouched), untouched
sd.update(new)
dit.load_state_dict(sd)


def bfl_sample(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """policy._sample's non-prepared path for the DROID default profile."""
    model = dit.to(dtype)
    fps, scale = float(p["fps"]), float(p["action_scale"])
    hw = (p["latent_height"], p["latent_width"])
    n_pred = p["pred_frames"]
    video_noise = values["video_noise"].T.reshape(1, p["latent_channels"], n_pred, *hw)
    x_video, x_video_ids = batched_prc_vid(video_noise, packing.video_time_ids(n_pred, 1, 1, fps=fps))
    times = packing.default_action_times(1, p["chunk"], fps)
    x_action, x_action_ids = batched_prc_action(values["action_noise"].T[None], times_to_ids(times))
    cond_latent = values["video_cond"].T.reshape(1, p["latent_channels"], 1, *hw)
    video_cond, video_cond_ids = batched_prc_vid(cond_latent.to(torch.bfloat16), packing.video_time_ids(1, 0, 1, fps=fps))
    state = values["state"][None]
    action_cond, action_cond_ids = batched_prc_action((state[:, None] * scale).transpose(1, 2),
                                                      times_to_ids(torch.zeros(1, 1)))
    flow = {"x_video": x_video, "x_action": x_action}
    fixed = {"x_video_ids": x_video_ids, "x_action_ids": x_action_ids,
             "x_video_cond": video_cond.to(dtype), "x_video_cond_ids": video_cond_ids,
             "x_video_cond_timesteps": torch.zeros(1, video_cond.shape[1]),
             "x_action_cond": action_cond.to(dtype), "x_action_cond_ids": action_cond_ids,
             "x_action_cond_timesteps": torch.zeros(1, action_cond.shape[1]),
             "vector": torch.zeros(1, params.vec_in_dim, dtype=dtype)}
    guidance = {"x_video": float(p["video_guidance"]), "x_action": float(p["action_guidance"])}

    def ctx(text):
        packed = packing.pack_text(text[None].to(dtype))
        return packed["ctx"], packed["ctx_ids"]

    ctx_c, ctx_uc = ctx(values["text"]), ctx(values["null_text"])

    def predict(samples, t):
        t = float(t) / 1000.0 if isinstance(t, torch.Tensor) and not t.is_floating_point() else float(t)
        timesteps = {"x_video_timesteps": torch.full((1, samples["x_video"].shape[1]), t),
                     "x_action_timesteps": torch.full((1, p["chunk"]), t)}
        model_in = {k: v.to(dtype) for k, v in samples.items()}
        pred = sampling.cfg_two_pass(model, model_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
        return {k: v.float() for k, v in pred.items()}

    with torch.no_grad():
        out = sampling.cosmos_unipc_order2(flow, predict, n_steps=p["denoise_steps"], shift=float(p["sampler_shift"]))
    return {"actions": out["x_action"][0].float() / scale, "video_latent": out["x_video"][0].float()}


def rel(a, b):
    return float((a - b).norm() / b.norm())


ours32 = fp32_reference(fa, case, values)
theirs32 = bfl_sample(torch.float32)
with torch.no_grad():
    ours16 = fa.reference(case, values)
theirs16 = bfl_sample(torch.bfloat16)
for k in ("actions", "video_latent"):
    print(f"{k:13s} fp32 ours-vs-BFL rel {rel(ours32[k], theirs32[k]):.2e} | bf16 ours-vs-BFL rel "
          f"{rel(ours16[k], theirs16[k]):.2e} | bf16-vs-fp32 (ours) {rel(ours16[k], ours32[k]):.2e} "
          f"(BFL) {rel(theirs16[k], theirs32[k]):.2e} | norm {float(ours32[k].norm()):.3g}")
worst = max(rel(ours32[k], theirs32[k]) for k in ours32)
print("PASS" if worst < args.fp32_rtol else "FAIL", f"FP32 max relative difference {worst:.2e}")
sys.exit(0 if worst < args.fp32_rtol else 1)
