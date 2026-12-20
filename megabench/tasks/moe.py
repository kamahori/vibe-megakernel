"""Full Qwen3-30B-A3B synthetic-weight MoE decode fixture and oracle."""

from __future__ import annotations

import torch

from .references.moe import MoeConfig, MoeRefDecoder, batched_moe_step
from .references.qwen3 import rope_tables

from ..cases import Case
from .common import fill_layer_weights, random_norm, random_weight


WEIGHT_NAMES = (
    "ln1", "ln2", "fnorm", "wq", "wk", "wv", "wo", "qn", "kn",
    "wrt", "wg", "wu", "wd", "embed", "lm_head",
)


def config(case: Case) -> MoeConfig:
    p = case.params
    return MoeConfig(
        hidden=p["hidden"], layers=p["layers"], q_heads=p["q_heads"],
        kv_heads=p["kv_heads"], head_dim=p["head_dim"],
        experts=p["experts"], topk=p["topk"], moe_inter=p["intermediate"],
        vocab=p["vocab"], max_seq=p["context"] + 1,
    )


def _batched(case: Case) -> bool:
    """Batch > 1 or explicit per-sequence KV lengths: the dense task's batched layout
    (token [B], caches [L, B, S, KVH, D], context_lens [B])."""
    return case.params["batch"] != 1 or bool(case.contexts)


def _cache(g: torch.Generator, device: str, shape: tuple[int, ...], d: int,
           batched: bool) -> torch.Tensor:
    """A KV cache. Batched caches are drawn one layer at a time: one FP32 draw of a
    64-sequence 7k-token cache is 44 GB next to 61 GB of weights. The batch-one draw
    is unchanged, so its inputs stay bit-identical."""
    if not batched:
        return random_weight(g, device, shape, d)
    out = torch.empty(shape, dtype=torch.bfloat16, device=device)
    for layer in range(shape[0]):
        out[layer] = random_weight(g, device, shape[1:], d)
    return out


def make_inputs(case: Case, seed: int, device: str) -> dict[str, torch.Tensor]:
    p, cfg = case.params, config(case)
    batched, batch = _batched(case), p["batch"]
    if case.contexts and (len(case.contexts) != batch or max(case.contexts) > p["context"]):
        raise ValueError(f"{case.id}: contexts must list {batch} lengths <= context")
    g = torch.Generator(device=device).manual_seed(seed)
    h, layers, inter, d, experts = (cfg.hidden, cfg.layers, cfg.moe_inter,
                                    cfg.head_dim, cfg.experts)
    qdim, kdim = cfg.q_heads * d, cfg.kv_heads * d
    cache_shape = ((layers, batch, p["context"], cfg.kv_heads, d) if batched
                   else (layers, p["context"], cfg.kv_heads, d))
    out = {
        "token": torch.randint(cfg.vocab, (batch,) if batched else (), generator=g,
                               device=device, dtype=torch.int64),
        "ln1": random_norm(g, device, (layers, h)),
        "ln2": random_norm(g, device, (layers, h)),
        "fnorm": random_norm(g, device, (h,)),
        "wq": fill_layer_weights(g, device, (layers, qdim, h), h),
        "wk": fill_layer_weights(g, device, (layers, kdim, h), h),
        "wv": fill_layer_weights(g, device, (layers, kdim, h), h),
        "wo": fill_layer_weights(g, device, (layers, h, qdim), qdim),
        "qn": random_norm(g, device, (layers, d)),
        "kn": random_norm(g, device, (layers, d)),
        "wrt": fill_layer_weights(g, device, (layers, experts, h), h),
        "wg": fill_layer_weights(g, device, (layers, experts, inter, h), h),
        "wu": fill_layer_weights(g, device, (layers, experts, inter, h), h),
        "wd": fill_layer_weights(g, device, (layers, experts, h, inter), inter),
        "embed": random_weight(g, device, (cfg.vocab, h), h),
        "lm_head": random_weight(g, device, (cfg.vocab, h), h),
        "kcache": _cache(g, device, cache_shape, d, batched),
        "vcache": _cache(g, device, cache_shape, d, batched),
    }
    if batched:
        lens = case.contexts or (p["context"],) * batch
        out["context_lens"] = torch.tensor(lens, dtype=torch.int32, device=device)
    return out


def reference(case: Case, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cfg = config(case)
    if _batched(case):
        weights = {name: values[name] for name in WEIGHT_NAMES}
        cos, sin = rope_tables(cfg, str(values["token"].device))
        logits, k_write, v_write = batched_moe_step(
            cfg, weights, values["token"], values["kcache"], values["vcache"],
            values["context_lens"], cos, sin)
        return {"logits": logits, "next_token": logits.argmax(-1).to(torch.int64),
                "k_write": k_write.contiguous(), "v_write": v_write.contiguous()}
    ref = MoeRefDecoder(cfg, {name: values[name] for name in WEIGHT_NAMES},
                        device=str(values["token"].device))
    context = case.params["context"]
    ref.k_cache[:, :context] = values["kcache"]
    ref.v_cache[:, :context] = values["vcache"]
    ref.pos = context
    logits = ref.step(int(values["token"].item()))
    return {
        "logits": logits.float(),
        "next_token": logits.argmax().to(torch.int64),
        "k_write": ref.k_cache[:, context].contiguous(),
        "v_write": ref.v_cache[:, context].contiguous(),
    }
