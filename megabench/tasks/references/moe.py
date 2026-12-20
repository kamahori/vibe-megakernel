"""Qwen3 MoE decoder used only by MegaBench's PyTorch oracle."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .qwen3 import _rms, _rot_half, rope_tables
from ..common import attention


@dataclass
class MoeConfig:
    hidden: int = 2048
    layers: int = 48
    q_heads: int = 32
    kv_heads: int = 4
    head_dim: int = 128
    experts: int = 128
    topk: int = 8
    moe_inter: int = 768
    vocab: int = 151936
    eps: float = 1e-6
    rope_theta: float = 1e6
    max_seq: int = 2048

    # aliases so rope_tables()/Config-shaped helpers work unchanged
    @property
    def inter(self):
        return self.moe_inter


class MoeRefDecoder:
    """BF16 model execution with FP32 routing and expert-output reduction."""

    def __init__(self, cfg: MoeConfig, w: dict[str, torch.Tensor], device="cuda"):
        self.cfg, self.w = cfg, w
        self.cos, self.sin = rope_tables(cfg, device)
        L, S = cfg.layers, cfg.max_seq
        self.k_cache = torch.zeros(L, S, cfg.kv_heads, cfg.head_dim,
                                  device=device, dtype=torch.bfloat16)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.pos = 0

    def step(self, token: int) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        D, QH, KVH, I = cfg.head_dim, cfg.q_heads, cfg.kv_heads, cfg.moe_inter
        pos = self.pos
        x = w["embed"][token]

        for l in range(cfg.layers):
            xn = _rms(x, w["ln1"][l], cfg.eps)
            q = _rms((w["wq"][l] @ xn).view(QH, D), w["qn"][l], cfg.eps)
            k = _rms((w["wk"][l] @ xn).view(KVH, D), w["kn"][l], cfg.eps)
            v = (w["wv"][l] @ xn).view(KVH, D)
            cos, sin = self.cos[pos], self.sin[pos]
            q = q * cos.to(q.dtype) + _rot_half(q) * sin.to(q.dtype)
            k = k * cos.to(k.dtype) + _rot_half(k) * sin.to(k.dtype)
            self.k_cache[l, pos], self.v_cache[l, pos] = k, v

            ks, vs = self.k_cache[l, : pos + 1], self.v_cache[l, : pos + 1]
            o = attention(q, ks, vs).reshape(QH * D)
            x = x + w["wo"][l] @ o

            # --- MoE block ---
            xn = _rms(x, w["ln2"][l], cfg.eps)
            logits = w["wrt"][l].float() @ xn.float()              # FP32 router
            top_v, top_i = torch.topk(logits, cfg.topk)
            probs = torch.softmax(top_v, dim=-1)                   # == softmax-all + renorm
            acc = torch.zeros_like(x, dtype=torch.float32)
            for s in range(cfg.topk):
                e = int(top_i[s])
                gate = w["wg"][l, e] @ xn
                up = w["wu"][l, e] @ xn
                h = torch.nn.functional.silu(gate) * up
                acc = acc + (w["wd"][l, e] @ h).float() * probs[s]
            x = x + acc.to(x.dtype)

        logits = w["lm_head"] @ _rms(x, w["fnorm"], cfg.eps)
        self.pos += 1
        return logits.float()


def batched_moe_step(cfg: MoeConfig, w: dict[str, torch.Tensor], tokens: torch.Tensor,
                     kcache: torch.Tensor, vcache: torch.Tensor, lens: torch.Tensor,
                     cos: torch.Tensor, sin: torch.Tensor):
    """One decode step for B sequences with ragged cache lengths.

    Same layout as the dense ``batched_step``: kcache/vcache are [L, B, S, KVH, D];
    sequence b attends cache positions below lens[b] and its own new key at position
    lens[b]; the caches are not modified. Routing is per token in FP32, as in
    ``MoeRefDecoder``, and each token's expert outputs are added in FP32 in the same
    slot order (top-1 first). Returns logits[B, vocab] fp32 and new k/v [L, B, KVH, D].
    """
    D, QH, KVH = cfg.head_dim, cfg.q_heads, cfg.kv_heads
    B = tokens.shape[0]
    width = kcache.shape[2]
    lens = lens.to(tokens.device).long()
    visible = torch.cat([torch.arange(width, device=tokens.device)[None] < lens[:, None],
                         torch.ones(B, 1, dtype=torch.bool, device=tokens.device)], dim=1)
    visible = visible[:, None, None, :]  # [B, 1, 1, T]
    c, s = cos[lens][:, None], sin[lens][:, None]  # [B, 1, D]
    x = w["embed"][tokens]  # [B, H]
    k_new, v_new = [], []

    for l in range(cfg.layers):
        xn = _rms(x, w["ln1"][l], cfg.eps)
        q = _rms((xn @ w["wq"][l].T).view(B, QH, D), w["qn"][l], cfg.eps)
        k = _rms((xn @ w["wk"][l].T).view(B, KVH, D), w["kn"][l], cfg.eps)
        v = (xn @ w["wv"][l].T).view(B, KVH, D)
        q = q * c.to(q.dtype) + _rot_half(q) * s.to(q.dtype)
        k = k * c.to(k.dtype) + _rot_half(k) * s.to(k.dtype)
        k_new.append(k)
        v_new.append(v)

        keys = torch.cat([kcache[l, :, :width], k[:, None]], dim=1)  # [B, T, KVH, D]
        vals = torch.cat([vcache[l, :, :width], v[:, None]], dim=1)
        qg = q.view(B, KVH, QH // KVH, D)
        scores = (qg @ keys.permute(0, 2, 3, 1)) * D ** -0.5  # [B, KVH, G, T]
        scores = scores.masked_fill(~visible, -torch.inf)
        probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        o = (probs @ vals.permute(0, 2, 1, 3)).reshape(B, QH * D)
        x = x + o @ w["wo"][l].T

        # --- MoE block: route each token, group tokens by expert within each slot ---
        xn = _rms(x, w["ln2"][l], cfg.eps)
        logits = xn.float() @ w["wrt"][l].float().T  # [B, E] FP32 router
        top_v, top_i = torch.topk(logits, cfg.topk, dim=-1)
        gates = torch.softmax(top_v, dim=-1)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(cfg.topk):
            chosen = top_i[:, slot]
            for e in torch.unique(chosen).tolist():
                rows = (chosen == e).nonzero(as_tuple=True)[0]
                xe = xn[rows]
                h = torch.nn.functional.silu(xe @ w["wg"][l, e].T) * (xe @ w["wu"][l, e].T)
                acc[rows] += (h @ w["wd"][l, e].T).float() * gates[rows, slot, None]
        x = x + acc.to(x.dtype)

    logits = _rms(x, w["fnorm"], cfg.eps) @ w["lm_head"].T
    return logits.float(), torch.stack(k_new, 0), torch.stack(v_new, 0)
