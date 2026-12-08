"""Serving precision primitives shared by the synthetic model oracles.

Model activations are BF16. Normalization and attention reductions use FP32,
and their results return to the activation dtype at operator boundaries.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6,
        *, gemma: bool = False, weight_in_fp32: bool = False) -> torch.Tensor:
    scale = 1.0 + weight.float() if gemma else weight.float()
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    # Gemma applies its offset weight before the activation cast; ordinary
    # Llama/Qwen RMSNorm casts the normalized activation before weighting.
    if gemma or weight_in_fp32:
        return (normalized * scale).to(x.dtype)
    return normalized.to(x.dtype) * weight.to(x.dtype)


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
              *, scale: float | None = None,
              allowed: torch.Tensor | None = None) -> torch.Tensor:
    """GQA over [tokens, heads, dim], or one [heads, dim] decode query.

    The eager serving path publishes BF16 scores/probabilities, with FP32
    softmax reduction. A boolean mask uses True for visible positions.
"""
    single = query.ndim == 2
    if single:
        query = query.unsqueeze(0)
    groups = query.shape[-2] // key.shape[-2]
    key = key.repeat_interleave(groups, dim=-2)
    value = value.repeat_interleave(groups, dim=-2)
    q, k, v = (tensor.transpose(0, 1) for tensor in (query, key, value))
    scores = (q @ k.transpose(-1, -2)) * (scale if scale is not None else query.shape[-1] ** -0.5)
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    result = (probabilities @ v).transpose(0, 1)
    return result.squeeze(0) if single else result


def rope(x: torch.Tensor, positions: torch.Tensor, theta: float,
         *, factor: float = 1.0) -> torch.Tensor:
    """Rotate half the head dimensions, with Gemma's optional position scale."""
    width = x.shape[-1]
    inv = theta ** (-torch.arange(0, width, 2, device=x.device,
                                  dtype=torch.float64) / width)
    phase = torch.outer(positions.to(torch.float64) / factor, inv)
    phase = torch.cat((phase, phase), dim=-1)
    cos, sin = phase.cos().float(), phase.sin().float()
    while cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    half = width // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


def llama31_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Llama 3.1's wavelength-dependent factor-8 extension, original size 8192."""
    width = x.shape[-1]
    inv = 500_000.0 ** (-torch.arange(0, width, 2, device=x.device,
                                    dtype=torch.float64) / width)
    wavelength = 2 * torch.pi / inv
    smooth = (8192 / wavelength - 1) / 3
    blended = (1 - smooth) * inv / 8 + smooth * inv
    inv = torch.where(wavelength > 8192, inv / 8,
                      torch.where(wavelength < 2048, inv, blended))
    phase = torch.outer(positions.to(torch.float64), inv)
    phase = torch.cat((phase, phase), -1)
    cos, sin = phase.cos().float(), phase.sin().float()
    while cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    half = width // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), -1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


def random_weight(generator: torch.Generator, device: str, shape: tuple[int, ...],
                  fan_in: int) -> torch.Tensor:
    return (torch.randn(shape, generator=generator, device=device) *
            fan_in ** -0.5).to(torch.bfloat16)


def random_norm(generator: torch.Generator, device: str, shape: tuple[int, ...],
                *, gemma: bool = False) -> torch.Tensor:
    values = 0.1 * torch.randn(shape, generator=generator, device=device)
    return (values if gemma else 1.0 + values).to(torch.bfloat16)


def fill_layer_weights(generator: torch.Generator, device: str,
                       shape: tuple[int, ...], fan_in: int) -> torch.Tensor:
    """Avoid a full-stack fp32 temporary for model-sized BF16 weights."""
    out = torch.empty(shape, device=device, dtype=torch.bfloat16)
    for layer in range(shape[0]):
        out[layer].copy_(random_weight(generator, device, shape[1:], fan_in))
    return out


# Conditioning of synthetic full-model weights.
#
# A deep random network with fan-in-scaled weights is chaotic: every residual
# branch adds an update as large as the stream, so BF16 rounding differences,
# amplified by MoE route flips, grow layer by layer until the BF16 reference is
# uncorrelated with its FP32 oracle (logits 70-140% relative L2 apart) and no
# implementation can be graded. Trained checkpoints are not chaotic: their
# per-layer updates are small relative to the stream. Synthetic full-model
# MoE steps therefore sample
#
# * the token embedding with unit element RMS (``random_embedding``). With a
#   fan-in-scaled embedding the first branch output is about sqrt(hidden)
#   times larger than the embedding, and the pre-norm stack normalizes any
#   branch gain away; and
# * every projection that writes back into the residual stream (attention
#   output, dense and expert down, shared-expert down, latent up) with gain
#   ``residual_gain(layers)`` = 1/(4 * sqrt(2 * layers)) beyond fan-in, so
#   the 2 * layers branch updates together stay below the embedding's scale.
#
# Quantized weights take the gain in the BF16 sample, before the format's own
# packer runs (``residual_fan_in``): FP8 and MXFP4 payloads and scales stay
# valid, and any gain is possible, where scaling E8M0 scales could only apply
# powers of two. Separate LM heads keep fan-in scaling; they read the
# RMS-normalized final stream, so the logits' scale does not change.
EMBED_FAN_IN = 1
RESIDUAL_GAIN_DIVISOR = 4


def residual_gain(layers: int) -> float:
    """Gain beyond fan-in of a residual-branch output projection."""
    return 1.0 / (RESIDUAL_GAIN_DIVISOR * (2 * layers) ** 0.5)


def residual_fan_in(fan_in: int, layers: int) -> int:
    """Sampling fan-in whose scale ``fan_in ** -0.5`` includes ``residual_gain(layers)``."""
    return fan_in * 2 * layers * RESIDUAL_GAIN_DIVISOR ** 2


def random_embedding(generator: torch.Generator, device: str,
                     shape: tuple[int, ...]) -> torch.Tensor:
    """Unit-RMS embedding rows; draws from ``generator`` exactly as random_weight."""
    return random_weight(generator, device, shape, EMBED_FAN_IN)
