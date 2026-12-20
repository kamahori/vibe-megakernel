"""Conditioned synthetic weights of the full-model MoE steps (tasks.common)."""

from __future__ import annotations

import os
import unittest
from dataclasses import replace

import torch

from ..cases import select_cases
from ..harness.correctness import _compare, _near_greedy
from ..tasks import distributed, frontier, glm53, gptoss, kimi, moe
from ..tasks.common import random_embedding, random_weight, residual_fan_in, residual_gain
from ..tasks.quantization import unpack_fp8_weight, unpack_mxfp4
from ..tasks.oracle import fp32_reference
from ..tasks.references.qwen3 import _rms
from .distributed_probe import development as distributed_development
from .test_frontier import development as frontier_development
from .test_glm53 import development as glm53_development
from .test_kimi import development as kimi_development
from .test_non_p0 import tiny_gptoss


def rms(value: torch.Tensor) -> float:
    return float(value.double().square().mean().sqrt())


def tiny_moe():
    case = select_cases("p0", ["moe-step-qwen3-30b-a3b-b1-s128"])[0]
    return replace(case, params=case.params | {
        "context": 4, "layers": 6, "hidden": 64, "q_heads": 4, "kv_heads": 2,
        "head_dim": 16, "experts": 4, "topk": 2, "intermediate": 128, "vocab": 256})


def serial(case):
    return replace(case, gpus=1, tp=1, ep=1, ready=True)


class ConditioningRuleTests(unittest.TestCase):
    def test_gain_rule(self):
        for layers in (24, 45, 48, 78, 93):
            self.assertAlmostEqual(residual_gain(layers), 1 / (4 * (2 * layers) ** 0.5))
            for fan_in in (64, 768, 2880):
                self.assertIsInstance(residual_fan_in(fan_in, layers), int)
                self.assertAlmostEqual(residual_fan_in(fan_in, layers) ** -0.5,
                                       fan_in ** -0.5 * residual_gain(layers))

    def test_embedding_has_unit_rms_and_draws_like_random_weight(self):
        first = torch.Generator().manual_seed(3)
        second = torch.Generator().manual_seed(3)
        embed = random_embedding(first, "cpu", (512, 256))
        weight = random_weight(second, "cpu", (512, 256), 256)
        self.assertEqual(embed.dtype, torch.bfloat16)
        self.assertAlmostEqual(rms(embed), 1.0, delta=0.02)
        # 256 ** -0.5 = 1/16 is exact, so the two samples differ only by that factor.
        self.assertTrue(torch.equal(weight, (embed.float() / 16).to(torch.bfloat16)))
        # The generator advances equally, so later inputs keep their values.
        self.assertTrue(torch.equal(torch.randn(8, generator=first), torch.randn(8, generator=second)))


class ConditionedInputTests(unittest.TestCase):
    """Embeddings have unit RMS; residual-branch outputs carry the gain, other weights do not."""

    def check(self, embed, branches, others, layers, extra=1):
        self.assertAlmostEqual(rms(embed), 1.0, delta=0.05)
        gain = residual_gain(layers) / extra
        for name, (value, fan_in) in branches.items():
            with self.subTest(branch=name):
                self.assertAlmostEqual(rms(value) * fan_in ** 0.5 / gain, 1.0, delta=0.2)
        for name, (value, fan_in) in others.items():
            with self.subTest(other=name):
                self.assertAlmostEqual(rms(value) * fan_in ** 0.5, 1.0, delta=0.2)

    def test_qwen3_moe(self):
        case = tiny_moe()
        p = case.params
        values = moe.make_inputs(case, 17, "cpu")
        qdim = p["q_heads"] * p["head_dim"]
        self.check(values["embed"], {"wo": (values["wo"], qdim), "wd": (values["wd"], p["intermediate"])},
                   {"wq": (values["wq"], p["hidden"]), "wg": (values["wg"], p["hidden"]),
                    "lm_head": (values["lm_head"], p["hidden"])}, p["layers"])

    def test_gptoss_mxfp4_experts(self):
        case = tiny_gptoss()
        p = case.params
        values = gptoss.make_inputs(case, 17, "cpu")
        down = unpack_mxfp4(values["down_blocks"], values["down_scales"])
        gate_up = unpack_mxfp4(values["gate_up_blocks"], values["gate_up_scales"])
        self.assertFalse(bool((values["down_scales"] == 255).any()))
        self.check(values["embed"],
                   {"wo": (values["wo"], p["q_heads"] * p["head_dim"]), "down": (down, p["intermediate"])},
                   {"gate_up": (gate_up, p["hidden"]), "wq": (values["wq"], p["hidden"])}, p["layers"])

    def test_distributed_qwen3_moe_and_unchanged_gemma(self):
        for case in select_cases("all"):
            if case.family != "distributed_step":
                continue
            small = distributed_development(case)
            p = small.params
            values = distributed.make_inputs(serial(small), 17, "cpu", rank=0)
            qdim = p["q_heads"] * p["head_dim"]
            with self.subTest(case=case.id):
                if "gemma" in case.model.lower():
                    self.assertAlmostEqual(rms(values["embed"]) * p["hidden"] ** 0.5, 1.0, delta=0.05)
                    self.assertAlmostEqual(rms(values["wo"]) * qdim ** 0.5, 1.0, delta=0.05)
                else:
                    self.check(values["embed"],
                               {"wo": (values["wo"], qdim), "wd": (values["wd"], p["intermediate"])},
                               {"wq": (values["wq"], p["hidden"]), "wg": (values["wg"], p["hidden"]),
                                "lm_head": (values["lm_head"], p["hidden"])}, p["layers"])

    def test_tensor_parallel_shards_match_the_unsharded_conditioned_weights(self):
        case = next(c for c in select_cases("all") if c.id == "distributed-step-qwen3-30b-a3b-tp2-ep2")
        small = distributed_development(case)
        full = distributed.make_inputs(serial(small), 5, "cpu", rank=0)
        half = small.params["intermediate"] // small.tp
        local_experts = small.params["experts"] // small.ep
        for rank in range(small.gpus):
            shard = distributed.make_inputs(small, 5, "cpu", rank=rank)
            tensor_rank, expert_rank = rank % small.tp, rank // small.tp
            experts = slice(expert_rank * local_experts, (expert_rank + 1) * local_experts)
            columns = slice(tensor_rank * half, (tensor_rank + 1) * half)
            self.assertTrue(torch.equal(shard["wd"], full["wd"][:, experts, :, columns]))

    def test_glm52_fp8(self):
        for case in select_cases("p3"):
            if case.family not in ("glm52_step", "deepseek_v32_step") or case.id.endswith("k"):
                continue
            small = serial(frontier_development(case))
            p = small.params
            values = frontier.make_inputs(small, 17, "cpu", rank=0)
            layer = p["layers"] - 1
            weight = lambda name, expert=None: unpack_fp8_weight(
                values[f"l{layer}_{name}"] if expert is None else values[f"l{layer}_{name}"][expert],
                values[f"l{layer}_{name}_scale"] if expert is None else values[f"l{layer}_{name}_scale"][expert])
            branches = {"o": (weight("o"), p["q_heads"] * p["v_head_dim"]),
                        "down": (weight("down", 0), p["intermediate"]),
                        "shared_down": (weight("shared_down"), p["intermediate"] * p["shared_experts"]),
                        "dense_down": (unpack_fp8_weight(values["l0_down"], values["l0_down_scale"]),
                                       p["dense_intermediate"])}
            others = {"qa": (weight("qa"), p["hidden"]), "gate": (weight("gate", 0), p["hidden"]),
                      "lm_head": (values["lm_head"], p["hidden"])}
            with self.subTest(case=case.id):
                if case.family == "glm52_step":
                    self.check(values["embed"], branches, others, p["layers"])
                else:  # DeepSeek V3.2 keeps fan-in weights (its full cases read the checkpoint).
                    self.assertAlmostEqual(rms(values["embed"]) * p["hidden"] ** 0.5, 1.0, delta=0.05)
                    self.assertAlmostEqual(rms(branches["o"][0]) * branches["o"][1] ** 0.5, 1.0, delta=0.2)

    def test_glm53_fp8_and_bf16(self):
        small = serial(glm53_development())
        p = small.params
        values = glm53.make_inputs(small, 17, "cpu", rank=0)
        fp8 = lambda key, expert=None: unpack_fp8_weight(
            values[key] if expert is None else values[key][expert],
            values[key + "_scale"] if expert is None else values[key + "_scale"][expert])
        mla, kda, last = 3, 4, p["layers"] - 1
        self.check(values["embed"],
                   {"mla_o": (fp8(f"l{mla}_o"), p["q_heads"] * p["v_head_dim"]),
                    "kda_o": (values[f"l{kda}_o"], p["linear_heads"] * p["linear_head_dim"]),
                    "dense_down": (fp8("l0_down"), p["dense_intermediate"]),
                    "down": (fp8(f"l{last}_down", 0), p["intermediate"]),
                    "shared_down": (fp8(f"l{last}_shared_down"), p["intermediate"] * p["shared_experts"])},
                   {"qa": (fp8(f"l{mla}_qa"), p["hidden"]), "kda_q": (values[f"l{kda}_q"], p["hidden"]),
                    "gate": (fp8(f"l{last}_gate", 0), p["hidden"])}, p["layers"])

    def test_kimi_latent_moe(self):
        small = serial(kimi_development())
        p = small.params
        values = kimi.make_inputs(small, 17, "cpu", rank=0)
        last = p["layers"] - 1
        expert_down = unpack_mxfp4(values[f"l{last}_down_blocks"][0], values[f"l{last}_down_scales"][0])
        self.check(values["embed"],
                   {"o": (values[f"l{last}_o"], p["q_heads"] * p["v_head_dim"]),
                    "kda_o": (values["l0_o"], p["q_heads"] * p["head_dim"]),
                    "dense_down": (values["l0_down"], p["dense_intermediate"]),
                    "latent_up": (values[f"l{last}_latent_up"], p["latent_hidden"]),
                    "shared_down": (values[f"l{last}_shared_down"], p["intermediate"] * p["shared_experts"])},
                   {"latent_down": (values[f"l{last}_latent_down"], p["hidden"]),
                    # Experts write the latent, which latent_norm rescales, so they keep fan-in scaling.
                    "expert_down": (expert_down, p["intermediate"])}, p["layers"],
                   extra=kimi.ATTENTION_RESIDUAL_DIVISOR)


def embedding_only(case, values, expected):
    """A wrong step: logits from the embedding row alone, skipping every layer."""
    cfg = moe.config(case)
    x = values["embed"][int(values["token"])]
    logits = (values["lm_head"] @ _rms(x, values["fnorm"], cfg.eps)).float()
    return expected | {"logits": logits, "next_token": logits.argmax().to(torch.int64)}


class WrongStepTests(unittest.TestCase):
    """With conditioned weights the grading band rejects a step that skips the layers."""

    def test_embedding_only_logits_fail(self):
        # Full depth (48 layers) at tiny width: with the old fan-in weights this wrong step
        # already passed on some seeds here, and on 8 of 8 at full width. The full-width
        # check is in FullModelOracleBoundTests.
        case = replace(tiny_moe(), params=tiny_moe().params | {"layers": 48})
        for seed in range(1, 9):
            with self.subTest(seed=seed), torch.no_grad():
                values = moe.make_inputs(case, seed, "cpu")
                expected = moe.reference(case, values)
                exact = fp32_reference(moe, case, values)
                _compare(expected, expected, case, "cpu", exact)  # the reference itself passes
                with self.assertRaises(AssertionError):
                    _compare(expected, embedding_only(case, values, expected), case, "cpu", exact)


# The full-model check needs the whole stack resident: about 60 GB for Qwen3 MoE. It is
# opt-in, so a plain test run never loads it onto a shared GPU outside the scheduler:
#   MEGABENCH_FULL_GPU_TESTS=1 srun --gres=gpu:1 python -m unittest \
#       megabench.tests.test_conditioning.FullModelOracleBoundTests
FULL_MODEL_GPU_BYTES = 80 * 2 ** 30


@unittest.skipUnless(os.environ.get("MEGABENCH_FULL_GPU_TESTS") == "1",
                     "opt-in full-geometry GPU test: set MEGABENCH_FULL_GPU_TESTS=1 in a GPU job")
class FullModelOracleBoundTests(unittest.TestCase):
    """The full-depth BF16 reference stays near its FP32 oracle (issue #34), and
    logits from the embedding alone fail the grading band."""

    def test_reference_is_within_ten_percent_of_the_oracle(self):
        if not torch.cuda.is_available():
            self.skipTest("needs a CUDA GPU")
        if torch.cuda.get_device_properties(0).total_memory < FULL_MODEL_GPU_BYTES:
            self.skipTest("needs a GPU with at least 80 GB")
        seeds = [int(s) for s in os.environ.get("MEGABENCH_CONDITIONING_SEEDS", "1 2").split()]
        for case_id, module in (("moe-step-qwen3-30b-a3b-b1-s128", moe), ("gptoss-step-20b-b1-s128", gptoss)):
            case = select_cases("all", [case_id])[0]
            for seed in seeds:
                with self.subTest(case=case_id, seed=seed), torch.no_grad():
                    values = module.make_inputs(case, seed, "cuda")
                    expected = module.reference(case, values)
                    exact = fp32_reference(module, case, values)
                    error = (expected["logits"].double() - exact["logits"].double()).norm()
                    self.assertLessEqual(float(error / exact["logits"].double().norm()), 0.10)
                    token = int(expected["next_token"])
                    self.assertTrue(token == int(exact["next_token"]) or _near_greedy(
                        token, expected["logits"], exact["logits"], case))
                    if module is moe:
                        with self.assertRaises(AssertionError):
                            _compare(expected, embedding_only(case, values, expected), case,
                                     "cuda", exact)
                    del values, expected, exact
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
