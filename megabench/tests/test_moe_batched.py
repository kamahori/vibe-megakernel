"""Batched, ragged-KV Qwen3 MoE decode: the oracle matches one sequence at a time."""

from __future__ import annotations

import importlib.util
import math
import unittest
from dataclasses import replace
from unittest import mock

import torch

from .. import baselines
from ..baselines import build
from ..cases import select_cases
from ..harness.correctness import _compare
from ..sol import estimate_case
from ..tasks import moe
from ..tasks.references.moe import MoeRefDecoder

BASE = select_cases("all", ["moe-step-qwen3-30b-a3b-b1-s128"])[0]
TINY = {"layers": 2, "hidden": 64, "q_heads": 4, "kv_heads": 2, "head_dim": 16,
        "experts": 8, "topk": 2, "intermediate": 32, "vocab": 97, "context": 12, "batch": 1}


def tiny(batch: int, contexts: tuple[int, ...] = ()):
    return replace(BASE, params=BASE.params | TINY | {"batch": batch}, contexts=contexts)


class BatchedMoeTests(unittest.TestCase):
    def test_each_row_matches_a_single_sequence_decode(self) -> None:
        case = tiny(3, (12, 5, 9))
        values = moe.make_inputs(case, seed=7, device="cpu")
        self.assertEqual(tuple(values["kcache"].shape), (2, 3, 12, 2, 16))
        self.assertEqual(values["context_lens"].tolist(), [12, 5, 9])
        out = moe.reference(case, values)
        self.assertEqual(tuple(out["logits"].shape), (3, 97))
        self.assertEqual(tuple(out["k_write"].shape), (2, 3, 2, 16))
        cfg = moe.config(case)
        weights = {name: values[name] for name in moe.WEIGHT_NAMES}
        for b, length in enumerate((12, 5, 9)):
            ref = MoeRefDecoder(cfg, weights, device="cpu")
            ref.k_cache[:, :length] = values["kcache"][:, b, :length]
            ref.v_cache[:, :length] = values["vcache"][:, b, :length]
            ref.pos = length
            logits = ref.step(int(values["token"][b]))
            scale = logits.abs().max()
            self.assertLess(float((out["logits"][b] - logits).abs().max() / scale), 0.03, b)
            torch.testing.assert_close(out["k_write"][:, b].float(),
                                       ref.k_cache[:, length].float(), atol=0.03, rtol=0.03)
            torch.testing.assert_close(out["v_write"][:, b].float(),
                                       ref.v_cache[:, length].float(), atol=0.03, rtol=0.03)

    def test_batch_one_keeps_the_unbatched_layout_and_inputs(self) -> None:
        values = moe.make_inputs(tiny(1), seed=3, device="cpu")
        self.assertEqual(values["token"].shape, ())
        self.assertNotIn("context_lens", values)
        self.assertEqual(tuple(values["kcache"].shape), (2, 12, 2, 16))

    def test_contexts_must_fit_the_batch_and_width(self) -> None:
        with self.assertRaises(ValueError):
            moe.make_inputs(tiny(2, (3,)), seed=0, device="cpu")
        with self.assertRaises(ValueError):
            moe.make_inputs(tiny(2, (3, 13)), seed=0, device="cpu")

    def test_capture_safe_baseline_matches_the_ragged_reference(self) -> None:
        case = replace(tiny(3, (12, 5, 9)), atol=0.03, rtol=0.03, bf16_rtol=0.03)
        values = moe.make_inputs(case, seed=5, device="cpu")
        with torch.inference_mode():
            expected = moe.reference(case, values)
            _compare(expected, build(case, "cpu")(values), case, "cpu", expected)

    def test_floor_counts_expected_distinct_experts_and_ragged_cache(self) -> None:
        one = estimate_case(BASE)
        self.assertEqual(one["status"], "estimated")
        params = BASE.params | {"batch": 4, "context": 1000}
        four = estimate_case(replace(BASE, params=params, contexts=(1000, 10, 500, 90)))
        self.assertEqual(four["status"], "estimated")
        parts = {c["name"]: c["bytes"] for c in four["components"]}
        per_expert = 48 * 3 * 768 * 2048 * 2
        expected = 128 * (1 - (1 - 8 / 128) ** 4)
        self.assertAlmostEqual(parts["active_expert_weights"] / per_expert, expected, places=2)
        self.assertEqual(parts["old_kv_cache_reads"], 2 * 48 * 1600 * 4 * 128 * 2)
        self.assertGreater(four["hbm_floor_ms"], one["hbm_floor_ms"])

    def test_one_sequence_uses_the_one_token_step(self) -> None:
        # Batch one, unbatched and as a one-sequence regime (batched layout), matches the
        # reference through the one-token step; one_token=False takes the batched path.
        for case in (tiny(1), tiny(1, (12,))):
            case = replace(case, atol=0.03, rtol=0.03, bf16_rtol=0.03)
            values = moe.make_inputs(case, seed=6, device="cpu")
            with torch.inference_mode():
                expected = moe.reference(case, values)
                for one_token in (None, False):
                    with self.subTest(contexts=case.contexts, one_token=one_token):
                        step = build(case, "cpu", one_token=one_token)
                        _compare(expected, step(values), case, "cpu", expected)
        with self.assertRaises(ValueError):
            build(tiny(3, (12, 5, 9)), "cpu", one_token=True)


class MergeOwnKeyTests(unittest.TestCase):
    def test_merge_matches_attention_over_cache_and_new_key(self) -> None:
        torch.manual_seed(0)
        rows, qh, kvh, d, width = 3, 8, 2, 16, 7
        scale = d ** -0.5
        q = torch.randn(rows, qh, d)
        kc, vc = torch.randn(rows, width, kvh, d), torch.randn(rows, width, kvh, d)
        k, v = torch.randn(rows, kvh, d), torch.randn(rows, kvh, d)
        group = qh // kvh

        def attend(keys, values):  # [rows, T, kvh, d] -> output, base-2 LSE
            keys = keys.repeat_interleave(group, dim=2)
            values = values.repeat_interleave(group, dim=2)
            scores = torch.einsum("rhd,rthd->rht", q, keys) * scale
            out = torch.einsum("rht,rthd->rhd", scores.softmax(-1), values)
            return out, torch.logsumexp(scores, -1) / math.log(2)

        cached, lse = attend(kc, vc)
        full, _ = attend(torch.cat((kc, k[:, None]), 1), torch.cat((vc, v[:, None]), 1))
        merged = baselines._merge_own_key(cached, lse, q, k, v, scale)
        torch.testing.assert_close(merged, full, atol=1e-5, rtol=1e-5)


class TimingBaselineErrorTests(unittest.TestCase):
    def test_builder_error_marks_variants_unavailable(self) -> None:
        # A missing FlashInfer must not turn a candidate's evaluation into an error.
        with mock.patch.object(baselines, "build", side_effect=ImportError("no flashinfer")):
            result = baselines.timing_baselines(BASE, {}, "cpu", 1, 1, expected={}, exact={},
                                                variants=("torch_compile_graph",))
        self.assertNotIn("best", result)
        self.assertIn("ImportError", result["variants"]["torch_compile_graph"]["unavailable"])
        self.assertIn("no flashinfer", result["unavailable"])


# FlashInfer decode needs a supported head size; the fused CUTLASS MoE needs 128-wide tiles.
GPU_TINY = TINY | {"hidden": 256, "q_heads": 4, "kv_heads": 2, "head_dim": 128,
                   "experts": 8, "topk": 2, "intermediate": 256, "context": 64}


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("flashinfer"),
                     "needs a CUDA GPU and FlashInfer")
class GpuBaselineTests(unittest.TestCase):
    """The CUDA paths that are timed: FlashInfer decode plus the own-key merge, and the
    grouped and fused CUTLASS experts, each against the ragged reference."""

    def check(self, experts: str) -> None:
        case = replace(BASE, params=BASE.params | GPU_TINY | {"batch": 3},
                       contexts=(64, 17, 40), atol=0.03, rtol=0.03, bf16_rtol=0.03)
        for seed in (1, 2):
            with self.subTest(experts=experts, seed=seed), torch.inference_mode():
                values = moe.make_inputs(case, seed=seed, device="cuda")
                expected = moe.reference(case, values)
                _compare(expected, build(case, "cuda", experts=experts)(values), case, "cuda",
                         expected)
        baselines._PACKED.clear()

    def test_grouped_experts(self) -> None:
        if torch.cuda.get_device_capability() < (9, 0):
            self.skipTest("torch._grouped_mm needs SM90 or newer")
        self.check("grouped")

    def test_cutlass_experts(self) -> None:
        self.check("cutlass")

    def test_batch_one(self) -> None:
        case = replace(BASE, params=BASE.params | GPU_TINY, atol=0.03, rtol=0.03,
                       bf16_rtol=0.03)
        with torch.inference_mode():
            values = moe.make_inputs(case, seed=4, device="cuda")
            expected = moe.reference(case, values)
            for one_token in (None, False):  # the one-token step, then fused CUTLASS
                _compare(expected, build(case, "cuda", experts="cutlass",
                                         one_token=one_token)(values), case, "cuda", expected)
        baselines._PACKED.clear()


if __name__ == "__main__":
    unittest.main()
