"""Batched, ragged-KV Qwen3 MoE decode: the oracle matches one sequence at a time."""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch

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


if __name__ == "__main__":
    unittest.main()
