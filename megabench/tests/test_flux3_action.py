"""FLUX 3 Action chunk task at a tiny CPU geometry."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import torch

from ..cases import CASES
from ..harness.runner import evaluate_case
from ..sol import estimate_case
from ..tasks import flux3_action as fa
from ..tasks.oracle import fp32_reference

CASE_ID = "wam-chunk-step-flux3-action-7b-droid"
REFERENCE_SUBMISSION = Path(__file__).resolve().parents[1] / "examples" / "reference_submission.py"


def full_case():
    return next(case for case in CASES if case.id == CASE_ID)


def tiny_case():
    return replace(full_case(), params=full_case().params | {
        "hidden": 64, "heads": 2, "head_dim": 32, "mode_depth": 2, "single_depth": 2, "mlp_hidden": 96,
        "context_dim": 40, "text_tokens": 6, "null_text_tokens": 4, "latent_channels": 5,
        "latent_height": 3, "latent_width": 4, "pred_frames": 2, "action_dim": 3, "chunk": 4})


def changed(a: dict, b: dict) -> bool:
    return any(not torch.equal(a[k], b[k]) for k in a)


class Flux3ActionGeometryTests(unittest.TestCase):
    def test_released_droid_geometry(self):
        case = full_case()
        self.assertEqual(fa.stream_tokens(case),
                         {"txt": 80, "video": 2720, "video_cond": 340, "action": 32, "action_cond": 1})
        # 25 mode blocks and 28 joint blocks of ~122.7M weights: the released "7B".
        p = case.params
        block = 4 * p["hidden"] ** 2 + 3 * p["mlp_hidden"] * p["hidden"]
        self.assertAlmostEqual((5 * p["mode_depth"] + p["single_depth"]) * block / 1e9, 6.50, places=2)

    def test_schedule_matches_cosmos_unipc(self):
        sigmas, ticks = fa.schedule(4, 5.0)
        self.assertEqual(ticks.tolist(), [999, 937, 833, 624])
        self.assertEqual(float(sigmas[-1]), 0.0)
        self.assertEqual(fa.schedule(1, 5.0)[1].tolist(), [999])

    def test_position_ids(self):
        ids = fa.position_ids(full_case(), 80)
        self.assertEqual(ids["txt"][:, 3].tolist(), list(range(80)))
        # Latent frame i is video frame 4i at 15 fps: 26, 53, ... centiseconds.
        self.assertEqual(ids["video"][::340, 0].tolist(), [26, 53, 80, 106, 133, 160, 186, 213])
        self.assertEqual(ids["video"][:20, 2].tolist(), list(range(20)))
        self.assertEqual(ids["action"][:4, 0].tolist(), [6, 13, 20, 26])
        self.assertEqual(ids["video_cond"][:, 0].unique().tolist(), [0])
        self.assertEqual(ids["action_cond"].tolist(), [[0, 0, 0, 0]])

    def test_rope_rotates_interleaved_pairs(self):
        x = torch.randn(3, 2, 32)
        ids = torch.tensor([[0, 0, 0, 0], [1, 2, 3, 4], [5, 0, 7, 0]])
        out = fa.apply_rope(x, fa.rope_table(ids, 32))
        self.assertTrue(torch.allclose(out[0], x[0]))
        self.assertTrue(torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5))

    def test_sol_is_compute_bound(self):
        row = estimate_case(replace(full_case(), ready=True), measured_ms=1000.0)
        self.assertEqual(row["bound"], "tensor_core")
        self.assertGreater(row["tensor_flops"], 2e14)

    def test_trainium_variant(self):
        trn = next(case for case in CASES if case.id == CASE_ID + "-trn2-nc1")
        self.assertEqual((trn.backend, trn.gpus, trn.tp), ("neuron", 1, 1))


class Flux3ActionReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = tiny_case()
        cls.values = fa.make_inputs(cls.case, 7, "cpu")
        cls.out = fa.reference(cls.case, cls.values)

    def test_layout_and_dtypes(self):
        p, v, out = self.case.params, self.values, self.out
        self.assertEqual(v["text"].dtype, torch.bfloat16)
        self.assertEqual(v["video_noise"].shape, (p["pred_frames"] * 12, p["latent_channels"]))
        self.assertEqual(out["actions"].shape, (p["chunk"], p["action_dim"]))
        self.assertEqual(out["video_latent"].shape, v["video_noise"].shape)
        self.assertTrue(all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in out.values()))

    def test_deterministic_and_seed_dependent(self):
        self.assertFalse(changed(self.out, fa.reference(self.case, fa.make_inputs(self.case, 7, "cpu"))))
        self.assertTrue(changed(self.out, fa.reference(self.case, fa.make_inputs(self.case, 8, "cpu"))))

    def test_no_input_mutation(self):
        before = {k: v.clone() for k, v in self.values.items()}
        fa.reference(self.case, self.values)
        self.assertFalse(changed(before, self.values))

    def test_every_conditioning_input_matters(self):
        for name in ("text", "null_text", "video_cond", "state", "video_noise", "action_noise"):
            with self.subTest(input=name):
                bumped = self.values | {name: self.values[name] + 0.5}
                self.assertTrue(changed(self.out, fa.reference(self.case, bumped)))

    def test_bf16_reference_is_near_fp32_oracle(self):
        exact = fp32_reference(fa, self.case, self.values)
        for key in self.out:
            err = (self.out[key] - exact[key]).norm() / exact[key].norm()
            self.assertLess(float(err), 0.1, key)

    def test_reference_submission_passes_cpu_harness(self):
        result = evaluate_case(replace(self.case, backend="cuda"), REFERENCE_SUBMISSION, device="cpu",
                               trials=2, warmup=0, reps=1)
        self.assertEqual(result["status"], "correctness_only", result)


if __name__ == "__main__":
    unittest.main()
