"""Per-case library baseline options, and the batched Dense library baseline."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import torch

from .. import baselines
from ..baselines import build
from ..cases import CASES, Case
from ..harness.correctness import _compare
from ..tasks import dense

DENSE = next(c for c in CASES if c.family == "dense_step")
MOE = next(c for c in CASES if c.family == "moe_step")
TINY = {"batch": 1, "context": 8, "layers": 2, "hidden": 64, "q_heads": 4,
        "kv_heads": 2, "head_dim": 16, "intermediate": 96, "vocab": 200}


class BaselineOptionsTests(unittest.TestCase):
    def test_options_normalize_and_round_trip(self) -> None:
        case = replace(DENSE, baseline_options={"pdl": True, "experts": "cutlass"})
        self.assertEqual(case.baseline_options, (("pdl", True), ("experts", "cutlass")))
        data = json.loads(json.dumps(case.to_dict()))
        self.assertEqual(data["baseline_options"], {"pdl": True, "experts": "cutlass"})
        self.assertEqual(Case(**data), case)
        self.assertEqual(Case(**json.loads(json.dumps(MOE.to_dict()))), MOE)

    def test_no_options_leave_the_contract_unchanged(self) -> None:
        self.assertNotIn("baseline_options", replace(DENSE, baseline_options=()).to_dict())

    def test_cases_select_the_strong_library(self) -> None:
        self.assertEqual(dict(MOE.baseline_options), {"experts": "cutlass", "pdl": True})
        self.assertEqual(dict(DENSE.baseline_options), {"pdl": True})
        for case in (DENSE, MOE):
            self.assertEqual(case.baselines, ("torch_compile_graph",))

    def test_options_are_part_of_the_cache_key(self) -> None:
        calls = []

        def fake(case, inputs, device, warmup, reps, **kwargs):
            calls.append(kwargs["options"])
            return {"best": {"variant": "torch_compile_graph", "cuda_event_p50_ms": 1.0}}

        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.dict(os.environ, {"MEGABENCH_BASELINE_CACHE": cache}), \
                mock.patch.object(baselines, "timing_baselines", side_effect=fake), \
                mock.patch.object(torch.cuda, "get_device_name", return_value="test GPU"):
            for options in ({"pdl": True}, {"pdl": False}, {"pdl": True}):
                baselines.cached_timing_baselines(DENSE, {}, "cuda", 1, 1, expected={},
                                                  exact={}, options=options)
            files = sorted(os.listdir(cache))
        # The third call is served from the cache written by the first.
        self.assertEqual(calls, [{"pdl": True}, {"pdl": False}])
        self.assertEqual(len(files), 2)

    def test_unknown_option_leaves_the_variants_unavailable(self) -> None:
        result = baselines.timing_baselines(DENSE, {}, "cpu", 1, 1, expected={}, exact={},
                                            variants=("torch_compile_graph",),
                                            options={"bogus": 1})
        self.assertNotIn("best", result)
        self.assertIn("TypeError", result["unavailable"])

    def test_pdl_option_turns_on_inductor_pdl_while_timing(self) -> None:
        import torch._inductor.config as inductor_config

        seen = []

        def record(*args, **kwargs):
            seen.append(inductor_config.triton.enable_pdl)
            raise ImportError("stop after build")

        before = inductor_config.triton.enable_pdl
        for pdl in (True, False):
            with mock.patch.object(baselines, "build", side_effect=record):
                baselines.timing_baselines(DENSE, {}, "cpu", 1, 1, expected={}, exact={},
                                           variants=("torch_compile_graph",),
                                           options={"pdl": pdl})
        self.assertEqual(seen, [True, False])
        self.assertEqual(inductor_config.triton.enable_pdl, before)


class DenseBatchedBaselineTests(unittest.TestCase):
    def test_batched_case_dispatches_and_matches_the_reference_on_cpu(self) -> None:
        case = replace(DENSE, id="tiny", params=TINY | {"batch": 3}, contexts=(8, 3, 5),
                       atol=0.03, rtol=0.03, bf16_rtol=0.03)
        values = dense.make_inputs(case, seed=5, device="cpu")
        with torch.inference_mode():
            expected = dense.reference(case, values)
            _compare(expected, build(case, "cpu", pdl=True)(values), case, "cpu", expected)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("flashinfer"),
                         "needs a CUDA GPU and FlashInfer")
    def test_flashinfer_path_matches_the_reference(self) -> None:
        # FlashInfer decode needs a supported head size.
        params = TINY | {"batch": 3, "context": 64, "hidden": 256, "head_dim": 128,
                         "intermediate": 256}
        case = replace(DENSE, id="tiny", params=params, contexts=(64, 17, 40),
                       atol=0.03, rtol=0.03, bf16_rtol=0.03)
        for pdl in (False, True):
            with self.subTest(pdl=pdl), torch.inference_mode():
                values = dense.make_inputs(case, seed=2, device="cuda")
                expected = dense.reference(case, values)
                _compare(expected, build(case, "cuda", pdl=pdl)(values), case, "cuda",
                         expected)


if __name__ == "__main__":
    unittest.main()
