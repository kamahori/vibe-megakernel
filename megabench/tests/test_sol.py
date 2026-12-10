"""Validate the public speed-of-light estimate against the P0 task contracts."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ..cases import Case, select_cases
from ..harness.runner import main
from ..sol import estimate_case


class SolTests(unittest.TestCase):
    def test_p0_byte_counts_match_issue_7_floor(self) -> None:
        expected = {
            "dense-step-qwen3-06b-b1-s128": 1207502352,
            "moe-step-qwen3-30b-a3b-b1-s128": 6097028624,
            "quant-step-gemma3-4b-w8-b1-s128": 4574608400,
            "quant-step-gemma3-4b-w4-b1-s128": 2970287120,
            "spec-target-step-llama31-8b-k4": 15029912680,
        }
        for case in select_cases("p0"):
            with self.subTest(case=case.id):
                row = estimate_case(case)
                self.assertEqual(row["minimum_bytes"], expected[case.id])
                self.assertEqual(sum(x["bytes"] for x in row["components"]),
                                 row["minimum_bytes"])
                self.assertAlmostEqual(row["hbm_floor_ms"],
                                       expected[case.id] / 8e9)

    def test_moe_counts_only_selected_experts_and_gemma_window(self) -> None:
        moe = select_cases("p0", ["moe-step-qwen3-30b-a3b-b1-s128"])[0]
        base = estimate_case(moe)
        doubled = Case(**(moe.to_dict() | {
            "params": moe.params | {"topk": 16},
        }))
        change = estimate_case(doubled)["minimum_bytes"] - base["minimum_bytes"]
        self.assertEqual(change, 8 * 3 * moe.params["layers"] *
                         moe.params["intermediate"] * moe.params["hidden"] * 2)

        gemma = select_cases("p0", ["quant-step-gemma3-4b-w4-b1-s128"])[0]
        short_window = Case(**(gemma.to_dict() | {
            "params": gemma.params | {"local_window": 33},
        }))
        parts = {part["name"]: part["bytes"]
                 for part in estimate_case(short_window)["components"]}
        local_layers = gemma.params["layers"] - gemma.params["layers"] // 6
        positions = local_layers * 32 + gemma.params["layers"] // 6 * 128
        self.assertEqual(parts["old_kv_cache_reads"],
                         2 * positions * gemma.params["kv_heads"] *
                         gemma.params["head_dim"] * 2)

    def test_cli_json_result_gap_and_planned_case(self) -> None:
        case = select_cases("p0")[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.jsonl"
            path.write_text(json.dumps({
                "case": case.to_dict(),
                "candidate_timing": {"cuda_event_p50_ms": 2.0},
            }) + "\n")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["sol", "--case", case.id,
                                       "--result", str(path), "--json"]), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["method"], "optimistic_one_read_hbm_floor")
            item = report["cases"][0]
            self.assertAlmostEqual(item["gap_to_hbm_floor_x"],
                                   2.0 / item["hbm_floor_ms"])
            self.assertAlmostEqual(item["percent_of_hbm_sol"],
                                   100 / item["gap_to_hbm_floor_x"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["sol", "--suite", "planned", "--json"]), 0)
            self.assertTrue(all(row["status"] == "unavailable"
                                for row in json.loads(output.getvalue())["cases"]))

    def test_work_floors_take_the_binding_resource(self) -> None:
        expected = {"tts-frame-step-csm-1b-b1-s128": "hbm",
                    "vla-action-step-pi05-b1": "hbm",
                    "world-frame-step-waypoint15-1b-f128": "tensor_core",
                    "megamoe-layer-deepseek-v4-pro-ep8-t512": "hbm",
                    "megamoe-layer-deepseek-v4-pro-ep8-t4096": "tensor_core",
                    "megamoe-layer-deepseek-v4-pro-1gpu-e48-t512": "hbm",
                    "megamoe-layer-deepseek-v4-pro-1gpu-e48-t4096": "tensor_core"}
        for case in select_cases("all", list(expected)):
            with self.subTest(case=case.id):
                row = estimate_case(Case(**(case.to_dict() | {"ready": True})), measured_ms=10.0)
                self.assertEqual(sum(x["bytes"] for x in row["components"]),
                                 row["minimum_bytes"])
                self.assertEqual(row["floor_ms"], max(row["hbm_floor_ms"], row["compute_floor_ms"],
                                                      row["nvlink_floor_ms"]))
                self.assertEqual(row["bound"], expected[case.id])
                self.assertAlmostEqual(row["gap_to_floor_x"], 10.0 / row["floor_ms"])
        megamoe = select_cases("all", ["megamoe-layer-deepseek-v4-pro-ep8-t4096"])[0]
        row = estimate_case(Case(**(megamoe.to_dict() | {"ready": True})))
        p = megamoe.params
        self.assertEqual(row["tensor_flops"],
                         2 * p["tokens"] * p["topk"] * 3 * p["intermediate"] * p["hidden"])
        # The single-GPU case has one EP8 rank's average work without the link term.
        for tokens in (512, 4096):
            wide, single = (estimate_case(Case(**(select_cases("all", [i])[0].to_dict() | {"ready": True})))
                            for i in (f"megamoe-layer-deepseek-v4-pro-ep8-t{tokens}",
                                      f"megamoe-layer-deepseek-v4-pro-1gpu-e48-t{tokens}"))
            self.assertEqual(single["nvlink_floor_ms"], 0)
            self.assertEqual((single["minimum_bytes"], single["tensor_flops"]),
                             (wide["minimum_bytes"], wide["tensor_flops"]))

    def test_sequential_steps_reread_weights_larger_than_l2(self) -> None:
        def parts(case_id: str, **params) -> dict:
            case = select_cases("all", [case_id])[0]
            case = Case(**(case.to_dict() | {"ready": True, "params": case.params | params}))
            return {part["name"]: part["bytes"] for part in estimate_case(case)["components"]}

        csm = select_cases("all", ["tts-frame-step-csm-1b-b1-s128"])[0].params
        fewer = parts("tts-frame-step-csm-1b-b1-s128", codebooks=csm["codebooks"] - 1)
        full = parts("tts-frame-step-csm-1b-b1-s128")
        once = full["depth_decoder_weights"] // (csm["codebooks"] - 1)
        self.assertEqual(full["depth_decoder_weights"] - fewer["depth_decoder_weights"], once)
        self.assertEqual(full["depth_decoder_weights"], 31 * once)

        pi05 = select_cases("all", ["vla-action-step-pi05-b1"])[0].params
        one = parts("vla-action-step-pi05-b1", denoise_steps=1)
        self.assertEqual(parts("vla-action-step-pi05-b1")["expert_weights"],
                         pi05["denoise_steps"] * one["expert_weights"])

    def test_frontier_tp_decode_floor_counts_selected_experts_from_real_shapes(self) -> None:
        # Issue #23's hand estimates: GLM-5.3-Flash TP4 reads about 6.05 GB per rank,
        # and GLM-5.2 TP8 has a 0.863 ms HBM floor at 8 TB/s per GPU.
        glm53, glm52 = select_cases("all", ["glm53-flash-step", "glm52-step"])
        row = estimate_case(glm53, 5.3, measured_ms=12.755)
        self.assertEqual(row["bound"], "hbm")
        self.assertAlmostEqual(row["minimum_gb"], 6.055, places=3)
        self.assertAlmostEqual(row["percent_of_sol"], 9.0, places=1)
        self.assertAlmostEqual(estimate_case(glm52)["hbm_floor_ms"], 0.863, places=3)

        def part(case: Case, name: str, **params) -> int:
            case = Case(**(case.to_dict() | {"params": case.params | params}))
            return {x["name"]: x["bytes"] for x in estimate_case(case)["components"]}[name]

        # Each rank reads its TP slice of the top-k routed experts only.
        experts = part(glm52, "routed_expert_weights")
        self.assertEqual(part(glm52, "routed_expert_weights", topk=4) * 2, experts)
        # Sparse attention reads at most index_topk old latent rows (the indexer's
        # own cache is still read in full), so a dense read of every row costs more.
        for case in select_cases("all", ["deepseek-v32-step-ctx4k", "deepseek-v32-step-ctx32k"]):
            with self.subTest(case=case.id):
                self.assertLess(part(case, "old_cache_and_state"),
                                part(case, "old_cache_and_state", index_topk=case.params["context"]))

    def test_bandwidth_scales_floor_and_rejects_invalid_values(self) -> None:
        case = select_cases("p0")[0]
        base = estimate_case(case)
        self.assertAlmostEqual(estimate_case(case, 4)["hbm_floor_ms"],
                               2 * base["hbm_floor_ms"])
        with self.assertRaises(ValueError):
            estimate_case(case, 0)
        with self.assertRaises(ValueError):
            estimate_case(case, measured_ms=float("nan"))


if __name__ == "__main__":
    unittest.main()
