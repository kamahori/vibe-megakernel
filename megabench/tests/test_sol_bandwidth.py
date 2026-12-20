"""GPU-aware HBM floors: the bandwidth table, the explicit override, and the labels they print."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
import unittest
from unittest import mock

from .. import sol
from ..cases import select_cases
from ..harness.runner import main

CASE = "dense-step-qwen3-06b-b1-s128"


def fake_torch(name: str | None, arch: str | None = None) -> types.ModuleType:
    """A torch module whose current device is *name* (None: no device)."""
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip="6.2" if arch else None)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: name is not None,
        current_device=lambda: 0,
        get_device_name=lambda index=0: name,
        get_device_properties=lambda index=0: types.SimpleNamespace(gcnArchName=arch))
    return torch


@contextlib.contextmanager
def device(name: str | None, arch: str | None = None):
    sol.detect_gpu.cache_clear()
    try:
        with mock.patch.dict(sys.modules, {"torch": fake_torch(name, arch)}):
            yield
    finally:
        sol.detect_gpu.cache_clear()


class BandwidthTableTests(unittest.TestCase):
    def test_device_names_map_to_their_peak(self) -> None:
        expected = {
            "NVIDIA B200": 8.0, "NVIDIA GB200": 8.0, "NVIDIA B300 SXM6 AC": 8.0,
            "NVIDIA H200": 4.8, "NVIDIA H200 NVL": 4.8,
            "NVIDIA H100 80GB HBM3": 3.35, "NVIDIA H100 PCIe": 2.0, "NVIDIA H100 NVL": 3.9,
            "NVIDIA H20": 4.0,
            "NVIDIA A100-SXM4-80GB": 2.039, "NVIDIA A100 80GB PCIe": 1.935,
            "NVIDIA A100-SXM4-40GB": 1.555, "NVIDIA A100-PCIE-40GB": 1.555,
            "NVIDIA L40S": 0.864, "NVIDIA L40": 0.864, "NVIDIA L4": 0.3, "NVIDIA A10G": 0.6,
            "NVIDIA GeForce RTX 5060 Laptop GPU": 0.384, "NVIDIA GeForce RTX 5060": 0.448,
            "NVIDIA GeForce RTX 4090": 1.008, "NVIDIA GeForce RTX 5090": 1.792,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition": 1.792,
            "AMD Instinct MI300X": 5.3, "AMD Instinct MI325X": 6.0, "AMD Instinct MI355X": 8.0,
            "AMD Instinct MI250X/MI250": 1.6, "AMD Instinct MI250X": 1.6, "AMD Instinct MI210": 1.6,
            "NVIDIA GH200 480GB": 4.0, "NVIDIA GH200 144G HBM3e": 4.9,
        }
        for name, tb_s in expected.items():
            with self.subTest(name=name):
                self.assertEqual(sol.lookup_hbm_tb_s(name)[1], tb_s)
        self.assertIsNone(sol.lookup_hbm_tb_s("NVIDIA Tesla T4"))

    def test_rocm_arch_fallback_when_the_name_is_unknown(self) -> None:
        self.assertEqual(sol.lookup_hbm_tb_s("", "gfx942:sramecc+:xnack-")[1], 5.3)
        with device("AMD Radeon Graphics", arch="gfx950"):
            bw = sol.resolve_hbm_bandwidth()
        self.assertEqual(bw["tb_s"], 8.0)
        self.assertIn("gfx950", bw["source"])


class ResolveTests(unittest.TestCase):
    def test_visible_gpu_sets_the_floor_and_names_it(self) -> None:
        case = select_cases("all", [CASE])[0]
        with device(None):
            b200 = sol.estimate_case(case)
        with device("NVIDIA H200"):
            h200 = sol.estimate_case(case)
        self.assertEqual(b200["hbm_bandwidth_tb_s"], 8.0)
        self.assertIn("reference; no GPU visible", b200["hbm_gpu"])
        self.assertEqual((h200["hbm_bandwidth_tb_s"], h200["hbm_gpu"]), (4.8, "NVIDIA H200"))
        self.assertAlmostEqual(h200["hbm_floor_ms"], b200["hbm_floor_ms"] * 8.0 / 4.8)

    def test_explicit_value_wins(self) -> None:
        with device("NVIDIA H200"):
            explicit = sol.resolve_hbm_bandwidth(1.0)
        self.assertEqual((explicit["tb_s"], explicit["source"]), (1.0, "--bandwidth-tb-s"))
        # The visible device is still named next to an explicit bandwidth.
        self.assertEqual(explicit["gpu"], "NVIDIA H200")
        with device(None):
            self.assertEqual(sol.resolve_hbm_bandwidth(1.0)["gpu"], "unspecified GPU")
        for bad in (0.0, -1.0, float("nan")):
            with device(None), self.assertRaises(ValueError):
                sol.resolve_hbm_bandwidth(bad)

    def test_unknown_gpu_uses_the_b200_reference_and_says_so(self) -> None:
        with device("NVIDIA Tesla T4"):
            bw = sol.resolve_hbm_bandwidth()
        self.assertEqual(bw["tb_s"], sol.DEFAULT_B200_BANDWIDTH_TB_S)
        self.assertIn("NVIDIA Tesla T4 (unknown", bw["gpu"])
        self.assertIn("--bandwidth-tb-s", bw["source"])

    def test_sol_command_reports_the_gpu_and_bandwidth(self) -> None:
        with device("NVIDIA A100-SXM4-80GB"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["sol", "--case", CASE, "--json"]), 0)
            report = json.loads(out.getvalue())
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                main(["sol", "--case", CASE])
        self.assertEqual(report["assumed_bandwidth_tb_s_per_gpu"], 2.039)
        self.assertEqual(report["bandwidth_gpu"], "NVIDIA A100-SXM4-80GB")
        self.assertEqual(report["cases"][0]["hbm_gpu"], "NVIDIA A100-SXM4-80GB")
        self.assertIn("2.039 TB/s peak HBM, NVIDIA A100-SXM4-80GB", text.getvalue())


class FeedbackTests(unittest.TestCase):
    def test_regime_weights_do_not_depend_on_the_gpu(self) -> None:
        from dataclasses import replace

        from ..harness import runner
        from .test_regimes import CASE_ID, REGIMES

        case = replace(select_cases("all", [CASE_ID])[0], regimes=tuple(REGIMES["regimes"]))
        items = {}
        for name in (None, "NVIDIA H200", "NVIDIA L40S"):
            with device(name):
                items[name] = runner._estimate_regimes(case, None, None)
        weights = {name: [s["weight"] for s in item["regimes"]] for name, item in items.items()}
        self.assertEqual(weights[None], [0.25, 0.75])
        self.assertEqual(weights[None], weights["NVIDIA H200"])
        self.assertEqual(weights[None], weights["NVIDIA L40S"])
        self.assertAlmostEqual(items["NVIDIA L40S"]["hbm_floor_ms"],
                               items[None]["hbm_floor_ms"] * 8.0 / 0.864)


if __name__ == "__main__":
    unittest.main()
