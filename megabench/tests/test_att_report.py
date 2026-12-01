"""Tests for the megakernel-phase-profiling ATT report script (no GPU, no decoder needed)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "megakernel-phase-profiling"
          / "scripts" / "att_report.py")
spec = importlib.util.spec_from_file_location("att_report", SCRIPT)
att = importlib.util.module_from_spec(spec)
spec.loader.exec_module(att)

HDR = "/opt/rocm/include/hip/amd_detail/amd_hip_atomic.h"


def row(isa, loc, vaddr, lat, stall=0, hits=1, oid=7):
    # [ISA, _, index, "file:line", codeobj, vaddr, hits, latency, stall, idle]
    return [isa, 0, vaddr, loc, oid, vaddr, hits, lat, stall, 0]


def args(**kw):
    base = dict(kernel="mk", source=None, line_offset=0, ranges=None, top=10, se_mask="0x1")
    base.update(kw)
    return argparse.Namespace(**base)


class AttributeTest(unittest.TestCase):
    def test_inline_chain_gives_helper_line_and_kernel_call_site(self):
        rows = [row("s_waitcnt vmcnt(0)", "mk.cu:20", 0x100, 50),
                row("global_atomic_add", HDR + ":90", 0x104, 10)]
        chains = {
            (7, 0x100): [("/w/mk.cu", 20, "wait"), ("/w/mk.cu", 300, "mk")],
            (7, 0x104): [(HDR, 90, "atomicAdd"), ("/w/mk.cu", 21, "wait"), ("/w/mk.cu", 410, "mk")],
        }
        out = att.attribute(rows, chains, 0)
        self.assertEqual(out[0], (("mk.cu", 20), ("mk.cu", 300), None))
        self.assertEqual(out[1], (("mk.cu", 21), ("mk.cu", 410), ("amd_hip_atomic.h", 90)))

    def test_fallback_charges_header_code_to_preceding_own_line(self):
        rows = [row("s_load", HDR + ":5", 0x0, 3),          # before any own line -> next own line
                row("v_add", "mk.cu:10", 0x4, 4),
                row("s_barrier", HDR + ":7", 0x8, 9)]
        out = att.attribute(rows, {}, 2)  # --line-offset 2
        self.assertEqual([o[0] for o in out], [("mk.cu", 8)] * 3)
        self.assertEqual(out[2][2], ("amd_hip_atomic.h", 7))


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name) / "cu0"
        ui = self.d / "ui_output_agent_1_dispatch_2"
        ui.mkdir(parents=True)
        rows = [["; mk", 0, 0, "", 7, 0, 0, 0, 0, 0],
                row("s_waitcnt vmcnt(0)", "/w/mk.cu:20", 0x100, 60, 60),
                row("global_load_dwordx4", "/w/mk.cu:50", 0x200, 30, 10),
                row("v_fma_f32", "/w/mk.cu:51", 0x204, 10)]
        (ui / "code.json").write_text(json.dumps({"code": rows}))
        (self.d / "run_gfx942_code_object_id_7.out").write_bytes(b"\x7fELF")
        (self.d / "run_gfx942_code_object_id_3.out").write_bytes(b"\x7fELF")
        (self.d / "x.att").write_bytes(b"raw")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ranges_use_call_sites(self):
        chains = {(7, 0x100): [("/w/mk.cu", 20, "wait"), ("/w/mk.cu", 300, "mk")],
                  (7, 0x200): [("/w/mk.cu", 50, "mk")], (7, 0x204): [("/w/mk.cu", 51, "mk")]}
        with unittest.mock.patch.object(att, "symbolize", return_value={a: c for (_, a), c in chains.items()}), \
                unittest.mock.patch.object(att, "build_kind", return_value="line-tables"):
            res = att.analyze(self.d, args(ranges="barrier:290-310,gemv:45-55"), 0)
        r = {x["name"]: x["cycles"] for x in res["data"]["ranges"]}
        self.assertEqual(r, {"barrier": 60, "gemv": 40})  # line 20 lives in the helper, called from 300
        self.assertIn("Hottest call sites", res["report"])
        self.assertIn("<- 300", res["report"])
        self.assertEqual(res["data"]["build"], "line-tables")

    def test_full_g_build_warns(self):
        with unittest.mock.patch.object(att, "symbolize", return_value={}), \
                unittest.mock.patch.object(att, "build_kind", return_value="full-g"):
            res = att.analyze(self.d, args(), 0)
        self.assertIn("built with full -g", res["report"])
        self.assertIn("decoder file:line", res["report"])
        self.assertNotIn("Hottest call sites", res["report"])

    def test_cleanup_keeps_traced_code_object(self):
        att.cleanup(self.d)
        left = sorted(p.name for p in self.d.iterdir() if p.is_file())
        self.assertEqual(left, ["run_gfx942_code_object_id_7.out"])
        self.assertTrue(att.has_waves(self.d))


class BuildKindTest(unittest.TestCase):
    def kind(self, dump):
        fake = unittest.mock.Mock(stdout=dump)
        with unittest.mock.patch.object(att, "llvm_tool", return_value="/bin/llvm-dwarfdump"), \
                unittest.mock.patch.object(att.subprocess, "run", return_value=fake):
            return att.build_kind(Path("obj.out"))

    def test_kinds(self):
        self.assertEqual(self.kind("DW_TAG_compile_unit\nDW_TAG_subprogram\nDW_TAG_inlined_subroutine"),
                         "line-tables")
        self.assertEqual(self.kind("DW_TAG_compile_unit\nDW_TAG_formal_parameter"), "full-g")
        self.assertEqual(self.kind(""), "none")
        self.assertEqual(att.build_kind(None), "unknown")


if __name__ == "__main__":
    unittest.main()
