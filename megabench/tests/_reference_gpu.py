"""Floors at the B200 reference bandwidth, whatever GPU the test host has.

``sol.estimate_case`` uses the visible GPU's peak HBM bandwidth by default. Tests whose
expected floors or binding resources assume B200 hide the device with this patch
(``tests/test_sol_bandwidth.py`` covers the per-GPU table itself).
"""

from __future__ import annotations

from unittest import mock

from .. import sol

B200_REFERENCE = mock.patch.object(sol, "detect_gpu", return_value=(None, None))
