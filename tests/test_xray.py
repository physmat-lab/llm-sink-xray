"""Unit tests for llm-sink-xray."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_sink_xray.plot import render_xray_chart  # noqa: E402
from llm_sink_xray.probe import build_demo_report, save_xray_report  # noqa: E402


class LlmSinkXrayTests(unittest.TestCase):
    def test_demo_dual_tower_profile_and_chart(self) -> None:
        rep = build_demo_report()
        self.assertEqual(rep.spike_layer, 3)
        self.assertEqual(rep.cancel_layer, 31)
        self.assertGreater(rep.cancel_rel_ratio, 10.0)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            jp = save_xray_report(rep, out)
            cp = render_xray_chart(rep, out / "xray.png")
            self.assertTrue(jp.exists())
            self.assertTrue(cp.exists())
            self.assertGreater(cp.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
