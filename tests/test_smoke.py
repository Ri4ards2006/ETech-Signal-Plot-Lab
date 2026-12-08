#!/usr/bin/env python3
"""Lightweight syntax, reference-math, and CLI smoke tests for ETech-Signal-Plot-Lab."""

import ast
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import parity_check  # noqa: E402


class TestRepositorySmoke(unittest.TestCase):
    def test_all_python_scripts_parse_cleanly(self):
        py_files = []
        for subdir in ("circuits", "comms", "src", "tests"):
            base = ROOT / subdir
            if base.is_dir():
                py_files.extend(sorted(base.rglob("*.py")))
        self.assertGreater(len(py_files), 0, "Expected Python files in repository")

        for path in py_files:
            source = path.read_text(encoding="utf-8")
            try:
                ast.parse(source, filename=str(path))
            except SyntaxError as exc:
                self.fail(f"SyntaxError in {path.relative_to(ROOT)}: {exc}")

    def test_py_bode_rc_and_sallen_key_cutoff(self):
        r = 1000.0
        c = 1e-6
        tau = r * c
        wc = 1.0 / tau

        rc_gain_db, rc_phase_deg = parity_check.py_bode([1.0], [tau, 1.0], [wc])[0]
        self.assertAlmostEqual(rc_gain_db, -3.010299956639812, places=11)
        self.assertAlmostEqual(rc_phase_deg, -45.0, places=11)

        sk_gain_db, sk_phase_deg = parity_check.py_bode(
            [1.0], [tau * tau, 2.0 * tau, 1.0], [wc]
        )[0]
        self.assertAlmostEqual(sk_gain_db, -6.020599913279624, places=11)
        self.assertAlmostEqual(sk_phase_deg, -90.0, places=11)

    def test_rust_cli_help_and_unknown_mode(self):
        rust_bin = parity_check.RUST_BIN
        if not rust_bin.is_file():
            self.skipTest(f"Release binary not built at {rust_bin}")

        help_res = subprocess.run(
            [str(rust_bin), "--help"], capture_output=True, text=True, check=False
        )
        self.assertEqual(help_res.returncode, 0)
        self.assertIn("Usage:", help_res.stderr)

        bad_res = subprocess.run(
            [str(rust_bin), "--unknown-mode"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_res.returncode, 0)
        self.assertIn("unknown mode", bad_res.stderr)


if __name__ == "__main__":
    unittest.main()
