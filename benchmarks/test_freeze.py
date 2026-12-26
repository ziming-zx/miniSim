"""Exercise the release guard on disposable copies, never on the live kernels."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .check_freeze import ROOT, check


class FreezeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("compositional_freeze.json", "linear_solver_freeze.json"):
            path = Path("benchmarks") / name
            manifest = json.loads((ROOT / path).read_text(encoding="utf8"))
            for rel in (path, *manifest["source_sha256_lf"]):
                (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, self.root / rel)

    def test_solver(self):
        path = self.root / "core/variable_cpr.py"
        data = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(data.replace(b"\n", b"\r\n"))
        self.assertIn("core/variable.dll", check(self.root))
        path.write_bytes(data + b"# changed\n")
        with self.assertRaisesRegex(RuntimeError, "variable_cpr"):
            check(self.root)

    def test_newton(self):
        path = self.root / "core/simulator.py"
        path.write_bytes(b"# changed\n" + path.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "simulator"):
            check(self.root)

    def test_native(self):
        with self.assertRaises(FileNotFoundError):
            check(self.root, strict_native=True)
        (self.root / "core/variable.dll").write_bytes(b"wrong build")
        with self.assertRaisesRegex(RuntimeError, "variable.dll"):
            check(self.root)
