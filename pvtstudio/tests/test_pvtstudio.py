import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pvtstudio import Fluid, experiment, read_deck, run

DEMO = Path(__file__).resolve().parents[1] / "cases" / "binary.dat"


class PVTTests(unittest.TestCase):
    def setUp(self):
        d, self.jobs, _ = read_deck(DEMO)
        self.m = Fluid(d)
        self.z = self.m.feeds[0]

    def test_stability_flash(self):
        self.assertLess(self.m.stability(5e6, 350, self.z), -0.1)
        self.assertAlmostEqual(self.m.stability(20e6, 350, self.z), 0, places=8)
        for model in ("PR78", "SRK"):
            if model == "SRK":
                d = dict(
                    self.m.data,
                    model=model,
                    omega_a=[0.427480234] * 2,
                    omega_b=[0.08664035] * 2,
                )
                self.m = Fluid(d)
            r = self.m.flash(5e6, 350, self.z)
            b = r["beta"]
            self.assertTrue(0 < b < 1)
            x, y = (np.array(r[k]["mole_fractions"]) for k in ("liquid", "vapor"))
            np.testing.assert_allclose((1 - b) * x + b * y, self.z, atol=1e-12, rtol=0)
            f = self.m._eos(350)
            np.testing.assert_allclose(
                np.log(x) + f(5e6, x)[0], np.log(y) + f(5e6, y)[0], atol=1e-8
            )
            self.assertGreater(r["liquid"]["rho_kg_m3"], r["vapor"]["rho_kg_m3"])

    def test_bubble_dew_envelope(self):
        rows = self.m.envelope([310, 330, 350], self.z, 12e6, "bubble")
        self.assertAlmostEqual(rows[-1]["P_Pa"] / 1e6, 12.515205, places=5)
        for r in rows:
            p = r["P_Pa"]
            self.assertEqual(
                self.m.flash(p * 1.01, r["T_K"], self.z)["phase"], "liquid"
            )
            self.assertEqual(self.m.flash(p * 0.99, r["T_K"], self.z)["phase"], "two")
        dew = self.m.saturation(350, [0.98, 0.02], 2e7, "dew")
        self.assertAlmostEqual(dew["P_Pa"] / 1e6, 25.624497, places=5)

    def test_cvd(self):
        model = Fluid(dict(self.m.data, feeds=[[0.98, 0.02]]))
        result = experiment(
            model,
            dict(kind="CVD", feed=0, P_Pa=2e7, T_K=350, pressures=[20e6, 15e6, 10e6]),
        )
        vs = result["saturation"]["feed"]["v_m3_mol"]
        for b in result["rows"]:
            gas = b["state"]["vapor"]["v_m3_mol"] * b["gas_removed_mol"]
            self.assertAlmostEqual(b["Vrel"] - gas / vs, 1, places=10)
            self.assertLess(b["component_error"], 1e-12)

    def test_roundtrip_and_material_balance(self):
        with TemporaryDirectory() as folder:
            results = run(DEMO, folder)
            m = Fluid.load(Path(folder) / "fluid.json")
            self.assertEqual(m.flash(5e6, 350, self.z), results[0]["result"])
            for entry in results[2:]:
                for b in entry["result"]["rows"]:
                    self.assertLess(b["component_error"], 1e-12)
            self.assertEqual(
                json.loads((Path(folder) / "results.json").read_text()), results
            )

    def test_derivatives(self):
        j = self.m.derivatives(5e6, 350, self.z)
        self.assertLess(j["P_Pa"]["beta"], 0)
        self.assertAlmostEqual(
            j["n.C1"]["beta"] * 0.4 + j["n.nC10"]["beta"] * 0.6, 0, places=7
        )
        dp = (
            self.m.flash(5001000, 350, self.z)["beta"]
            - self.m.flash(4999000, 350, self.z)["beta"]
        ) / 2000
        self.assertAlmostEqual(j["P_Pa"]["beta"] / dp, 1, places=5)
        self.assertAlmostEqual(sum(j["T_K"]["liquid.mole_fractions"]), 0, places=8)

    def test_reject_bad_input(self):
        for value in ([0, 0], [-1, 2], [1, np.nan]):
            with self.assertRaises(ValueError):
                self.m.flash(5e6, 350, value)
        with self.assertRaises(ValueError):
            Fluid(dict(self.m.data, kij=[[0, 1], [0, 0]]))
        with TemporaryDirectory() as folder:
            f = Path(folder) / "bad.dat"
            f.write_text(DEMO.read_text(encoding="utf-8-sig") + "\n*UNKNOWN\n")
            with self.assertRaisesRegex(ValueError, "UNKNOWN"):
                read_deck(f)

    def test_pvc3_short_triangle(self):
        text = DEMO.read_text(encoding="utf-8-sig").replace(
            "*BIN 0.03", "*HCFLAG 1 1\n*PVC3 1.2\n*BIN"
        )
        with TemporaryDirectory() as folder:
            f = Path(folder) / "short.dat"
            f.write_text(text)
            model = Fluid(read_deck(f)[0])
            r = np.cbrt(model.vc)
            self.assertAlmostEqual(
                model.kij[1, 0], 1 - (2 * np.sqrt(np.prod(r)) / sum(r)) ** 1.2
            )
