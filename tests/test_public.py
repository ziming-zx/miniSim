"""Fixed miniSim-only numerical targets on small, synthetic grids."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core import accelerated, variable_cpr
from core.parser import read_case
from pvtstudio import batch
from run_cli import run

# Native Direct reference, mean P (bar), sum Sg, final oil/water/gas (Sm3).
TARGET = {
    "Depletion": (90.96711801986119, .7855930870974446, 235.87573606175744, .002307247599164297, 107151.62069657883),
    "Water": (272.31694317786526, 0, 317.6709983439551, .0005297152830182721, 15512.558692964485),
    "CO2": (195.87410523215664, 0, 108.55919450264176, .00041515669994049984, 8217.35838762312),
    "Condensate": (138.69467525036123, 3.1011074176016544, 47.915964579548664, .00483448316000592, 394837.7756238753),
    "black_oil_depletion": (145.22241088007036, 7.480636389834229, 1254.4763480351983, .0025107556886978656, 361481.1187046704),
}


class PublicCases(unittest.TestCase):
    def test_backends(self):
        loaded = [bool(module.lib) for module in (accelerated, variable_cpr, batch)]
        print("Loaded black-oil, CPR, flash:", loaded)
        if os.getenv("MINISIM_EXPECT") in {"portable", "native"}:
            self.assertEqual(loaded, [os.environ["MINISIM_EXPECT"] == "native"] * 3)

    def test_decks(self):
        for name, expected in TARGET.items():
            with self.subTest(name=name), TemporaryDirectory() as folder:
                black = name.startswith("black_oil")
                path = name + ".dat" if black else f"COMP_{name}/COMP_{name}.dat"
                case = read_case(Path("cases") / path)
                d = run(case, folder, mode="direct")
                t = d["times"]
                self.assertAlmostEqual(t[-1], 120 if black else 8)
                self.assertTrue(np.all(np.diff(t) > 0))
                self.assertEqual(d["rejected"], 0)
                self.assertLessEqual(np.max(d["residual"]), 1e-6 if black else 2e-10)
                np.testing.assert_allclose(d["so"] + d["sw"] + d["sg"], 1, atol=1e-10, rtol=0)
                self.assertTrue(np.all(np.isfinite(d["balance_peak"])))
                self.assertLess(max(d["balance_peak"]), 1e-7)
                values = [d["pressure"][-1].mean(), d["sg"][-1].sum()]
                for phase in ("oil", "water", "gas"):
                    rate = d[phase + "_rate"]
                    total = d["cum_" + phase]
                    np.testing.assert_allclose(np.diff(t) @ rate[1:], total[-1], rtol=1e-9, atol=1e-9)
                    values.append(total[-1].sum())
                np.testing.assert_allclose(values, expected, rtol=1e-7, atol=1e-9)
                if not black:
                    rates = d["component_rate_mol_s"][1:]
                    stock = d["inventory_mol"]
                    dt = np.diff(t)[:, None] * 86400
                    net = np.cumsum(dt * rates.sum(axis=1), axis=0)
                    inj = np.cumsum(dt * np.maximum(-rates, 0).sum(axis=1), axis=0)
                    err = abs(stock[1:] - stock[0] + net) / np.maximum(stock[0] + inj, 1)
                    self.assertLess(err.max(), 1e-7)
                print(name, "days", t[-1], "solves", d["solves"], "peak", max(d["balance_peak"]))

