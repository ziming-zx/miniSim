import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from compositional import BAR, DAY, deck_model, parser
from compositional.report import run_compositional

ROOT = Path(__file__).resolve().parents[2]


def read(name="Depletion"):
    name = "COMP_" + name
    return parser.read_case(ROOT / "cases" / name / (name + ".dat"))


def check_jacobian(c, pressure):
    m = deck_model.build_model(c)
    u = m.initial.copy().reshape(-1, m.n_vars)
    u[:, 0] = (pressure + np.arange(len(u)) * 2) * BAR
    u[:, 1] = 0.29 + np.arange(len(u)) * 0.004
    x = u.ravel()
    old = m.inventory(x)
    dt = DAY * 0.3
    jac = m.assemble(x, old, dt)[1].toarray()
    cols = np.ones(x.size)
    cols[:: m.n_vars] = 1e7
    fd = []
    for h in np.diag(cols * 1e-6):
        plus = m.assemble(x + h, old, dt)[0]
        minus = m.assemble(x - h, old, dt)[0]
        fd.append((plus - minus) / 2e-6)
    exact = jac * cols
    return np.linalg.norm(exact - np.array(fd).T) / np.linalg.norm(exact)


class CompositionalTests(unittest.TestCase):
    def test_jacobian(self):
        for name, pressure in [
            ("Depletion", 90),
            ("Depletion", 198),
            ("CO2", 240),
            ("Water", 280),
            ("Condensate", 345),
        ]:
            err = check_jacobian(read(name), pressure)
            print(name, pressure, "Jacobian", err)
            self.assertLess(err, 2e-6)

    def test_multilayer_rate(self):
        c = read()
        c["CART"] = (2, 1, 2)
        c["wells"] = [(("P1", "PROD", 1, 0, 0, 1, 0.1, 10 / DAY), "RATE", 50 * BAR)]
        self.assertLess(check_jacobian(c, 110), 2e-6)

    def test_schedule(self):
        c = read()
        c.update(
            TMAX=0.6 * DAY,
            DT_MAX=0.1 * DAY,
            EVENTS=[
                dict(time=t * DAY, well="P1", action=action, **opts)
                for t, action, opts in [
                    (0.0, "RATE", dict(value=10 / DAY)),
                    (0.2, "SHUT", {}),
                    (0.3, "OPEN", {}),
                    (0.4, "BHP", dict(value=180 * BAR)),
                ]
            ],
        )
        with TemporaryDirectory() as folder:
            r = run_compositional(c, folder)
            t = r["times"]
            shut = (t > 0.2) & (t <= 0.3)
            active = (t <= 0.4) & ~shut
            np.testing.assert_allclose(r["oil_rate"][active, 0], 10, rtol=1e-7)
            self.assertGreater(shut.sum(), 0)
            self.assertTrue(np.all(r["component_rate_mol_s"][shut] == 0))
            np.testing.assert_allclose(r["bhp"][t > 0.4, 0], 180)
            self.assertLess(max(r["balance_peak"]), 1e-7)

    def test_no_flow(self):
        c = read()
        c.update(wells=[], TMAX=0.1 * DAY, PINIT=100 * BAR)
        with TemporaryDirectory() as folder:
            r = run_compositional(c, folder)
            np.testing.assert_allclose(r["pressure"], 100)
            self.assertEqual(r["solves"], 0)
            self.assertLess(max(r["balance_peak"]), 1e-13)

    def test_satnum(self):
        c = read()
        region = dict(
            swc=0.2,
            sor=0.1,
            sgc=0,
            ko=1,
            kw=0.8,
            kg=1,
            no=2,
            nw=2,
            ng=2,
            pcow=2e4,
            pcgo=1e4,
        )
        c.update(
            scal_regions=[region, dict(region, pcow=0, pcgo=0)],
            satnum=np.array([0, 1, 0, 1]),
        )
        self.assertLess(check_jacobian(c, 110), 2e-6)

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, "mole fractions"):
            path = ROOT / "cases/COMP_Depletion/COMP_Depletion.dat"
            parser.parse(
                path.read_text().replace("FEED 0", "ZINIT .1 .2 .3"), path.parent
            )
        with self.assertRaisesRegex(ValueError, "Direct"):
            run_compositional(read(), ".", mode="block")
