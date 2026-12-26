"""Run with a clean venv's python -I from a fresh directory after wheel installation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import unittest

import numpy as np
import minisim

CLI = Path(sysconfig.get_path("scripts")) / ("minisim.exe" if os.name == "nt" else "minisim")
MODULE = [sys.executable, "-I", "-m", "minisim"]
ENTRIES = ([str(CLI)], MODULE, [*MODULE[:-1], "minisim.run_cli"])
FIELDS = ("times", "pressure", "sw", "sg", "z", "cum_oil", "cum_gas", "cum_water",
          "component_rate_mol_s", "inventory_mol", "bhp", "balance_peak", "iterations")
ROOT = Path(__file__).resolve().parents[1]


def invoke(entry, *args, success=True, portable=False):
    env = dict(os.environ, MINISIM_COMP_THREADS="6", MINISIM_PORTABLE=str(int(portable)))
    env.pop("PYTHONPATH", None)
    p = subprocess.run([*entry, *args], env=env, timeout=120, capture_output=True)
    if (p.returncode == 0) != success:
        raise RuntimeError((args, p.returncode, p.stdout, p.stderr))
    return p


def verify(out, ref=None):
    with np.load(Path(out) / "results.npz") as a:
        if a["times"][-1] != 8 or not all(np.isfinite(a[k]).all() for k in FIELDS):
            raise ValueError(out)
        np.testing.assert_allclose(a["z"].sum(-1), 1, atol=1e-12, rtol=0)
        peak = float(np.max(a["balance_peak"]))
        if peak >= 1e-7:
            raise ValueError(peak)
        if ref:
            with np.load(Path(ref) / "results.npz") as baseline:
                for key in FIELDS:
                    np.testing.assert_array_equal(a[key], baseline[key], err_msg=key)
        return peak


def smoke(previous):
    installed = Path(minisim.__file__).resolve()
    if not installed.is_relative_to(Path(sysconfig.get_path("purelib")).resolve()):
        raise RuntimeError(f"Expected a wheel installation, found {installed}")
    report = {"installed": str(installed), "runs": {}, "invalid": {}}
    for entry in ENTRIES:
        invoke(entry, "--help")
    for name in ("Depletion", "Water", "CO2", "Condensate"):
        folder = Path("example " + name)
        deck = folder / f"COMP_{name}.dat"
        invoke(MODULE, "--copy-example", "COMP_" + name, "--out", folder)
        check = json.loads(invoke(ENTRIES[0], deck, "--check").stdout)
        if check["model"] != "COMPOSITIONAL":
            raise ValueError(check)
        for solver, entry in zip(("direct", "lag", "cpr-amg"), ENTRIES):
            out = name + "_" + solver
            status = json.loads(invoke(entry, deck, "--solver", solver, "--out", out).stdout)
            if status["status"] != "ok" or status != json.loads((Path(out) / "status.json").read_text()):
                raise ValueError(status)
            status["balance"] = verify(out, previous / out if previous else None)
            report["runs"][out] = status
            print(out, status["balance"], flush=True)
        case = minisim.read_case(deck)
        minisim.run(case, name + "_api", solver="direct")
        verify(name + "_api", name + "_direct")

    deck = Path("example Depletion/COMP_Depletion.dat")
    minisim.run(deck, "path_api", solver="direct")
    verify("path_api", "Depletion_direct")
    with unittest.TestCase().assertRaises(FileExistsError):
        minisim.run(deck, "path_api")
    invoke([sys.executable, ROOT / "run_cli.py"], deck, "--solver", "direct", "--out", "legacy")
    report["legacy"] = verify("legacy", "Depletion_direct")
    invoke(MODULE, deck, "--solver", "lag", "--out", "portable", portable=True)
    report["portable"] = verify("portable")
    invoke(MODULE, deck, "--out", "Depletion_direct", success=False)
    verify("Depletion_direct", "path_api")
    invoke(MODULE, deck, "--out", "expired", "--timeout", "0.01", success=False)
    if Path("expired/results.npz").exists() or json.loads(Path("expired/status.json").read_text())["category"] != "timeout":
        raise ValueError("Timeout protection failed")

    text = deck.read_text(encoding="utf8")
    for key, before, after in (("POR", "POR 0.2", "POR 0.2 0.05"),
                               ("PINIT", "PINIT 200", "PINIT 300\nPINIT 200"),
                               ("NONEXISTENT", "DT_MAX 0.5", "DT_MAX 0.5\n*NONEXISTENT"),
                               ("SWINIT", "SWINIT 0.2", "SWINIT 1.2")):
        bad = deck.with_name(key + ".dat")
        bad.write_text(text.replace(before, after), encoding="utf8")
        with unittest.TestCase().assertRaises(ValueError):
            minisim.run(bad, key + "_api")
        check = json.loads(invoke(MODULE, bad, "--check", success=False).stderr)
        out = Path(key + "_bad")
        invoke(ENTRIES[0], bad, "--out", out, success=False)
        status = json.loads((out / "status.json").read_text(encoding="utf8"))
        if (status["category"] != "input" or status["keyword"] != key or not status["line"]
                or status["detail"] != check["detail"] or (out / "results.npz").exists()
                or Path(key + "_api/results.npz").exists()):
            raise ValueError(status)
        report["invalid"][key] = status

    bo = ROOT / "cases/black_oil_depletion.dat"
    invoke(MODULE, bo, "--out", "black")
    result = minisim.run(bo, "black_api")
    with np.load("black/results.npz") as a:
        for key in ("times", "pressure", "sg", "sw", "cum_oil", "balance_peak"):
            np.testing.assert_array_equal(result[key], a[key])
        if abs(a["times"][-1] - 120) > 1e-8:
            raise ValueError("Incomplete black oil run")
        report["black_oil_days"] = float(a["times"][-1])
    Path("smoke.json").write_text(json.dumps(report, indent=2))
    print("Installed smoke passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Optional pre-change readiness output directory")
    smoke(parser.parse_args().previous)
