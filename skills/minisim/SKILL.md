---
name: minisim
description: Run miniSim two-phase, black-oil and fractured models, audit conservation and compare solvers.
---

Use an installed miniSim wheel or install the checkout with `python -m pip install -e .`. Use `python -m minisim --help`. For EOS flow follow minisim-compositional. Keep input data local and use fresh output directories.

Start with `cases/black_oil_depletion.dat` in the checkout. Check the source deck, units, well targets, report times and sidecars. For the SI graph example run `python -m minisim.fracstudio build cases/fracture.json --out graph` and use graph/graph.dat. Rebuild after changing geometry or fracture properties.

Run `python -m minisim <deck> --check`, then `python -m minisim <deck> --solver direct --out <new-folder>`. In Python use `minisim.read_case(path)` and `minisim.run(path, output, solver="direct")`. Check exit status before consuming results.npz. Verify final day, accepted steps, rejected attempts, finite fields and balance_peak. In the checkout run `python skills/minisim/scripts/check_run.py <results.npz> --days <end>`. Report units and the peak error. Hold inputs and tolerances fixed for comparisons.
