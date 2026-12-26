---
name: minisim-pvt
description: Inspect a miniSim fluid, run a flash and export an EOS model.
---

Use the installed Python environment. Start with pvtstudio/cases/binary.dat from the checkout and inspect it with `python -m minisim.pvtstudio inspect <deck>`. Run `python -m minisim.pvtstudio run <deck> --out <fresh-folder>`. Verify the JSON response and fluid.json. Check component order, mole closure, pressure units and stability. CLI flash arguments --pa and --kelvin are absolute SI. Keep temperatures, pressures and feed indices explicit. Use minisim-compositional for flow.
