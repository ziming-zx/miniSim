---
name: minisim-compositional
description: Build and run miniSim isothermal compositional reservoir decks, audit water and EOS component balance, diagnose phase transitions. Use for reservoir flow with fluid.json. Route standalone PVT experiments to minisim-pvt and black-oil flow to minisim.
---

# miniSim Compositional

Use the target interpreter with miniSim installed from the local wheel or with `python -m pip install -e .` in the checkout. Check `python -m minisim --help`. To work outside the repository, copy a complete starter with `python -m minisim --copy-example COMP_Depletion --out demo`. Other choices are COMP_CO2, COMP_Water and COMP_Condensate. Keep originals and commercial references intact.

The public Python equivalents are `import minisim`, `case = minisim.read_case(deck)` and `result = minisim.run(case, output, solver="direct")`. Passing a deck path to run also validates it. Only pass a dictionary for trusted SI data. The API runs in process and raises exceptions. Use the CLI for worker isolation, timeout and status.json. Do not call the internal SI decoder directly.

1. Read fluid.json and match every ZINIT and GINJ vector to its names order. FEED is zero-based. Use PVTStudio to generate a missing fluid. Keep all component slots including zero fractions. Specify temperature in Â°C and absolute pressure in bar. Require *MODEL COMPOSITIONAL and a relative *FLUID path.
2. Check grid size, endpoints, saturation and BHP limits. Standard volumes refer to the surface flash. A production RATE targets stock tank oil. Injection RATE targets surface water or gas. Events use days and apply to the following interval.
3. First validate with `python -m minisim demo/COMP_Depletion.dat --check`. Stop on nonzero exit. Correct the indicated source, line, keyword and previous_line when present. Never guess which duplicate value was intended. Run `python -m minisim demo/COMP_Depletion.dat --solver direct --out outputs/compositional/my-run` with case-specific paths. Use a fresh destination. Use direct for verification. For large grids select lag (pressure-first CPR with step-local AMG and block ILU reuse) or cpr-amg (rebuild for each Newton solve). Default switches at 500 cells. Avoid the Black Oil-only block and cpr modes. Set MINISIM_COMP_THREADS before process startup. See the module guide for build instructions and portable switches.
4. Open results.npz with NumPy. Require the final day, finite fields, mole fraction and saturation closure, and peak balance below 1e-7 per component. component_rate_mol_s is signed positive for withdrawal. Integrate with step seconds, excluding the initial rate. H2O precedes the EOS components in inventory and source arrays. z contains only EOS species.
5. Report Newton solves, cuts, worst balance and its component, pressure and production with units. Check zero flow while shut and pressure limits during rate control.

Use --timeout for unattended CLI jobs. Do not relax solver tolerances to bypass a failure.
