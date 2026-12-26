# miniSim PVTStudio

Work from the MiniSim project root containing `pvtstudio/`. Use Python 3.10+ with NumPy and SciPy. Use absolute Pa and K for CLI flash arguments. Keep reference decks unchanged and use a separate output directory for every case.

1. Inspect the input with `python -m minisim.pvtstudio inspect PATH.dat`. Confirm the EOS, component order, zero-based feed, pressure basis and temperature. Distinguish *PRES guesses for saturation from experimental and calculated results. If creating a deck, start from `pvtstudio/cases/binary.dat` and replace all affected fluid arrays together. Never invent missing component data for a reference comparison.
2. Run `python -m minisim.pvtstudio run PATH.dat --out pvtstudio/outputs/CASE`. For fluid-only decks use `python -m minisim.pvtstudio export PATH.dat --out pvtstudio/outputs/CASE/fluid.json`. Require a zero exit code before reading artifacts.
3. Read `results.json` by task kind and feed. Check beta, composition closure, two-phase log fugacity residual below 1e-8 and step component_error below 1e-9. Report unresolved roots or dense splits explicitly. Check viscosity in Pa s before converting to cP. Report CVD liquid dropout against saturation volume.
4. Verify the exported fluid with `python -m minisim.pvtstudio flash pvtstudio/outputs/CASE/fluid.json --feed 0 --pa 5000000 --kelvin 350` using the requested state. Add `--derivatives` only on a smooth phase branch. For a curve use `python -m minisim.pvtstudio envelope PATH.dat --feed 0 --branch bubble --pa 12000000 --kelvin 310 330 350`. Check every row for errors.
For a smoke test use the bundled binary deck at 350 K and 5 MPa. Expect two phases and vapor mole fraction near 0.263891. Run `python -m unittest discover -s pvtstudio/tests` for regression checks.
