# miniSim

**AI-native reservoir simulation for research** · v0.1.0-alpha · Python 3.10–3.13 · [Apache 2.0](LICENSE)

Run a waterflood, shut in a producer or refine a hydraulic fracture with a small, editable input file. Inspect the result in 3D or use NumPy to compare runs. The CLI, Python API and agent skill work locally without an AI account or a commercial simulator.

![Delta water saturation after 540 days in miniSim Display](docs/images/delta.png)

*Delta · An off-centre injector pushes water towards four producers. The colour scale shows water saturation. The horizontal permeability is higher along I than J.*

## Run your first waterflood

Start in the extracted source directory with an activated Python virtual environment. Install once, then run the deck and check the result.

```sh
python -m pip install -e .
python -m minisim cases/delta.dat --out outputs/delta
python skills/minisim/scripts/check_run.py outputs/delta/results.npz --days 540 --balance 1e-7
```

Look for day 540 and about **106,154 Sm³** of cumulative oil across all four producers. To test the effect of anisotropy, copy [delta.dat](cases/delta.dat), change PERMJ from 85 to 200 mD and run again in a fresh output directory.

## Explore the examples

All three examples use synthetic properties and well layouts. Each image shows an actual miniSim run.

### Restart · What happens when a producer shuts in?

```sh
python -m minisim cases/restart.dat --out outputs/restart
```

Open the [schedule](cases/restart.dat) and compare the event days with the pressure curve. P1 closes at day 20, reopens at day 30 and switches to 135 bar at day 50. Oil production should stop during the shut-in. The final cumulative oil is about 3,381 Sm³.

![Restart pressure history with three schedule events](docs/images/restart.png)

### Ridge · Three fracture stages along a horizontal well

```sh
python -m minisim.fracstudio build cases/ridge.json --out outputs/ridge
python -m minisim outputs/ridge/ridge.dat --out outputs/ridge-run
```

[The constraints](cases/ridge.json) define a 15 × 9 × 3 parent grid, logarithmic local refinement and two seeded fracture populations. The 30-day run produces about 48.17 Sm³ of oil. Keep the generated deck and sidecars together. Select **Main frac LGR** and **DFN** to see the three stages and secondary fractures.

![Ridge horizontal well with refined fracture planes and DFN](docs/images/ridge.png)

### Parallel wells · Shut in the middle producer

[Three horizontal wells](cases/MSHF_Parallel_3W/constraints.json) share one reservoir. H1 and H3 have six clusters each. H2 has four, with its own fracture conductivity and rate target. Try changing only H2 and compare its neighbours against the original run.

```sh
python -m minisim.fracstudio build cases/MSHF_Parallel_3W/constraints.json --out outputs/pad
python -m minisim outputs/pad/pad.dat --out outputs/pad-run
python skills/minisim/scripts/check_run.py outputs/pad-run/results.npz --days 12 --balance 1e-7
```

In **miniSim Display**, select **Frac Studio · Parallel wells** to edit placement, fracture settings and schedules. Choose a new case name and click **Build & open**, then **Run simulation**. Alternatively, load the CLI results from outputs/pad-run/results.npz. In **2D Results**, select H2 and oil rate. Production stops after day 4 and resumes after day 7 while H1 and H3 stay online.

The editor uses days, MPa and Sm³/day for well controls. JSON uses seconds, Pa and Sm³/s. Laterals run parallel to +I. Use one-based layers and avoid overlapping main fracture parents. For automation see the [fracStudio guide](skills/minisim/references/fracstudio.md).


### Compositional flow · Follow a fluid through depletion

```sh
python -m minisim --copy-example COMP_Depletion --out demo
python -m minisim demo/COMP_Depletion.dat --check
python -m minisim demo/COMP_Depletion.dat --solver direct --out results-eos
```

Use fresh destinations. Check exit codes and, for compositional jobs, require status.json to show success before reading results.npz. The default compositional timeout is 1,800 seconds. Use --timeout to change it. Invalid inputs can include source, line, keyword and previous_line. Numerical failures need separate investigation.

```python
import minisim
case = minisim.read_case("demo/COMP_Depletion.dat")
data = minisim.run(case, "results-api", solver="lag")
print(data["times"][-1], data["balance_peak"])
```

The in-process API accepts a path or a trusted SI case dictionary. Use the CLI for isolated workers. Conventional decks use metres, bar absolute, mD and days. Fracture graphs use SI, including Pa and seconds. In compositional results, times are days and pressure is bar. Water precedes the EOS species in inventory_mol. Positive component_rate_mol_s denotes withdrawal. Integrate accepted right-endpoint rates in seconds.

| Example | What to check |
|---|---|
| cases/five_spot_3d.dat | Water displacement |
| cases/black_oil_*.dat | Gas liberation, repressurization and 3-D flow |
| COMP_Depletion, COMP_Water, COMP_CO2, COMP_Condensate | Three to six EOS components with separate water |
| pvtstudio/cases/binary.dat | Binary fluid flash, saturation and depletion |
| cases/fracture.json | One-stage synthetic LGR graph with matrix and fracture continua |

The four COMP examples ship with the wheel. Keep fluid.json next to its deck. Match ZINIT and injection fractions to the fluid component order. EOS temperature is in °C in the flow deck. Use direct for verification, cpr-amg for a new pressure hierarchy each solve or lag for step-local reuse. The default selects direct below 500 cells and lag otherwise. Extreme near-critical states and local displacement fronts need time-step and grid sensitivity studies.

## Plugins and desktop viewer

```sh
python -m minisim.pvtstudio run pvtstudio/cases/binary.dat --out fluid-study
python -m minisim.fracstudio build cases/fracture.json --out graph
python -m minisim graph/graph.dat --out production
```

For the optional desktop viewer in the checkout on Windows with WebView2, install `python -m pip install -e ".[display]"` and run `python ui/app.py`. Choose delta.dat or restart.dat and click **Run simulation**. To view an existing run, use **Load results** and select its results.npz. Use **2D Results** for the pressure history. Use the CLI or Python API for compositional runs. The CI suite is headless.

## One skill for AI assistants

Copy the entire [skills/minisim](skills/minisim) folder to your agent's skills directory (for Codex, ~/.codex/skills/minisim). The [single entry point](skills/minisim/SKILL.md) loads Black Oil, Compositional, PVTStudio and fracStudio guides as needed. Install the Python package separately and point the agent at your checkout.

> Use $minisim to build three parallel producers, shut in H2 from day 4 to day 7 and compare oil production by well. Check component balance.

## Research scope and contributions

The solvers use implicit finite volumes. This alpha is intended for research and teaching. Check grid and time-step sensitivity before interpreting a local front or a near-critical state. The example totals are reproducibility checks for these synthetic inputs.

For a bug report, include a minimal shareable deck, Python version, solver, command and observed behaviour. For a numerical change, add a small regression with a conservation check. Keep proprietary models and reference results private.

## Regressions

Run from a clean checkout with a disposable virtual environment **outside** the source tree. The portable test installs the locally built wheel into that environment.

```sh
python -m pip install "setuptools>=77.0.3" wheel "numpy>=1.23" "scipy>=1.12" "pyamg>=5.2" "threadpoolctl>=3"
python -B ci/regress.py portable
```

The optional native Flash adapter requires Python 3.11 or newer. On Python 3.10 use the public API, which selects the scalar path without importing the 3.11-only adapter. On Windows x64 with Python 3.11+, MSVC, OpenMP and AVX2 use `python -B ci/regress.py native` to compile three kernels in temporary storage. The portable wheel contains no prebuilt libraries. The source freeze is checked before compilation. Binary fingerprints refer to the original validation build only. Fresh binaries must pass the native tests. Use MINISIM_PORTABLE=1 to force portable computation.

PUBLIC_FILES.json lists the reviewed files with SHA-256 digests (LF-normalized text and exact PNG bytes). Review changes before updating any entry. CI verifies tracked paths and contents, the frozen source manifests, numerical and error tests, and the installed package. The fixed numerical targets in tests/test_public.py come from miniSim on the included synthetic inputs. Keep private inputs, generated results and external validation artifacts outside this tree.

Third-party viewer files retain their license in ui/web/vendor/LICENSE. miniSim is licensed under the [Apache License 2.0](LICENSE).
