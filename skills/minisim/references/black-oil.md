# Black Oil and oil-water

Use cases/delta.dat for a waterflood or cases/restart.dat for black-oil well events. Read the deck and any linked files before editing. Conventional decks use metres, bar absolute, mD, days and Sm³/day. Fracture graphs use SI. Events under *SCHEDULE take effect on the next interval. OPEN restores the last active control.

Run `python -m minisim cases/restart.dat --check`, then `python -m minisim cases/restart.dat --out outputs/restart`. For this example check day 90 and no flow after day 20 through day 30. For oil-water use default or direct. Check the solver choices with --help for three-phase flow. Keep graph files together and rebuild for geometry changes.

For comparisons hold nonexperimental inputs, tolerances and thread settings fixed. Distinguish solver runtime from process wall time. Inspect linear iterations and fallback counts when available. Compare fields at common times and align production using cumulative differences over common intervals. Record missing baselines and never label miniSim output as commercial data.

## Verify and report

Run `python <skill-folder>/scripts/check_run.py <results.npz> --days <expected-end-day>`. Add `--balance <limit>` for a specified strict bound. The script checks reported peaks and independently integrates rates. For an independent inventory audit use fracstudio/checks.py on SI graph states or run_cli.diagnostics before conventional display conversion. Do not claim closure from rate integration alone.

Report completion, cuts, Newton solves, peak errors by component, physical results with units, and artifact paths. Investigate failed or missing checks. For shutdowns verify zero rates and flat cumulative volumes. Shut pressure represents WI-weighted connection pressure. Use right-endpoint rates for integration and include dissolved gas in total gas.

For solver modifications preserve LinearSolver.solve and inspect core/solver_options.py. Run relevant regressions such as `python -m unittest tests.test_cpr`, `python -m tests.test_black_oil` or `python -m unittest discover -s tests` for core changes.
