# fracStudio

Start with a copy of cases/MSHF_Parallel_3W/constraints.json from the checkout or the installed minisim package. For one lateral use cases/ridge.json in the checkout. Keep originals and write new builds to fresh paths. Existing result analysis does not need a rebuild.

## Design a pad

- Read fracstudio/constraints.schema.json and validate with Case.load from minisim.fracstudio.schema. Use metres, Pa, seconds, m² and Sm³/s. The main fracture kf_mD field uses mD. Convert days and daily rates with 86400.
- The shared box contains parallel +I producers. Each wells entry needs a unique name, x_start, length, y and one-based layer. Use minisim.fracstudio.pad.parallel(count, spacing, case.box) to start a centered layout. Preserve requested offsets and seeds. Do not silently move wells to fix a conflict.
- Use main for shared fracture settings and wells[i].main for overrides such as n_stages, half_length and kf_mD. Use one grid method for the pad. Check fracture reach in Y and Z, distinct snapped I columns per well and no shared main fracture parent between wells. Rebuild after edits.
- Put timed controls in well.events with time, well, action and value for RATE or BHP. SHUT and OPEN take no value. Events affect the next interval. Use active=false only for removing a well from the model and remove its events. OPEN resumes the preceding control.

## Run and verify

From the checkout with miniSim installed, run these commands for the unmodified example.

```sh
python -m minisim.fracstudio build cases/MSHF_Parallel_3W/constraints.json --out outputs/pad
python -m minisim outputs/pad/pad.dat --out outputs/pad-run
python skills/minisim/scripts/check_run.py outputs/pad-run/results.npz --days 12 --balance 1e-7
```

Keep graph sidecars together. Check exit codes before reading output. Verify the well order against the manifest. Inspect each rate column, cumulative oil and BHP. Graph times are seconds and rates are per second. In this example H2 must have zero flow and flat cumulative oil for intervals ending after day 4 through day 7, then resume production. H1 and H3 remain online. Shut pressure represents connection pressure. Report end day, rejected steps, component balance peaks and per-well totals. Rate integration alone does not establish mass conservation.
