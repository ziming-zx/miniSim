---
name: minisim
description: Build, run and verify miniSim reservoir simulations. Use for Black Oil, oil-water or compositional flow, PVTStudio fluid studies, fracStudio fractured well pads, schedules and solver comparisons.
---

# miniSim

Work in the requested checkout with the target Python environment. Identify the deck, units, requested outputs and end time. If asked only for analysis, inspect existing results first. Use `python -m minisim --help` to check the installation. From a source checkout install with `python -m pip install -e .` if needed.

Read only the relevant guides. Combine them in workflow order.

- [Black Oil](references/black-oil.md) for oil-water and three-phase decks, well events, solver comparisons and conservation checks.
- [Compositional](references/compositional.md) for EOS flow, injection streams and component inventories.
- [PVTStudio](references/pvtstudio.md) for standalone flash, fluid experiments and fluid.json generation before compositional flow.
- [fracStudio](references/fracstudio.md) for single or parallel horizontal wells, DFN and grid refinement. Build the graph first, then use Black Oil for flow and reporting.

Keep source inputs intact and run in fresh directories. Use the CLI for isolated runs. Check exit status, final time, finite results and component balance before reporting. Use scripts/check_run.py relative to this skill for Black Oil and oil-water archives only. Report units, assumptions, solver, rejected steps and artifact locations. Keep private inputs and external validation results out of shared artifacts.
