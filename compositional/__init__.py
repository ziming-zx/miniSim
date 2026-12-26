"""Isothermal overall-composition finite-volume simulator."""

if "." in __package__:
    from ..core import (
        deck_model,
        parser,
        rock_fluid,
        scal,
        schedule,
        simulator,
        solver_options,
        wells,
    )
    from ..core.fixed_csr import FixedCSR
    from ..pvtstudio import Fluid
else:
    from core import (
        deck_model,
        parser,
        rock_fluid,
        scal,
        schedule,
        simulator,
        solver_options,
        wells,
    )
    from core.fixed_csr import FixedCSR
    from pvtstudio import Fluid

# Importing compositional.wells replaces the package's wells attribute.
# Keep a stable handle to the core well implementation and gravity constant.
core_wells = wells
BAR, DAY, MD = parser.BAR, parser.DAY, parser.MD


__all__ = [
    "BAR", "DAY", "MD", "FixedCSR", "Fluid", "deck_model", "parser", "rock_fluid",
    "scal", "schedule", "simulator", "solver_options", "wells",
]
