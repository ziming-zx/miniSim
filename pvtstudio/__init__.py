"""Independent PVTStudio API."""

from .deck import read_deck
from .eos import Fluid
from .experiments import experiment, run

__all__ = ["Fluid", "experiment", "read_deck", "run"]

# The optional native adapter uses starred subscripts (Python 3.11+).
# Offer the same availability flag as a missing DLL on older interpreters.
import sys as _sys

if _sys.version_info < (3, 11):
    from types import SimpleNamespace as _Namespace

    batch = _Namespace(lib=None)
