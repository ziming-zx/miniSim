"""miniSim public Python interface. Import numerical backends only on use."""


def read_case(deck):
    """Load a miniSim deck and resolve sidecars relative to it. Values are SI."""
    from .core.parser import read_case as load

    return load(deck)


def run(deck, output, *, solver="default", progress=None):
    """Run a path or a previously loaded case in process and return result arrays."""
    from pathlib import Path
    from .run_cli import run as simulate

    case = deck if isinstance(deck, dict) else read_case(deck)
    if case["MODEL"] == "COMPOSITIONAL" and any(
        (Path(output) / name).exists() for name in ("results.npz", "status.json")
    ):
        raise FileExistsError("Choose a fresh run directory")
    return simulate(case, output, progress=progress, mode=solver)


def copy_example(name, output):
    """Copy a bundled compositional deck and fluid into a new directory."""
    from .run_cli import copy_example as copy

    return copy(name, output)
