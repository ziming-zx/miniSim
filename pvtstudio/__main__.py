"""AI-facing command line. All successful responses are JSON."""

import argparse
import json
import sys
from pathlib import Path

from . import Fluid, read_deck, run


def main():
    p = argparse.ArgumentParser(prog="pvtstudio")
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("inspect", "run", "export", "flash", "envelope"):
        cmd = sub.add_parser(name)
        cmd.add_argument("input", type=Path)
        if name in ("run", "export"):
            cmd.add_argument("--out", type=Path, required=True)
        if name in ("flash", "envelope"):
            cmd.add_argument("--feed", type=int, default=0)
            cmd.add_argument(
                "--pa",
                type=float,
                required=True,
                help="Absolute pressure or saturation guess",
            )
        if name == "flash":
            cmd.add_argument("--kelvin", type=float, required=True)
            cmd.add_argument("--derivatives", action="store_true")
        if name == "envelope":
            cmd.add_argument("--kelvin", type=float, nargs="+", required=True)
            cmd.add_argument("--branch", choices=["dew", "bubble"])
    a = p.parse_args()
    if a.action == "run":
        results = run(a.input, a.out)
        return dict(
            tasks=len(results),
            fluid=str(a.out / "fluid.json"),
            results=str(a.out / "results.json"),
        )
    if a.input.suffix.lower() == ".json":
        model = Fluid.load(a.input)
        tasks = []
    else:
        data, tasks, _ = read_deck(a.input)
        model = Fluid(data)
    if a.action == "inspect":
        return dict(
            model=model.model,
            components=model.data["names"],
            feeds=len(model.feeds),
            tasks=tasks,
        )
    if a.action == "export":
        if a.out.resolve() == a.input.resolve():
            raise ValueError("Choose a new output path")
        a.out.parent.mkdir(exist_ok=True, parents=True)
        model.export(a.out)
        return dict(fluid=str(a.out))
    if not 0 <= a.feed < len(model.feeds):
        raise ValueError("Feed out of range")
    z = model.feeds[a.feed]
    if a.action == "envelope":
        return model.envelope(a.kelvin, z, a.pa, a.branch)
    result = model.flash(a.pa, a.kelvin, z)
    if a.derivatives:
        result["derivatives"] = model.derivatives(a.pa, a.kelvin, z)
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except (ValueError, ArithmeticError, KeyError, IndexError, OSError) as e:
        print(json.dumps({"error": str(e), "type": type(e).__name__}), file=sys.stderr)
        sys.exit(1)
