"""python -m fracstudio {build,run} ..."""
import argparse
from pathlib import Path
import numpy as np
from .builder import build
from .schema import Case
from .model import load, run
from .checks import balance


def execute(folder):
    m = load(folder)
    print(folder, m.grid.n, "nodes",flush=True)
    def progress(step,t,dt,it,error,elapsed):
        if step%20==0:
            print(f"{step}  day {t:.6g}  dt {dt:.4g}  Newton {it}  residual {error:.2e}",flush=True)
    o = run(m,progress)
    peak,final = balance(m,o)
    print("solves, cuts, seconds, peak, final",o["solves"],o["rejected"],o["runtime"],peak,final,flush=True)
    if not np.all(np.isfinite(peak)) or max(peak)>=1e-7:
        raise RuntimeError("Component balance failed")
    np.savez_compressed(folder/"result.npz",**o,balance_peak=peak,balance_final=final)
    return o


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True,dest="command")
    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("constraints",type=Path)
    destination = build_cmd.add_mutually_exclusive_group(required=True)
    destination.add_argument("folder",nargs="?",type=Path)
    destination.add_argument("--out",type=Path)
    commands.add_parser("run").add_argument("folder",type=Path)
    args = parser.parse_args()
    if args.command=="build":
        build(Case.load(args.constraints),args.out or args.folder)
    elif args.command=="run":
        execute(args.folder)


if __name__ == "__main__":
    main()
