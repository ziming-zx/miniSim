from pathlib import Path
import numpy as np
if __package__:
    from .core.parser import read_case, is_compositional, DAY, BAR
    from .core.deck_model import build_model, geometry
    from .core.simulator import simulate
    from .core.solver_options import make_solver, record, OPTIONS
else:
    from core.parser import read_case, is_compositional, DAY, BAR
    from core.deck_model import build_model, geometry
    from core.simulator import simulate
    from core.solver_options import make_solver, record, OPTIONS

def diagnostics(model,data,solver):
    """Component closure on accepted states in SI before display conversion."""
    flags=model.phase_state
    stock=[]
    net=[data["cum_oil"],data["cum_water"]-data["cum_injection"]]
    if "sg" in data:
        net.append(data["cum_gas"]-data["cum_gas_injection"])
    try:
        for i,p in enumerate(data["pressure"]):
            state=[p,data["sw"][i]]
            if "sg" in data:
                model.phase_state=data["phase_state"][i]
                state.append(np.where(model.phase_state,data["sg"][i],data["rs"][i]))
            stock.append(model.inventory(np.column_stack(state).ravel()).sum(0))
    finally:
        model.phase_state=flags
    error=np.asarray(stock)-stock[0]+np.column_stack([a.sum(1) for a in net])
    data["balance_peak"]=np.max(np.abs(error),axis=0)/np.maximum(stock[0],1e-30)
    data["pv_ref"]=model.grid.pv
    record(data,solver,model.grid.n)

def run(case, output="outputs", progress=None, mode="default"):
    if case["MODEL"]=="COMPOSITIONAL":
        if __package__:
            from .compositional.report import run_compositional
        else:
            from compositional.report import run_compositional
        return run_compositional(case,output,progress,mode)
    solver=make_solver(mode,"GRAPH" in case,case["MODEL"]=="BLACK_OIL",case.get("EXPORT_GNN",False))
    if "GRAPH" in case:
        if __package__:
            from .fracstudio.deck import simulate_graph
        else:
            from fracstudio.deck import simulate_graph
        out=simulate_graph(case["GRAPH"],case["folder"],Path(output),solver,progress,case["text"],case.get("dfn"))
        record(out,solver,out["pressure"].shape[1])
        np.savez_compressed(Path(output)/"results.npz",**out)
        return out
    model = build_model(case)
    options = {}
    if case.get("EVENTS"):
        options["tolerance"] = 1e-8
    data = simulate(model, case, output, solver=solver, progress=progress, **options)
    diagnostics(model,data,solver)
    data.update(geometry(case, model.grid))
    return save_results(case, data, output)


def save_results(case, data, output):
    data.update(model=case["MODEL"], case_name=case.get("case_name", ""),
                property_keys=["pressure", "sw", "por", "ki", "kj", "kk"],
                property_names=["Pressure", "Water saturation", "Porosity",
                                "Permeability I", "Permeability J", "Permeability K"],
                property_units=["bar", "fraction", "fraction", "mD", "mD", "mD"],
                length_unit="m", time_unit="day", rate_unit="Sm3/day", cumulative_unit="Sm3")
    if "sg" in data:
        data["pb"] /= BAR
        data["property_keys"] += ["so", "sg", "rs", "pb", "phase_state"]
        data["property_names"] += ["Oil saturation", "Gas saturation", "Dissolved gas ratio (Rs)",
                                   "Bubble point pressure", "Phase state"]
        data["property_units"] += ["fraction", "fraction", "Sm3/Sm3", "bar", "0 = Rs, 1 = Sg"]
        data["gor_unit"] = "Sm3/Sm3"
    data["times"] /= DAY
    data["pressure"] /= BAR
    for name in [k for k in data if k.endswith("_rate")]:
        data[name] *= DAY
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "results.npz", **data)
    return data


def log(step, day, dt, it, error, elapsed):
    print(f"{step:4} | {day:10.4f} | {dt:8.4f} | {it:6} | {error:8.2e} | {elapsed:.2f}s")


EXAMPLES = ("COMP_Depletion", "COMP_CO2", "COMP_Water", "COMP_Condensate")
COMP_SOLVERS = ("default", "direct", "lag", "cpr-amg")


def copy_example(name, folder):
    """Create an editable example without overwriting a user deck."""
    from shutil import copyfile
    if name not in EXAMPLES:
        raise ValueError(f"Unknown example {name}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for filename in (name + ".dat", "fluid.json"):
        copyfile(Path(__file__).parent / "cases" / name / filename, folder / filename)
    return folder / (name + ".dat")


def main(argv=None):
    import argparse
    import json
    import sys

    cli = argparse.ArgumentParser(prog="minisim", description="Validate or simulate a miniSim deck.")
    cli.add_argument("deck", type=Path, nargs="?")
    cli.add_argument("--solver", choices=OPTIONS, default="default",
                     help="Compositional supports default, direct, lag and cpr-amg")
    cli.add_argument("--out", type=Path, help="Fresh run directory or example destination")
    cli.add_argument("--timeout", type=float, help="Compositional worker timeout in seconds (default 1800)")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Read and validate the deck without solving")
    action.add_argument("--copy-example", choices=EXAMPLES, help="Copy an example to a new --out folder")
    args = cli.parse_args(argv)
    stage = "input"
    try:
        if args.copy_example:
            if args.deck or not args.out:
                cli.error("--copy-example requires --out and no deck")
            print(copy_example(args.copy_example, args.out))
            return 0
        if not args.deck:
            cli.error("a deck path is required")
        comp = is_compositional(args.deck.read_text(encoding="utf-8-sig"))
        if comp and args.solver not in COMP_SOLVERS:
            cli.error("Compositional supports default, direct, lag and cpr-amg")
        if args.timeout is not None and (not comp or args.check):
            cli.error("--timeout applies only to compositional simulations")
        if args.check:
            case = read_case(args.deck)
            print(json.dumps(dict(status="ok", model=case["MODEL"], deck=str(args.deck))))
            return 0
        if comp:
            if __package__:
                from .compositional.safe import supervise
            else:
                from compositional.safe import supervise
            output = args.out or Path("outputs") / args.deck.stem
            status = supervise(args.deck, output, args.solver,
                               1800 if args.timeout is None else args.timeout)
            print(json.dumps(status))
            return 0 if status["status"] == "ok" else 1

        case = read_case(args.deck)
        output = args.out or (Path("outputs") / args.deck.stem if "GRAPH" in case else Path("outputs"))
        stage = "simulation"
        print("Step | Time (day) | dt (day) | Newton | Residual | Runtime")
        result = run(case, output, log, args.solver)
        print(f"{result['solves']} solves | {result['rejected']} rejected | "
              f"{sum(result['switches'])} phase switches")
        return 0
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        error = dict(status="failed", category=stage, detail=str(exc), **getattr(exc, "location", {}))
        print(json.dumps(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
