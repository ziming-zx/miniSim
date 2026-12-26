"""Named configurations of the existing linear solver."""
from .linear_solver import LinearSolver
from .accelerated import lib

OPTIONS={"default":"Default","direct":"Direct · SuperLU","cpr-amg":"CPR-AMG","lag":"CPR-AMG · lag"}
if lib:
    OPTIONS.update(block="Native block",cpr="Native CPR")

def make_solver(mode,graph=False,black=True,export=False):
    if mode not in OPTIONS: raise ValueError("Unknown solver")
    if mode not in ("default","direct") and (not black or export):
        raise ValueError("Select Default or Direct for two-phase or GNN export decks")
    if mode in ("cpr-amg","lag"):
        from .cpr import CPRPreconditioner
        solver=LinearSolver(preconditioner=CPRPreconditioner(),reuse_within_step=mode=="lag",
                            rtol=1e-7,max_iter=150)
    else:
        solver=LinearSolver()
        if mode!="default" or graph:
            solver.method="direct" if mode=="default" else mode
    solver.label=OPTIONS[mode] if mode!="default" else "Default / "+solver.method
    return solver

def record(data,solver,n):
    data.update(linear_solver=solver.label,active_cells=n,steps=len(data["times"])-1,
                linear_iterations=solver.stats["linear_iterations"],
                fallback=solver.stats["fallback"]+solver.stats.get("cpr_fallback",0))
    return data
