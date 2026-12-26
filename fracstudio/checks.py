"""Reconstruct component inventories from reported states, including dissolved gas."""
import numpy as np


def balance(model, out):
    flags = model.phase_state
    inventories = []
    try:
        for p, sw, sg, rs, free in zip(*(out[k] for k in ("pressure","sw","sg","rs","phase_state"))):
            model.phase_state = free
            x = np.column_stack((p, sw, np.where(free, sg, rs))).ravel()
            inventories.append(model.stock(p, *model.properties(x))[0].sum(0))
    finally:
        model.phase_state = flags
    cumulative = np.column_stack([out["cum_"+k].sum(1) for k in ("oil","water","gas")])
    error = np.abs(np.array(inventories)-inventories[0]+cumulative)
    return error.max(0)/inventories[0], error[-1]/np.maximum(cumulative[-1], 1e-30)
