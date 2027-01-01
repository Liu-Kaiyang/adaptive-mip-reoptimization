"""Release implementation of the binary correction-label problem in Appendix A.4."""
from pyscipopt import quicksum

from collect import build_model


def hamming_distance(sol, anchor, binary_keys):
    return sum(round(sol[k]) != round(anchor[k]) for k in binary_keys)


def find_nearest_optimal(family, idx, size, seed, backend, anchor, keys,
                         f_star, sense, eps_abs, eps_rel, timelimit):
    """Minimize changes to the binary anchor subject to the certified cutoff."""
    model = build_model(family, gen_seed=idx, backend=backend, size=size)
    model.hideOutput()
    model.setParam("limits/time", float(timelimit))
    model.setParam("randomization/randomseedshift", int(seed))
    model.setParam("randomization/permutevars", True)
    model.setParam("randomization/permutationseed", int(seed))
    variables = {v.name: v for v in model.getVars(transformed=False)}
    if any(variables[k].vtype() != "BINARY" for k in keys):
        raise ValueError("The correction label requires binary variables")
    eta = max(eps_abs, eps_rel * abs(f_star))
    objective = model.getObjective() + model.getObjoffset()
    if sense == "minimize":
        model.addCons(objective <= f_star + eta)
    elif sense == "maximize":
        model.addCons(objective >= f_star - eta)
    else:
        raise ValueError(sense)
    distance = quicksum(1 - variables[k] if round(anchor[k]) else variables[k]
                        for k in keys)
    model.setObjective(distance, "minimize")
    model.optimize()
    status = str(model.getStatus())
    sol = None
    if status == "optimal":
        sol = {k: model.getVal(v) for k, v in variables.items()}
    return {"status": status, "sol": sol}
