"""Root-LP state per variable (pre-branching, search-free)."""
from __future__ import annotations

import numpy as np

from collect import build_model


def _vartype_str(v) -> str:
    raw = v.vtype()
    if isinstance(raw, str):
        return raw.upper()
    return str(raw).upper()


def lp_relax_state(
    family: str,
    idx: int,
    size: str,
    backend: str,
    timelimit: float,
) -> dict[str, dict[str, float]]:
    """Solve LP relaxation; return var_name → feature dict."""
    m = build_model(family, gen_seed=idx, backend=backend, size=size)
    m.hideOutput()
    m.setParam("limits/time", float(timelimit))

    var_info: dict[str, str] = {}
    for v in m.getVars(transformed=False):
        vt = _vartype_str(v)
        var_info[v.name] = vt
        if vt in ("BINARY", "INTEGER", "B", "I"):
            m.chgVarType(v, "CONTINUOUS")

    m.optimize()
    out: dict[str, dict[str, float]] = {}
    for v in m.getVars(transformed=False):
        name = v.name
        vt = var_info[name]
        try:
            lp = float(m.getVal(v))
        except Exception:
            lp = 0.5
        try:
            rc = float(m.getRedcost(v))
        except Exception:
            rc = 0.0
        try:
            basis = int(v.getBasisStatus())
        except Exception:
            basis = -1

        frac = abs(lp - round(lp)) if vt in ("BINARY", "INTEGER", "B", "I") else 0.0
        if vt in ("BINARY", "B"):
            q = float(np.clip(abs(lp - 0.5) * 2.0, 0.0, 1.0))
        elif vt in ("INTEGER", "I"):
            frac_i = abs(lp - round(lp))
            q = float(np.clip(1.0 - 2.0 * min(frac_i, 0.5), 0.0, 1.0))
        else:
            q = 0.5

        lb = float(v.getLbLocal())
        ub = float(v.getUbLocal())
        at_lb = float(abs(lp - lb) < 1e-5)
        at_ub = float(abs(lp - ub) < 1e-5)

        out[name] = dict(
            x_lp=lp,
            lp_fractionality=frac,
            lp_confidence=q,
            lp_reduced_cost=rc,
            lp_basis_status=float(basis),
            lp_at_lb=at_lb,
            lp_at_ub=at_ub,
        )
    return out
