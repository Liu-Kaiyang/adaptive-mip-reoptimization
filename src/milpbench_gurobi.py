#!/usr/bin/env python3
"""
All-Gurobi backend for MILPBench SC.

Protocol:
  Gurobi anchor → Gurobi root LP → GBDT → Gurobi restricted MIP
  + Unrestricted Gurobi baseline under the same B / Threads / Seed.

Gap Estimation (MILPBench): solver-reported Model.MIPGap after optimize
(see Baseline Library/Gurobi/Code/Gurobi_the_benchmark.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import gurobipy as gp  # noqa: E402


def gurobi_version_str() -> str:
    v = gp.gurobi.version()
    return f"{v[0]}.{v[1]}.{v[2]}"


def read_lp(lp_path: Path | str) -> gp.Model:
    m = gp.read(str(lp_path))
    m.setParam("OutputFlag", 0)
    return m


def configure_model(
    m: gp.Model,
    *,
    timelimit: float,
    seed: int = 0,
    threads: int = 1,
    mip_gap: float | None = None,
) -> None:
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", float(max(timelimit, 0.0)))
    m.setParam("Seed", int(seed))
    m.setParam("Threads", int(threads))
    if mip_gap is not None:
        m.setParam("MIPGap", float(mip_gap))


def sense_str(m: gp.Model) -> str:
    return "maximize" if int(m.ModelSense) == -1 else "minimize"


def var_names(m: gp.Model) -> list[str]:
    return [v.VarName for v in m.getVars()]


def objective_value(m: gp.Model, x: dict[str, float]) -> float:
    """f = c^T x (+ ObjCon)."""
    total = float(m.ObjCon)
    for v in m.getVars():
        total += float(v.Obj) * float(x.get(v.VarName, 0.0))
    return total


def mip_gap_estimate(m: gp.Model) -> float:
    """MILPBench Gap Estimation ≡ Gurobi Model.MIPGap when defined."""
    try:
        g = float(m.MIPGap)
        if np.isfinite(g):
            return g
    except Exception:
        pass
    return float("nan")


def extract_solution(m: gp.Model) -> dict[str, float] | None:
    try:
        if m.SolCount <= 0:
            return None
        return {v.VarName: float(v.X) for v in m.getVars()}
    except Exception:
        return None


def solve_unrestricted(
    lp_path: Path | str,
    *,
    budget: float,
    seed: int = 0,
    threads: int = 1,
) -> dict:
    """Full-model Gurobi under wall-clock budget B (MILPBench-style)."""
    t0 = time.perf_counter()
    m = read_lp(lp_path)
    configure_model(m, timelimit=budget, seed=seed, threads=threads)
    m.optimize()
    wall = time.perf_counter() - t0
    sol = extract_solution(m)
    obj = float(m.ObjVal) if sol is not None else float("nan")
    return dict(
        status=int(m.Status),
        final_obj=obj,
        gap_mb=mip_gap_estimate(m),
        time_e2e=wall,
        time_opt=float(m.Runtime),
        nnodes=int(m.NodeCount),
        sol=sol,
        sense=sense_str(m),
    )


def solve_teacher(
    lp_path: Path | str,
    *,
    mip_gap: float = 0.005,
    t_max: float = 1200.0,
    seed: int = 0,
    threads: int = 1,
) -> dict:
    """
    Teacher / high-quality reference solve for training supervision.

    Stop when Model.MIPGap <= mip_gap OR wall TimeLimit >= t_max
    (both set as Gurobi parameters; first condition wins).
    """
    t0 = time.perf_counter()
    m = read_lp(lp_path)
    configure_model(m, timelimit=t_max, seed=seed, threads=threads)
    m.setParam("MIPGap", float(mip_gap))
    m.optimize()
    wall = time.perf_counter() - t0
    sol = extract_solution(m)
    if sol is None:
        raise RuntimeError(
            f"no feasible teacher within T_max={t_max}s "
            f"(status={m.Status})"
        )
    gap = mip_gap_estimate(m)
    hit_gap = bool(np.isfinite(gap) and gap <= float(mip_gap) + 1e-12)
    return dict(
        status=int(m.Status),
        x_teach=sol,
        teach_obj=float(m.ObjVal),
        g_ref_MB=gap,  # same semantics as MILPBench pickle second field
        time_teach=wall,
        time_opt=float(m.Runtime),
        nnodes=int(m.NodeCount),
        hit_mipgap=int(hit_gap),
        mip_gap_target=float(mip_gap),
        t_max=float(t_max),
        sense=sense_str(m),
    )


def solve_anchor(
    lp_path: Path | str,
    *,
    tau_a: float,
    seed: int = 0,
    threads: int = 1,
) -> dict:
    """Cheap feasible anchor on the full model."""
    t0 = time.perf_counter()
    m = read_lp(lp_path)
    configure_model(m, timelimit=tau_a, seed=seed, threads=threads)
    m.optimize()
    wall = time.perf_counter() - t0
    sol = extract_solution(m)
    if sol is None:
        raise RuntimeError(
            f"no feasible anchor within τ_A={tau_a}s "
            f"(status={m.Status})"
        )
    return dict(
        status=int(m.Status),
        x_anchor=sol,
        anchor_obj=float(m.ObjVal),
        gap_mb_anchor=mip_gap_estimate(m),
        time_anchor=wall,
        sense=sense_str(m),
    )


def normalize_lp_method(method: str | int | None) -> str:
    """
    Map user/CLI method to {barrier, pdhg, none}.
      barrier — Gurobi Method=2 (default Easy/Medium)
      pdhg    — Gurobi Method=6 (Hard default under auto)
      none    — skip root LP (features stay neutral / No-LP path)
    """
    if method is None:
        return "barrier"
    if isinstance(method, (int, float)):
        code = int(method)
        if code == 2:
            return "barrier"
        if code == 6:
            return "pdhg"
        if code < 0:
            return "none"
        raise ValueError(f"unsupported Method code for root LP: {code}")
    key = str(method).strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "barrier": "barrier",
        "bar": "barrier",
        "method2": "barrier",
        "2": "barrier",
        "pdhg": "pdhg",
        "method6": "pdhg",
        "6": "pdhg",
        "none": "none",
        "nolp": "none",
        "skip": "none",
        "off": "none",
    }
    if key not in aliases:
        raise ValueError(
            f"unknown lp method {method!r}; expected barrier|pdhg|none|auto"
        )
    return aliases[key]


def resolve_lp_method(method: str | int | None, *, scale: str | None = None) -> str:
    """
    auto → pdhg on Hard (Barrier ordering never starts iters), else barrier.
    Explicit barrier/pdhg/none always wins.
    """
    if method is None:
        method = "auto"
    raw = str(method).strip().lower()
    if raw in ("auto", "default", ""):
        if str(scale or "").strip().lower() == "hard":
            return "pdhg"
        return "barrier"
    return normalize_lp_method(method)


def _max_violation(m: gp.Model) -> float:
    """Best-effort primal violation magnitude (NaN if unavailable)."""
    for attr in ("MaxVio", "ConstrVio", "BoundVio"):
        try:
            v = float(getattr(m, attr))
            if np.isfinite(v):
                return v
        except Exception:
            continue
    return float("nan")


def _pdhg_iterate_usable(
    m: gp.Model,
    x_map: dict[str, float],
) -> tuple[bool, str, float]:
    """
    Accept a PDHG mid-iterate without using half-integrality as a poison signal.

    MIS/MVC root LPs are often legitimately near 0.5 (half-integral geometry).
    Reject only on non-finite values, clearly bad solver status, or absurd
    residual — never on \"most coordinates ≈ 0.5\".
    """
    xs = np.fromiter(x_map.values(), dtype=float, count=len(x_map))
    if xs.size == 0 or not bool(np.all(np.isfinite(xs))):
        return False, "X_nonfinite", float("nan")

    status = int(m.Status)
    # Numeric / infeasible-style failures: do not salvage.
    bad = {
        int(gp.GRB.INFEASIBLE),
        int(gp.GRB.INF_OR_UNBD),
        int(gp.GRB.UNBOUNDED),
        int(gp.GRB.NUMERIC),
    }
    if status in bad:
        return False, f"X_bad_status_{status}", float("nan")

    maxvio = _max_violation(m)
    # Loose gate: mid-iterates can be imperfect; only drop pathological residuals.
    if np.isfinite(maxvio) and maxvio > 1e3:
        return False, "X_high_vio", float(maxvio)
    return True, "X_timeout", float(maxvio) if np.isfinite(maxvio) else float("nan")


def _read_root_primal(
    m: gp.Model,
    *,
    method: str,
) -> tuple[dict[str, float] | None, dict[str, float] | None, str, float]:
    """
    Read a usable root-LP primal (and optional RC).

    barrier: require SolCount>0 (do not treat 0-iter BarX as lp_ok).
    pdhg:    SolCount>0 → X; else force-read X after timeout if finite /
             status / residual checks pass (keep legitimate half-integral X).

    Returns (x_map, rc_map, x_from, maxvio).
    """
    sol_count = int(m.SolCount)
    names = [v.VarName for v in m.getVars()]
    maxvio = _max_violation(m)

    def _from_attr(attr: str) -> dict[str, float] | None:
        try:
            vals = [float(getattr(v, attr)) for v in m.getVars()]
        except Exception:
            return None
        if not all(np.isfinite(vals)):
            return None
        return {n: x for n, x in zip(names, vals)}

    x_map: dict[str, float] | None = None
    x_from = "none"
    if sol_count > 0:
        x_map = _from_attr("X")
        if x_map is None:
            x_map = _from_attr("Xn")
            x_from = "Xn" if x_map is not None else "none"
        else:
            x_from = "X"
    elif method == "pdhg":
        # TimeLimit often leaves SolCount=0 even when PDHG has a usable iterate.
        x_map = _from_attr("X")
        if x_map is not None:
            ok, x_from, maxvio = _pdhg_iterate_usable(m, x_map)
            if not ok:
                x_map = None

    rc_map: dict[str, float] | None = None
    if x_map is not None:
        try:
            rc_map = {v.VarName: float(v.RC) for v in m.getVars()}
        except Exception:
            rc_map = None
    return x_map, rc_map, x_from, float(maxvio) if np.isfinite(maxvio) else float("nan")


def root_lp_state(
    lp_path: Path | str,
    *,
    timelimit: float,
    threads: int = 1,
    bar_conv_tol: float = 1e-3,
    method: str | int | None = "barrier",
    scale: str | None = None,
) -> tuple[dict[str, dict[str, float]], dict]:
    """
    Root LP relaxation features (Gurobi), matching SC LP semantics:
      x_lp, lp_fractionality, lp_confidence, lp_reduced_cost, lp_at_lb, lp_at_ub

    method:
      barrier — Method=2, Crossover=0, BarConvTol (Easy/Medium)
      pdhg    — Method=6, Crossover=0; read X even if SolCount=0 (Hard)
      none    — skip optimize; lp_ok=False (caller should No-LP score)
      auto    — hard→pdhg else barrier (via resolve_lp_method)

    lp_ok means a usable primal was obtained for LP-dependent features
    (not merely SolCount>0).
    """
    method_key = resolve_lp_method(method, scale=scale)
    empty_meta = dict(
        lp_ok=False,
        sol_count=0,
        status=-1,
        runtime=0.0,
        bar_conv_tol=float(bar_conv_tol),
        lp_method=method_key,
        x_from="none",
        pdhg_iter=-1,
        bar_iter=-1,
        max_vio=float("nan"),
    )
    if method_key == "none":
        return {}, empty_meta

    m = read_lp(lp_path)
    # Relax integer/binary → continuous
    for v in m.getVars():
        if v.VType in (gp.GRB.BINARY, gp.GRB.INTEGER):
            v.VType = gp.GRB.CONTINUOUS
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", float(max(timelimit, 0.0)))
    m.setParam("Threads", int(threads))
    m.setParam("Crossover", 0)
    if method_key == "barrier":
        m.setParam("Method", 2)
        m.setParam("BarConvTol", float(bar_conv_tol))
    elif method_key == "pdhg":
        m.setParam("Method", 6)
    else:
        raise ValueError(f"internal lp method error: {method_key}")
    m.optimize()

    x_map, rc_map, x_from, maxvio = _read_root_primal(m, method=method_key)
    lp_ok = x_map is not None
    out: dict[str, dict[str, float]] = {}
    for v in m.getVars():
        name = v.VarName
        if lp_ok:
            lp = float(x_map[name])
            rc = float(rc_map[name]) if rc_map is not None else 0.0
        else:
            lp = 0.5
            rc = 0.0
        lb, ub = float(v.LB), float(v.UB)
        frac = abs(lp - round(lp))
        q = float(np.clip(abs(lp - 0.5) * 2.0, 0.0, 1.0))
        out[name] = dict(
            x_lp=lp,
            lp_fractionality=frac,
            lp_confidence=q,
            lp_reduced_cost=rc,
            lp_at_lb=float(abs(lp - lb) < 1e-5) if np.isfinite(lb) else 0.0,
            lp_at_ub=float(abs(lp - ub) < 1e-5) if np.isfinite(ub) else 0.0,
        )

    bar_iter = -1
    pdhg_iter = -1
    try:
        bar_iter = int(m.BarIterCount)
    except Exception:
        pass
    try:
        pdhg_iter = int(m.PDHGIterCount)
    except Exception:
        pass

    meta = dict(
        lp_ok=bool(lp_ok),
        sol_count=int(m.SolCount),
        status=int(m.Status),
        runtime=float(m.Runtime),
        bar_conv_tol=float(bar_conv_tol),
        lp_method=method_key,
        x_from=x_from,
        pdhg_iter=pdhg_iter,
        bar_iter=bar_iter,
        max_vio=float(maxvio) if np.isfinite(maxvio) else float("nan"),
    )
    return out, meta


def solve_restricted(
    lp_path: Path | str,
    *,
    x_anchor: dict[str, float],
    free: set[str],
    timelimit: float,
    seed: int = 0,
    threads: int = 1,
    warm_start: bool = True,
    mip_gap: float | None = None,
) -> dict:
    """
    Fix all non-free integer vars to x^A; solve with remaining budget.
    Reports Model.MIPGap of this restricted model (MILPBench-style for
    predict-and-fix / neighborhood methods).

    mip_gap: if set, Gurobi MIPGap stop tolerance (default None → Gurobi 1e-4).
    """
    t0 = time.perf_counter()
    m = read_lp(lp_path)
    configure_model(
        m, timelimit=timelimit, seed=seed, threads=threads, mip_gap=mip_gap
    )

    for v in m.getVars():
        name = v.VarName
        if name in free:
            continue
        if v.VType not in (gp.GRB.BINARY, gp.GRB.INTEGER):
            continue
        if name not in x_anchor:
            continue
        val = float(round(x_anchor[name]))
        v.LB = val
        v.UB = val

    if warm_start:
        for v in m.getVars():
            if v.VarName in x_anchor:
                v.Start = float(x_anchor[v.VarName])

    m.optimize()
    wall = time.perf_counter() - t0
    sol = extract_solution(m)
    # Fall back to anchor if restricted search finds nothing
    fallback = False
    if sol is None:
        fallback = True
        sol = dict(x_anchor)
        obj = objective_value(m, sol)
        gap = float("nan")
    else:
        obj = float(m.ObjVal)
        gap = mip_gap_estimate(m)
    return dict(
        status=int(m.Status),
        final_obj=obj,
        gap_mb=gap,
        time_reopt=wall,
        time_opt=float(m.Runtime) if not fallback else 0.0,
        nnodes=int(m.NodeCount) if not fallback else 0,
        sol=sol,
        fallback_anchor=int(fallback),
        sense=sense_str(m),
    )


def verify_reference_objective(
    lp_path: Path | str,
    x_ref: dict[str, float],
    *,
    check_feasible: bool = False,
) -> dict:
    """Return f_ref = c^T x_ref. Optionally test feasibility by fixing to x_ref."""
    m = read_lp(lp_path)
    f_ref = objective_value(m, x_ref)
    out = dict(f_ref=f_ref, sense=sense_str(m), ref_feasible=None, status=None)
    if not check_feasible:
        return out
    for v in m.getVars():
        if v.VarName in x_ref:
            val = float(round(x_ref[v.VarName]))
            v.LB = val
            v.UB = val
    m.setParam("TimeLimit", 5.0)
    m.setParam("OutputFlag", 0)
    m.optimize()
    out["ref_feasible"] = bool(m.SolCount > 0 or m.Status == gp.GRB.OPTIMAL)
    out["status"] = int(m.Status)
    return out
