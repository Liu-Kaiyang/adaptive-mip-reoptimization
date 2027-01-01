#!/usr/bin/env python3
"""
oracle_actionability.py — Oracle Actionability Experiment（Stage 1 最高优先级）

链：Concentration → Reliability → Predictability → Actionability → Acceleration

对金标实例：
  1) 无干预重解 → 得到 x* 与 T_baseline（默认关 VBC，计时干净）
  2) 按金标多 seed 均值 effort 排序，取 top-k%
  3) 将 top-k 固定到 x*_i（或收窄界），再解 → T_oracle(k)
  4) 报告 S(k)=T_baseline/T_oracle(k)、节点比、LP 迭代比
  5) 对照：随机 k 个变量固定到 x*；bottom-k effort 固定到 x*

计时：S 使用 wall_total = build_model + fix/narrow + optimize（墙钟）。
CSV 另存 scip_time（getSolvingTime）、wall_opt（仅 optimize）。

判定（建议）：
  top-2%~5% 若 S≥5 → effort 是因果瓶颈，方向立住
  若 S≈1.1–1.2 → effort 只是轨迹相关，改做 U_i / U(S) 干预效用

用法：
    # 墙钟 S：top 1/2/5% + fix bottom 85/90/95%（释放 top 15/10/5%）
    python oracle_actionability.py --from-list gold_dev_blacklist.csv \\
        --labels gold_out/var_labels.parquet \\
        --k-fracs 0.01,0.02,0.05 --bottom-fracs 0.85,0.90,0.95 \\
        --no-controls --eval-seeds 0,1,2 --workers 4 \\
        --out-csv figs/oracle_gold_dev_wall.csv

    python oracle_actionability.py --from-list facility_gold_dev_blacklist.csv \\
        --labels gold_out_facility/var_labels.parquet \\
        --k-fracs 0.01,0.02,0.05 --bottom-fracs 0.85,0.90,0.95 \\
        --universe binary --no-controls --eval-seeds 0,1,2 --workers 4 \\
        --outdir runs_oracle_facility_wall \\
        --out-csv figs/oracle_facility_gold_dev_wall_bin.csv

Facility：默认/推荐 --universe binary（仅 100 个开/关；continuous s_ij 永不 fix）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from collect import build_model  # noqa: E402


def _strip_t(name: str) -> str:
    return name[2:] if isinstance(name, str) and name.startswith("t_") else name


def mean_effort_rank(labels: pd.DataFrame, family: str, size: str, idx: int) -> pd.Series:
    """返回 var_key → mean effort_share（降序）。无 labels 时返回空 Series（hard 推理）。"""
    if labels.empty:
        return pd.Series(dtype=float)
    m = labels[
        (labels.family == family) & (labels["size"] == size) & (labels.idx == idx)
    ]
    if len(m) == 0:
        return pd.Series(dtype=float)
    g = m.groupby(m["var_name"].map(_strip_t))["effort_share"].mean()
    return g.sort_values(ascending=False)


def objective_sense(m) -> str:
    """Return 'maximize' or 'minimize' from a PySCIPOpt Model."""
    try:
        raw = m.getObjectiveSense()
    except Exception:
        return "minimize"
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("maximize", "max"):
            return "maximize"
        if s in ("minimize", "min"):
            return "minimize"
    try:
        return "maximize" if int(raw) == -1 else "minimize"
    except (TypeError, ValueError):
        pass
    return "minimize"


def solve_once(
    family: str,
    idx: int,
    size: str,
    seed: int,
    timelimit: float,
    backend: str,
    fix: dict[str, float] | None = None,
    narrow: dict[str, tuple[float, float]] | None = None,
    with_vbc: bool = False,
    vbc_path: str | None = None,
) -> dict:
    """构建实例、施加 oracle 干预、求解；返回计时与节点等。

    计时约定：
      wall_total — build_model + fix/narrow + optimize（墙钟，S 应用这个）
      wall_opt   — 仅 optimize()
      time       — SCIP getSolvingTime()（不含 build/fix，易低估）
    """
    t_all0 = time.perf_counter()
    m = build_model(family, gen_seed=idx, backend=backend, size=size)
    m.hideOutput()
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))
    m.setParam("limits/time", float(timelimit))
    if with_vbc and vbc_path:
        m.setParam("visual/vbcfilename", vbc_path)
        m.setParam("visual/realtime", True)

    name_to_var = {v.name: v for v in m.getVars(transformed=False)}
    n_fixed = 0
    if fix:
        for vn, val in fix.items():
            v = name_to_var.get(vn)
            if v is None:
                continue
            # pyscipopt: fixVar(var, val) → (infeasible, fixed)
            try:
                infeas, did = m.fixVar(v, float(val))
                if did and not infeas:
                    n_fixed += 1
            except Exception:
                try:
                    m.chgVarLb(v, float(val))
                    m.chgVarUb(v, float(val))
                    n_fixed += 1
                except Exception:
                    pass
    if narrow:
        for vn, (lo, hi) in narrow.items():
            v = name_to_var.get(vn)
            if v is None:
                continue
            try:
                m.chgVarLb(v, float(lo))
                m.chgVarUb(v, float(hi))
                n_fixed += 1
            except Exception:
                pass

    t_opt0 = time.perf_counter()
    m.optimize()
    wall_opt = time.perf_counter() - t_opt0
    wall_total = time.perf_counter() - t_all0

    status = m.getStatus()
    sol = {}
    # 有 incumbent 就导出（含 timelimit 下的可行解，供 cheap anchor）
    try:
        nsols = int(m.getNSols())
    except Exception:
        nsols = 1 if status == "optimal" else 0
    if status == "optimal" or nsols > 0:
        for v in m.getVars(transformed=False):
            try:
                sol[v.name] = float(m.getVal(v))
            except Exception:
                pass

    nlp = None
    try:
        nlp = int(m.getNLPIterations())
    except Exception:
        pass

    sense = objective_sense(m)

    return dict(
        status=status,
        time=float(m.getSolvingTime()),
        wall=wall_total,          # 兼容旧字段：现为 build+fix+opt 墙钟
        wall_opt=wall_opt,
        wall_total=wall_total,
        nnodes=int(m.getNNodes()),
        gap=float(m.getGap()) if status != "infeasible" else None,
        primal=m.getPrimalbound() if status != "infeasible" else None,
        dual=m.getDualbound(),
        nlpiters=nlp,
        n_fixed=n_fixed,
        n_orig_vars=len(name_to_var),
        binary_vars=[
            n for n, v in name_to_var.items()
            if str(v.vtype()).upper() in ("BINARY", "INTEGER")
        ],
        sense=sense,
        sol=sol,
    )


def pick_topk(effort: pd.Series, k_frac: float, n_universe: int | None = None) -> list[str]:
    """按 effort 降序取 top floor(k_frac * n_universe)；缺省用 effort 长度。"""
    n_u = int(n_universe) if n_universe else len(effort)
    n = max(1, int(round(n_u * k_frac)))
    n = min(n, len(effort))
    return list(effort.head(n).index)


def pick_top_abs(effort: pd.Series, k_abs: int) -> list[str]:
    n = max(1, min(int(k_abs), len(effort)))
    return list(effort.head(n).index)


def pick_bottom_frac(effort: pd.Series, bottom_frac: float, n_universe: int) -> list[str]:
    """固定 bottom bottom_frac（effort 最低），释放 top (1−bottom_frac)。"""
    bf = float(bottom_frac)
    if not (0.0 < bf < 1.0):
        raise ValueError(f"bottom_frac 须在 (0,1)，得到 {bf}")
    n_free = max(1, int(round(n_universe * (1.0 - bf))))
    n_free = min(n_free, max(1, len(effort) - 1))
    free = set(effort.head(n_free).index)
    return [n for n in effort.index if n not in free]


def resolve_universe_mode(family: str, universe: str) -> str:
    """auto: facility→binary（combinatorial core）；其它族→all。"""
    u = (universe or "auto").lower()
    if u == "auto":
        return "binary" if family == "facility" else "all"
    if u not in ("all", "binary"):
        raise ValueError(f"unknown universe={universe}")
    return u


def intervention_effort(
    effort: pd.Series,
    xstar_keys: list[str],
    binary_vars: list[str],
    universe: str,
) -> tuple[pd.Series, int, str]:
    """返回 (effort 排序 Series, n_core, universe_used)。

    binary：只在 INTEGER/BINARY 上 rank / 取 percentile；continuous 永不进入 fix 集。
    all：全变量（BIP 族与 binary 等价）。
    """
    if universe == "binary":
        keys = [n for n in binary_vars if n in set(xstar_keys)]
        if not keys:
            # fallback：名字启发式（facility f_*）
            keys = [n for n in xstar_keys if n.startswith("f_")]
        if not keys:
            raise ValueError("binary universe 为空")
        eff = effort.reindex(keys, fill_value=0.0).sort_values(ascending=False)
        return eff, len(eff), "binary"
    eff = effort.reindex(xstar_keys, fill_value=0.0).sort_values(ascending=False)
    return eff, len(eff), "all"


def run_instance(
    family: str,
    size: str,
    idx: int,
    labels: pd.DataFrame,
    k_specs: list[tuple[str, float]],
    bottom_fracs: list[float],
    eval_seeds: list[int],
    timelimit: float,
    backend: str,
    mode: str,
    outdir: str,
    controls: bool = True,
    universe: str = "auto",
) -> pd.DataFrame:
    effort = mean_effort_rank(labels, family, size, idx)
    rows = []
    tag = f"{family}/{size}/{idx:04d}"

    for seed in eval_seeds:
        # --- baseline：无干预，拿 x* 与 T0 ---
        base = solve_once(family, idx, size, seed, timelimit, backend)
        if base["status"] != "optimal" or not base["sol"]:
            print(f"[skip] {tag}/seed{seed} baseline status={base['status']}", flush=True)
            continue
        xstar = base["sol"]
        # S 用墙钟 wall_total（build+fix/narrow+opt）；scip_time 仅对照
        T0 = float(base.get("wall_total", base.get("wall", base["time"])))
        T0_scip = float(base["time"])
        N0, L0 = base["nnodes"], base["nlpiters"]
        n_orig = base["n_orig_vars"]
        univ = resolve_universe_mode(family, universe)
        eff_core, n_core, univ = intervention_effort(
            effort, list(xstar.keys()), list(base.get("binary_vars") or []), univ,
        )

        # 保存 x*
        rundir = os.path.join(outdir, family, size, f"{idx:04d}", f"seed{seed}")
        os.makedirs(rundir, exist_ok=True)
        with open(os.path.join(rundir, "xstar.json"), "w") as f:
            json.dump({k: v for k, v in xstar.items()}, f)
        rows.append(dict(
            family=family, size=size, idx=idx, seed=seed,
            condition="baseline", k_mode="", k_value=0.0, k_frac=0.0, n_fix=0,
            n_orig_vars=n_orig, n_core=n_core, universe=univ,
            status=base["status"], time=T0, scip_time=T0_scip,
            wall_opt=float(base.get("wall_opt", float("nan"))),
            nnodes=N0, nlpiters=L0,
            speedup=1.0, node_ratio=1.0, lp_ratio=1.0 if L0 else None,
            gap=base["gap"],
        ))

        def _apply_and_record(cond: str, names: list[str], k_mode: str, k_val: float):
            # 只固定在 x* 里存在的名字
            names = [n for n in names if n in xstar]
            if mode == "fix":
                fix = {n: xstar[n] for n in names}
                narrow = None
            else:
                fix = None
                # 二元：收窄到 {0} 或 {1}；连续：±eps
                narrow = {}
                for n in names:
                    val = xstar[n]
                    if abs(val - round(val)) < 1e-6 and abs(val) <= 1 + 1e-6:
                        vv = float(round(val))
                        narrow[n] = (vv, vv)
                    else:
                        eps = 1e-5 * (1 + abs(val))
                        narrow[n] = (val - eps, val + eps)
            r = solve_once(
                family, idx, size, seed, timelimit, backend,
                fix=fix, narrow=narrow,
            )
            Tt = float(r.get("wall_total", r.get("wall", r["time"])))
            Tt_scip = float(r["time"])
            Tt_opt = float(r.get("wall_opt", float("nan")))
            Nt, Lt = r["nnodes"], r["nlpiters"]
            rows.append(dict(
                family=family, size=size, idx=idx, seed=seed,
                condition=cond, k_mode=k_mode, k_value=k_val,
                k_frac=(k_val if k_mode in ("frac", "bottom_frac") else float("nan")),
                n_fix=len(names), n_orig_vars=n_orig, n_core=n_core, universe=univ,
                status=r["status"], time=Tt, scip_time=Tt_scip, wall_opt=Tt_opt,
                nnodes=Nt, nlpiters=Lt,
                speedup=(T0 / Tt) if Tt and Tt > 0 else float("nan"),
                node_ratio=(N0 / Nt) if Nt and Nt > 0 else float("nan"),
                lp_ratio=(L0 / Lt) if (L0 and Lt and Lt > 0) else float("nan"),
                gap=r["gap"],
            ))
            print(
                f"[{tag}/seed{seed}] {cond} {k_mode}={k_val} "
                f"univ={univ} n_core={n_core} nfix={len(names)} "
                f"Twall={Tt:.2f}s (scip={Tt_scip:.2f}s opt={Tt_opt:.2f}s) "
                f"S={rows[-1]['speedup']:.2f}x "
                f"nodes {N0}→{Nt} status={r['status']}",
                flush=True,
            )

        rng = np.random.default_rng(seed + 17)
        all_keys = list(eff_core.index)
        for k_mode, k_val in k_specs:
            if k_mode == "abs":
                n = min(int(k_val), len(eff_core))
                top = pick_top_abs(eff_core, n)
                bot = list(eff_core.tail(n).index)
                rnd = list(rng.choice(all_keys, size=n, replace=False))
            else:
                top = pick_topk(eff_core, k_val, n_universe=n_core)
                n = len(top)
                bot = list(eff_core.tail(n).index)
                rnd = list(rng.choice(all_keys, size=min(n, len(all_keys)), replace=False))
            _apply_and_record("oracle_top_effort", top, k_mode, k_val)
            if controls:
                _apply_and_record("oracle_bottom_effort", bot, k_mode, k_val)
                _apply_and_record("oracle_random", rnd, k_mode, k_val)

        # 大比例 bottom：固定 bottom β（释放 top 1−β），仅在 combinatorial core 上
        for bf in bottom_fracs:
            names = pick_bottom_frac(eff_core, bf, n_core)
            _apply_and_record("oracle_fix_bottom", names, "bottom_frac", bf)

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    gcols = ["family", "condition", "k_mode", "k_value"]
    if "k_mode" not in df.columns:
        gcols = ["family", "condition", "k_frac"]
    g = (
        df[df.condition != "baseline"]
        .groupby(gcols, as_index=False)
        .agg(
            n=("speedup", "count"),
            speedup_med=("speedup", "median"),
            speedup_mean=("speedup", "mean"),
            node_ratio_med=("node_ratio", "median"),
            lp_ratio_med=("lp_ratio", "median"),
            time_med=("time", "median"),
            n_fix_med=("n_fix", "median"),
            frac_optimal=("status", lambda s: (s == "optimal").mean()),
        )
    )
    return g.sort_values(gcols)


def _worker(payload: tuple) -> pd.DataFrame:
    """模块级 worker，供 ProcessPoolExecutor pickle。"""
    (fam, size, idx, labels_path, k_specs, bottom_fracs, eval_seeds, timelimit,
     backend, mode, outdir, controls, universe) = payload
    labels = pd.read_parquet(labels_path)
    return run_instance(
        fam, size, idx, labels, k_specs, bottom_fracs, eval_seeds, timelimit,
        backend, mode, outdir, controls=controls, universe=universe,
    )


def main():
    p = argparse.ArgumentParser(description="Oracle Actionability Experiment")
    p.add_argument("--family", default="")
    p.add_argument("--size", default="medium")
    p.add_argument("--idx", type=int, default=-1)
    p.add_argument("--from-list", default="", help="CSV: family,size,idx")
    p.add_argument("--family-filter", default="",
                   help="仅跑该族（与 --from-list 联用）")
    p.add_argument("--labels", default="gold_out/var_labels.parquet")
    p.add_argument("--k-fracs", default="",
                   help="top-effort 固定比例，e.g. 0.01,0.02,0.05")
    p.add_argument("--k-abs", default="", help="absolute budgets (vars), e.g. 5,10,20,50")
    p.add_argument("--bottom-fracs", default="",
                   help="固定 bottom 大比例，e.g. 0.85,0.90,0.95 "
                        "(释放 top 15%%/10%%/5%%)")
    p.add_argument("--free-top-fracs", default="",
                   help="等价写法：释放 top 比例；会转为 bottom=1-α")
    p.add_argument("--eval-seeds", default="0,1,2")
    p.add_argument("--mode", choices=["fix", "narrow"], default="fix")
    p.add_argument("--backend", default="ecole")
    p.add_argument("--timelimit", type=float, default=3600)
    p.add_argument("--outdir", default="runs_oracle")
    p.add_argument("--out-csv", default="figs/oracle_actionability.csv")
    p.add_argument("--no-controls", action="store_true",
                   help="跳过小比例 bottom/random 对照（仍跑 top + bottom-fracs）")
    p.add_argument("--universe", default="auto",
                   choices=["auto", "all", "binary"],
                   help="干预宇宙：auto=facility→binary 其它→all；"
                        "binary=仅 INTEGER/BINARY（Facility combinatorial core）")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="最多跑几个实例（0=全部）")
    a = p.parse_args()

    k_fracs = [float(x) for x in a.k_fracs.split(",") if x.strip()]
    k_abs = [int(x) for x in a.k_abs.split(",") if x.strip()]
    bottom_fracs = [float(x) for x in a.bottom_fracs.split(",") if x.strip()]
    for ft in [float(x) for x in a.free_top_fracs.split(",") if x.strip()]:
        bottom_fracs.append(1.0 - ft)
    # 去重保序
    seen = set()
    bottom_fracs = [x for x in bottom_fracs if not (x in seen or seen.add(x))]

    if not k_fracs and not k_abs and not bottom_fracs:
        k_fracs = [0.01, 0.02, 0.05]
        bottom_fracs = [0.85, 0.90, 0.95]
    k_specs = [("frac", k) for k in k_fracs] + [("abs", float(k)) for k in k_abs]
    eval_seeds = [int(x) for x in a.eval_seeds.split(",") if x.strip()]
    labels = pd.read_parquet(a.labels)

    jobs = []
    if a.from_list:
        lst = pd.read_csv(a.from_list)
        if a.family_filter:
            lst = lst[lst.family == a.family_filter]
        for _, r in lst.iterrows():
            jobs.append((str(r.family), str(r["size"]), int(r.idx)))
    else:
        if not a.family or a.idx < 0:
            raise SystemExit("需要 --family/--idx 或 --from-list")
        jobs.append((a.family, a.size, a.idx))
    if a.limit:
        jobs = jobs[: a.limit]

    n_cond = len(k_specs) * (1 + (0 if a.no_controls else 2)) + len(bottom_fracs)
    print(
        f"Oracle actionability | {len(jobs)} inst | k_specs={k_specs} | "
        f"bottom_fracs={bottom_fracs} | universe={a.universe} | "
        f"seeds={eval_seeds} | mode={a.mode} | "
        f"≈{len(eval_seeds) * (1 + n_cond)} MIPs/inst (wall_total)",
    )
    if a.dry_run:
        from collect import build_model as _bm
        for fam, size, idx in jobs[:10]:
            try:
                univ = resolve_universe_mode(fam, a.universe)
                eff = mean_effort_rank(labels, fam, size, idx)
                m = _bm(fam, gen_seed=idx, backend=a.backend, size=size)
                bins = [
                    v.name for v in m.getVars(transformed=False)
                    if str(v.vtype()).upper() in ("BINARY", "INTEGER")
                ]
                keys = bins if univ == "binary" else list(eff.index)
                eff_c, n_core, univ = intervention_effort(eff, keys, bins, univ)
                print(f"  {fam}/{size}/{idx}: universe={univ} n_core={n_core}")
                for k_mode, k_val in k_specs:
                    if k_mode == "abs":
                        top = pick_top_abs(eff_c, int(k_val))
                    else:
                        top = pick_topk(eff_c, k_val, n_universe=n_core)
                    print(f"    top {k_mode}={k_val} nfix={len(top)} e.g. {top[:3]}")
                for bf in bottom_fracs:
                    bot = pick_bottom_frac(eff_c, bf, n_core)
                    print(
                        f"    bottom_frac={bf} nfix={len(bot)} "
                        f"n_free_core={n_core - len(bot)}",
                    )
            except Exception as e:
                print(f"  {fam}/{size}/{idx}: FAIL {e}")
        return

    os.makedirs(a.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True)
    parts = []
    controls = not a.no_controls
    payloads = [
        (fam, size, idx, a.labels, k_specs, bottom_fracs, eval_seeds, a.timelimit,
         a.backend, a.mode, a.outdir, controls, a.universe)
        for fam, size, idx in jobs
    ]

    if a.workers <= 1:
        for payload in payloads:
            parts.append(_worker(payload))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_worker, p): p for p in payloads}
            for fut in as_completed(futs):
                parts.append(fut.result())

    df = pd.concat([p for p in parts if len(p)], ignore_index=True) if parts else pd.DataFrame()
    if len(df) == 0:
        print("无结果")
        return
    df.to_csv(a.out_csv, index=False)
    summ = summarize(df)
    summ_path = a.out_csv.replace(".csv", "_summary.csv")
    summ.to_csv(summ_path, index=False)
    print("\n======== S(k) 摘要（中位 speedup, wall_total）========")
    print(summ.to_string(index=False))
    print(f"\n明细: {a.out_csv}")
    print(f"摘要: {summ_path}")
    top = summ[summ.condition == "oracle_top_effort"]
    if len(top):
        best = float(top["speedup_med"].max())
        at = top.loc[top["speedup_med"].idxmax()]
        kv = at.get("k_value", at.get("k_frac"))
        km = at.get("k_mode", "frac")
        print(f"\n>>> top-effort 最佳中位 S≈{best:.2f}x @ {km}={kv} "
              f"(nfix≈{at['n_fix_med']:.0f})")
    botm = summ[summ.condition == "oracle_fix_bottom"]
    if len(botm):
        bestb = float(botm["speedup_med"].max())
        atb = botm.loc[botm["speedup_med"].idxmax()]
        print(f">>> fix-bottom 最佳中位 S≈{bestb:.2f}x @ bottom_frac={atb['k_value']} "
              f"(nfix≈{atb['n_fix_med']:.0f})")


if __name__ == "__main__":
    main()