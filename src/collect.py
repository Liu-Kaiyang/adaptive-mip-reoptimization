"""
collect.py — 单实例 × 单 seed 的标签采集（设计为可并行：每个 (idx, seed) 一次进程调用）

用法：
    # 正式实验（Ecole 官方生成器）
    python collect.py --backend ecole --family setcover --size easy --idx 0 --seed 0 --outdir runs
    # 冒烟（内置小规模生成器）
    python collect.py --backend builtin --family mis --idx 0 --seed 0 --outdir runs
    # 并行：xargs -P 32 或 slurm array job，每个任务一个 (family, idx, seed) 组合

输出目录结构：
    runs/<family>/<idx:04d>/seed<seed>/
        meta.json       实例级元数据（状态/节点数/时间/gap/变量数）
        var_stats.csv   逐变量 API 标签（y1 分支次数、类型、目标系数、最终界）
        tree.vbc        SCIP 导出的完整 B&B 树（y2/y4 的原始材料，勿删）
"""
import argparse, json, os, sys
from pyscipopt import Model, SCIP_BRANCHDIR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instances import FAMILIES, GENERATORS, make_ecole_pyscipopt


def build_model_builtin(family, gen_seed):
    """内置生成器 → PySCIPOpt（冒烟用）。gen_seed 固定实例身份（与 solver seed 解耦）。"""
    m = Model()
    m.hideOutput()
    if family == "setcover":
        rows_of, costs = GENERATORS[family](seed=gen_seed)
        xs = [m.addVar(f"x{j}", vtype="B", obj=float(costs[j])) for j in range(len(costs))]
        for i, cols in enumerate(rows_of):
            if cols:
                m.addCons(sum(xs[j] for j in cols) >= 1, name=f"c{i}")
    elif family == "auction":
        m.setMaximize()
        bids = GENERATORS[family](seed=gen_seed)
        xs = [m.addVar(f"x{b}", vtype="B", obj=price) for b, (_, price) in enumerate(bids)]
        n_items = max(max(items) for items, _ in bids) + 1
        for i in range(n_items):
            cover = [b for b, (items, _) in enumerate(bids) if i in items]
            if cover:
                m.addCons(sum(xs[b] for b in cover) <= 1, name=f"c{i}")
    elif family == "facility":
        demands, capacities, fixed, trans = GENERATORS[family](seed=gen_seed)
        C, F = len(demands), len(capacities)
        y = [m.addVar(f"y{j}", vtype="B", obj=float(fixed[j])) for j in range(F)]
        x = {(i, j): m.addVar(f"x{i}_{j}", vtype="C", obj=float(trans[i, j]))
             for i in range(C) for j in range(F)}
        for i in range(C):
            m.addCons(sum(x[i, j] for j in range(F)) >= demands[i])
        for j in range(F):
            m.addCons(sum(x[i, j] for i in range(C)) <= capacities[j] * y[j])
    elif family == "mis":
        m.setMaximize()
        edges, n = GENERATORS[family](seed=gen_seed)
        xs = [m.addVar(f"x{i}", vtype="B", obj=1.0) for i in range(n)]
        for k, (u, v) in enumerate(edges):
            m.addCons(xs[u] + xs[v] <= 1, name=f"c{k}")
    else:
        raise ValueError(family)
    return m


def build_model(family, gen_seed, backend="ecole", size="easy"):
    if backend == "ecole":
        return make_ecole_pyscipopt(family, gen_seed, size=size)
    if backend == "builtin":
        return build_model_builtin(family, gen_seed)
    raise ValueError(f"unknown backend: {backend}")


def run_dir(outdir, family, idx, seed, size="easy"):
    """统一输出路径：runs/<family>/<size>/<idx:04d>/seed<seed>/（避免多档规模互相覆盖）"""
    return os.path.join(outdir, family, size, f"{idx:04d}", f"seed{seed}")


def y1_top20_share(rows):
    """y1：分支次数最多的 top-20% 变量占总分支次数的比例。"""
    br = sorted((r["n_branch_down"] + r["n_branch_up"] for r in rows), reverse=True)
    tot = sum(br)
    if not br or tot <= 0:
        return 0.0
    k = max(1, len(br) // 5)
    return sum(br[:k]) / tot


def collect(family, idx, seed, outdir, timelimit, backend="ecole", size="easy"):
    rundir = run_dir(outdir, family, idx, seed, size=size)
    os.makedirs(rundir, exist_ok=True)
    m = build_model(family, gen_seed=idx, backend=backend, size=size)

    # --- 求解器配置：除 seed 与可视化外一律默认（标签必须反映默认 solver 行为）---
    m.setParam("visual/vbcfilename", os.path.join(rundir, "tree.vbc"))
    m.setParam("visual/realtime", True)
    m.setParam("randomization/randomseedshift", seed)
    # 单一协议：始终 permutevars，用 permutationseed 区分路径（避免奇偶双总体混合）
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", seed)
    m.setParam("limits/time", timelimit)

    orig_names = sorted(v.name for v in m.getVars(transformed=False))   # presolve 前快照
    m.optimize()

    # --- 逐变量 API 标签（变换后变量，名字带 t_ 前缀）---
    rows = []
    for v in m.getVars(transformed=True):
        rows.append(dict(
            var_name=v.name, vartype=v.vtype, obj_coef=v.getObj(),
            n_branch_down=v.getNBranchings(SCIP_BRANCHDIR.DOWNWARDS),  # y1 全程累计
            n_branch_up=v.getNBranchings(SCIP_BRANCHDIR.UPWARDS),
            lb_final=v.getLbGlobal(), ub_final=v.getUbGlobal(),  # 供 stage_label 判定
        ))
    import csv
    with open(os.path.join(rundir, "var_stats.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    top20 = y1_top20_share(rows)
    meta = dict(family=family, idx=idx, seed=seed, backend=backend, size=size,
                status=m.getStatus(),
                nnodes=m.getNNodes(), time=m.getSolvingTime(), gap=m.getGap(),
                n_orig_vars=len(orig_names), n_trans_vars=len(rows),
                y1_top20_share=top20,
                primal=m.getPrimalbound() if m.getStatus() != "infeasible" else None,
                dual=m.getDualbound())
    json.dump(dict(meta, orig_names=orig_names), open(os.path.join(rundir, "meta.json"), "w"))
    print(f"[done] {backend}/{size} {family}/{idx}/seed{seed}: "
          f"{meta['status']} nodes={meta['nnodes']} t={meta['time']:.1f}s "
          f"y1_top20={top20:.3f}", flush=True)
    return rundir, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, choices=list(FAMILIES))
    p.add_argument("--idx", type=int, required=True, help="实例编号（同时是生成器 seed）")
    p.add_argument("--seed", type=int, required=True, help="solver 随机 seed")
    p.add_argument("--backend", choices=["ecole", "builtin"], default="ecole",
                   help="ecole=官方生成器（正式）；builtin=内置小规模（冒烟）")
    p.add_argument("--size", choices=["easy", "medium", "hard"], default="easy",
                   help="仅 backend=ecole 时生效（Gasse 三档；hard 很慢，本机建议 medium）")
    p.add_argument("--outdir", default="runs")
    p.add_argument("--timelimit", type=float, default=3600)
    a = p.parse_args()
    collect(a.family, a.idx, a.seed, a.outdir, a.timelimit, backend=a.backend, size=a.size)
