"""
instances.py — 阶段 0 实例生成器
================================
- builtin：本文件内置生成器，仅用于管线冒烟测试（规模小，易被根节点秒杀）。
- ecole：官方生成器（Gasse 2019 / ND / PaS 对齐）。需 `conda install -c conda-forge ecole`。

用法（经 collect.py）：
    python collect.py --backend ecole --family setcover --size easy --idx 0 --seed 0
"""
import numpy as np

FAMILIES = ("setcover", "auction", "facility", "mis")

# Gasse 2019 / learn2branch-ecole 三档；本机试跑用 easy/medium，hard 留给集群
ECOLE_SIZES = {
    "setcover": {
        "easy": dict(n_rows=500, n_cols=1000, density=0.05),
        "medium": dict(n_rows=1000, n_cols=1000, density=0.05),
        "hard": dict(n_rows=2000, n_cols=1000, density=0.05),
    },
    "auction": {
        "easy": dict(n_items=100, n_bids=500),
        "medium": dict(n_items=200, n_bids=1000),
        "hard": dict(n_items=300, n_bids=1500),
    },
    "facility": {
        # 注意：Ecole CFL 在 macOS arm64 上 n_customers==n_facilities 会 SIGSEGV
        # （Gasse easy 原为 100×100）。改为 100×80 避开；medium/hard 本就不方。
        "easy": dict(n_customers=100, n_facilities=80),
        "medium": dict(n_customers=200, n_facilities=100),
        "hard": dict(n_customers=400, n_facilities=100),
    },
    "mis": {
        "easy": dict(n_nodes=500, graph_type="erdos_renyi", affinity=4),
        "medium": dict(n_nodes=1000, graph_type="erdos_renyi", affinity=4),
        "hard": dict(n_nodes=1500, graph_type="erdos_renyi", affinity=4),
    },
}


def _ecole_generator_cls(family):
    import ecole
    return {
        "setcover": ecole.instance.SetCoverGenerator,
        "auction": ecole.instance.CombinatorialAuctionGenerator,
        "facility": ecole.instance.CapacitatedFacilityLocationGenerator,
        "mis": ecole.instance.IndependentSetGenerator,
    }[family]


def make_ecole_pyscipopt(family, gen_seed, size="easy"):
    """用 Ecole 官方生成器产出实例，再转成 PySCIPOpt Model（供 collect.py 采标签）。"""
    if family not in ECOLE_SIZES:
        raise ValueError(f"unknown family: {family}")
    if size not in ECOLE_SIZES[family]:
        raise ValueError(f"size must be one of {list(ECOLE_SIZES[family])}, got {size!r}")
    gen = _ecole_generator_cls(family)(**ECOLE_SIZES[family][size])
    gen.seed(int(gen_seed))
    m = next(gen).as_pyscipopt()
    m.hideOutput()
    return m


# ---------- builtin（冒烟）----------

def setcover_balas_ho(n_rows=200, n_cols=500, density=0.05, max_coef=100, seed=0):
    """Balas-Ho 集合覆盖（近似 Ecole setcover）。返回 {row: [col,...]}, costs。"""
    rng = np.random.default_rng(seed)
    k = max(2, int(round(n_rows * density)))
    rows_of = [[] for _ in range(n_rows)]
    for j in range(n_cols):
        start = rng.integers(n_rows)
        cover = {(start + i) % n_rows for i in range(k)}
        cover |= set(rng.integers(0, n_rows, size=max(2, k // 2)).tolist())
        for i in cover:
            rows_of[i].append(j)
    costs = rng.integers(1, max_coef + 1, size=n_cols)
    return rows_of, costs


def combinatorial_auction(n_items=100, n_bids=500, seed=0):
    """简化版组合拍卖（正式实验用 Ecole CombinatorialAuctionGenerator）。
    返回 bids: [(items_list, price)]。最大化收益，每物品至多选一次。"""
    rng = np.random.default_rng(seed)
    bids = []
    for _ in range(n_bids):
        k = rng.integers(2, max(3, n_items // 10))
        items = sorted(rng.choice(n_items, size=min(k, n_items), replace=False).tolist())
        price = float(rng.integers(1, 100) * len(items))
        bids.append((items, price))
    return bids


def capacitated_facility_location(n_customers=50, n_facilities=20, seed=0):
    """Cornuejols 风格 CFL。返回 demands, capacities, fixed_costs, trans_costs。"""
    rng = np.random.default_rng(seed)
    demands = rng.uniform(1, 10, size=n_customers)
    capacities = rng.uniform(10, 30, size=n_facilities)
    total_d = demands.sum()
    capacities *= (1.5 * total_d) / capacities.sum()   # 紧容量 → 难实例
    fixed_costs = rng.uniform(50, 150, size=n_facilities)
    cust_xy = rng.uniform(0, 1, size=(n_customers, 2))
    fac_xy = rng.uniform(0, 1, size=(n_facilities, 2))
    trans = np.linalg.norm(cust_xy[:, None] - fac_xy[None], axis=-1) * 10
    return demands, capacities, fixed_costs, trans


def independent_set(n_nodes=100, edge_prob=0.25, seed=0):
    """Erdos-Renyi 图最大独立集（MIP 形式）。返回 edges: [(u,v)]。"""
    rng = np.random.default_rng(seed)
    A = np.triu(rng.random((n_nodes, n_nodes)) < edge_prob, 1)
    return np.argwhere(A).tolist(), n_nodes


GENERATORS = {
    "setcover": setcover_balas_ho,
    "auction": combinatorial_auction,
    "facility": capacitated_facility_location,
    "mis": independent_set,
}
