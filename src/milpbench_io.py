#!/usr/bin/env python3
"""MILPBench I/O: official splits, LP paths, reference pickles (SC / IS / MVC)."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

SCALES = ("easy", "medium", "hard")
FAMILIES = ("SC", "IS", "MVC")
BUDGETS = {"easy": 600.0, "medium": 2000.0, "hard": 4000.0}
# Frozen protocol: τ_A = α * B (feasibility prerequisite only; not tuned on gap).
ALPHA_ANCHOR = 0.10
RHO_FROZEN = 0.875

# Dir / LP / pickle stem prefix (after renaming MIS_* → IS_*).
FAMILY_PREFIX = {
    "SC": "SC",
    "IS": "IS",
    "MVC": "MVC",
}

# Default objective sense (LP text still parsed for reporting).
FAMILY_SENSE = {
    "SC": "minimize",
    "IS": "maximize",
    "MVC": "minimize",
}

# Published Table-12 Gap Estimation (MILPBench SC), for caption/reference only.
PUBLISHED_GAP = {
    "GNN&GBDT": {"easy": 0.039, "medium": 0.985, "hard": 0.989},
    "Predict&Search": {"easy": 0.022, "medium": None, "hard": None},
    "GNN-MILP": {"easy": 0.117, "medium": None, "hard": None},
    "Neural Diving": {"easy": 0.024, "medium": 0.986, "hard": None},
    "Gurobi": {"easy": 0.041, "medium": 0.986, "hard": 0.992},
}


def normalize_family(family: str | None) -> str:
    """Map aliases → {SC, IS, MVC}."""
    if family is None or str(family).strip() == "":
        return "SC"
    key = str(family).strip().upper().replace("-", "").replace("_", "")
    aliases = {
        "SC": "SC",
        "SETCOVER": "SC",
        "SETCOVERING": "SC",
        "IS": "IS",
        "MIS": "IS",
        "INDEPENDENTSET": "IS",
        "MAXINDEPENDENTSET": "IS",
        "MVC": "MVC",
        "VERTEXCOVER": "MVC",
        "MINVERTEXCOVER": "MVC",
    }
    if key not in aliases:
        raise ValueError(
            f"unknown family {family!r}; expected one of {FAMILIES} "
            f"(aliases: MIS→IS, SetCover→SC, ...)"
        )
    return aliases[key]


def family_prefix(family: str | None) -> str:
    return FAMILY_PREFIX[normalize_family(family)]


def family_sense(family: str | None) -> str:
    return FAMILY_SENSE[normalize_family(family)]


def default_out_dir(family: str | None) -> str:
    return f"figs/milpbench_{normalize_family(family).lower()}"


@dataclass(frozen=True)
class InstanceRef:
    scale: str
    idx: int
    name: str
    lp_path: Path
    pickle_path: Path
    is_test: bool
    family: str = "SC"


def scale_dir(root: Path | str, scale: str, family: str | None = "SC") -> Path:
    pref = family_prefix(family)
    return Path(root) / f"{pref}_{scale}_instance"


def parse_test_indices(test_set_txt: Path) -> set[int]:
    """Parse official test_set.txt → instance indices."""
    out: set[int] = set()
    if not test_set_txt.is_file():
        raise FileNotFoundError(test_set_txt)
    for line in test_set_txt.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"_(\d+)\.lp$", line)
        if not m:
            raise ValueError(f"unrecognized test entry: {line!r}")
        out.add(int(m.group(1)))
    return out


def discover_scale(
    root: Path | str,
    scale: str,
    family: str | None = "SC",
) -> list[InstanceRef]:
    fam = normalize_family(family)
    pref = family_prefix(fam)
    d = scale_dir(root, scale, fam)
    lp_dir = d / "LP"
    pk_dir = d / "Pickle"
    if not lp_dir.is_dir() or not pk_dir.is_dir():
        raise FileNotFoundError(f"missing LP/Pickle under {d}")
    test_idx = parse_test_indices(d / "test_set.txt")
    refs: list[InstanceRef] = []
    for lp in sorted(lp_dir.glob(f"{pref}_*_instance_*.lp")):
        m = re.search(r"_(\d+)\.lp$", lp.name)
        if not m:
            continue
        idx = int(m.group(1))
        name = lp.stem
        pk = pk_dir / f"{name}.pickle"
        if not pk.is_file():
            raise FileNotFoundError(f"missing pickle for {name}: {pk}")
        refs.append(
            InstanceRef(
                scale=scale,
                idx=idx,
                name=name,
                lp_path=lp,
                pickle_path=pk,
                is_test=idx in test_idx,
                family=fam,
            )
        )
    if not refs:
        raise RuntimeError(f"no instances in {d} (glob {pref}_*_instance_*.lp)")
    return refs


def train_test_split(refs: list[InstanceRef]) -> tuple[list[InstanceRef], list[InstanceRef]]:
    train = [r for r in refs if not r.is_test]
    test = [r for r in refs if r.is_test]
    return train, test


def load_reference(pickle_path: Path | str) -> tuple[dict[str, float], float]:
    """
    MILPBench Pickle format (verified on SC / IS / MVC release):
      [x_ref: dict[var_name → 0/1], gap_estimate: float]

    gap_estimate is the reference solve's Gap Estimation (≈ Gurobi MIPGap),
    NOT the objective value. Recover f_ref via c^T x_ref on the model.
    Also used for our self-generated teacher pickles (same layout).
    """
    with open(pickle_path, "rb") as f:
        obj = pickle.load(f)
    if not (isinstance(obj, (list, tuple)) and len(obj) == 2):
        raise ValueError(f"unexpected pickle layout: {pickle_path}")
    x_ref, gap_est = obj[0], obj[1]
    if not isinstance(x_ref, dict):
        raise ValueError(f"pickle[0] not a solution dict: {pickle_path}")
    return {str(k): float(v) for k, v in x_ref.items()}, float(gap_est)


def save_reference(
    pickle_path: Path | str,
    x: dict[str, float],
    g_ref_MB: float,
) -> None:
    """Write MILPBench-compatible [x, g_ref_MB] pickle."""
    path = Path(pickle_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{str(k): float(v) for k, v in x.items()}, float(g_ref_MB)]
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def teach_dir(out_dir: Path | str, scale: str) -> Path:
    """Directory for self-generated teacher pickles (train only)."""
    return Path(out_dir) / f"teach_pickles_{scale}"


def resolve_ref_pickle(
    ref: InstanceRef,
    *,
    teach_root: Path | str | None = None,
) -> Path:
    """Prefer teach pickle if present; else official MILPBench pickle."""
    if teach_root is not None:
        cand = Path(teach_root) / f"{ref.name}.pickle"
        if cand.is_file():
            return cand
    return Path(ref.pickle_path)


def objective_from_lp_text(lp_path: Path | str, x: dict[str, float]) -> tuple[str, float]:
    """
    Parse .lp objective without Gurobi (license-free f_ref check).
    Returns (sense, c^T x).
    """
    text = Path(lp_path).read_text(errors="ignore")
    m = re.search(
        r"(Minimize|Maximize)\s*(.*?)\s*Subject To",
        text,
        flags=re.S | re.I,
    )
    if not m:
        raise ValueError(f"cannot parse objective in {lp_path}")
    sense = "maximize" if m.group(1).lower().startswith("max") else "minimize"
    body = m.group(2)
    total = 0.0
    for sign, coef, name in re.findall(
        r"([+-]?)\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*)?([A-Za-z_][\w]*)",
        body,
    ):
        s = -1.0 if sign == "-" else 1.0
        c = float(coef) if coef else 1.0
        total += s * c * float(x.get(name, 0.0))
    return sense, total


def assert_official_counts(
    root: Path | str,
    family: str | None = "SC",
) -> dict[str, dict[str, int]]:
    """Sanity-check 30 = 25 train + 5 test per scale for one family."""
    fam = normalize_family(family)
    summary = {}
    for scale in SCALES:
        refs = discover_scale(root, scale, fam)
        train, test = train_test_split(refs)
        summary[scale] = dict(total=len(refs), train=len(train), test=len(test))
        if len(refs) != 30 or len(train) != 25 or len(test) != 5:
            raise AssertionError(
                f"{fam}/{scale}: expected 30/25/5, got {summary[scale]}"
            )
    return summary
