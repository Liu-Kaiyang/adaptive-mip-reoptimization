# Learning to Allocate Solver Freedom

**Adaptive Reoptimization for Mixed-Integer Programming**
Kaiyang Liu and Jingrong Wang · Memorial University of Newfoundland

Given a feasible incumbent, which binary decisions should a MIP solver revisit? A gradient-boosted tree ensemble ranks variables by their predicted need for correction. The algorithm frees the shortest ranked prefix whose cumulative score reaches a fraction ρ of the total score, fixes the remaining binary decisions to the incumbent, and reoptimizes. Continuous variables stay free.

This repository provides the GBDT implementation, eight frozen model bundles, controlled instance IDs, baseline drivers, and checks. It supports fresh computational runs. Historical solve logs, per-instance result tables, saved anchors, external learned baselines, and supplementary paired-control experiments are outside this release. The scripts do not reconstruct every table in the manuscript.

## Quick check without a solver

Run from the repository root in a Python 3.12 environment. Use only trusted joblib and pickle files. Loading either can execute code. The checksums detect changes relative to this checkout.

```bash
python -m pip install -r requirements.txt
python tests/test_release.py -v
```

This checks the disjoint instance splits, mass cutoff, SHA-256 hashes and a prediction from each frozen model. The numerical package versions match the local validation environment. Scikit-learn models may be incompatible with other versions.

## Controlled problems with SCIP

The environment file targets the conda-forge builds of Ecole, SCIP and PySCIPOpt. Use a compatible platform and run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate adaptive-mip
python -m unittest discover -s tests -v
python scripts/smoke.py
```

The smoke test generates one medium auction instance, runs GBDT reoptimization and checks that Unrestricted, Local Branching and Value Fixing produce matching instance and seed IDs. It writes temporary files. Short reference and solve limits make its objectives unsuitable for performance comparisons.

### Evaluate the frozen models

```bash
bash scripts/run_controlled.sh
```

| Split | Instances per family | Seeds | Anchor limit | Mass fraction |
| --- | ---: | --- | ---: | ---: |
| Medium test | 10 | 0, 1, 2 | 0.5 s | 0.875 |
| Hard test | 5 | 0, 1, 2 | 1.0 s | 0.875 |

Ecole generates Set Cover, Combinatorial Auction and Capacitated Facility Location instances from the IDs in `src/*blacklist.csv`. The frozen 23-feature models are in `src/models/`. The combined medium and hard runs produce 90 and 45 rows, respectively, under `src/figs/{medium,hard}_frozen_ours.csv`. Full runs can take hours. The default offline reference and restricted solve limits are each 3,600 seconds per case.

Inspect `f_ref_proven` before interpreting gaps. A time-limited reference is an incumbent. The controlled evaluation caches features and solves the anchor again for timing. Wall limits may lead to different incumbents across solves. Start from a fresh checkout or use distinct cache paths when changing settings. The charged components are anchor, root LP, prediction and restricted solve. Offline reference solves and cache construction are excluded.

After both splits have completed, run the following commands from `src/` for the hard matched baselines and the two cross-scale drivers. The hard aggregation helper reports diagnostic medians. Use raw run rows for other summaries.

```bash
python run_hard_sealed.py --step baselines --workers 1
python figs/rins_e2e/run_rins.py
python figs/ecole_lns_acp/run_lns_acp.py
```

### Refit the controlled models

The training manifest contains 100 easy and 80 medium IDs per family. The release implementation in `nearest_optimal.py` rebuilds the binary Hamming-distance minimization described in Appendix A.4. It constrains the original objective to within max(10⁻⁶, 10⁻⁹ |z*|) of the certified optimum. Different optimal ties can yield different labels. The supplied frozen models retain their original bytes.

```bash
cd src
python collect_correction_features.py --from-list controlled_train.csv \
  --allow-solve --eval-seeds 0,1,2 --tau 0.5 --out-parquet data/train.parquet
python ../scripts/fit_controlled.py
```

The fit script validates all 978,000 training rows and saves new models in `src/runs/controlled/`. To try one label-generation case, add `--limit 1` to collection and use a different output path. The full fit requires complete inputs.

## MILPBench with Gurobi

Obtain the SC, MVC and MIS datasets from the [MILPBench authors](https://github.com/thuiar/MILPBench/tree/main/Benchmark%20Datasets). The loader uses the prefix IS for MIS. In a working copy, normalize MIS prefixes to IS in directory names, LP and pickle filenames and test-set entries. Preserve the official instance numbers and splits. The expected layout for each family and scale is

```text
MILPBench/
  SC_easy_instance/
    LP/SC_easy_instance_0.lp
    Pickle/SC_easy_instance_0.pickle
    test_set.txt
  ...
  IS_hard_instance/
  MVC_hard_instance/
```

From the repository root, check all nine directories without a solver. Each must contain 25 training and five test instances.

```bash
export BENCH=/path/to/MILPBench
python scripts/check_milpbench.py "$BENCH"
```

For optimization, install Gurobi 12.0.3 and configure a valid license for large models using [Gurobi's licensing instructions](https://www.gurobi.com/downloads/licenses/). Keep credentials outside the repository. The MILPBench path uses the base Python requirements and gurobipy. Ecole is only needed for the controlled problems.

```bash
python -m pip install gurobipy==12.0.3
bash scripts/run_milpbench.sh "$BENCH"
```

The driver runs frozen easy-trained models on 30 medium and hard test instances, along with unrestricted Gurobi under the nominal limits of 2,000 and 4,000 seconds. It uses eight threads, seed 0, a 60-second anchor, a 120-second LP limit, and a restricted-solve MIPGap of 0.005. It selects barrier for medium and PDHG for hard. The LP-aware path uses ρ = 0.96. If no usable LP assignment exists or more than half of binary LP values are within 10⁻⁶ of 0.5, the NoLP companion uses ρ = 0.825.

Outputs go to `src/runs/<family>/<scale>/`. Check the metadata and row counts. The nominal unrestricted comparison uses the full scale budget. For a runtime-matched comparison, run `milpbench_run.py --mode unr` with `--match-ours-csv` pointing to the corresponding Ours CSV. The Random-LNS, root RINS and ACP drivers accept that same input. The separate shared-anchor 600-second control requires additional inputs.

To refit an LP-aware and NoLP pair from official easy training instances, run the following from `src/`. Repeat with MVC and IS. The output directory is separate from the frozen models.

```bash
python milpbench_run.py --mode train --family SC --scale easy \
  --root "$BENCH" --threads 8 --seed 0 --out-dir runs/train_sc
```

## Code map

| File under src/ | Purpose |
| --- | --- |
| correction_common.py | Score-mass cutoff and free-set operations |
| correction_gbdt.py, collect_correction_features.py | Controlled fitting and label generation |
| instances.py, static_features.py, lp_state.py | Instance generation and features |
| e2e_reopen.py, hard_frozen_transfer.py | Controlled evaluation |
| adaptive_size_ablation.py, baseline_*.py | Sizing controls and matched baselines |
| milpbench_io.py, milpbench_features.py, milpbench_gurobi.py | External data, LP features and solving |
| milpbench_run.py, milpbench_{acp,random_lns,rins}.py | Benchmark workflow and baselines |

The ACP wrapper adapts the MILPBench baseline for measured per-instance budgets. See [the upstream Apache 2.0 license](third_party/MILPBench-LICENSE.txt). Third-party software and datasets remain subject to their respective terms.
