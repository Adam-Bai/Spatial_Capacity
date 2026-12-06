import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ==========================================
# 1. Configuration
# ==========================================

K = 20
DMAX = 32
REG = 1e-3

# Preserve E40 mean-model settings.
AVG = 8
BUDGET = K * AVG
STEPS = 64

# Covariance experiments.
COV_STEPS = 32
MAX_RANK = 8
RANKS = [1, 2, 4]

TAU = 64.0

# Eigenvalue constraints:
# prevent unstable covariance estimates.
VMIN = .5
VMAX = 2.0

SEEDS = [42, 123, 2026]

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E37 = Path(
    "results/E37_local_consensus/20261129_130457"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E41_covariance_rank") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Reuse exact E40 mean models
# ==========================================

def import_functions(path, names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(
                body=nodes,
                type_ignores=[]
            ),
            path,
            "exec"
        ),
        globals()
    )


import_functions(
    "scripts/E33_region_dimension.py",
    [
        "reorder",
        "load_rna",
        "load_q",
        "nested_pca",
        "whiten",
        "align",
        "vote"
    ]
)

import_functions(
    "scripts/E40_marginal_capacity.py",
    [
        "load_dims",
        "baseline_dims",
        "statistics",
        "parameters",
        "posterior",
        "fit"
    ]
)

base_fit = fit

# ==========================================
# 3. Regularized covariance eigenbank
# ==========================================

def covariance_bank(residuals, q, side="Both"):

    nk = q.sum(axis=0)

    bank = []

    for k in range(K):

        R = residuals[k]
        weight = q[:, k]

        scatter = (
            R.T * weight
        ) @ R

        C = (
            scatter + TAU*np.eye(DMAX)
        ) / (nk[k]+TAU)

        C = (C+C.T)/2

        s, U = np.linalg.eigh(C)

        assert (s > 0).all()

        if side == "Both":

            v = np.clip(s, VMIN, VMAX)

        elif side == "Expand":

            v = np.clip(s, 1., VMAX)

        elif side == "Contract":

            v = np.clip(s, VMIN, 1.)

        else:

            raise ValueError(side)

        gain = (
            .5*(nk[k]+TAU)
            * (s-s/v-np.log(v))
        )

        assert gain.min() >= -1e-8

        gain = np.maximum(gain, 0.)

        order = np.argsort(
            -gain,
            kind="stable"
        )

        bank.append({
            "s": s[order],
            "v": v[order],
            "U": U[:, order],
            "gain": gain[order],
            "mass": nk[k]
        })

    return bank


# ==========================================
# 4. Exact rank allocation
# ==========================================

def allocate_rank(bank, avg, fixed=None):

    total = K*avg

    if fixed is not None:

        dims = np.asarray(
            fixed, dtype=int
        ).copy()

    else:

        gains = np.stack([
            b["gain"][:MAX_RANK]
            for b in bank
        ])

        order = np.argsort(
            -gains.ravel(),
            kind="stable"
        )[:total]

        dims = np.bincount(
            order//MAX_RANK,
            minlength=K
        )

    assert dims.shape == (K,)
    assert dims.sum() == total
    assert (dims >= 0).all()
    assert (dims <= MAX_RANK).all()

    return dims


# ==========================================
# 5. Covariance likelihood correction
# ==========================================

def covariance_update(
    residuals, bank, dims, base_logits
):

    logits = base_logits.copy()

    penalty = 0.
    actual_rank = np.zeros(K, dtype=int)

    for k, r in enumerate(dims):

        if r == 0:
            continue

        U = bank[k]["U"][:, :r]
        v = bank[k]["v"][:r]

        Z = residuals[k] @ U

        correction = (
            .5*(Z*Z) @ (1.-1./v)
            - .5*np.log(v).sum()
        )

        logits[:, k] += correction

        # TAU * KL(N(0,I) || N(0,Sigma_k))
        penalty += (
            .5*TAU
            * np.sum(
                np.log(v)+1./v-1.
            )
        )

        actual_rank[k] = np.sum(
            np.abs(v-1.) > 1e-8
        )

    lse = logsumexp(
        logits, axis=1
    )

    q = np.exp(
        logits-lse[:, None]
    )

    ll = lse.mean()

    objective = ll-penalty/N

    return q, ll, objective, actual_rank


# ==========================================
# 6. Covariance-only recurrent EM
# ==========================================

def run_covariance(
    residuals,
    base,
    avg,
    fixed=None,
    side="Both",
    steps=COV_STEPS
):

    # Mean vectors and mixing priors
    # remain completely frozen.

    q = base["q"].copy()

    history = [base["ll"]]

    snapshots = {}

    for t in range(1, steps+1):

        bank = covariance_bank(
            residuals, q, side
        )

        dims = allocate_rank(
            bank, avg, fixed
        )

        qnew, ll, obj, actual = (
            covariance_update(
                residuals,
                bank,
                dims,
                base["logits"]
            )
        )

        assert obj >= history[-1]-1e-7, (
            "Objective decreased",
            history[-1],
            obj
        )

        residual = np.mean(
            np.abs(qnew-q)
        )

        history.append(obj)

        q = qnew

        if t in [1, 4, 8, 16, steps]:

            snapshots[t] = {
                "q": q.copy(),
                "dims": dims.copy(),
                "actual_rank": actual.copy(),
                "LL": ll,
                "objective": obj,
                "residual": residual
            }

    return snapshots, np.asarray(history)


# ==========================================
# 7. Spectrum and cross-fit audit
# ==========================================

spectrum_records = []
crossfit_records = []


def spectrum_audit(
    residuals, base, name, seed
):

    q = base["q"]

    bank = covariance_bank(
        residuals, q
    )

    for k, b in enumerate(bank):

        for j in range(DMAX):

            spectrum_records.append({
                "base": name,
                "seed": seed,
                "component": k,
                "mass": b["mass"],
                "direction": j+1,
                "eigenvalue": b["s"][j],
                "fitted_variance": b["v"][j],
                "gain": b["gain"][j],
                "gain_per_spot":
                    b["gain"][j] /
                    max(b["mass"], 1e-12)
            })

    # Random held-out spots for auditing
    # covariance estimation, not external
    # or fully inductive validation.

    rng = np.random.default_rng(
        seed+41000
    )

    fold = np.empty(N, dtype=int)

    fold[rng.permutation(N)] = (
        np.arange(N)%3
    )

    for f in range(3):

        train = fold != f
        test = ~train

        qtrain = q*train[:, None]
        qtest = q*test[:, None]

        for side in [
            "Both", "Expand", "Contract"
        ]:

            train_bank = covariance_bank(
                residuals,
                qtrain,
                side
            )

            for k, b in enumerate(train_bank):

                R = residuals[k][test]

                weights = qtest[test, k]
                mass = weights.sum()

                if mass <= 1e-10:
                    continue

                # Inspect top four directions.
                U = b["U"][:, :4]
                v = b["v"][:4]

                Z = R @ U

                ss = (
                    weights[:, None]*Z**2
                ).sum(axis=0)

                # Held-out expected
                # log-likelihood improvement.

                test_gain = (
                    .5*(1.-1./v)*ss
                    - .5*mass*np.log(v)
                )

                for j in range(4):

                    crossfit_records.append({
                        "base": name,
                        "seed": seed,
                        "fold": f,
                        "side": side,
                        "component": k,
                        "direction": j+1,
                        "variance": v[j],
                        "active":
                            abs(v[j]-1.) > 1e-8,
                        "train_gain":
                            b["gain"][j],
                        "test_mass": mass,
                        "test_gain": test_gain[j],
                        "test_gain_per_spot":
                            test_gain[j]/mass
                    })


# ==========================================
# 8. Evaluation
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels >= 0).all()
assert len(np.unique(labels)) == K

records = []
allocations = []


def evaluate(
    name, method, seed, avg, t,
    result, base, qh, mean_dims
):

    q = result["q"]
    dims = result["dims"]
    actual = result["actual_rank"]

    # Standard HR consensus.
    hr = vote(qh, q)

    pred = hr.argmax(axis=1)
    rawpred = q.argmax(axis=1)

    # Fixed Hybrid alignment control.
    rows, cols = linear_sum_assignment(
        -(qh.T @ base["q"])
    )

    aligned = np.zeros_like(q)
    aligned[:, rows] = q[:, cols]

    fixed_pred = (
        (qh+aligned)/2
    ).argmax(axis=1)

    # Covariance manifold parameter count:
    # for distinct nonzero eigenvalue deviations.
    cov_params = np.sum(
        DMAX*actual
        - actual*(actual-1)//2
    )

    row = {
        "base": name,
        "method": method,
        "seed": seed,
        "budget": avg,
        "iteration": t,

        "ARI":
            adjusted_rand_score(labels, pred),

        "RawARI":
            adjusted_rand_score(labels, rawpred),

        "FixedAlignARI":
            adjusted_rand_score(
                labels, fixed_pred
            ),

        "NMI":
            normalized_mutual_info_score(
                labels, pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                labels, pred
            ),

        "clusters":
            len(np.unique(pred)),

        "min_size":
            np.bincount(
                pred, minlength=K
            ).min(),

        "mean_rank": dims.mean(),

        "actual_rank": actual.mean(),

        "rank_std": dims.std(),

        "spot_rank":
            (q @ dims).mean(),

        "mean_spot_dim":
            (q @ mean_dims).mean(),

        "cov_params": cov_params,

        "LL": result["LL"],

        "objective": result["objective"],

        "residual": result["residual"]
    }

    records.append(row)

    if t in [0, COV_STEPS]:

        print(
            seed, name, method,
            "Rank", avg,
            "ARI", round(row["ARI"], 5),
            "RawARI", round(row["RawARI"], 5),
            "ActualRank",
            round(row["actual_rank"], 2),
            "K", row["clusters"],
            flush=True
        )

        np.savez_compressed(
            OUT /
            f"{name}_{method}_R{avg}_{seed}.npz",
            barcode=ids,
            posterior=hr,
            raw_posterior=q,
            prediction=pred,
            covariance_rank=dims,
            actual_rank=actual,
            mean_dimensions=mean_dims
        )

        for k in range(K):

            allocations.append({
                "base": name,
                "method": method,
                "seed": seed,
                "budget": avg,
                "component": k,
                "mean_dimension": mean_dims[k],
                "covariance_rank": dims[k],
                "actual_rank": actual[k],
                "mass": q[:, k].sum(),
                "spots":
                    int((rawpred == k).sum())
            })


def evaluate_loop(
    name, method, seed, avg,
    snapshots, base, qh, mean_dims
):

    for t, result in snapshots.items():

        evaluate(
            name, method,
            seed, avg, t,
            result, base,
            qh, mean_dims
        )


# ==========================================
# 9. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q(
            "RawMulti8", seed
        )

        qh = load_q(
            "Hybrid16", seed
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale", seed
            ),
            seed
        )

        y = whiten(x, qr)

        for name, dims in (
            baseline_dims(seed).items()
        ):

            base = base_fit(
                y, qr, dims
            )

            residuals = [
                y-base["W"][k]
                for k in range(K)
            ]

            # Original mean-only model.

            result = {
                "q": base["q"],
                "dims": np.zeros(K, dtype=int),
                "actual_rank":
                    np.zeros(K, dtype=int),
                "LL": base["ll"],
                "objective": base["ll"],
                "residual": 0.
            }

            evaluate(
                name, "MeanOnly",
                seed, 0, 0,
                result, base, qh, dims
            )

            # A. Independent covariance
            # structure diagnostic.

            spectrum_audit(
                residuals,
                base,
                name,
                seed
            )

            for avg in RANKS:

                uniform = np.full(
                    K, avg, dtype=int
                )

                # B. Uniform covariance rank.

                snapshots, history = (
                    run_covariance(
                        residuals,
                        base,
                        avg,
                        fixed=uniform
                    )
                )

                evaluate_loop(
                    name, "UniformCov",
                    seed, avg,
                    snapshots,
                    base, qh, dims
                )

                # C. Dynamic covariance rank.

                snapshots, history = (
                    run_covariance(
                        residuals,
                        base,
                        avg
                    )
                )

                evaluate_loop(
                    name, "DynamicCov",
                    seed, avg,
                    snapshots,
                    base, qh, dims
                )

                learned = snapshots[
                    COV_STEPS
                ]["dims"]

                print(
                    "Learned covariance ranks:",
                    learned.tolist()
                )

                # D. Freeze learned ranks.

                snapshots, _ = run_covariance(
                    residuals,
                    base,
                    avg,
                    fixed=learned
                )

                evaluate_loop(
                    name, "FrozenCovRank",
                    seed, avg,
                    snapshots,
                    base, qh, dims
                )

                # E. Matched-rank permutations.

                for rep in range(2):

                    rng = np.random.default_rng(
                        seed+42000+rep
                    )

                    shuffled = rng.permutation(
                        learned
                    )

                    snapshots, _ = (
                        run_covariance(
                            residuals,
                            base,
                            avg,
                            fixed=shuffled
                        )
                    )

                    evaluate_loop(
                        name, f"ShuffleCov{rep}",
                        seed, avg,
                        snapshots,
                        base, qh, dims
                    )

                # F. Direction-specific ablation.
                # Fixed allowed rank = 2.

                if avg == 2:

                    for side in [
                        "Expand", "Contract"
                    ]:

                        snapshots, _ = (
                            run_covariance(
                                residuals,
                                base,
                                avg,
                                fixed=uniform,
                                side=side
                            )
                        )

                        evaluate_loop(
                            name, side+"Only",
                            seed, avg,
                            snapshots,
                            base, qh, dims
                        )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )

            pd.DataFrame(allocations).to_csv(
                OUT/"allocation.csv",
                index=False
            )

            pd.DataFrame(
                spectrum_records
            ).to_csv(
                OUT/"spectrum.csv",
                index=False
            )

            pd.DataFrame(
                crossfit_records
            ).to_csv(
                OUT/"crossfit.csv",
                index=False
            )

# ==========================================
# 10. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby([
    "base",
    "method",
    "budget",
    "iteration"
]).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),
    FixedAlignARI=("FixedAlignARI", "mean"),
    NMI=("NMI", "mean"),
    clusters=("clusters", "min"),
    min_size=("min_size", "min"),
    rank=("actual_rank", "mean"),
    spot_rank=("spot_rank", "mean"),
    rank_std=("rank_std", "mean"),
    cov_params=("cov_params", "mean"),
    LL=("LL", "mean"),
    objective=("objective", "mean"),
    runs=("ARI", "size")
).reset_index()

summary.to_csv(
    OUT/"summary_all.csv",
    index=False
)

final = summary[
    summary.iteration.isin(
        [0, COV_STEPS]
    )
].copy()

final.to_csv(
    OUT/"summary_final.csv",
    index=False
)

print("\n===== E41 ALL RESULTS =====")

print(
    final.sort_values(
        ["base", "ARI"],
        ascending=[True, False]
    ).round(5).to_string(index=False)
)

print("\n===== E41 FULL 20 CLUSTERS =====")

print(
    final[
        final.clusters == K
    ].sort_values(
        "ARI", ascending=False
    ).head(25).round(5).to_string(index=False)
)

# ==========================================
# 11. Direction generalization audit
# ==========================================

cf = pd.DataFrame(
    crossfit_records
)

active = cf[cf.active].copy()

direction_rows = []

for (base, side), g in active.groupby(
    ["base", "side"]
):

    direction_rows.append({
        "base": base,
        "side": side,
        "directions": len(g),
        "positive_fraction":
            np.mean(g.test_gain > 0),
        "mean_test_gain":
            g.test_gain_per_spot.mean(),
        "weighted_test_gain":
            g.test_gain.sum() /
            g.test_mass.sum()
    })

direction_summary = pd.DataFrame(
    direction_rows
)

direction_summary.to_csv(
    OUT/"direction_summary.csv",
    index=False
)

print("\n===== E41 CROSS-FIT DIRECTIONS =====")

print(
    direction_summary.round(5)
    .to_string(index=False)
)

# ==========================================
# 12. Rank allocation and loop comparison
# ==========================================

print("\n===== E41 COVARIANCE LOOP =====")

print(
    summary[
        (summary.base == "CrossBank")
        & summary.method.isin([
            "UniformCov",
            "DynamicCov"
        ])
    ].sort_values(
        ["budget", "method", "iteration"]
    ).round(5).to_string(index=False)
)

print("\n===== E41 DYNAMIC VS UNIFORM =====")

pivot = final.pivot(
    index=["base", "budget"],
    columns="method",
    values="ARI"
)

pivot["DynamicGain"] = (
    pivot["DynamicCov"]
    - pivot["UniformCov"]
)

pivot["ShuffleGain"] = (
    pivot["DynamicCov"]
    - .5*(
        pivot["ShuffleCov0"]
        + pivot["ShuffleCov1"]
    )
)

pivot.to_csv(
    OUT/"rank_comparison.csv"
)

print(
    pivot.round(5).to_string()
)

print("\nFinished:", OUT)

