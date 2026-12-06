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

OUT = Path("results/E33_region_dimension") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

SEEDS = [42, 123, 2026]

K = 20
DMAX = 32
STEP = 4

OPTIONS = np.arange(4, DMAX+1, STEP)

BUDGETS = [8, 12, 16, 24, 32]

MAX_ITER = 150
TOL = 1e-7
REG = 1e-3

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Data loading
# ==========================================

def reorder(z, bc):

    bc = np.asarray(bc).astype(str)

    assert len(set(bc)) == N
    assert set(bc) == set(ids)

    idx = pd.Index(bc).get_indexer(ids)

    assert (idx >= 0).all()

    z = z[idx].astype(np.float64)

    assert np.isfinite(z).all()

    return z


def load_rna(method, seed):

    path = E14 / (
        f"{method}_{seed}_features.npz"
    )

    with np.load(
        path, allow_pickle=True
    ) as f:

        return reorder(
            f["embedding"],
            f["barcode"]
        )


def load_q(method, seed):

    path = E30 / (
        f"{method}_K20_{seed}.npz"
    )

    with np.load(
        path, allow_pickle=True
    ) as f:

        q = reorder(
            f["posterior"],
            f["barcode"]
        )

    assert q.shape == (N, K)
    assert (q >= 0).all()
    assert (q.sum(axis=1) > 0).all()

    return q/q.sum(axis=1, keepdims=True)


def nested_pca(x, seed):

    dmax = min(
        128, x.shape[1], N-1
    )

    z = PCA(
        n_components=dmax,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(x)

    assert z.shape[1] >= DMAX

    return z[:, :DMAX]


# ==========================================
# 3. Shared covariance whitening
# ==========================================

def whiten(x, q0):

    x = x-x.mean(
        axis=0, keepdims=True
    )

    x /= max(
        np.sqrt(np.mean(x*x)),
        1e-12
    )

    nk = q0.sum(axis=0)

    assert (nk > 0).all()

    mu = (
        q0.T @ x
    ) / nk[:, None]

    # Estimate shared within-component covariance.

    cov = (
        x.T @ x
        - (mu.T * nk) @ mu
    ) / N

    cov = (cov+cov.T)/2

    cov += REG*np.eye(DMAX)

    L = np.linalg.cholesky(cov)

    y = solve_triangular(
        L, x.T, lower=True
    ).T

    assert np.isfinite(y).all()

    return y


# ==========================================
# 4. Exact dynamic programming allocation
# ==========================================

def allocate(gains, budget):

    # gains[k,j]: benefit of retaining
    # coordinate j for component k.

    assert gains.shape == (K, DMAX)

    assert budget % STEP == 0

    units = budget//STEP

    options = OPTIONS//STEP

    prefix = np.column_stack([
        np.zeros(K),
        np.cumsum(gains, axis=1)
    ])

    dp = np.full(
        units+1, -np.inf
    )

    dp[0] = 0.0

    back = np.full(
        (K, units+1),
        -1,
        dtype=int
    )

    for k in range(K):

        new = np.full_like(
            dp, -np.inf
        )

        for u in options:

            if u > units:
                continue

            candidate = (
                dp[:units+1-u]
                + prefix[k, u*STEP]
            )

            improve = candidate > new[u:]

            new[u:][improve] = (
                candidate[improve]
            )

            back[k, u:][improve] = u

        dp = new

    assert np.isfinite(dp[units])

    dims = np.zeros(
        K, dtype=int
    )

    remain = units

    for k in range(K-1, -1, -1):

        u = back[k, remain]

        assert u > 0

        dims[k] = u*STEP

        remain -= u

    assert remain == 0
    assert dims.sum() == budget
    assert np.isin(dims, OPTIONS).all()

    return dims


# ==========================================
# 5. Region-adaptive EM
# ==========================================

def fit_em(y, q0, budget, fixed_dims=None):

    q = q0.copy()

    trace = []

    converged = False

    previous_dims = None

    for iteration in range(MAX_ITER):

        # ----------------------------------
        # M-step: sufficient statistics
        # ----------------------------------

        nk = np.maximum(
            q.sum(axis=0), 1e-12
        )

        S = q.T @ y

        gains = (
            .5*S*S/nk[:, None]
        )

        if fixed_dims is None:

            dims = allocate(
                gains, budget
            )

        else:

            dims = np.asarray(
                fixed_dims, dtype=int
            )

        assert dims.sum() == budget

        mask = (
            np.arange(DMAX)[None, :]
            < dims[:, None]
        )

        mu = S/nk[:, None]

        # Inactive coordinates share
        # the standard-normal background.

        mu *= mask

        pi = nk/nk.sum()

        # ----------------------------------
        # E-step
        # ----------------------------------

        logits = (
            y @ mu.T
            - .5*np.sum(
                mu*mu, axis=1
            )[None, :]
            + np.log(pi)[None, :]
        )

        logz = logsumexp(
            logits, axis=1
        )

        q = np.exp(
            logits-logz[:, None]
        )

        # Shared background term omitted.
        # LL differences remain valid within
        # the same whitened representation.

        ll = logz.sum()

        if trace:

            tolerance = (
                1e-8*max(
                    1.0, abs(trace[-1])
                )
            )

            assert ll >= (
                trace[-1]-tolerance
            ), (
                "Non-monotonic EM",
                trace[-1], ll
            )

        trace.append(ll)

        same_dims = (
            previous_dims is not None
            and np.array_equal(
                dims, previous_dims
            )
        )

        if len(trace)>1:

            improvement = (
                trace[-1]-trace[-2]
            )/N

            if improvement<TOL and same_dims:

                converged = True

                break

        previous_dims = dims.copy()

    return {
        "posterior": q,
        "dims": dims.copy(),
        "ll": trace[-1]/N,
        "trace": np.asarray(trace),
        "iterations": len(trace),
        "converged": converged
    }


# ==========================================
# 6. Consensus posterior
# ==========================================

def align(anchor, q):

    rows, cols = linear_sum_assignment(
        -(anchor.T @ q)
    )

    out = np.zeros_like(q)

    out[:, rows] = q[:, cols]

    return out


def vote(qh, qr):

    return (
        qh + align(qh, qr)
    )/2


# ==========================================
# 7. Evaluation only
# ==========================================

records = []
allocation_records = []


def evaluate(name, q, seed, budget,
             view, result=None):

    pred = q.argmax(axis=1)

    # True pathology labels are used only
    # inside this evaluation function.

    labels = pd.Categorical(
        meta.fine_annot_type
    )

    y = labels.codes

    assert (y >= 0).all()
    assert len(np.unique(y)) == K

    row = {
        "method": name,
        "view": view,
        "seed": seed,
        "budget": budget,

        "ARI":
            adjusted_rand_score(y, pred),

        "NMI":
            normalized_mutual_info_score(
                y, pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                y, pred
            ),

        "clusters":
            len(np.unique(pred))
    }

    saved = {
        "barcode": ids,
        "prediction": pred,
        "posterior": q
    }

    if result is not None:

        dims = result["dims"]

        row.update({
            "mean_dim": dims.mean(),
            "min_dim": dims.min(),
            "max_dim": dims.max(),
            "dim_std": dims.std(),

            "spot_mean_dim":
                np.mean(dims[pred]),

            "soft_mean_dim":
                np.mean(q @ dims),

            "LL": result["ll"],

            "iterations":
                result["iterations"],

            "converged":
                result["converged"]
        })

        saved["dimensions"] = dims

        saved["ll_trace"] = result["trace"]

        # Evaluation-only description of
        # discovered components.

        for k in range(K):

            mask = pred == k

            size = int(mask.sum())

            if size:

                counts = np.bincount(
                    y[mask], minlength=K
                )

                majority = int(
                    counts.argmax()
                )

                majority_name = str(
                    labels.categories[majority]
                )

                purity = counts.max()/size

            else:

                majority_name = "EMPTY"
                purity = np.nan

            allocation_records.append({
                "method": name,
                "view": view,
                "seed": seed,
                "budget": budget,
                "component": k,
                "dimension": dims[k],
                "spots": size,

                "soft_mass":
                    q[:,k].sum(),

                "majority_true_label":
                    majority_name,

                "purity": purity
            })

    records.append(row)

    np.savez_compressed(
        OUT/f"{view}_{name}_B{budget}_{seed}.npz",
        **saved
    )

    print(
        seed,
        view,
        name,
        "B=", budget,
        "ARI=", round(row["ARI"],5),
        "NMI=", round(row["NMI"],5),
        "clusters=", row["clusters"],
        flush=True
    )


# ==========================================
# 8. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED", seed, "=====",
            flush=True
        )

        qh = load_q(
            "Hybrid16", seed
        )

        qr = load_q(
            "RawMulti8", seed
        )

        evaluate(
            "Original", qh,
            seed, 16, "Hybrid"
        )

        evaluate(
            "Original", qr,
            seed, 8, "Raw"
        )

        evaluate(
            "OriginalVote",
            vote(qh,qr),
            seed, 0, "HR"
        )

        specs = {

            "Hybrid": (
                "HybridRNA_multiscale", qh
            ),

            "Raw": (
                "OldRNA64_multiscale", qr
            )
        }

        bank = {}

        for view, (method,q0) in specs.items():

            x = nested_pca(
                load_rna(method,seed),
                seed
            )

            y = whiten(x,q0)

            rng = np.random.default_rng(
                seed+33000
            )

            for avg in BUDGETS:

                budget = K*avg

                # --------------------------
                # A. Uniform dimension
                # --------------------------

                fixed = fit_em(
                    y,q0,budget,
                    fixed_dims=np.full(K,avg)
                )

                bank[
                    view,avg,"Fixed"
                ] = fixed["posterior"]

                evaluate(
                    "Fixed",
                    fixed["posterior"],
                    seed,avg,view,fixed
                )

                if avg == DMAX:
                    continue

                # --------------------------
                # B. Dynamic dimension
                # --------------------------

                dynamic = fit_em(
                    y,q0,budget
                )

                bank[
                    view,avg,"Dynamic"
                ] = dynamic["posterior"]

                evaluate(
                    "Dynamic",
                    dynamic["posterior"],
                    seed,avg,view,dynamic
                )

                print(
                    "Learned dimensions:",
                    dynamic["dims"].tolist(),
                    flush=True
                )

                # --------------------------
                # C. Matched-budget shuffle
                # --------------------------

                shuffled_dims = (
                    rng.permutation(
                        dynamic["dims"]
                    )
                )

                shuffled = fit_em(
                    y,q0,budget,
                    fixed_dims=shuffled_dims
                )

                bank[
                    view,avg,"Shuffled"
                ] = shuffled["posterior"]

                evaluate(
                    "Shuffled",
                    shuffled["posterior"],
                    seed,avg,view,shuffled
                )

                # --------------------------
                # D. Freeze learned allocation
                #    and restart from q0
                # --------------------------

                frozen = fit_em(
                    y,q0,budget,
                    fixed_dims=dynamic["dims"]
                )

                evaluate(
                    "FrozenAllocation",
                    frozen["posterior"],
                    seed,avg,view,frozen
                )

        # ----------------------------------
        # E. Hybrid + Raw consensus
        # ----------------------------------

        for avg in BUDGETS:

            modes = (
                ["Fixed"] if avg == DMAX
                else [
                    "Fixed",
                    "Dynamic",
                    "Shuffled"
                ]
            )

            for mode in modes:

                h = bank[
                    "Hybrid",avg,mode
                ]

                r = bank[
                    "Raw",avg,mode
                ]

                evaluate(
                    mode+"_Vote",
                    vote(h,r),
                    seed,avg,"HR"
                )

                # Keep one strong original
                # expert as a stable anchor.

                if mode=="Dynamic":

                    evaluate(
                        "DynamicHybrid_OriginalRaw",
                        vote(h,qr),
                        seed,avg,"HR"
                    )

                    evaluate(
                        "OriginalHybrid_DynamicRaw",
                        vote(qh,r),
                        seed,avg,"HR"
                    )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(
            allocation_records
        ).to_csv(
            OUT/"allocation.csv",
            index=False
        )

# ==========================================
# 9. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["view","method","budget"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min"),
    dim_std=("dim_std","mean"),
    spot_mean_dim=("spot_mean_dim","mean"),
    LL=("LL","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E33 TOP 35 =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).head(35).round(5).to_string(index=False)
)

paired = df[
    df.method.isin([
        "Fixed","Dynamic","Shuffled"
    ])
].pivot(
    index=["view","budget","seed"],
    columns="method",
    values="ARI"
)

paired["Dynamic_minus_Fixed"] = (
    paired["Dynamic"]-paired["Fixed"]
)

paired["Dynamic_minus_Shuffled"] = (
    paired["Dynamic"]-paired["Shuffled"]
)

paired.to_csv(
    OUT/"paired_comparison.csv"
)

print("\n===== E33 MATCHED BUDGET =====")

print(
    paired.groupby(
        ["view","budget"]
    ).mean().round(5).to_string()
)

alloc = pd.DataFrame(
    allocation_records
)

print("\n===== E33 DYNAMIC ALLOCATION =====")

print(
    alloc[
        (alloc.method=="Dynamic")
        & (alloc.budget==16)
    ].round(4).to_string(index=False)
)

print("\nFinished:",OUT)
