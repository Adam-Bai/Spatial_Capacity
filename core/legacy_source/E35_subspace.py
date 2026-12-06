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
STEPS = 64

SEEDS = [42, 123, 2026]
BUDGETS = [8, 12, 16, 20]
CHECKPOINTS = [1, 4, 8, 16, 32, 64]

OUT = Path("results/E35_subspace") / (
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

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Reuse previous implementations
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
    "scripts/E34_loop_dimension.py",
    ["allocate"]
)

# ==========================================
# 3. Exact free-subspace allocation
# ==========================================

def free_mask(gain, budget, fixed_dims=None):

    assert gain.shape == (K, DMAX)

    order = np.argsort(
        -gain, axis=1,
        kind="stable"
    )

    mask = np.zeros(
        (K, DMAX), dtype=bool
    )

    # Fixed regional capacity,
    # but independently selected coordinates.

    if fixed_dims is not None:

        for k,d in enumerate(fixed_dims):

            mask[k, order[k,:d]] = True

        assert mask.sum() == budget

        return mask

    # Reserve four coordinates per region.

    for k in range(K):

        mask[k, order[k,:4]] = True

    remaining = budget-mask.sum()

    assert remaining >= 0

    # Optimal global allocation.

    flat_order = np.argsort(
        -gain.ravel(),
        kind="stable"
    )

    for idx in flat_order:

        if remaining == 0:
            break

        k,j = divmod(
            int(idx), DMAX
        )

        if not mask[k,j]:

            mask[k,j] = True

            remaining -= 1

    assert remaining == 0
    assert mask.sum() == budget
    assert (mask.sum(axis=1)>=4).all()

    return mask


def prefix_mask(gain,budget,
                step=1,fixed_dims=None):

    if fixed_dims is None:

        dims = allocate(
            gain,budget,step
        )

    else:

        dims = np.asarray(
            fixed_dims,dtype=int
        )

    assert dims.sum() == budget

    return (
        np.arange(DMAX)[None,:]
        < dims[:,None]
    )


# ==========================================
# 4. Regularized recurrent EM
# ==========================================

def run(
    y,q0,qref,avg,
    kind="free",
    step=1,
    lam=0.,
    fixed_dims=None
):

    budget = K*avg

    q = q0.copy()

    logref = np.log(
        np.maximum(qref,1e-8)
    )

    # Normalize the smoothed reference.

    logref -= logsumexp(
        logref,axis=1,keepdims=True
    )

    history = []

    snapshots = {}

    previous_mask = None

    for t in range(1,STEPS+1):

        nk = q.sum(axis=0)

        assert (nk>0).all(), (
            "Zero soft component mass"
        )

        S = q.T@y

        mu = S/nk[:,None]

        gain = (
            .5*S*S/nk[:,None]
        )

        if kind == "free":

            mask = free_mask(
                gain,
                budget,
                fixed_dims
            )

        elif kind == "prefix":

            mask = prefix_mask(
                gain,
                budget,
                step,
                fixed_dims
            )

        else:

            raise ValueError(kind)

        mu *= mask

        pi = nk/nk.sum()

        logits = (
            y@mu.T
            - .5*np.sum(
                mu*mu,axis=1
            )[None,:]
            + np.log(pi)[None,:]
        )

        # Exact regularized E-step.

        a = (
            logits + lam*logref
        )/(1+lam)

        normalizer = logsumexp(
            a,axis=1
        )

        qnew = np.exp(
            a-normalizer[:,None]
        )

        # Maximized variational objective.
        # The shared Gaussian background
        # constant is omitted.

        objective = (
            (1+lam)
            * normalizer.sum()
        )

        if history:

            tolerance = (
                1e-8
                * max(
                    1.,
                    abs(history[-1])
                )
            )

            assert objective >= (
                history[-1]-tolerance
            ), (
                "Objective decreased",
                history[-1],
                objective
            )

        history.append(objective)

        residual = np.mean(
            np.abs(qnew-q)
        )

        changes = (
            mask.size
            if previous_mask is None
            else np.count_nonzero(
                mask!=previous_mask
            )
        )

        q = qnew

        if t in CHECKPOINTS:

            snapshots[t] = {
                "posterior":q.copy(),
                "mask":mask.copy(),
                "dims":mask.sum(axis=1),
                "objective":objective/N,
                "residual":residual,
                "support_changes":changes
            }

        previous_mask = mask.copy()

    return snapshots,np.array(history)


# ==========================================
# 5. Evaluation
# ==========================================

ytrue = pd.Categorical(
    meta.fine_annot_type
).codes

assert (ytrue>=0).all()
assert len(np.unique(ytrue))==K

records = []
allocations = []


def evaluate(name,head,q,seed,avg,t,result):

    pred = q.argmax(axis=1)

    dims = result["dims"]

    raw = result["posterior"]

    raw_pred = raw.argmax(axis=1)

    row = {
        "method":name,
        "head":head,
        "seed":seed,
        "budget":avg,
        "iteration":t,

        "ARI":
            adjusted_rand_score(ytrue,pred),

        "NMI":
            normalized_mutual_info_score(
                ytrue,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                ytrue,pred
            ),

        "clusters":
            len(np.unique(pred)),

        "min_cluster_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "dim_std":
            dims.std(),

        "spot_mean_dim":
            dims[raw_pred].mean(),

        "soft_mean_dim":
            (raw@dims).mean(),

        "objective":
            result["objective"],

        "residual":
            result["residual"],

        "support_changes":
            result["support_changes"]
    }

    records.append(row)

    if t==STEPS:

        print(
            seed,name,head,
            "B",avg,
            "ARI",round(row["ARI"],5),
            "NMI",round(row["NMI"],5),
            "K",row["clusters"],
            "spot_dim",
            round(row["spot_mean_dim"],2),
            flush=True
        )


def evaluate_run(name,snapshots,
                 history,qh,seed,avg):

    for t,result in snapshots.items():

        raw = result["posterior"]

        hr = vote(qh,raw)

        evaluate(
            name,"Raw",raw,
            seed,avg,t,result
        )

        evaluate(
            name,"HR",hr,
            seed,avg,t,result
        )

    final = snapshots[STEPS]

    raw = final["posterior"]

    hr = vote(qh,raw)

    mask = final["mask"]

    np.savez_compressed(
        OUT/f"{name}_B{avg}_{seed}.npz",
        barcode=ids,
        raw_posterior=raw,
        posterior=hr,
        prediction=hr.argmax(axis=1),
        dimensions=final["dims"],
        mask=mask,
        objective_trace=history
    )

    for k in range(K):

        selected = np.flatnonzero(
            mask[k]
        )

        allocations.append({
            "method":name,
            "seed":seed,
            "budget":avg,
            "component":k,
            "dimension":len(selected),
            "coordinates":
                ",".join(
                    map(str,selected+1)
                ),
            "spots":
                int(
                    (raw.argmax(axis=1)==k).sum()
                )
        })

    return final


# ==========================================
# 6. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qh = load_q("Hybrid16",seed)
        qr = load_q("RawMulti8",seed)

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",seed
            ),
            seed
        )

        y = whiten(x,qr)

        # Immutable reference,
        # aligned only once.

        qref = (
            qr+align(qr,qh)
        )/2

        for avg in BUDGETS:

            fixed = np.full(
                K,avg,dtype=int
            )

            configs = {

                "PrefixFixed":dict(
                    kind="prefix",
                    fixed_dims=fixed
                ),

                "PrefixDynamic4":dict(
                    kind="prefix",
                    step=4
                ),

                "PrefixDynamic1":dict(
                    kind="prefix",
                    step=1
                ),

                "FreeFixed":dict(
                    kind="free",
                    fixed_dims=fixed
                ),

                "FreeDynamic":dict(
                    kind="free"
                ),

                "PrefixLoopKL":dict(
                    kind="prefix",
                    step=1,
                    lam=.25
                ),

                "FreeFixedLoopKL":dict(
                    kind="free",
                    fixed_dims=fixed,
                    lam=.25
                ),

                "FreeDynamicLoopKL":dict(
                    kind="free",
                    lam=.25
                )
            }

            learned = None

            for name,config in configs.items():

                snapshots,history = run(
                    y,qr,qref,avg,
                    **config
                )

                final = evaluate_run(
                    name,snapshots,
                    history,qh,seed,avg
                )

                if name=="FreeDynamic":

                    learned = final["dims"]

            # Fixed learned dimensions.
            # Separate dynamic updates from
            # final allocation itself.

            snapshots,history = run(
                y,qr,qref,avg,
                kind="free",
                fixed_dims=learned
            )

            evaluate_run(
                "FreeFrozen",
                snapshots,history,
                qh,seed,avg
            )

            # Matched allocation multiset.
            # Independently shuffled 3 times.

            for rep in range(3):

                rng = np.random.default_rng(
                    seed+35000+rep
                )

                dims = rng.permutation(
                    learned
                )

                snapshots,history = run(
                    y,qr,qref,avg,
                    kind="free",
                    fixed_dims=dims
                )

                evaluate_run(
                    f"FreeShuffle{rep}",
                    snapshots,history,
                    qh,seed,avg
                )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(allocations).to_csv(
            OUT/"allocation.csv",
            index=False
        )

# ==========================================
# 7. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    [
        "method",
        "head",
        "budget",
        "iteration"
    ]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_cluster_size","min"),
    spot_mean_dim=("spot_mean_dim","mean"),
    dim_std=("dim_std","mean"),
    objective=("objective","mean"),
    residual=("residual","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary_all.csv",
    index=False
)

final = summary[
    summary.iteration==STEPS
]

final.to_csv(
    OUT/"summary_final.csv",
    index=False
)

print("\n===== E35 TOP 30 =====")

print(
    final.sort_values(
        "ARI",ascending=False
    ).head(30)
    .round(5)
    .to_string(index=False)
)

print("\n===== E35 ALL 20 CLUSTERS =====")

print(
    final[
        (final.clusters==20)
        & (final.runs==3)
    ].sort_values(
        "ARI",ascending=False
    ).head(25)
    .round(5)
    .to_string(index=False)
)

print("\n===== E35 MATCHED BUDGET =====")

print(
    final[
        final["head"]=="HR"
    ].pivot(
        index="budget",
        columns="method",
        values="ARI"
    ).round(5).to_string()
)

print("\n===== E35 LOOP TRAJECTORY =====")

print(
    summary[
        (summary["head"]=="HR")
        & (summary.method.isin([
            "FreeDynamic",
            "FreeDynamicLoopKL"
        ]))
    ].sort_values(
        ["budget","method","iteration"]
    ).round(5).to_string(index=False)
)

print("\nFinished:",OUT)

