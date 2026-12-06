import ast
import argparse

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import softmax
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

parser = argparse.ArgumentParser()

parser.add_argument(
    "--max-dim", type=int,
    default=32, choices=[32,64]
)

parser.add_argument(
    "--steps", type=int,
    default=64
)

args = parser.parse_args()

K = 20
DMAX = args.max_dim
REG = 1e-3

SEEDS = [42,123,2026]

BUDGETS = [8,12,16]

CHECKPOINTS = {
    1,4,8,16,32,64,args.steps
}

OUT = Path("results/E34_loop_dimension") / (
    f"D{DMAX}_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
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
    E14/"aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)

N = len(ids)

assert N == 3798
assert len(set(ids)) == N


# ==========================================
# 2. Reuse E33 functions
# ==========================================

def import_functions(path,names):

    tree = ast.parse(
        Path(path).read_text()
    )

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name in names
    ]

    assert {
        n.name for n in nodes
    } == set(names)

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


# ==========================================
# 3. Exact dimension allocation
# ==========================================

def allocate(gain,budget,step=1):

    assert gain.shape == (K,DMAX)

    assert budget % step == 0

    options = np.arange(
        4,DMAX+1,step
    )

    prefix = np.column_stack([
        np.zeros(K),
        np.cumsum(gain,axis=1)
    ])

    dp = np.full(
        budget+1,-np.inf
    )

    dp[0] = 0.

    back = np.full(
        (K,budget+1),
        -1,
        dtype=int
    )

    for k in range(K):

        new = np.full_like(
            dp,-np.inf
        )

        for d in options:

            if d > budget:
                continue

            score = (
                dp[:budget+1-d]
                + prefix[k,d]
            )

            better = score > new[d:]

            new[d:][better] = (
                score[better]
            )

            back[k,d:][better] = d

        dp = new

    assert np.isfinite(
        dp[budget]
    )

    dims = np.zeros(K,dtype=int)

    remaining = budget

    for k in range(K-1,-1,-1):

        d = back[k,remaining]

        assert d >= 4

        dims[k] = d

        remaining -= d

    assert remaining == 0
    assert dims.sum() == budget

    return dims


# ==========================================
# 4. Region competition attention
# ==========================================

def competition_attention(mu):

    diff = (
        mu[:,None,:]
        - mu[None,:,:]
    )

    distance = np.sum(
        diff**2,axis=-1
    )

    offdiag = ~np.eye(
        K,dtype=bool
    )

    tau = max(
        np.median(
            distance[offdiag]
        ),
        1e-8
    )

    logits = -distance/tau

    np.fill_diagonal(
        logits,-np.inf
    )

    A = softmax(
        logits,axis=1
    )

    # Expected coordinate-wise difference
    # from competing region prototypes.

    contrast = np.sum(
        A[:,:,None]*diff**2,
        axis=1
    )

    return A,contrast


# ==========================================
# 5. One recurrent update
# ==========================================

def recurrent_step(
    y,q,anchor,budget,
    step=1,
    beta=0.,
    rho=0.,
    feedback=0.,
    damping=1.,
    fixed_dims=None
):

    # Spot -> region cross-attention.
    # Posterior-weighted region tokens.

    nk = np.maximum(
        q.sum(axis=0),
        1e-12
    )

    mu = (
        q.T@y
    )/nk[:,None]

    A,contrast = (
        competition_attention(mu)
    )

    # Region-specific information gain.

    gain = (
        .5
        * nk[:,None]**(1-beta)
        * (
            (1-rho)*mu**2
            + rho*contrast
        )
    )

    if fixed_dims is None:

        dims = allocate(
            gain,budget,step
        )

    else:

        dims = np.asarray(
            fixed_dims,dtype=int
        )

    assert dims.sum()==budget

    # Exact prefix-dimensional mask.

    mask = (
        np.arange(DMAX)[None,:]
        < dims[:,None]
    )

    active_mu = mu*mask

    pi = nk/nk.sum()

    # Region -> spot cross-attention.
    # Shared Gaussian background cancels.

    logits = (
        y@active_mu.T
        - .5*np.sum(
            active_mu**2,axis=1
        )[None,:]
        + np.log(pi)[None,:]
    )

    p = softmax(
        logits,axis=1
    )

    # Stable Hybrid expert provides
    # feedback at every recurrent step.

    target = (
        (1-feedback)*p
        + feedback*anchor
    )

    qnext = (
        (1-damping)*q
        + damping*target
    )

    qnext /= qnext.sum(
        axis=1,keepdims=True
    )

    assert np.isfinite(qnext).all()

    return qnext,p,dims,A,gain


# ==========================================
# 6. Recurrent inference
# ==========================================

def run_loop(
    y,q0,qh,avg,
    step=1,
    beta=0.,
    rho=0.,
    feedback=0.,
    damping=1.,
    fixed_dims=None
):

    budget = K*avg

    q = q0.copy()

    # Align Hybrid to Raw component IDs.
    # Fixed once before recurrent updates.

    anchor = align(
        q0,qh
    )

    snapshots = {}

    previous_dims = None

    for t in range(
        1,args.steps+1
    ):

        qnext,p,dims,A,gain = (
            recurrent_step(
                y,q,anchor,budget,
                step=step,
                beta=beta,
                rho=rho,
                feedback=feedback,
                damping=damping,
                fixed_dims=fixed_dims
            )
        )

        residual = np.mean(
            np.abs(qnext-q)
        )

        dim_changes = (
            K
            if previous_dims is None
            else np.count_nonzero(
                dims!=previous_dims
            )
        )

        if t in CHECKPOINTS:

            snapshots[t] = {

                "posterior":p.copy(),

                "state":qnext.copy(),

                "dims":dims.copy(),

                "attention":A.copy(),

                "gain":gain.copy(),

                "residual":residual,

                "dim_changes":
                    dim_changes
            }

        q = qnext

        previous_dims = dims.copy()

    return snapshots


# ==========================================
# 7. Evaluation only
# ==========================================

ytrue = pd.Categorical(
    meta.fine_annot_type
).codes

assert (ytrue>=0).all()
assert len(np.unique(ytrue))==K

records = []
allocations = []


def evaluate(
    name,q,seed,avg,t,
    result=None,
    head="Raw"
):

    pred = q.argmax(axis=1)

    row = {

        "method":name,

        "head":head,

        "seed":seed,

        "budget":avg,

        "iteration":t,

        "ARI":
            adjusted_rand_score(
                ytrue,pred
            ),

        "NMI":
            normalized_mutual_info_score(
                ytrue,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                ytrue,pred
            ),

        "clusters":
            len(np.unique(pred))
    }

    if result is not None:

        dims = result["dims"]

        # Capacity audit always uses
        # Raw component coordinates.

        raw_p = result["posterior"]

        raw_pred = raw_p.argmax(axis=1)

        row.update({

            "dim_std":dims.std(),

            "min_dim":dims.min(),

            "max_dim":dims.max(),

            "spot_mean_dim":
                dims[raw_pred].mean(),

            "soft_mean_dim":
                (raw_p@dims).mean(),

            "residual":
                result["residual"],

            "dim_changes":
                result["dim_changes"]
        })

    records.append(row)

    if t==args.steps or t==0:

        saved = {
            "barcode":ids,
            "prediction":pred,
            "posterior":q
        }

        if result is not None:

            saved["dimensions"] = (
                result["dims"]
            )

            saved["attention"] = (
                result["attention"]
            )

            saved["gain"] = (
                result["gain"]
            )

            saved["raw_posterior"] = (
                result["posterior"]
            )

        np.savez_compressed(
            OUT/
            f"{name}_{head}_B{avg}_{seed}.npz",
            **saved
        )

        print(
            seed,
            name,
            head,
            "B",avg,
            "ARI",round(row["ARI"],5),
            "NMI",round(row["NMI"],5),
            "K",row["clusters"],
            flush=True
        )


def audit_allocation(
    name,result,seed,avg
):

    p = result["posterior"]

    pred = p.argmax(axis=1)

    for k,d in enumerate(
        result["dims"]
    ):

        allocations.append({

            "method":name,

            "seed":seed,

            "budget":avg,

            "component":k,

            "dimension":d,

            "spots":
                int((pred==k).sum()),

            "soft_mass":
                p[:,k].sum()
        })


def evaluate_loop(
    name,snapshots,qh,seed,avg
):

    for t,result in (
        snapshots.items()
    ):

        p = result["posterior"]

        evaluate(
            name,p,seed,avg,t,
            result,"Raw"
        )

        # E33-style terminal consensus.

        consensus = vote(
            qh,p
        )

        evaluate(
            name,consensus,
            seed,avg,t,
            result,"HR"
        )

    audit_allocation(
        name,snapshots[args.steps],
        seed,avg
    )


# ==========================================
# 8. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED",seed,"=====",
            flush=True
        )

        qh = load_q(
            "Hybrid16",seed
        )

        qr = load_q(
            "RawMulti8",seed
        )

        evaluate(
            "OriginalVote",
            vote(qh,qr),
            seed,0,0,
            head="HR"
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",
                seed
            ),
            seed
        )

        y = whiten(x,qr)

        for avg in BUDGETS:

            print(
                "\n===== BUDGET",avg,"=====",
                flush=True
            )

            fixed = np.full(
                K,avg
            )

            configs = {

                "EM_Fixed":dict(
                    fixed_dims=fixed
                ),

                "EM_Dynamic4":dict(
                    step=4
                ),

                "EM_Dynamic1":dict(
                    step=1
                ),

                "Loop_Fixed":dict(
                    fixed_dims=fixed,
                    feedback=.25,
                    damping=.5
                ),

                "Loop_Dynamic":dict(
                    step=1,
                    feedback=.25,
                    damping=.5
                ),

                "Loop_Balanced":dict(
                    step=1,
                    beta=.5,
                    feedback=.25,
                    damping=.5
                ),

                "Loop_Attention":dict(
                    step=1,
                    beta=.5,
                    rho=.5,
                    feedback=.25,
                    damping=.5
                ),

                "Loop_Attention_NoFeedback":dict(
                    step=1,
                    beta=.5,
                    rho=.5,
                    feedback=0.,
                    damping=.5
                )
            }

            learned = None

            for name,config in (
                configs.items()
            ):

                snapshots = run_loop(
                    y,qr,qh,avg,
                    **config
                )

                evaluate_loop(
                    name,snapshots,
                    qh,seed,avg
                )

                if name=="Loop_Attention":

                    learned = snapshots[
                        args.steps
                    ]["dims"]

                    print(
                        "Learned dimensions:",
                        learned.tolist(),
                        flush=True
                    )

            assert learned is not None

            # Same allocation multiset,
            # same recurrent settings.
            # Randomly assign dimensions
            # to different initial regions.

            for rep in range(3):

                rng = np.random.default_rng(
                    seed+34000+rep
                )

                shuffled = rng.permutation(
                    learned
                )

                snapshots = run_loop(
                    y,qr,qh,avg,
                    beta=.5,
                    rho=.5,
                    feedback=.25,
                    damping=.5,
                    fixed_dims=shuffled
                )

                evaluate_loop(
                    f"Loop_Shuffle{rep}",
                    snapshots,qh,
                    seed,avg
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
# 9. Final results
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
    mean_clusters=("clusters","mean"),
    dim_std=("dim_std","mean"),
    spot_mean_dim=("spot_mean_dim","mean"),
    residual=("residual","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary_all_loops.csv",
    index=False
)

final = summary[
    summary.iteration.isin(
        [0,args.steps]
    )
].copy()

final.to_csv(
    OUT/"summary_final.csv",
    index=False
)

print("\n===== E34 FINAL TOP 30 =====")

print(
    final.sort_values(
        "ARI",ascending=False
    ).head(30)
    .round(5)
    .to_string(index=False)
)

print("\n===== ALL 20 CLUSTERS =====")

print(
    final[
        (final.clusters==20)
        & (final.runs==3)
    ].sort_values(
        "ARI",ascending=False
    ).head(20)
    .round(5)
    .to_string(index=False)
)

print("\n===== LOOP TRAJECTORY =====")

print(
    summary[
        (summary.method=="Loop_Attention")
        & (summary["head"]=="HR")
    ].sort_values(
        ["budget","iteration"]
    ).round(5)
    .to_string(index=False)
)

print("\n===== DIMENSION GRANULARITY =====")

print(
    final[
        final.method.isin([
            "EM_Dynamic4",
            "EM_Dynamic1",
            "Loop_Dynamic",
            "Loop_Attention"
        ])
        & (final["head"]=="HR")
    ].round(5)
    .to_string(index=False)
)

print("\nFinished:",OUT)

