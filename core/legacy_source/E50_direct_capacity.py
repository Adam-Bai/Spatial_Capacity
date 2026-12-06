import ast
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.special import logsumexp, expit
from scipy.linalg import solve_triangular

from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ==========================================
# 1. Configuration
# ==========================================

K = 20
DMAX = 32
REG = 1e-3

SEEDS = [42,123,2026]

STAGES = [0,1,2,4,6,8,12,16,24,32]

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E46 = Path(
    "results/E46_basis_invariance_stable/"
    "20261129_141832"
)

E47 = Path(
    "results/E47_relational_rank/"
    "20261129_143011"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E50_direct_capacity") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14/"aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798

# ==========================================
# 2. Import previous implementations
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

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(body=nodes,type_ignores=[]),
            path,"exec"
        ),
        globals()
    )


import_functions(
    "scripts/E33_region_dimension.py",
    [
        "reorder","load_rna","load_q",
        "nested_pca","whiten"
    ]
)

import_functions(
    "scripts/E47_relational_rank.py",
    ["softmax"]
)

import_functions(
    "scripts/E48_capacity_theorem.py",
    ["load_source"]
)

import_functions(
    "scripts/E49_certified_dimension.py",
    ["other_lse","certificate"]
)

box_certificate = certificate

# ==========================================
# 3. Recover original sparse discriminants
# ==========================================

def load_direct_weights(source,seed):

    method = (
        "CrossLocked"
        if source=="CrossFrozen"
        else "Uniform32"
    )

    path = (
        E46/f"Original_{method}_{seed}.npz"
    )

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        W = f["W"].copy()

    assert W.shape == (K,DMAX)

    assert np.isfinite(W).all()

    return W

# ==========================================
# 4. Exact pairwise HR certificate
# ==========================================

def pair_certificate(logits,radius,h):

    pad = 1e-9*(
        1.+np.abs(logits)+radius
    )

    L = logits-radius-pad
    U = logits+radius+pad

    n = len(logits)
    rows = np.arange(n)

    # Current partial-model winner.
    winner = (
        softmax(logits)+h
    ).argmax(axis=1)

    delta = (
        h[rows,winner,None]-h
    )

    delta = np.clip(
        delta,-1.,1.
    )

    # Remove winner from sums.
    #
    # other_lse then removes each
    # individual competitor.

    Lother = L.copy()
    Uother = U.copy()

    Lother[rows,winner] = -np.inf
    Uother[rows,winner] = -np.inf

    lsL = other_lse(Lother)
    lsU = other_lse(Uother)

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        logdelta = np.log(
            np.abs(delta)
        )

        positive = (
            L[rows,winner,None]
            +np.log1p(delta)
        )

        negative = (
            U+np.log1p(-delta)
        )

    # delta >= 0:
    # remaining exponential terms
    # contribute to the positive side.

    lhs_pos = np.logaddexp(
        positive,
        logdelta+lsL
    )

    rhs_pos = negative

    # delta < 0:
    # remaining exponential terms
    # contribute to the negative side.

    lhs_neg = positive

    rhs_neg = np.logaddexp(
        negative,
        logdelta+lsU
    )

    lhs = np.where(
        delta>=0,
        lhs_pos,lhs_neg
    )

    rhs = np.where(
        delta>=0,
        rhs_pos,rhs_neg
    )

    pair_safe = (
        lhs>rhs+1e-10
    )

    pair_safe[rows,winner] = True

    cert = pair_safe.all(axis=1)

    return cert,winner

# ==========================================
# 5. Nested coordinate schedules
# ==========================================

def build_masks(W,policy):

    active = W!=0.

    order = np.argsort(
        -W**2,
        axis=1,
        kind="stable"
    )

    shared_order = np.argsort(
        -np.sum(W*W,axis=0),
        kind="stable"
    )

    mandatory = np.zeros_like(active)

    for k in range(K):

        j = order[k,0]

        if active[k,j]:

            mandatory[k,j] = True

    remaining = np.flatnonzero(
        (active&~mandatory).ravel()
    )

    remaining = remaining[
        np.argsort(
            -(W.ravel()[remaining]**2),
            kind="stable"
        )
    ]

    stages = STAGES

    if policy=="Uniform2ThenFull":

        stages = [0,2,32]

    masks = []

    for d in stages:

        mask = np.zeros_like(active)

        if d==0:

            pass

        elif policy=="Shared":

            mask[:,shared_order[:d]] = True
            mask &= active

        elif policy in [
            "Uniform",
            "Uniform2ThenFull"
        ]:

            for k in range(K):

                mask[k,order[k,:d]] = True

            mask &= active

        elif policy=="Dynamic":

            mask = mandatory.copy()

            extra = max(
                K*d-int(mask.sum()),
                0
            )

            mask.ravel()[
                remaining[:extra]
            ] = True

        else:

            raise ValueError(policy)

        if masks:

            assert (
                ~masks[-1]|mask
            ).all()

            if np.array_equal(
                mask,masks[-1]
            ):

                continue

        masks.append(mask)

    assert np.array_equal(
        masks[-1],active
    )

    return masks

# ==========================================
# 6. Precompile sparse stage updates
# ==========================================

def compile_plan(W,policy):

    masks = build_masks(
        W,policy
    )

    previous = np.zeros_like(
        masks[0]
    )

    plan = []

    for mask in masks:

        added = mask&~previous

        # Actually use sparse multiplication,
        # instead of dense multiplication
        # with zero-masked coefficients.

        delta_W = sparse.csr_matrix(
            W*added
        )

        delta_mask = sparse.csr_matrix(
            added.astype(np.float64)
        )

        tail = np.sum(
            (W*(~mask))**2,
            axis=1
        )

        plan.append({

            "delta_W":delta_W,

            "delta_mask":delta_mask,

            "added":added.sum(axis=1),

            "used":mask.sum(axis=1),

            "tail":tail,

            "terms":int(added.sum())
        })

        previous = mask.copy()

    return plan

# ==========================================
# 7. Exact dense and sparse heads
# ==========================================

def dense_predict(y,W,b,h):

    return (
        softmax(y@W.T+b)+h
    ).argmax(axis=1)


def sparse_predict(y,Wcsr,b,h):

    logits = (
        Wcsr@y.T
    ).T+b

    return (
        softmax(logits)+h
    ).argmax(axis=1)


def benchmark(fn,repeats=7):

    result = fn()

    times = []

    for _ in range(repeats):

        start = time.perf_counter()

        result = fn()

        times.append(
            time.perf_counter()-start
        )

    return result,float(np.median(times))

# ==========================================
# 8. Progressive direct-coordinate inference
# ==========================================

def progressive(
    y,Wcsr,b,h,plan,cert_fn
):

    n,D = y.shape

    # No SVD coordinate projection.
    #
    # y is the existing white-space input.

    y2 = y*y

    norm2 = y2.sum(axis=1)

    known_energy = np.zeros(
        (n,K)
    )

    partial = np.broadcast_to(
        b,(n,K)
    ).copy()

    used = np.zeros(
        (n,K),dtype=np.int16
    )

    pred = np.full(
        n,-1,dtype=int
    )

    stop_stage = np.full(
        n,-1,dtype=int
    )

    rounds = np.zeros(
        n,dtype=int
    )

    dot_terms = np.zeros(
        n,dtype=int
    )

    bound_terms = np.zeros(
        n,dtype=int
    )

    fallback = np.zeros(
        n,dtype=bool
    )

    stage_records = []

    for stage,item in enumerate(plan):

        rows = np.flatnonzero(
            pred<0
        )

        if len(rows)==0:

            break

        rounds[rows] += 1

        if item["terms"]>0:

            partial[rows] += (
                item["delta_W"]
                @y[rows].T
            ).T

            known_energy[rows] += (
                item["delta_mask"]
                @y2[rows].T
            ).T

            used[rows] += (
                item["added"][None,:]
            )

            dot_terms[rows] += (
                item["terms"]
            )

            bound_terms[rows] += (
                item["terms"]
            )

        remaining = np.maximum(
            norm2[rows,None]
            -known_energy[rows],
            0.
        )

        remaining += (
            1e-12
            *(1.+norm2[rows,None])
        )

        radius = np.sqrt(
            remaining
            *item["tail"][None,:]
        )

        cert,winner = cert_fn(
            partial[rows],
            radius,
            h[rows]
        )

        accepted = rows[cert]

        pred[accepted] = winner[cert]
        stop_stage[accepted] = stage

        stage_records.append({

            "stage":stage,

            "stage_terms":
                int(item["used"].sum()),

            "entered":len(rows),

            "accepted":len(accepted),

            "cumulative_coverage":
                np.mean(pred>=0)
        })

    # Strict certificate may remain
    # unresolved due to numerical ties.
    #
    # Charge the complete sparse head
    # again if fallback is required.

    rows = np.flatnonzero(pred<0)

    if len(rows):

        pred[rows] = sparse_predict(
            y[rows],
            Wcsr,b,h[rows]
        )

        fallback[rows] = True

        dot_terms[rows] += Wcsr.nnz

        stop_stage[rows] = len(plan)

    assert (pred>=0).all()

    assert (
        used.sum(axis=1)<=Wcsr.nnz
    ).all()

    return {

        "prediction":pred,

        "used":used,

        "dot_terms":dot_terms,

        "bound_terms":bound_terms,

        "rounds":rounds,

        "fallback":fallback,

        "stop_stage":stop_stage,

        "stage_records":stage_records
    }

# ==========================================
# 9. Evaluation
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
stage_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q(
            "RawMulti8",seed
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",seed
            ),
            seed
        )

        y = whiten(x,qr)

        for source in [
            "CrossFrozen","Full32"
        ]:

            Wcenter,b,q0,hr0,h = (
                load_source(
                    source,seed
                )
            )

            W = load_direct_weights(
                source,seed
            )

            # Reversing the common-logit
            # gauge must preserve predictions.

            assert np.allclose(
                W-W.mean(axis=0),
                Wcenter,
                atol=1e-8
            )

            assert np.allclose(
                softmax(y@W.T+b),
                q0,
                atol=1e-8
            )

            teacher = hr0.argmax(axis=1)

            Wcsr = sparse.csr_matrix(W)

            nnz = Wcsr.nnz

            dense,td = benchmark(
                lambda:dense_predict(
                    y,W,b,h
                )
            )

            sp,ts = benchmark(
                lambda:sparse_predict(
                    y,Wcsr,b,h
                )
            )

            assert np.array_equal(
                dense,teacher
            )

            assert np.array_equal(
                sp,teacher
            )

            print(
                "\nSOURCE",
                source,seed,
                "NNZ",nnz,
                "DenseTime",td,
                "SparseTime",ts,
                flush=True
            )

            for policy in [
                "Shared",
                "Uniform",
                "Dynamic",
                "Uniform2ThenFull"
            ]:

                plan = compile_plan(
                    W,policy
                )

                for cert_name,cert_fn in [
                    ("Box",box_certificate),
                    ("Pair",pair_certificate)
                ]:

                    result,seconds = benchmark(
                        lambda:progressive(
                            y,Wcsr,b,h,
                            plan,cert_fn
                        ),
                        repeats=3
                    )

                    pred = result["prediction"]

                    mismatch = (
                        pred!=teacher
                    ).sum()

                    assert mismatch==0,(
                        seed,source,
                        policy,cert_name,
                        mismatch
                    )

                    terms = result["dot_terms"]
                    bound = result["bound_terms"]

                    row = {

                        "seed":seed,

                        "source":source,

                        "policy":policy,

                        "certificate":cert_name,

                        "ARI":
                            adjusted_rand_score(
                                labels,pred
                            ),

                        "NMI":
                            normalized_mutual_info_score(
                                labels,pred
                            ),

                        "exact_match":
                            np.mean(pred==teacher),

                        "certified":
                            1.-result[
                                "fallback"
                            ].mean(),

                        "fallback":
                            result[
                                "fallback"
                            ].mean(),

                        "sparse_full_terms":
                            nnz,

                        "mean_terms":
                            terms.mean(),

                        "p50_terms":
                            np.quantile(
                                terms,.5
                            ),

                        "p90_terms":
                            np.quantile(
                                terms,.9
                            ),

                        "max_terms":
                            terms.max(),

                        "saving_vs_sparse":
                            1.-terms.mean()/nnz,

                        "saving_vs_dense":
                            1.-terms.mean()/(DMAX*K),

                        "bound_accumulation_terms":
                            bound.mean(),

                        "input_norm_squares":
                            DMAX,

                        # This is an arithmetic
                        # proxy, not total FLOPs.
                        #
                        # Softmax, exp/log,
                        # comparisons and indexing
                        # remain additional costs.

                        "arithmetic_proxy":
                            terms.mean()
                            +bound.mean()
                            +DMAX,

                        "mean_rounds":
                            result["rounds"].mean(),

                        "seconds":seconds,

                        "dense_seconds":td,

                        "sparse_seconds":ts,

                        "speedup_vs_dense":
                            td/seconds,

                        "speedup_vs_sparse":
                            ts/seconds
                    }

                    records.append(row)

                    for item in result[
                        "stage_records"
                    ]:

                        stage_records.append({

                            "seed":seed,

                            "source":source,

                            "policy":policy,

                            "certificate":cert_name,

                            **item
                        })

                    np.savez_compressed(
                        OUT/
                        f"{source}_{policy}_"
                        f"{cert_name}_{seed}.npz",

                        barcode=ids,

                        prediction=pred,

                        used=result["used"],

                        dot_terms=terms,

                        bound_terms=bound,

                        rounds=result["rounds"],

                        stop_stage=result[
                            "stop_stage"
                        ],

                        fallback=result["fallback"]
                    )

                    print(
                        seed,source,
                        policy,cert_name,

                        "ARI",
                        round(row["ARI"],5),

                        "Terms",
                        round(row["mean_terms"],2),

                        "SparseSaving",
                        round(
                            row["saving_vs_sparse"],4
                        ),

                        "Seconds",
                        round(seconds,5),

                        flush=True
                    )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )

            pd.DataFrame(
                stage_records
            ).to_csv(
                OUT/"stages.csv",
                index=False
            )

# ==========================================
# 10. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby([
    "source","policy","certificate"
]).agg(

    ARI=("ARI","mean"),

    NMI=("NMI","mean"),

    ExactMatch=("exact_match","min"),

    Certified=("certified","mean"),

    SparseFull=("sparse_full_terms","mean"),

    MeanTerms=("mean_terms","mean"),

    P90Terms=("p90_terms","mean"),

    SparseSaving=("saving_vs_sparse","mean"),

    DenseSaving=("saving_vs_dense","mean"),

    ArithmeticProxy=("arithmetic_proxy","mean"),

    MeanRounds=("mean_rounds","mean"),

    Seconds=("seconds","mean"),

    DenseSeconds=("dense_seconds","mean"),

    SparseSeconds=("sparse_seconds","mean"),

    SparseSpeedup=("speedup_vs_sparse","mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E50 DIRECT CAPACITY =====")

print(
    summary.sort_values(
        ["source","MeanTerms"]
    ).round(5).to_string(index=False)
)

# ==========================================
# 11. Paired certificate comparison
# ==========================================

p = df.pivot(
    index=["source","policy","seed"],
    columns="certificate",
    values="mean_terms"
)

p["PairSavingVsBox"] = (
    1.-p.Pair/p.Box
)

print("\n===== E50 PAIR CERTIFICATE GAINS =====")

print(
    p.groupby(
        ["source","policy"]
    ).mean().round(5).to_string()
)

p.to_csv(
    OUT/"certificate_gains.csv"
)

print("\nFinished:",OUT)

