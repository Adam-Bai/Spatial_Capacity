import ast
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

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
BUDGETS = [2,4,8]

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E47 = Path(
    "results/E47_relational_rank/20261129_143011"
)

E48 = Path(
    "results/E48_capacity_theorem/20261129_143635"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E49_certified_dimension") / (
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
            ast.Module(
                body=nodes,
                type_ignores=[]
            ),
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

# ==========================================
# 3. Verify the sharper spectral bound
# ==========================================

theory = pd.read_csv(
    E48/"theory.csv"
)

t = theory[
    theory.Gamma.notna()
].copy()

t["new_lower"] = (
    t.Gamma.clip(lower=0.)
)

t["new_upper"] = (
    t.transferred_rank
    *t.new_lower
)

tol = 1e-7*np.maximum(
    1.,t.uniform_tail
)

assert (
    t.spectral_gain
    >=t.new_lower-tol
).all()

assert (
    t.spectral_gain
    <=t.new_upper+tol
).all()

positive = t.spectral_gain>1e-8

t["new_bound_ratio"] = (
    t.spectral_gain
    /t.new_upper.replace(0.,np.nan)
)

t.to_csv(
    OUT/"sharper_bound.csv",
    index=False
)

print("\n===== E49 SHARPER SPECTRAL BOUND =====")

print(
    t[positive].groupby(
        ["source","budget"]
    ).agg(
        old_ratio=("bound_ratio","mean"),
        new_ratio=("new_bound_ratio","mean"),
        cases=("Gamma","size")
    ).round(6).to_string()
)

# ==========================================
# 4. Shared orthogonal discriminant basis
# ==========================================

def factorize(y,W):

    _,s,Vh = np.linalg.svd(
        W,full_matrices=False
    )

    rank = int(
        np.sum(
            s>max(s[0]*1e-12,1e-13)
        )
    )

    U = Vh[:rank].T

    Z = y@U
    A = W@U

    assert np.allclose(
        Z@A.T,
        y@W.T,
        atol=1e-8,
        rtol=1e-9
    )

    return Z,A,U

# ==========================================
# 5. Initial capacity allocation
# ==========================================

def capacity_config(A,avg,policy):

    r = A.shape[1]

    assert 1<=avg<=r

    dims = np.full(K,avg,dtype=int)

    if policy=="SharedProgressive":

        order = np.tile(
            np.arange(r),(K,1)
        )

        return dims,order

    # Each component uses its strongest
    # coefficients in the shared basis.

    order = np.argsort(
        -A**2,
        axis=1,
        kind="stable"
    )

    if policy=="UniformProgressive":

        return dims,order

    if policy!="DynamicProgressive":

        raise ValueError(policy)

    energy = np.take_along_axis(
        A**2,order,axis=1
    )

    # Minimum one direction per region.
    # Same total initial coordinate budget.

    dims = np.ones(K,dtype=int)

    remaining = energy[:,1:]

    indices = np.argsort(
        -remaining.ravel(),
        kind="stable"
    )

    for index in indices[:K*(avg-1)]:

        dims[index//(r-1)] += 1

    assert dims.sum()==K*avg
    assert dims.max()<=r

    return dims,order

# ==========================================
# 6. Stable leave-one-out logsumexp
# ==========================================

def other_lse(x):

    left = np.full_like(x,-np.inf)
    right = np.full_like(x,-np.inf)

    left[:,1:] = np.logaddexp.accumulate(
        x[:,:-1],axis=1
    )

    right[:,:-1] = (
        np.logaddexp.accumulate(
            x[:,1:][:,::-1],axis=1
        )[:,::-1]
    )

    return np.logaddexp(left,right)

# ==========================================
# 7. Certified HR probability intervals
# ==========================================

def certificate(logits,radius,h):

    # Numerical safety allowance.
    pad = 1e-9*(
        1.+np.abs(logits)+radius
    )

    L = logits-radius-pad
    U = logits+radius+pad

    qlo = expit(L-other_lse(U))
    qhi = expit(U-other_lse(L))

    lower = (qlo+h)/2
    upper = (qhi+h)/2

    winner = lower.argmax(axis=1)

    rows = np.arange(len(winner))

    best_lower = lower[rows,winner]

    upper[rows,winner] = -np.inf

    cert = (
        best_lower>upper.max(axis=1)
    )

    return cert,winner

# ==========================================
# 8. Progressive dynamic inference
# ==========================================

def progressive(Z,A,b,h,avg,policy):

    start = time.perf_counter()

    n,r = Z.shape

    initial,order = capacity_config(
        A,avg,policy
    )

    ordered_A = np.take_along_axis(
        A,order,axis=1
    )

    # Exact coefficient tail norms.

    tail = np.zeros((K,r+1))

    tail[:,:r] = np.cumsum(
        ordered_A[:,::-1]**2,
        axis=1
    )[:,::-1]

    used = np.zeros(
        (n,K),dtype=np.int64
    )

    partial = np.broadcast_to(
        b,(n,K)
    ).copy()

    remaining = np.broadcast_to(
        np.sum(Z*Z,axis=1)[:,None],
        (n,K)
    ).copy()

    all_rows = np.arange(n)

    def advance(rows,classes):

        positions = used[rows,classes]

        assert (positions<r).all()

        coords = order[
            classes,positions
        ]

        values = Z[rows,coords]

        weights = A[classes,coords]

        partial[rows,classes] += (
            values*weights
        )

        remaining[rows,classes] -= (
            values*values
        )

        used[rows,classes] += 1

    def get_radius(rows):

        d = used[rows]

        coeff_tail = tail[
            np.arange(K)[None,:],d
        ]

        input_tail = np.maximum(
            remaining[rows],0.
        )

        # Protect against accumulated
        # floating-point subtraction error.

        input_tail += (
            1e-12
            * (1.+np.sum(
                Z[rows]**2,axis=1
            ))[:,None]
        )

        return np.sqrt(
            coeff_tail*input_tail
        )

    # --------------------------------------
    # A. Initial class-specific dimensions
    # --------------------------------------

    for j in range(initial.max()):

        classes = np.flatnonzero(
            initial>j
        )

        rows = np.repeat(
            all_rows,len(classes)
        )

        cols = np.tile(classes,n)

        advance(rows,cols)

    initial_pred = (
        softmax(partial)+h
    ).argmax(axis=1)

    initial_cert,_ = certificate(
        partial,
        get_radius(all_rows),
        h
    )

    # --------------------------------------
    # B. Increase only unresolved capacity
    # --------------------------------------

    done = np.zeros(n,dtype=bool)

    pred = np.full(
        n,-1,dtype=int
    )

    certified = np.zeros(
        n,dtype=bool
    )

    fallback = np.zeros(
        n,dtype=bool
    )

    iterations = 0

    for step in range(K*r+1):

        rows = np.flatnonzero(~done)

        if not len(rows):
            break

        radius = get_radius(rows)

        cert,winner = certificate(
            partial[rows],
            radius,
            h[rows]
        )

        accepted = rows[cert]

        pred[accepted] = winner[cert]

        done[accepted] = True
        certified[accepted] = True

        unresolved = rows[~cert]

        if not len(unresolved):
            break

        exhausted = (
            used[unresolved]==r
        ).all(axis=1)

        full = unresolved[exhausted]

        # Exact full-information fallback.
        # Needed only when the strict
        # interval certificate cannot decide.

        if len(full):

            pred[full] = (
                softmax(partial[full])
                +h[full]
            ).argmax(axis=1)

            done[full] = True
            fallback[full] = True

        todo = unresolved[~exhausted]

        if not len(todo):
            continue

        if policy=="SharedProgressive":

            # All classes advance together.

            rr = np.repeat(todo,K)

            cc = np.tile(
                np.arange(K),len(todo)
            )

            valid = used[rr,cc]<r

            advance(
                rr[valid],cc[valid]
            )

        else:

            # Allocate the next direction
            # to the largest residual bound.

            priority = get_radius(todo)

            priority[
                used[todo]>=r
            ] = -np.inf

            classes = priority.argmax(
                axis=1
            )

            advance(todo,classes)

        iterations += 1

    assert done.all()
    assert (pred>=0).all()
    assert (used<=r).all()

    return {
        "prediction":pred,
        "initial_prediction":initial_pred,
        "initial_dims":initial,
        "used":used,
        "initial_cert":initial_cert,
        "certified":certified,
        "fallback":fallback,
        "iterations":iterations,
        "seconds":
            time.perf_counter()-start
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
allocations = []


def evaluate(
    result,teacher,labels,
    seed,source,avg,policy,r,
    dense_seconds
):

    pred = result["prediction"]
    used = result["used"]

    # This must preserve the source
    # hard partition exactly.

    assert np.array_equal(
        pred,teacher
    ), (
        "Teacher mismatch",
        seed,source,avg,policy,
        np.count_nonzero(pred!=teacher)
    )

    cost = used.sum(axis=1)

    mean_cost = cost.mean()

    full_cost = K*r

    # Shared feature projection is charged.
    # Interval calculation and control
    # overhead are not included in MACs.

    projection_cost = DMAX*r

    row = {
        "seed":seed,
        "source":source,
        "method":policy,
        "initial_budget":avg,

        "InitialARI":
            adjusted_rand_score(
                labels,
                result["initial_prediction"]
            ),

        "ARI":
            adjusted_rand_score(labels,pred),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "TeacherARI":
            adjusted_rand_score(
                teacher,pred
            ),

        "exact_match":
            np.mean(pred==teacher),

        "initial_certificate":
            result["initial_cert"].mean(),

        "final_certificate":
            result["certified"].mean(),

        "fallback_rate":
            result["fallback"].mean(),

        "mean_local_dim":
            used.mean(),

        "mean_dot_terms":
            mean_cost,

        "p90_dot_terms":
            np.quantile(cost,.9),

        "max_dot_terms":
            cost.max(),

        "coefficient_saving":
            1.-mean_cost/full_cost,

        "projection_MAC":
            projection_cost,

        "adaptive_MAC":
            projection_cost+mean_cost,

        "factorized_full_MAC":
            projection_cost+full_cost,

        "dense_full_MAC":
            DMAX*K,

        "initial_rank_std":
            result["initial_dims"].std(),

        "final_rank_std":
            used.std(axis=1).mean(),

        "rounds":
            result["iterations"],

        "seconds":
            result["seconds"],

        "dense_head_seconds":
            dense_seconds
    }

    records.append(row)

    np.savez_compressed(
        OUT/
        f"{source}_{policy}_B{avg}_{seed}.npz",
        barcode=ids,
        prediction=pred,
        initial_prediction=
            result["initial_prediction"],
        initial_dimensions=
            result["initial_dims"],
        final_dimensions=used,
        initial_certificate=
            result["initial_cert"],
        final_certificate=
            result["certified"]
    )

    for k in range(K):

        allocations.append({
            "seed":seed,
            "source":source,
            "method":policy,
            "budget":avg,
            "component":k,
            "initial_dim":
                result["initial_dims"][k],
            "mean_final_dim":
                used[:,k].mean(),
            "std_final_dim":
                used[:,k].std()
        })

    print(
        seed,source,policy,
        "B",avg,
        "ARI",round(row["ARI"],5),
        "InitialCert",
        round(row["initial_certificate"],4),
        "FinalDim",
        round(row["mean_local_dim"],3),
        "Saving",
        round(row["coefficient_saving"],4),
        "Seconds",
        round(row["seconds"],3),
        flush=True
    )

# ==========================================
# 10. Main
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q("RawMulti8",seed)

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

            W,b,q0,hr0,h = load_source(
                source,seed
            )

            Z,A,U = factorize(y,W)

            r = A.shape[1]

            teacher = hr0.argmax(axis=1)

            check = (
                softmax(Z@A.T+b)+h
            ).argmax(axis=1)

            assert np.array_equal(
                check,teacher
            )

            # Dense head timing control.
            times = []

            for _ in range(10):

                start = time.perf_counter()

                p = (
                    softmax(y@W.T+b)+h
                ).argmax(axis=1)

                times.append(
                    time.perf_counter()-start
                )

            dense_seconds = np.median(times)

            print(
                "\nSOURCE",
                source,seed,
                "Rank",r,
                "ARI",
                adjusted_rand_score(
                    labels,teacher
                )
            )

            for avg in BUDGETS:

                for policy in [
                    "SharedProgressive",
                    "UniformProgressive",
                    "DynamicProgressive"
                ]:

                    result = progressive(
                        Z,A,b,h,avg,policy
                    )

                    evaluate(
                        result,teacher,labels,
                        seed,source,avg,
                        policy,r,dense_seconds
                    )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",index=False
            )

            pd.DataFrame(allocations).to_csv(
                OUT/"allocation.csv",index=False
            )

# ==========================================
# 11. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["source","initial_budget","method"]
).agg(
    InitialARI=("InitialARI","mean"),
    ARI=("ARI","mean"),
    ExactMatch=("exact_match","min"),
    InitialCert=("initial_certificate","mean"),
    FinalCert=("final_certificate","mean"),
    Fallback=("fallback_rate","mean"),
    MeanDim=("mean_local_dim","mean"),
    MeanTerms=("mean_dot_terms","mean"),
    P90Terms=("p90_dot_terms","mean"),
    Saving=("coefficient_saving","mean"),
    AdaptiveMAC=("adaptive_MAC","mean"),
    FullFactorMAC=("factorized_full_MAC","mean"),
    DenseMAC=("dense_full_MAC","mean"),
    FinalRankStd=("final_rank_std","mean"),
    Seconds=("seconds","mean"),
    DenseSeconds=("dense_head_seconds","mean")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E49 CERTIFIED DYNAMIC DIMENSION =====")

print(
    summary.round(5).to_string(index=False)
)

pivot = summary.pivot(
    index=["source","initial_budget"],
    columns="method",
    values="MeanTerms"
)

pivot["DynamicSavingVsUniform"] = (
    1.-pivot.DynamicProgressive
    /pivot.UniformProgressive
)

pivot["DynamicSavingVsShared"] = (
    1.-pivot.DynamicProgressive
    /pivot.SharedProgressive
)

print("\n===== E49 TRUE COEFFICIENT BUDGET =====")

print(
    pivot.round(5).to_string()
)

pivot.to_csv(
    OUT/"capacity_gains.csv"
)

print("\nFinished:",OUT)

