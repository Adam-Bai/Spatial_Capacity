import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp, expit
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

AVG = 8
BUDGET = K*AVG
STEPS = 64

TAU = 64.
VMIN = .5
VMAX = 2.
MAX_RANK = 8

REL_BUDGET = 20
SEEDS = [42,123,2026]

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E37 = Path(
    "results/E37_local_consensus/20261129_130457"
)

E42 = Path(
    "results/E42_conditional_capacity/20261129_134258"
)

E44 = Path(
    "results/E44_relational_capacity/20261129_140044"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E45_capacity_oracle") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14/"aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)

N = len(ids)
M = N*(N-1)/2

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Exact previous functions
# ==========================================

def import_functions(path,names):

    tree = ast.parse(Path(path).read_text())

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
        "nested_pca","whiten","align","vote"
    ]
)

import_functions(
    "scripts/E40_marginal_capacity.py",
    [
        "load_dims","baseline_dims",
        "statistics","parameters",
        "posterior","fit"
    ]
)

import_functions(
    "scripts/E41_covariance_rank.py",
    ["covariance_bank"]
)

import_functions(
    "scripts/E42_conditional_capacity.py",
    [
        "build_dictionary",
        "logprob","prob","apply_mask"
    ]
)

import_functions(
    "scripts/E44_relational_capacity.py",
    [
        "fixed_hybrid",
        "hr_posterior"
    ]
)

# ==========================================
# 3. Reference hard partitions
# ==========================================

def reference_bank(seed,h):

    path = E42/f"reference_bank_{seed}.npz"

    with np.load(path,allow_pickle=True) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        q = f["posteriors"]

    assert q.shape == (16,N,K)

    p = (
        q+h[None,:,:]
    ).argmax(axis=2)

    return p[:8],p[8:]


# ==========================================
# 4. Exact batched hard ARI
# ==========================================

def choose2(x):

    return x*(x-1)/2


def bank_scores(preds,refs):

    preds = np.atleast_2d(
        np.asarray(preds,dtype=np.int64)
    )

    refs = np.atleast_2d(refs)

    J = len(preds)

    offset = np.arange(
        J,dtype=np.int64
    )[:,None]

    counts = np.bincount(
        (offset*K+preds).ravel(),
        minlength=J*K
    ).reshape(J,K)

    a = choose2(counts).sum(axis=1)

    total = np.zeros(J)

    for ref in refs:

        b = choose2(
            np.bincount(
                ref,minlength=K
            )
        ).sum()

        table = np.bincount(
            (
                offset*K*K
                +preds*K
                +ref[None,:]
            ).ravel(),
            minlength=J*K*K
        ).reshape(J,K*K)

        c = choose2(table).sum(axis=1)

        expected = a*b/M

        den = .5*(a+b)-expected

        value = np.ones(J)

        np.divide(
            c-expected,
            den,
            out=value,
            where=np.abs(den)>1e-12
        )

        total += value

    return total/len(refs)


# ==========================================
# 5. Fast exact directional interventions
# ==========================================

def candidate_predictions(z,h,k,Ck):

    """
    Compute hard HR predictions for all
    candidate directions of component k.

    No N x N relationship matrix required.
    """

    others = np.arange(K)!=k

    log_other = logsumexp(
        z[:,others],
        axis=1
    )

    conditional = np.zeros_like(z)

    conditional[:,others] = np.exp(
        z[:,others]-log_other[:,None]
    )

    delta = (
        z[:,k][None,:]
        +Ck
        -log_other[None,:]
    )

    pk = expit(delta)
    remain = expit(-delta)

    scores = (
        remain[:,:,None]
        *conditional[None,:,:]
        +h[None,:,:]
    )

    scores[:,:,k] = (
        pk+h[:,k][None,:]
    )

    return scores.argmax(axis=2)


def check_predictions(z,h,C):

    for k,j in [(0,0),(5,3),(19,31)]:

        pred = candidate_predictions(
            z,h,k,C[k,j:j+1]
        )[0]

        zz = z.copy()

        zz[:,k] += C[k,j]

        exact = hr_posterior(
            zz,h
        ).argmax(axis=1)

        assert np.array_equal(
            pred,exact
        ), ("Prediction mismatch",k,j)


# ==========================================
# 6. Exhaustive greedy marginal search
# ==========================================

trace = []


def search(
    base,C,active,h,refs,
    uniform,seed,name
):

    z = base["logits"].copy()

    mask = np.zeros_like(active)

    quota = 1 if uniform else MAX_RANK

    pred = hr_posterior(
        z,h
    ).argmax(axis=1)

    current = bank_scores(
        pred,refs
    )[0]

    stopped = None

    for step in range(REL_BUDGET):

        best = None
        best_value = -np.inf

        evaluated = 0

        # Exhaustive search over every
        # currently feasible addition.

        for k in range(K):

            if mask[k].sum()>=quota:
                continue

            js = np.flatnonzero(
                active[k]&~mask[k]
            )

            if not len(js):
                continue

            preds = candidate_predictions(
                z,h,k,C[k,js]
            )

            scores = bank_scores(
                preds,refs
            )

            i = int(scores.argmax())

            evaluated += len(js)

            if scores[i]>best_value:

                best_value = scores[i]

                best = (
                    k,int(js[i])
                )

        assert best is not None

        gain = best_value-current

        # Preserve the first stopping point.
        # Continue separately to measure the
        # exact-budget solution.

        if gain<=1e-12 and stopped is None:

            stopped = mask.copy()

        k,j = best

        mask[k,j] = True

        z[:,k] += C[k,j]

        # Verify accelerated score.

        pred = hr_posterior(
            z,h
        ).argmax(axis=1)

        exact = bank_scores(
            pred,refs
        )[0]

        assert abs(
            exact-best_value
        )<1e-10

        trace.append({
            "seed":seed,
            "method":name,
            "step":step+1,
            "component":k,
            "direction":j,
            "gain":gain,
            "score":exact,
            "evaluated":evaluated
        })

        current = exact

        print(
            seed,name,
            "step",step+1,
            "gain",round(gain,7),
            "score",round(current,6),
            flush=True
        )

    assert mask.sum()==REL_BUDGET

    if uniform:

        assert (
            mask.sum(axis=1)==1
        ).all()

    if stopped is None:

        stopped = mask.copy()

    return mask,stopped


# ==========================================
# 7. Evaluation
# ==========================================

records = []
allocation = []


def evaluate(
    name,mask,base,C,h,
    train,audit,labels,seed,
    supervised=False
):

    logits = apply_mask(
        base["logits"],C,mask
    )

    raw = prob(logits)

    q = hr_posterior(
        logits,h
    )

    pred = q.argmax(axis=1)

    rank = mask.sum(axis=1)

    met = {
        "seed":seed,
        "method":name,

        "supervised_diagnostic":
            supervised,

        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,raw.argmax(axis=1)
            ),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                labels,pred
            ),

        "train_agreement":
            bank_scores(pred,train)[0],

        "audit_agreement":
            bank_scores(pred,audit)[0],

        "clusters":
            len(np.unique(pred)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "total_rank":rank.sum(),

        "mean_rank":rank.mean(),

        "rank_std":rank.std(),

        "cov_params":
            np.sum(
                DMAX*rank
                -rank*(rank-1)//2
            )
    }

    records.append(met)

    np.savez_compressed(
        OUT/f"{name}_{seed}.npz",
        barcode=ids,
        posterior=q,
        raw_posterior=raw,
        prediction=pred,
        mask=mask,
        rank=rank,
        supervised_diagnostic=supervised
    )

    for k in range(K):

        allocation.append({
            "seed":seed,
            "method":name,
            "component":k,
            "rank":rank[k]
        })

    print(
        "FINAL",seed,name,
        "ARI",round(met["ARI"],5),
        "K",met["clusters"],
        "rank",rank.sum(),
        flush=True
    )


# ==========================================
# 8. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q(
            "RawMulti8",seed
        )

        qh = load_q(
            "Hybrid16",seed
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",
                seed
            ),
            seed
        )

        y = whiten(x,qr)

        dims = baseline_dims(
            seed
        )["CrossBank"]

        base = fit(
            y,qr,dims
        )

        h = fixed_hybrid(
            qh,base["q"]
        )

        C,G,bank,active = (
            build_dictionary(y,base)
        )

        check_predictions(
            base["logits"],h,C
        )

        train,audit = reference_bank(
            seed,h
        )

        models = {
            "MeanOnly":(
                np.zeros_like(active),
                False
            )
        }

        # ----------------------------------
        # A. E44 frozen controls
        # ----------------------------------

        for name in [
            "GenUniform",
            "HardRelation_Uniform",
            "HardRelation_Dynamic",
            "HardRelation_AtMost"
        ]:

            with np.load(
                E44/f"{name}_{seed}.npz"
            ) as f:

                assert np.array_equal(
                    f["barcode"].astype(str),
                    ids
                )

                mask = f["mask"].astype(bool)

            models["E44_"+name] = (
                mask,False
            )

        # ----------------------------------
        # B. Label-free exhaustive search
        # ----------------------------------

        for name,uniform in [
            ("RefUniform",True),
            ("RefDynamic",False)
        ]:

            full,stopped = search(
                base,C,active,h,train,
                uniform,seed,name
            )

            models[name] = (full,False)

            models[name+"_AtMost"] = (
                stopped,False
            )

        # ----------------------------------
        # C. Oracle capacity diagnostic
        # ----------------------------------
        # Reference-based selections are
        # completed before reading labels.

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()

        assert len(
            np.unique(labels)
        )==K

        oracle = labels[None,:]

        # Verify ARI implementation.

        p0 = hr_posterior(
            base["logits"],h
        ).argmax(axis=1)

        assert abs(
            bank_scores(p0,oracle)[0]
            -adjusted_rand_score(
                labels,p0
            )
        )<1e-10

        for name,uniform in [
            ("OracleUniform",True),
            ("OracleDynamic",False)
        ]:

            full,stopped = search(
                base,C,active,h,oracle,
                uniform,seed,name
            )

            models[name] = (full,True)

            models[name+"_AtMost"] = (
                stopped,True
            )

        # ----------------------------------
        # D. Common evaluation
        # ----------------------------------

        for name,(mask,supervised) in (
            models.items()
        ):

            evaluate(
                name,mask,
                base,C,h,
                train,audit,labels,
                seed,supervised
            )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(trace).to_csv(
            OUT/"search_trace.csv",
            index=False
        )

        pd.DataFrame(allocation).to_csv(
            OUT/"allocation.csv",
            index=False
        )


# ==========================================
# 9. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["method","supervised_diagnostic"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    train_agreement=(
        "train_agreement","mean"
    ),
    audit_agreement=(
        "audit_agreement","mean"
    ),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    total_rank=("total_rank","mean"),
    rank_std=("rank_std","mean"),
    cov_params=("cov_params","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E45 UNSUPERVISED =====")

print(
    summary[
        ~summary.supervised_diagnostic
    ].sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

print("\n===== E45 ORACLE DIAGNOSTIC ONLY =====")

print(
    summary[
        summary.supervised_diagnostic
    ].sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

p = df.pivot(
    index="seed",
    columns="method",
    values="ARI"
)

gaps = pd.DataFrame({

    "OracleHeterogeneityGain":
        p.OracleDynamic
        -p.OracleUniform,

    "OracleAtMostGain":
        p.OracleDynamic_AtMost
        -p.OracleDynamic,

    "ReferenceSelectionGap":
        p.OracleDynamic
        -p.RefDynamic,

    "ReferenceHeterogeneityGain":
        p.RefDynamic
        -p.RefUniform,

    "ExhaustiveSearchGain":
        p.RefDynamic
        -p.E44_HardRelation_Dynamic
})

print("\n===== E45 CAPACITY GAPS =====")

print(gaps.round(5).to_string())

print("\nMEAN")

print(
    gaps.mean().round(5)
    .to_string()
)

gaps.to_csv(
    OUT/"capacity_gaps.csv"
)

print("\nFinished:",OUT)

