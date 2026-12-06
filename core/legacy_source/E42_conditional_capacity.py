import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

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
RANKS = [1, 2]
SEEDS = [42, 123, 2026]

N_REF = 16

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

OUT = Path("results/E42_conditional_capacity") / (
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
assert len(set(ids)) == N

# ==========================================
# 2. Reuse exact previous models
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

import_functions(
    "scripts/E41_covariance_rank.py",
    ["covariance_bank"]
)

base_fit = fit

# ==========================================
# 3. Fresh reference expert bank
# ==========================================

def fresh_reference(y,qr,base,seed):

    dims = load_dims("Dynamic",seed)

    seen = {tuple(dims)}

    # Exclude previous candidate/reference
    # allocations used in E36 and E37.

    for arm in ["Random","Matched"]:

        for j in range(16):

            d = load_dims(
                f"{arm}{j:02d}",
                seed
            )

            seen.add(tuple(d))

    rng = np.random.default_rng(
        seed+420000
    )

    qs = []
    ds = []

    for attempt in range(10000):

        d = rng.permutation(dims)

        key = tuple(d)

        if key in seen:
            continue

        seen.add(key)

        result = base_fit(
            y,qr,d
        )

        q = align(
            base["q"],
            result["q"]
        )

        qs.append(q)
        ds.append(d)

        if len(qs)==N_REF:
            break

    assert len(qs)==N_REF

    qs = np.stack(qs)

    # Two disjoint allocation banks.
    # Not independent biological samples.

    train = qs[:8].mean(axis=0)
    audit = qs[8:].mean(axis=0)

    np.savez_compressed(
        OUT/f"reference_bank_{seed}.npz",
        barcode=ids,
        posteriors=qs,
        dimensions=np.stack(ds),
        train_reference=train,
        audit_reference=audit
    )

    return train,audit


# ==========================================
# 4. Frozen covariance direction dictionary
# ==========================================

def build_dictionary(y,base):

    residuals = [
        y-base["W"][k]
        for k in range(K)
    ]

    bank = covariance_bank(
        residuals,
        base["q"],
        side="Both"
    )

    # C[k,j,i] is the exact logit
    # correction on spot i from direction j
    # of component k.

    C = np.empty(
        (K,DMAX,N),
        dtype=np.float64
    )

    G = np.empty(
        (K,DMAX),
        dtype=np.float64
    )

    active = np.zeros(
        (K,DMAX),
        dtype=bool
    )

    for k,b in enumerate(bank):

        Z = residuals[k]@b["U"]
        v = b["v"]

        correction = (
            .5*Z**2*(1.-1./v)[None,:]
            -.5*np.log(v)[None,:]
        )

        C[k] = correction.T
        G[k] = b["gain"]

        active[k] = (
            np.abs(v-1.)>1e-8
        )

    assert np.isfinite(C).all()

    return C,G,bank,active


# ==========================================
# 5. Posterior utilities
# ==========================================

def logprob(logits):

    return logits-logsumexp(
        logits,
        axis=1,
        keepdims=True
    )


def prob(logits):

    return np.exp(
        logprob(logits)
    )


def cross_entropy(target,logits):

    return -np.mean(
        np.sum(
            target*logprob(logits),
            axis=1
        )
    )


def apply_mask(base_logits,C,mask):

    logits = base_logits.copy()

    for k in range(K):

        if mask[k].any():

            logits[:,k] += (
                C[k,mask[k]].sum(axis=0)
            )

    return logits


# ==========================================
# 6. Exact conditional marginal gains
# ==========================================

def conditional_scores(
    logits,C,target,mask,quota,active
):

    scores = np.full(
        (K,DMAX),
        -np.inf
    )

    old_lse = logsumexp(
        logits,axis=1
    )

    for k in range(K):

        if mask[k].sum()>=quota[k]:
            continue

        eligible = (
            ~mask[k] & active[k]
        )

        if not eligible.any():
            continue

        others = logsumexp(
            np.delete(
                logits,k,axis=1
            ),
            axis=1
        )

        c = C[k,eligible]

        # Exact change in log normalizer.
        # Stable even for extreme logits.

        new_lse = np.logaddexp(
            others[None,:],
            logits[:,k][None,:]+c
        )

        correction = (
            new_lse-old_lse[None,:]
        )

        values = np.mean(
            target[:,k][None,:]*c
            - correction,
            axis=1
        )

        scores[k,eligible] = values

    return scores


# ==========================================
# 7. Generative allocation controls
# ==========================================

def generative_mask(
    G,avg,active,dynamic=False
):

    mask = np.zeros(
        (K,DMAX),
        dtype=bool
    )

    if not dynamic:

        for k in range(K):

            order = np.argsort(
                -G[k],kind="stable"
            )

            order = order[
                active[k,order]
            ]

            assert len(order)>=avg

            mask[k,order[:avg]] = True

    else:

        remaining = K*avg

        order = np.argsort(
            -G.ravel(),
            kind="stable"
        )

        for index in order:

            k,j = divmod(
                int(index),DMAX
            )

            if mask[k].sum()>=MAX_RANK:
                continue

            if not active[k,j]:
                continue

            mask[k,j] = True
            remaining -= 1

            if remaining==0:
                break

        assert remaining==0

    assert mask.sum()==K*avg

    return mask


# ==========================================
# 8. Conditional capacity loop
# ==========================================

loop_records = []


def select_directions(
    base_logits,C,target,active,
    budget,quota,at_most,
    seed,name,avg
):

    logits = base_logits.copy()

    mask = np.zeros(
        (K,DMAX),
        dtype=bool
    )

    ce = cross_entropy(
        target,logits
    )

    for step in range(budget):

        score = conditional_scores(
            logits,C,target,
            mask,quota,active
        )

        index = int(
            np.argmax(score)
        )

        k,j = divmod(
            index,DMAX
        )

        gain = score[k,j]

        if not np.isfinite(gain):

            if at_most:
                break

            raise RuntimeError(
                "Insufficient eligible directions"
            )

        if at_most and gain<=1e-10:
            break

        mask[k,j] = True

        logits[:,k] += C[k,j]

        ce_new = cross_entropy(
            target,logits
        )

        # Verify the exact marginal theorem.

        assert abs(
            (ce-ce_new)-gain
        )<1e-8

        ce = ce_new

        loop_records.append({
            "seed":seed,
            "method":name,
            "budget":avg,
            "step":step+1,
            "component":k,
            "direction":j,
            "conditional_gain":gain,
            "reference_CE":ce
        })

    if not at_most:

        assert mask.sum()==budget

    assert mask.sum()<=budget

    assert (
        mask.sum(axis=1)<=quota
    ).all()

    return mask,logits


# ==========================================
# 9. Evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
allocation_records = []
direction_records = []


def evaluate(
    name,logits,mask,base,qh,
    target,audit,seed,avg,bank
):

    q = prob(logits)

    hr = vote(qh,q)

    pred = hr.argmax(axis=1)

    # Keep the original alignment fixed
    # as an additional control.

    rows,cols = linear_sum_assignment(
        -(qh.T@base["q"])
    )

    aligned = np.zeros_like(q)
    aligned[:,rows] = q[:,cols]

    fixed = (
        (qh+aligned)/2
    ).argmax(axis=1)

    rank = mask.sum(axis=1)

    params = np.sum(
        DMAX*rank-rank*(rank-1)//2
    )

    row = {
        "method":name,
        "seed":seed,
        "budget":avg,

        "ARI":
            adjusted_rand_score(labels,pred),

        "RawARI":
            adjusted_rand_score(
                labels,q.argmax(axis=1)
            ),

        "FixedAlignARI":
            adjusted_rand_score(labels,fixed),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                labels,pred
            ),

        "clusters":
            len(np.unique(pred)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "actual_rank":rank.mean(),

        "rank_std":rank.std(),

        "spot_rank":
            (q@rank).mean(),

        "cov_params":params,

        "LL_gain":
            np.mean(
                logsumexp(logits,axis=1)
                -logsumexp(
                    base["logits"],axis=1
                )
            ),

        "train_reference_gain":
            cross_entropy(
                target,base["logits"]
            )
            -cross_entropy(target,logits),

        "audit_reference_gain":
            cross_entropy(
                audit,base["logits"]
            )
            -cross_entropy(audit,logits)
    }

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_R{avg}_{seed}.npz",
        barcode=ids,
        posterior=hr,
        raw_posterior=q,
        prediction=pred,
        covariance_rank=rank,
        mask=mask,
        logits=logits
    )

    for k in range(K):

        for j in np.flatnonzero(
            mask[k]
        ):

            allocation_records.append({
                "seed":seed,
                "method":name,
                "budget":avg,
                "component":k,
                "direction":j,
                "variance":bank[k]["v"][j],
                "generative_gain":
                    bank[k]["gain"][j]
            })

    print(
        seed,name,
        "R",avg,
        "ARI",round(row["ARI"],5),
        "RawARI",round(row["RawARI"],5),
        "rank",round(rank.mean(),3),
        "ref",
        round(row["train_reference_gain"],5),
        "audit",
        round(row["audit_reference_gain"],5),
        "K",row["clusters"],
        flush=True
    )


# ==========================================
# 10. All individual direction audit
# ==========================================

def audit_directions(
    C,G,active,base,qh,
    target,audit,bank,seed
):

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    quota = np.full(
        K,MAX_RANK
    )

    train_scores = conditional_scores(
        base["logits"],C,target,
        mask,quota,active
    )

    audit_scores = conditional_scores(
        base["logits"],C,audit,
        mask,quota,active
    )

    rows,cols = linear_sum_assignment(
        -(qh.T@base["q"])
    )

    q0 = base["q"]

    aligned = np.zeros_like(q0)
    aligned[:,rows] = q0[:,cols]

    p0 = (
        (qh+aligned)/2
    ).argmax(axis=1)

    baseline_ari = (
        adjusted_rand_score(labels,p0)
    )

    baseline_raw = adjusted_rand_score(
        labels,q0.argmax(axis=1)
    )

    for k in range(K):

        for j in range(DMAX):

            if not active[k,j]:
                continue

            logits = base["logits"].copy()

            logits[:,k] += C[k,j]

            q = prob(logits)

            a = np.zeros_like(q)

            a[:,rows] = q[:,cols]

            pred = (
                (qh+a)/2
            ).argmax(axis=1)

            direction_records.append({
                "seed":seed,
                "component":k,
                "direction":j,

                "variance":
                    bank[k]["v"][j],

                "generative_gain":
                    G[k,j]/N,

                "conditional_gain":
                    train_scores[k,j],

                "audit_gain":
                    audit_scores[k,j],

                # Diagnostic only.
                # Never used in selection.

                "delta_ARI":
                    adjusted_rand_score(
                        labels,pred
                    )-baseline_ari,

                "delta_RawARI":
                    adjusted_rand_score(
                        labels,q.argmax(axis=1)
                    )-baseline_raw
            })


# ==========================================
# 11. Main experiment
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
                "OldRNA64_multiscale",seed
            ),
            seed
        )

        y = whiten(x,qr)

        dims = baseline_dims(
            seed
        )["CrossBank"]

        base = base_fit(
            y,qr,dims
        )

        # Fresh reference experts.

        target,audit = fresh_reference(
            y,qr,base,seed
        )

        C,G,bank,active = (
            build_dictionary(y,base)
        )

        zero = np.zeros(
            (K,DMAX),dtype=bool
        )

        evaluate(
            "MeanOnly",
            base["logits"],
            zero,
            base,qh,target,audit,
            seed,0,bank
        )

        audit_directions(
            C,G,active,base,qh,
            target,audit,bank,seed
        )

        for avg in RANKS:

            budget = K*avg

            uniform = np.full(
                K,avg,dtype=int
            )

            maximum = np.full(
                K,MAX_RANK,dtype=int
            )

            # A. One-step likelihood controls.

            for name,dynamic in [
                ("GenUniform",False),
                ("GenDynamic",True)
            ]:

                mask = generative_mask(
                    G,avg,active,dynamic
                )

                logits = apply_mask(
                    base["logits"],C,mask
                )

                evaluate(
                    name,logits,mask,
                    base,qh,target,audit,
                    seed,avg,bank
                )

            # B. Conditional utility.

            configs = [
                (
                    "RefUniform",
                    uniform,False
                ),
                (
                    "RefDynamic",
                    maximum,False
                ),
                (
                    "RefAtMost",
                    maximum,True
                )
            ]

            learned = None

            for name,quota,at_most in configs:

                mask,logits = select_directions(
                    base["logits"],
                    C,target,active,
                    budget,quota,at_most,
                    seed,name,avg
                )

                evaluate(
                    name,logits,mask,
                    base,qh,target,audit,
                    seed,avg,bank
                )

                if name=="RefDynamic":

                    learned = mask.sum(
                        axis=1
                    )

                    print(
                        "Conditional ranks:",
                        learned.tolist()
                    )

            # C. Matched rank distribution.
            # Only allocation identity changes.

            for rep in range(2):

                rng = np.random.default_rng(
                    seed+421000+rep
                )

                d = rng.permutation(
                    learned
                )

                name = f"RefShuffle{rep}"

                mask,logits = select_directions(
                    base["logits"],
                    C,target,active,
                    budget,d,False,
                    seed,name,avg
                )

                evaluate(
                    name,logits,mask,
                    base,qh,target,audit,
                    seed,avg,bank
                )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",index=False
        )

        pd.DataFrame(
            allocation_records
        ).to_csv(
            OUT/"allocation.csv",
            index=False
        )

        pd.DataFrame(
            direction_records
        ).to_csv(
            OUT/"direction_audit.csv",
            index=False
        )

        pd.DataFrame(
            loop_records
        ).to_csv(
            OUT/"loop_trace.csv",
            index=False
        )


# ==========================================
# 12. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["method","budget"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    FixedAlignARI=("FixedAlignARI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    actual_rank=("actual_rank","mean"),
    rank_std=("rank_std","mean"),
    spot_rank=("spot_rank","mean"),
    cov_params=("cov_params","mean"),
    LL_gain=("LL_gain","mean"),
    reference_gain=(
        "train_reference_gain","mean"
    ),
    audit_gain=(
        "audit_reference_gain","mean"
    ),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E42 CONDITIONAL CAPACITY =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

print("\n===== E42 PAIRED ARI =====")

print(
    df.pivot(
        index=["seed","budget"],
        columns="method",
        values="ARI"
    ).round(5).to_string()
)

# Individual direction utility audit.

directions = pd.DataFrame(
    direction_records
)

correlations = []

for seed,g in directions.groupby("seed"):

    row = {"seed":seed}

    for col in [
        "generative_gain",
        "conditional_gain",
        "audit_gain"
    ]:

        row[col+"_rho_ARI"] = (
            spearmanr(
                g[col],g.delta_ARI
            ).statistic
        )

        row[col+"_rho_RawARI"] = (
            spearmanr(
                g[col],g.delta_RawARI
            ).statistic
        )

    row["train_audit_rho"] = (
        spearmanr(
            g.conditional_gain,
            g.audit_gain
        ).statistic
    )

    correlations.append(row)

corr = pd.DataFrame(correlations)

corr.to_csv(
    OUT/"direction_correlations.csv",
    index=False
)

print("\n===== E42 DIRECTION UTILITY =====")

print(
    corr.round(5).to_string(index=False)
)

print("\nFinished:",OUT)

