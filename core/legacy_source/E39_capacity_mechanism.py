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

SEEDS = [42,123,2026]
BUDGETS = [8,12]

# Fixed before inspecting E39 scores.
SUPPORT_REPEATS = 4
MATCH_TOL = .25

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E39_capacity_mechanism") / (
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
# 2. Reuse exact E33 preprocessing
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
            ast.Module(body=nodes,type_ignores=[]),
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

# ==========================================
# 3. Read previous capacity experts
# ==========================================

def load_expert(name,avg,seed):

    path = E36 / f"{name}_B{avg}_{seed}.npz"

    with np.load(path,allow_pickle=True) as f:

        q = reorder(
            f["raw_posterior"],
            f["barcode"]
        )

        dims = f["dimensions"].astype(int)

    assert q.shape == (N,K)
    assert dims.sum() == K*avg
    assert (dims>=4).all()

    return q,dims


# ==========================================
# 4. Support selection
# ==========================================

def best_support(y,q,dims):

    nk = q.sum(axis=0)

    assert (nk>0).all()

    S = q.T@y

    gain = .5*S*S/nk[:,None]

    order = np.argsort(
        -gain,axis=1,kind="stable"
    )

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    for k,d in enumerate(dims):

        mask[k,order[k,:d]] = True

    return mask


def random_support(dims,seed):

    rng = np.random.default_rng(seed)

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    for k,d in enumerate(dims):

        idx = rng.choice(
            DMAX,d,replace=False
        )

        mask[k,idx] = True

    return mask


# ==========================================
# 5. Same EM, different support rules
# ==========================================

def fit(y,q0,dims,mode,seed):

    q = q0.copy()

    initial = best_support(
        y,q0,dims
    )

    if mode=="Prefix":

        static = (
            np.arange(DMAX)[None,:]
            < dims[:,None]
        )

    elif mode=="Frozen":

        static = initial.copy()

    elif mode=="RandomSupport":

        static = random_support(
            dims,seed
        )

    elif mode=="Adaptive":

        static = None

    else:

        raise ValueError(mode)

    history = []
    trajectory = {}

    for t in range(1,STEPS+1):

        nk = q.sum(axis=0)

        assert (nk>0).all()

        if static is None:

            mask = best_support(
                y,q,dims
            )

        else:

            mask = static

        assert np.array_equal(
            mask.sum(axis=1),dims
        )

        mu = (q.T@y)/nk[:,None]

        W = mu*mask

        pi = nk/nk.sum()

        logits = (
            y@W.T
            - .5*(W*W).sum(axis=1)[None,:]
            + np.log(pi)[None,:]
        )

        lse = logsumexp(
            logits,axis=1
        )

        qnew = np.exp(
            logits-lse[:,None]
        )

        objective = lse.mean()

        if history:

            assert objective >= (
                history[-1]-1e-7
            ), (
                mode,
                history[-1],
                objective
            )

        history.append(objective)

        residual = np.mean(
            np.abs(qnew-q)
        )

        q = qnew

        if t in [1,4,8,16,32,64]:

            trajectory[t] = q.copy()

    # Centered discriminant matrix.
    # Softmax is invariant to a common row.

    Wc = W-W.mean(
        axis=0,keepdims=True
    )

    singular = np.linalg.svd(
        Wc,compute_uv=False
    )

    energy = singular**2

    total_energy = energy.sum()

    if total_energy>0:

        prob = energy/total_energy

        positive = prob>0

        effective_rank = np.exp(
            -np.sum(
                prob[positive]
                * np.log(prob[positive])
            )
        )

        rank95 = (
            np.searchsorted(
                np.cumsum(prob),.95
            )+1
        )

    else:

        effective_rank = 0.
        rank95 = 0

    union = (
        mask|initial
    ).sum(axis=1)

    jaccard = np.mean(
        (mask&initial).sum(axis=1)
        /np.maximum(union,1)
    )

    return {
        "q":q,
        "mask":mask.copy(),
        "W":W.copy(),
        "objective":history[-1],
        "history":np.asarray(history),
        "trajectory":trajectory,
        "rank":np.linalg.matrix_rank(Wc),
        "rank95":rank95,
        "effective_rank":effective_rank,
        "support_jaccard":jaccard,
        "residual":residual
    }


# ==========================================
# 6. Evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
loops = []
region_records = []


def evaluate(
    group,name,q,dims,q0,qh,
    seed,avg,
    arm="",rep=-1,result=None
):

    p = vote(qh,q)

    pred = p.argmax(axis=1)
    rawpred = q.argmax(axis=1)

    row = {
        "group":group,
        "method":name,
        "arm":arm,
        "rep":rep,
        "seed":seed,
        "budget":avg,

        "region_dim":dims.mean(),

        "initial_spot_dim":
            (q0@dims).mean(),

        "final_spot_dim":
            (q@dims).mean(),

        "dim_std":dims.std(),

        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "Raw_ARI":
            adjusted_rand_score(
                labels,rawpred
            ),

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

        "initial_agreement":
            adjusted_rand_score(
                q0.argmax(axis=1),
                rawpred
            )
    }

    if result is not None:

        for key in [
            "objective","rank","rank95",
            "effective_rank","support_jaccard",
            "residual"
        ]:

            row[key] = result[key]

        np.savez_compressed(
            OUT/
            f"{group}_{name}_{seed}_{avg}.npz",
            barcode=ids,
            raw_posterior=q,
            posterior=p,
            dimensions=dims,
            mask=result["mask"],
            discriminant=result["W"],
            objective_trace=result["history"]
        )

        # All checkpoint evaluation:
        # never used for stopping.

        for t,qt in (
            result["trajectory"].items()
        ):

            pt = vote(qh,qt)

            loops.append({
                "method":name,
                "arm":arm,
                "rep":rep,
                "seed":seed,
                "budget":avg,
                "iteration":t,

                "ARI":
                    adjusted_rand_score(
                        labels,
                        pt.argmax(axis=1)
                    ),

                "spot_dim":
                    (qt@dims).mean()
            })

    nk0 = q0.sum(axis=0)
    nk1 = q.sum(axis=0)

    for k in range(K):

        region_records.append({
            "group":group,
            "method":name,
            "arm":arm,
            "rep":rep,
            "seed":seed,
            "budget":avg,
            "component":k,
            "dimension":dims[k],
            "initial_mass":nk0[k],
            "final_mass":nk1[k],
            "hard_size":
                int((rawpred==k).sum())
        })

    records.append(row)

    print(
        seed,group,name,
        "B",avg,
        "ARI",round(row["ARI"],5),
        "spot_dim",
        round(row["final_spot_dim"],3),
        "K",row["clusters"],
        flush=True
    )

    return row


# ==========================================
# 7. Main experiment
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

        # ----------------------------------
        # A. Uniform capacity response curve
        # ----------------------------------

        for d in [
            4,6,8,9,10,11,12,13,14,
            15,16,17,18,20,24,32
        ]:

            dims = np.full(
                K,d,dtype=int
            )

            result = fit(
                y,qr,dims,
                "Adaptive",seed
            )

            evaluate(
                "Uniform",
                f"Uniform{d}",
                result["q"],
                dims,qr,qh,
                seed,d,
                result=result
            )

        for avg in BUDGETS:

            # ------------------------------
            # B. Reuse all existing experts
            # ------------------------------

            for name in [
                "Dynamic",
                "Frozen",
                "Fixed",
                "Balanced0.0",
                "Balanced0.5",
                "Balanced1.0"
            ]:

                q,dims = load_expert(
                    name,avg,seed
                )

                evaluate(
                    "Existing",
                    name,q,dims,
                    qr,qh,seed,avg
                )

            for arm in [
                "Random","Matched"
            ]:

                for rep in range(16):

                    name = f"{arm}{rep:02d}"

                    q,dims = load_expert(
                        name,avg,seed
                    )

                    evaluate(
                        "Existing",
                        name,q,dims,
                        qr,qh,seed,avg,
                        arm,rep
                    )

                    # Predetermined paired
                    # support interventions.

                    if rep>=SUPPORT_REPEATS:

                        continue

                    for mode in [
                        "Adaptive",
                        "Prefix",
                        "Frozen",
                        "RandomSupport"
                    ]:

                        result = fit(
                            y,qr,dims,
                            mode,
                            seed+39000+rep
                        )

                        if mode=="Adaptive":

                            # Verify replay
                            # against E36.

                            replay_ari = (
                                adjusted_rand_score(
                                    q.argmax(axis=1),
                                    result["q"]
                                    .argmax(axis=1)
                                )
                            )

                            assert replay_ari>.999, (
                                "Replay mismatch",
                                name,seed,avg,
                                replay_ari
                            )

                        evaluate(
                            "Support",
                            name+"_"+mode,
                            result["q"],
                            dims,qr,qh,
                            seed,avg,
                            arm,rep,result
                        )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(loops).to_csv(
            OUT/"loop_trajectory.csv",
            index=False
        )

        pd.DataFrame(region_records).to_csv(
            OUT/"region_capacity.csv",
            index=False
        )

# ==========================================
# 8. Matched-capacity analysis
# ==========================================

df = pd.DataFrame(records)

uniform = df[
    df.group=="Uniform"
].copy()

existing = df[
    df.group=="Existing"
].copy()

support = df[
    df.group=="Support"
].copy()

matches = []

for _,row in existing.iterrows():

    u = uniform[
        uniform.seed==row.seed
    ].sort_values("region_dim")

    cost = row.final_spot_dim

    nearest = u.iloc[
        np.argmin(
            np.abs(
                u.region_dim.to_numpy()-cost
            )
        )
    ]

    lower = u[
        u.region_dim<=cost
    ]

    upper = u[
        u.region_dim>=cost
    ]

    gap = abs(
        nearest.region_dim-cost
    )

    rec = {
        "seed":row.seed,
        "budget":row.budget,
        "method":row.method,
        "arm":row.arm,
        "ARI":row.ARI,
        "spot_dim":cost,
        "matched_uniform":
            nearest.region_dim,
        "capacity_gap":gap,
        "matched":
            gap<=MATCH_TOL,
        "gain_nearest":
            row.ARI-nearest.ARI
    }

    if len(lower) and len(upper):

        lo = lower.iloc[-1]
        hi = upper.iloc[0]

        rec["gain_lower"] = (
            row.ARI-lo.ARI
        )

        rec["gain_upper"] = (
            row.ARI-hi.ARI
        )

        rec["beats_both"] = (
            row.ARI>max(lo.ARI,hi.ARI)
        )

    matches.append(rec)

matched = pd.DataFrame(matches)

matched.to_csv(
    OUT/"matched_capacity.csv",
    index=False
)

# ==========================================
# 9. Paired support comparisons
# ==========================================

support["mode"] = (
    support.method.str.split("_").str[-1]
)

paired = support.pivot(
    index=[
        "seed","budget","arm","rep"
    ],
    columns="mode",
    values="ARI"
)

paired["CoordinateGain"] = (
    paired.Adaptive-paired.Prefix
)

paired["LoopGain"] = (
    paired.Adaptive-paired.Frozen
)

paired["SignalGain"] = (
    paired.Adaptive-paired.RandomSupport
)

paired.to_csv(
    OUT/"paired_support.csv"
)

# ==========================================
# 10. Summary
# ==========================================

print("\n===== E39 UNIFORM CAPACITY =====")

print(
    uniform.groupby("region_dim").agg(
        ARI=("ARI","mean"),
        ARI_std=("ARI","std"),
        NMI=("NMI","mean"),
        rank=("rank","mean"),
        rank95=("rank95","mean"),
        effective_rank=(
            "effective_rank","mean"
        ),
        clusters=("clusters","min"),
        min_size=("min_size","min")
    ).round(5).to_string()
)

print("\n===== E39 SUPPORT FACTORIAL =====")

print(
    support.groupby(
        ["budget","mode"]
    ).agg(
        ARI=("ARI","mean"),
        NMI=("NMI","mean"),
        spot_dim=(
            "final_spot_dim","mean"
        ),
        rank95=("rank95","mean"),
        effective_rank=(
            "effective_rank","mean"
        ),
        support_jaccard=(
            "support_jaccard","mean"
        ),
        clusters=("clusters","min")
    ).round(5).to_string()
)

print("\n===== E39 PAIRED GAINS =====")

print(
    paired.groupby("budget")
    .mean().round(5).to_string()
)

print("\n===== E39 CAPACITY MATCH =====")

print(
    matched[
        matched.arm.isin(
            ["Random","Matched"]
        )
    ].groupby(
        ["budget","arm"]
    ).agg(
        ARI=("ARI","mean"),
        gain_nearest=(
            "gain_nearest","mean"
        ),
        gain_lower=("gain_lower","mean"),
        gain_upper=("gain_upper","mean"),
        beats_both=("beats_both","mean"),
        matched_fraction=("matched","mean"),
        capacity_gap=("capacity_gap","mean")
    ).round(5).to_string()
)

print("\n===== STRICT MATCH SUBSET =====")

print(
    matched[
        matched.matched
        & matched.arm.isin(
            ["Random","Matched"]
        )
    ].groupby(
        ["budget","arm"]
    ).agg(
        gain=("gain_nearest","mean"),
        runs=("ARI","size")
    ).round(5).to_string()
)

print("\nFinished:",OUT)

