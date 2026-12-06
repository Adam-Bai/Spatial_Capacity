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

# ========================================
# 1. Configuration
# ========================================

K = 20
DMAX = 32
REG = 1e-3
STEPS = 64

CHECKPOINTS = [64]
SEEDS = [42,123,2026]
BUDGETS = [8,12]

REPEATS = 16
POOL_SIZE = 4096

E35 = Path(
    "results/E35_subspace/20261127_211457"
)

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E36_capacity_ensemble") / (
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

# ========================================
# 2. Reuse E35 exactly
# ========================================

def import_functions(path,names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        node for node in tree.body
        if isinstance(node,ast.FunctionDef)
        and node.name in names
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

import_functions(
    "scripts/E34_loop_dimension.py",
    ["allocate"]
)

import_functions(
    "scripts/E35_subspace.py",
    ["free_mask","prefix_mask","run"]
)

# ========================================
# 3. Exact capacity reassignment
# ========================================

def assignment_gain(y,q,dims,beta):

    nk = np.maximum(
        q.sum(axis=0),1e-12
    )

    mu = (q.T@y)/nk[:,None]

    gain = (
        .5
        * nk[:,None]**(1-beta)
        * mu**2
    )

    sorted_gain = np.sort(
        gain,axis=1
    )[:,::-1]

    cumulative = np.column_stack([
        np.zeros(K),
        np.cumsum(sorted_gain,axis=1)
    ])

    value = cumulative[:,dims]

    rows,cols = linear_sum_assignment(
        -value
    )

    out = np.empty(K,dtype=int)

    out[rows] = dims[cols]

    assert np.array_equal(
        np.sort(out),np.sort(dims)
    )

    return out


# ========================================
# 4. Random capacity bank
# ========================================

def permutation_pool(dims,seed):

    rng = np.random.default_rng(seed)

    bank = []
    seen = {tuple(dims)}

    for _ in range(POOL_SIZE*2):

        d = rng.permutation(dims)

        key = tuple(d)

        if key in seen:
            continue

        seen.add(key)
        bank.append(d)

        if len(bank) >= POOL_SIZE:
            break

    assert len(bank)>=REPEATS*2

    return np.stack(bank)


def capacity_cost(q,dims):

    return float(
        (q@dims).mean()
    )


# ========================================
# 5. Fixed capacity recurrent experts
# ========================================

def fit_expert(y,qr,avg,dims):

    snapshots,history = run(
        y,
        qr,
        qr,
        avg,
        kind="free",
        lam=0.,
        fixed_dims=dims
    )

    result = snapshots[STEPS]

    assert result["dims"].sum() == K*avg

    return result


# ========================================
# 6. Posterior ensemble
# ========================================

def ensemble(qs,anchor):

    aligned = [
        align(anchor,q)
        for q in qs
    ]

    return np.mean(aligned,axis=0)


def medoid(qs):

    preds = [
        q.argmax(axis=1)
        for q in qs
    ]

    scores = np.eye(len(qs))

    for i in range(len(qs)):
        for j in range(i):

            v = adjusted_rand_score(
                preds[i],preds[j]
            )

            scores[i,j] = v
            scores[j,i] = v

    # No reference pathology labels used.

    i = int(
        scores.mean(axis=1).argmax()
    )

    return qs[i]


# ========================================
# 7. Evaluation only
# ========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
allocations = []


def evaluate(name,q,seed,avg,
             result=None,q0=None):

    pred = q.argmax(axis=1)

    row = {

        "method":name,
        "seed":seed,
        "budget":avg,

        "ARI":adjusted_rand_score(
            labels,pred
        ),

        "NMI":normalized_mutual_info_score(
            labels,pred
        ),

        "AMI":adjusted_mutual_info_score(
            labels,pred
        ),

        "clusters":len(np.unique(pred)),

        "min_size":np.bincount(
            pred,minlength=K
        ).min()
    }

    saved = {
        "barcode":ids,
        "posterior":q,
        "prediction":pred
    }

    if result is not None:

        dims = result["dims"]

        raw = result["posterior"]

        row.update({

            "initial_spot_dim":
                capacity_cost(q0,dims),

            "final_spot_dim":
                capacity_cost(raw,dims),

            "objective":
                result["objective"],

            "dim_std":dims.std()
        })

        saved["dimensions"] = dims
        saved["raw_posterior"] = raw

        for k in range(K):

            allocations.append({
                "method":name,
                "seed":seed,
                "budget":avg,
                "component":k,
                "dimension":dims[k],
                "initial_mass":q0[:,k].sum(),
                "final_mass":raw[:,k].sum()
            })

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_B{avg}_{seed}.npz",
        **saved
    )

    print(
        seed,name,"B",avg,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        "K",row["clusters"],
        flush=True
    )


# ========================================
# 8. Main experiment
# ========================================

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

        for avg in BUDGETS:

            print(
                "\n===== SEED",seed,
                "BUDGET",avg,"=====",
                flush=True
            )

            evaluate(
                "OriginalHR",
                vote(qh,qr),
                seed,avg
            )

            # Original learned capacity multiset.

            path = E35 / (
                f"FreeDynamic_B{avg}_{seed}.npz"
            )

            with np.load(
                path,allow_pickle=True
            ) as f:

                dims = f["dimensions"].astype(int)

            assert len(dims)==K
            assert dims.sum()==K*avg

            # -----------------------------
            # A. E35 reference
            # -----------------------------

            snapshots,_ = run(
                y,qr,qr,avg,
                kind="free",
                lam=0.
            )

            dynamic = snapshots[STEPS]

            evaluate(
                "Dynamic",
                vote(qh,dynamic["posterior"]),
                seed,avg,dynamic,qr
            )

            fixed = fit_expert(
                y,qr,avg,
                np.full(K,avg)
            )

            evaluate(
                "Fixed",
                vote(qh,fixed["posterior"]),
                seed,avg,fixed,qr
            )

            frozen = fit_expert(
                y,qr,avg,dims
            )

            evaluate(
                "Frozen",
                vote(qh,frozen["posterior"]),
                seed,avg,frozen,qr
            )

            # -----------------------------
            # B. Balanced reassignment
            # -----------------------------

            balanced_qs = []

            for beta in [0.,.5,1.]:

                d = assignment_gain(
                    y,qr,dims,beta
                )

                result = fit_expert(
                    y,qr,avg,d
                )

                p = result["posterior"]

                balanced_qs.append(p)

                evaluate(
                    f"Balanced{beta}",
                    vote(qh,p),
                    seed,avg,result,qr
                )

            # -----------------------------
            # C. Random capacity experts
            # -----------------------------

            pool = permutation_pool(
                dims,
                seed+36000+avg
            )

            mass = qr.mean(axis=0)

            costs = pool@mass

            target = mass@dims

            # Random, not selected by ARI.

            random_dims = pool[:REPEATS]

            # Approximate matching of
            # initial spot-weighted capacity.

            nearest = np.argsort(
                np.abs(costs-target)
            )[:REPEATS]

            matched_dims = pool[nearest]

            print(
                "Initial capacity target:",
                round(target,4)
            )

            print(
                "Matched capacity gap:",
                np.round(
                    np.abs(
                        costs[nearest]-target
                    ),4
                )
            )

            random_qs = []
            matched_qs = []

            cache = {}

            for arm,bank,qs in [

                ("Random",
                 random_dims,
                 random_qs),

                ("Matched",
                 matched_dims,
                 matched_qs)

            ]:

                for rep,d in enumerate(bank):

                    key = tuple(d)

                    if key not in cache:

                        cache[key] = fit_expert(
                            y,qr,avg,d
                        )

                    result = cache[key]

                    p = result["posterior"]

                    qs.append(p)

                    evaluate(
                        f"{arm}{rep:02d}",
                        vote(qh,p),
                        seed,avg,result,qr
                    )

                # Equal-weight ensemble.

                p = ensemble(qs,qr)

                evaluate(
                    arm+"_Ensemble",
                    vote(qh,p),
                    seed,avg
                )

                # Unsupervised stable solution.

                p = medoid(qs)

                evaluate(
                    arm+"_Medoid",
                    vote(qh,p),
                    seed,avg
                )

            # -----------------------------
            # D. Multi-capacity consensus
            # -----------------------------

            banks = {

                "BalancedEnsemble":
                    balanced_qs,

                "RandomPlusBalanced":
                    random_qs+balanced_qs,

                "RandomPlusDynamic":
                    random_qs+[
                        dynamic["posterior"]
                    ],

                "RandomPlusOriginal":
                    random_qs+[qr]
            }

            for name,qs in banks.items():

                p = ensemble(qs,qr)

                evaluate(
                    name,
                    vote(qh,p),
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


# ========================================
# 9. Summary
# ========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["method","budget"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    initial_dim=("initial_spot_dim","mean"),
    final_dim=("final_spot_dim","mean"),
    objective=("objective","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E36 ALL 20 CLUSTERS =====")

print(
    summary[
        (summary.clusters==20)
        & (summary.runs==3)
    ].sort_values(
        "ARI",ascending=False
    ).head(30)
    .round(5)
    .to_string(index=False)
)

print("\n===== E36 ENSEMBLE COMPARISON =====")

print(
    summary[
        ~summary.method.str.fullmatch(
            r"(Random|Matched)\d+"
        )
    ].sort_values(
        ["budget","ARI"],
        ascending=[True,False]
    ).round(5).to_string(index=False)
)

print("\n===== RANDOM DISTRIBUTION AUDIT =====")

for avg in BUDGETS:

    for arm in ["Random","Matched"]:

        a = df[
            (df.budget==avg)
            & df.method.str.fullmatch(
                arm+r"\d+"
            )
        ]

        print(
            "\nBudget",avg,arm
        )

        print(
            a.groupby("seed").agg(
                mean_ARI=("ARI","mean"),
                std_ARI=("ARI","std"),
                min_ARI=("ARI","min"),
                max_ARI=("ARI","max"),
                initial_dim=(
                    "initial_spot_dim","mean"
                ),
                final_dim=(
                    "final_spot_dim","mean"
                )
            ).round(5).to_string()
        )

print("\nFinished:",OUT)

