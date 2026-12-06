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

SEEDS = [42, 123, 2026]

REL_BUDGET = 20

# Fixed shortlist before ARI evaluation.
TOP_PER_REGION = 3
GLOBAL_TOP = 20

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

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E44_relational_capacity") / (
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
# 2. Reuse previous functions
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

# ==========================================
# 3. Fixed HR prediction head
# ==========================================

def fixed_hybrid(qh,qraw):

    rows,cols = linear_sum_assignment(
        -(qh.T@qraw)
    )

    # Hybrid columns in Raw coordinates.
    h = np.zeros_like(qh)

    h[:,cols] = qh[:,rows]

    return h


def hr_posterior(logits,h):

    return (prob(logits)+h)/2


def perturb(logits,C,k,j):

    z = logits.copy()
    z[:,k] += C[k,j]

    return z


# ==========================================
# 4. Load E42 reference banks
# ==========================================

def load_reference_bank(seed,h):

    path = E42/f"reference_bank_{seed}.npz"

    with np.load(
        path,allow_pickle=True
    ) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        qs = f["posteriors"]

    assert qs.shape == (16,N,K)

    # Same prediction head as candidates.
    hr = (qs+h[None,:,:])/2

    return hr[:8],hr[8:]


# ==========================================
# 5. Relational statistics
# ==========================================

def choose2(x):

    return x*(x-1)/2


def make_bank(qs):

    # Hard reference partitions.
    hard = qs.argmax(axis=2)

    return make_hard_bank(
        hard,
        target=qs.mean(axis=0)
    )


def make_hard_bank(hard,target=None):

    hard = np.asarray(
        hard,dtype=int
    )

    assert hard.ndim == 2
    assert hard.shape[1] == N

    size = len(hard)

    matrices = [
        np.eye(K)[p]
        for p in hard
    ]

    Hcat = np.concatenate(
        matrices,axis=1
    )

    counts = np.stack([
        np.bincount(p,minlength=K)
        for p in hard
    ])

    b = choose2(counts).sum(axis=1)

    return {
        "hard":hard,
        "Hcat":Hcat,
        "b":b,
        "size":size,
        "target":target
    }


def adjusted_pair_score(a,b,c):

    expected = a*b/M

    den = .5*(a+b)-expected

    out = np.ones_like(
        np.asarray(den,dtype=float)
    )

    valid = np.abs(den)>1e-12

    np.divide(
        c-expected,
        den,
        out=out,
        where=valid
    )

    return out


# ==========================================
# 6. Exact soft relation surrogate
# ==========================================

def soft_relation(q,bank):

    qnorm = np.sum(q*q)

    a = .5*(
        np.sum(q.sum(axis=0)**2)
        -qnorm
    )

    cross = (
        q.T@bank["Hcat"]
    ).reshape(
        K,bank["size"],K
    )

    c = .5*(
        np.sum(
            cross*cross,
            axis=(0,2)
        )-qnorm
    )

    return adjusted_pair_score(
        a,bank["b"],c
    ).mean()


# ==========================================
# 7. Exact hard partition agreement
# ==========================================

def hard_relation(q,bank):

    p = q.argmax(axis=1)

    counts = np.bincount(
        p,minlength=K
    )

    a = choose2(counts).sum()

    cross = []

    for reference in bank["hard"]:

        contingency = np.bincount(
            p*K+reference,
            minlength=K*K
        )

        cross.append(
            choose2(contingency).sum()
        )

    return adjusted_pair_score(
        a,
        bank["b"],
        np.asarray(cross)
    ).mean()


# ==========================================
# 8. Node CE on the same HR head
# ==========================================

def node_score(q,bank):

    target = bank["target"]

    assert target is not None

    return np.mean(
        np.sum(
            target*np.log(
                np.maximum(q,1e-15)
            ),
            axis=1
        )
    )


OBJECTIVES = {
    "NodeCE":node_score,
    "SoftRelation":soft_relation,
    "HardRelation":hard_relation
}


def score_all(q,bank):

    return {
        name:fn(q,bank)
        for name,fn in OBJECTIVES.items()
    }


# ==========================================
# 9. All single-direction scores
# ==========================================

def initial_scores(
    base,C,active,h,train
):

    q0 = hr_posterior(
        base["logits"],h
    )

    initial = score_all(
        q0,train
    )

    scores = {
        name:np.full(
            (K,DMAX),-np.inf
        )
        for name in OBJECTIVES
    }

    for k,j in np.argwhere(active):

        z = perturb(
            base["logits"],C,k,j
        )

        q = hr_posterior(z,h)

        values = score_all(q,train)

        for name,value in values.items():

            scores[name][k,j] = (
                value-initial[name]
            )

    return scores


# ==========================================
# 10. Uniform allocation control
# ==========================================

def uniform_mask(scores,active):

    mask = np.zeros_like(active)

    for k in range(K):

        j = int(scores[k].argmax())

        assert active[k,j]

        mask[k,j] = True

    assert mask.sum() == REL_BUDGET

    return mask


# ==========================================
# 11. Dynamic relational search
# ==========================================

def shortlist(scores,active):

    candidates = set()

    for k in range(K):

        order = np.argsort(
            -scores[k],
            kind="stable"
        )

        order = [
            j for j in order
            if active[k,j]
        ]

        for j in order[:TOP_PER_REGION]:

            candidates.add(
                (k,int(j))
            )

    order = np.argsort(
        -scores.ravel(),
        kind="stable"
    )

    for index in order[:GLOBAL_TOP]:

        k,j = divmod(
            int(index),DMAX
        )

        if active[k,j]:

            candidates.add((k,j))

    return sorted(candidates)


loop_records = []


def dynamic_search(
    name,scores,base,C,active,
    h,train,seed
):

    fn = OBJECTIVES[name]

    pool = shortlist(
        scores,active
    )

    z = base["logits"].copy()

    mask = np.zeros_like(active)

    current = fn(
        hr_posterior(z,h),
        train
    )

    stopped_mask = None

    for step in range(REL_BUDGET):

        best = None
        best_score = -np.inf

        for k,j in pool:

            if mask[k,j]:
                continue

            if mask[k].sum()>=MAX_RANK:
                continue

            candidate = perturb(
                z,C,k,j
            )

            value = fn(
                hr_posterior(candidate,h),
                train
            )

            if value>best_score:

                best_score = value
                best = (k,j)

        assert best is not None

        gain = best_score-current

        # First nonpositive move defines
        # the at-most-budget solution.

        if (
            gain<=1e-10
            and stopped_mask is None
        ):

            stopped_mask = mask.copy()

        k,j = best

        mask[k,j] = True
        z[:,k] += C[k,j]

        current = best_score

        loop_records.append({
            "seed":seed,
            "objective":name,
            "step":step+1,
            "component":k,
            "direction":j,
            "gain":gain,
            "score":current
        })

    assert mask.sum()==REL_BUDGET

    if stopped_mask is None:

        stopped_mask = mask.copy()

    return mask,stopped_mask


# ==========================================
# 12. Pathology evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
direction_records = []


def make_oracle(q0):

    onehot = np.eye(K)[labels]

    rows,cols = linear_sum_assignment(
        -(onehot.T@q0)
    )

    target = np.zeros_like(q0)

    target[:,cols] = onehot[:,rows]

    return make_hard_bank(
        labels[None,:],
        target=target
    )


def evaluate(
    name,mask,base,C,h,qh,
    train,audit,oracle,seed
):

    z = apply_mask(
        base["logits"],C,mask
    )

    raw = prob(z)
    q = hr_posterior(z,h)

    pred = q.argmax(axis=1)

    dynamic_hr = vote(qh,raw)

    q0 = hr_posterior(
        base["logits"],h
    )

    train0 = score_all(q0,train)
    audit0 = score_all(q0,audit)

    train1 = score_all(q,train)
    audit1 = score_all(q,audit)

    rank = mask.sum(axis=1)

    row = {
        "seed":seed,
        "method":name,

        "ARI":
            adjusted_rand_score(labels,pred),

        "DynamicAlignARI":
            adjusted_rand_score(
                labels,
                dynamic_hr.argmax(axis=1)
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

        "clusters":
            len(np.unique(pred)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "mean_rank":rank.mean(),
        "rank_std":rank.std(),

        "oracle_CE_gain":
            node_score(q,oracle)
            -node_score(q0,oracle),

        "oracle_soft_gain":
            soft_relation(q,oracle)
            -soft_relation(q0,oracle)
    }

    for key in OBJECTIVES:

        row["train_"+key] = (
            train1[key]-train0[key]
        )

        row["audit_"+key] = (
            audit1[key]-audit0[key]
        )

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_{seed}.npz",
        barcode=ids,
        prediction=pred,
        posterior=q,
        raw_posterior=raw,
        mask=mask,
        covariance_rank=rank
    )

    print(
        seed,name,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        "rank",round(rank.mean(),3),
        "K",row["clusters"],
        flush=True
    )


# ==========================================
# 13. Single-direction utility audit
# ==========================================

def audit_directions(
    base,C,G,active,h,
    train,audit,oracle,scores,seed
):

    q0 = hr_posterior(
        base["logits"],h
    )

    pred0 = q0.argmax(axis=1)

    base_ari = adjusted_rand_score(
        labels,pred0
    )

    base_oracle = score_all(
        q0,oracle
    )

    base_audit = score_all(
        q0,audit
    )

    # Verify the soft relation surrogate
    # exactly reduces to standard hard ARI.

    hard_q = np.eye(K)[pred0]

    assert abs(
        soft_relation(hard_q,oracle)
        -base_ari
    )<1e-10

    assert abs(
        hard_relation(q0,oracle)
        -base_ari
    )<1e-10

    for k,j in np.argwhere(active):

        z = perturb(
            base["logits"],C,k,j
        )

        q = hr_posterior(z,h)

        pred = q.argmax(axis=1)

        values = score_all(q,oracle)

        audit_values = score_all(
            q,audit
        )

        row = {
            "seed":seed,
            "component":k,
            "direction":j,

            "GenerativeGain":G[k,j]/N,

            "delta_ARI":
                values["HardRelation"]
                -base_ari,

            "changed_fraction":
                np.mean(pred!=pred0),

            "changed_nodes":
                np.count_nonzero(pred!=pred0)
        }

        for name in OBJECTIVES:

            row["train_"+name] = (
                scores[name][k,j]
            )

            row["audit_"+name] = (
                audit_values[name]
                -base_audit[name]
            )

            row["oracle_"+name] = (
                values[name]
                -base_oracle[name]
            )

        direction_records.append(row)


# ==========================================
# 14. Main experiment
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

        base = fit(
            y,qr,dims
        )

        h = fixed_hybrid(
            qh,base["q"]
        )

        C,G,bank,active = (
            build_dictionary(y,base)
        )

        train_q,audit_q = (
            load_reference_bank(seed,h)
        )

        train = make_bank(train_q)
        audit = make_bank(audit_q)

        # All selection completed
        # before oracle diagnostics.

        scores = initial_scores(
            base,C,active,h,train
        )

        models = {
            "MeanOnly":
                np.zeros_like(active)
        }

        # E42 one-step generative control.

        with np.load(
            E42/f"GenUniform_R1_{seed}.npz"
        ) as f:

            assert np.array_equal(
                f["barcode"].astype(str),
                ids
            )

            gen = f["mask"].astype(bool)

        assert gen.sum()==REL_BUDGET

        models["GenUniform"] = gen

        for name in OBJECTIVES:

            models[name+"_Uniform"] = (
                uniform_mask(
                    scores[name],active
                )
            )

            dynamic,stopped = (
                dynamic_search(
                    name,scores[name],
                    base,C,active,
                    h,train,seed
                )
            )

            models[name+"_Dynamic"] = (
                dynamic
            )

            models[name+"_AtMost"] = (
                stopped
            )

        # Pathology labels now used
        # strictly for evaluation.

        oracle = make_oracle(
            hr_posterior(
                base["logits"],h
            )
        )

        for name,mask in models.items():

            evaluate(
                name,mask,
                base,C,h,qh,
                train,audit,
                oracle,seed
            )

        audit_directions(
            base,C,G,active,h,
            train,audit,oracle,
            scores,seed
        )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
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
# 15. Model summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby("method").agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    rank=("mean_rank","mean"),
    rank_std=("rank_std","mean"),
    train_CE=("train_NodeCE","mean"),
    train_soft=("train_SoftRelation","mean"),
    train_hard=("train_HardRelation","mean"),
    audit_soft=("audit_SoftRelation","mean"),
    audit_hard=("audit_HardRelation","mean"),
    oracle_CE=("oracle_CE_gain","mean"),
    oracle_soft=("oracle_soft_gain","mean"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E44 RELATIONAL CAPACITY =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

# ==========================================
# 16. Direction utility correlation
# ==========================================

def rho(x,y):

    if len(x)<3:
        return np.nan

    if np.std(x)==0 or np.std(y)==0:
        return np.nan

    return spearmanr(x,y).statistic


directions = pd.DataFrame(
    direction_records
)

rows = []

for seed,g in directions.groupby(
    "seed"
):

    for subset,part in [
        ("All",g),
        ("ChangedNodes",
         g[g.changed_nodes>0])
    ]:

        for name in OBJECTIVES:

            rows.append({
                "seed":seed,
                "subset":subset,
                "objective":name,

                "directions":len(part),

                "train_ARI_rho":
                    rho(
                        part["train_"+name],
                        part.delta_ARI
                    ),

                "audit_ARI_rho":
                    rho(
                        part["audit_"+name],
                        part.delta_ARI
                    ),

                "oracle_ARI_rho":
                    rho(
                        part["oracle_"+name],
                        part.delta_ARI
                    ),

                "train_audit_rho":
                    rho(
                        part["train_"+name],
                        part["audit_"+name]
                    )
            })

correlations = pd.DataFrame(rows)

correlations.to_csv(
    OUT/"correlations.csv",
    index=False
)

print("\n===== E44 DIRECTION CORRELATIONS =====")

print(
    correlations.round(5)
    .to_string(index=False)
)

print("\n===== E44 MEAN CORRELATIONS =====")

print(
    correlations.groupby(
        ["subset","objective"]
    )[
        [
            "train_ARI_rho",
            "audit_ARI_rho",
            "oracle_ARI_rho",
            "train_audit_rho"
        ]
    ].mean().round(5).to_string()
)

print("\nFinished:",OUT)

