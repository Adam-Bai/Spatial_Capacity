import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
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
MAX_RANK = K-1

SEEDS = [42,123,2026]

ALPHAS = [
    0.,.01,.025,.05,.1,.2,
    .3,.4,.5,.6,.7,.8,.9,1.
]

RANKS = [1,2,4,8,12,19]

E47 = Path(
    "results/E47_relational_rank/"
    "20261129_143011"
)

E30 = Path(
    "results/E30_rna_dominant/"
    "20261127_203707"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E48_capacity_theorem") / (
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
# 2. Import previous exact implementations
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
        "whiten"
    ]
)

import_functions(
    "scripts/E47_relational_rank.py",
    [
        "softmax",
        "center",
        "contrasts",
        "rank_stats",
        "relation_weights",
        "relation_matrices",
        "eigensystem",
        "allocate",
        "projectors",
        "global_projectors",
        "edge_energy",
        "reconstruct"
    ]
)

# ==========================================
# 3. Load frozen E47 source models
# ==========================================

def load_source(source,seed):

    path = E47 / (
        f"{source}_None_Source_B0_R-1_{seed}.npz"
    )

    with np.load(path,allow_pickle=True) as f:

        assert np.array_equal(
            f["barcode"].astype(str),
            ids
        )

        W = f["W"].copy()
        b = f["b"].copy()

        q = f["raw_posterior"].copy()
        hr = f["posterior"].copy()

    # Recover the fixed Hybrid posterior.
    h = 2*hr-q

    assert h.min() >= -1e-10
    assert np.allclose(h.sum(axis=1),1.)

    return W,b,q,hr,h

# ==========================================
# 4. Spectral tail and allocation tests
# ==========================================

def spectral_tail(values,dims):

    return sum(
        values[k,dims[k]:].sum()
        for k in range(K)
    )


def transfer_gap(values,d):

    # At either capacity boundary,
    # nontrivial budget-preserving transfers
    # are impossible.

    if d==1 or d==MAX_RANK:
        return np.nan

    return (
        values[:,d].max()
        -values[:,d-1].min()
    )


def perturbation_norm(C,C0):

    eig = np.linalg.eigvalsh(
        C-C0
    )

    return np.max(
        np.abs(eig),
        axis=1
    )

# ==========================================
# 5. Equal-weight rank-one theorem
# ==========================================

def verify_equal_theorem(W,C0,omega0):

    W = center(W)

    off = ~np.eye(K,dtype=bool)

    scale = omega0[off][0]

    assert np.allclose(
        omega0[off],scale
    )

    S = scale*(W.T@W)

    common = np.linalg.eigvalsh(
        S
    )[::-1]

    worst_identity = 0.
    worst_interlace = 0.

    for k in range(K):

        expected = (
            S+scale*K*np.outer(
                W[k],W[k]
            )
        )

        error = np.max(
            np.abs(C0[k]-expected)
        )

        worst_identity = max(
            worst_identity,error
        )

        eig = np.linalg.eigvalsh(
            C0[k]
        )[::-1]

        lower_error = (
            common-eig
        ).max()

        upper_error = (
            eig[1:]-common[:-1]
        ).max()

        worst_interlace = max(
            worst_interlace,
            lower_error,
            upper_error
        )

    assert worst_identity < 1e-8
    assert worst_interlace < 1e-8

    return worst_identity,worst_interlace

# ==========================================
# 6. Degree-balanced overlap control
# ==========================================

def balance_weights(omega):

    # Symmetric scaling:
    # preserve relative edge preferences
    # while making all weighted degrees equal.

    A = omega.copy()

    target = 2./K

    for t in range(10000):

        degree = A.sum(axis=1)

        err = np.max(
            np.abs(degree-target)
        )

        if err<1e-12:
            break

        factor = np.sqrt(
            target/degree
        )

        A = (
            factor[:,None]
            *A
            *factor[None,:]
        )

    A /= np.triu(A,1).sum()

    assert np.allclose(
        A,A.T,atol=1e-10
    )

    assert np.allclose(
        A.sum(axis=1),
        target,
        atol=1e-8
    )

    return A

# ==========================================
# 7. True global predictive-rank constraint
# ==========================================

def truncate_global_rank(W,omega,r):

    # Best rank-r approximation to W
    # under the weighted edge-error metric.

    L = (
        np.diag(omega.sum(axis=1))
        -omega
    )

    C = W.T@L@W
    C = (C+C.T)/2

    eig,U = np.linalg.eigh(C)

    order = np.argsort(-eig)[:r]

    Ur = U[:,order]

    Wnew = W@Ur@Ur.T

    Wnew = center(Wnew)

    rank = rank_stats(Wnew)[0]

    assert rank <= r

    return Wnew

# ==========================================
# 8. Evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
theory_records = []
allocation_records = []
identity_records = []


def evaluate(
    W,W0,b,y,h,q0,hr0,omega,
    seed,source,weight,alpha,
    avg,method
):

    q = softmax(
        y@W.T+b
    )

    hr = (q+h)/2

    pred = hr.argmax(axis=1)
    raw = q.argmax(axis=1)

    rank,erank,rank95 = (
        rank_stats(W)
    )

    error = edge_energy(
        contrasts(W-W0),
        omega
    )

    row = {
        "seed":seed,
        "source":source,
        "weight":weight,
        "alpha":alpha,
        "budget":avg,
        "method":method,

        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,raw
            ),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "teacher_ARI":
            adjusted_rand_score(
                hr0.argmax(axis=1),
                pred
            ),

        "raw_preserved":
            np.mean(
                raw==q0.argmax(axis=1)
            ),

        "posterior_L1":
            np.abs(q-q0)
            .sum(axis=1).mean(),

        "clusters":
            len(np.unique(pred)),

        "raw_clusters":
            len(np.unique(raw)),

        "actual_rank":rank,

        "effective_rank":erank,

        "predictive_dof":
            rank*(DMAX+K-1-rank),

        "relation_error":error
    }

    records.append(row)

    return row

# ==========================================
# 9. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q(
            "RawMulti8",seed
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",
                seed
            ),
            seed
        )

        y = whiten(x,qr)

        for source in [
            "CrossFrozen","Full32"
        ]:

            W0,b,q0,hr0,h = (
                load_source(source,seed)
            )

            assert np.allclose(
                softmax(y@W0.T+b),
                q0,
                atol=1e-8
            )

            omega0 = relation_weights(
                hr0,"Equal"
            )

            omega1 = relation_weights(
                hr0,"Overlap"
            )

            C0 = relation_matrices(
                W0,omega0
            )

            identity,interlace = (
                verify_equal_theorem(
                    W0,C0,omega0
                )
            )

            identity_records.append({
                "seed":seed,
                "source":source,
                "identity_error":identity,
                "interlace_violation":interlace
            })

            # Heterogeneity interpolation.

            configurations = [
                (
                    "Interpolation",
                    a,
                    (1-a)*omega0+a*omega1
                )
                for a in ALPHAS
            ]

            # Control for node weighted degree.

            configurations.append((
                "BalancedOverlap",
                1.,
                balance_weights(omega1)
            ))

            for weight,alpha,omega in configurations:

                C = relation_matrices(
                    W0,omega
                )

                values,U = eigensystem(C)

                delta = perturbation_norm(
                    C,C0
                )

                for avg in RANKS:

                    uniform = np.full(
                        K,avg,dtype=int
                    )

                    dynamic = allocate(
                        values,avg
                    )

                    tail_u = spectral_tail(
                        values,uniform
                    )

                    tail_d = spectral_tail(
                        values,dynamic
                    )

                    gain = tail_u-tail_d

                    moved = (
                        np.abs(dynamic-uniform)
                        .sum()/2
                    )

                    gap = transfer_gap(
                        values,avg
                    )

                    bound = np.sum(
                        np.abs(dynamic-uniform)
                        *delta
                    )

                    loose_bound = (
                        2*moved*delta.max()
                    )

                    tol = 1e-7*max(
                        1.,tail_u
                    )

                    # Theorem 1:
                    # Equal weights imply uniform
                    # is globally optimal.

                    if alpha==0.:

                        assert abs(gain)<tol

                    # Theorem 2:
                    # Exact uniform optimality test.

                    if np.isfinite(gap):

                        if gap>tol:

                            assert gain>=gap-tol

                        elif gap<=0.:

                            assert gain<tol

                    # Theorem 3:
                    # Heterogeneity gain bound.

                    assert gain>=-tol

                    assert gain<=bound+tol

                    assert bound<=loose_bound+tol

                    theory_records.append({

                        "seed":seed,
                        "source":source,
                        "weight":weight,
                        "alpha":alpha,
                        "budget":avg,

                        "Gamma":gap,

                        "uniform_tail":tail_u,
                        "dynamic_tail":tail_d,

                        "spectral_gain":gain,

                        "relative_gain":
                            gain/max(tail_u,1e-12),

                        "rank_std":
                            dynamic.std(),

                        "transferred_rank":moved,

                        "perturbation_bound":bound,

                        "loose_bound":loose_bound,

                        "bound_ratio":
                            gain/max(bound,1e-12),

                        "degree_std":
                            omega.sum(axis=1).std()
                    })

                    for k in range(K):

                        allocation_records.append({

                            "seed":seed,
                            "source":source,
                            "weight":weight,
                            "alpha":alpha,
                            "budget":avg,
                            "component":k,
                            "rank":dynamic[k],

                            "degree":
                                omega[k].sum(),

                            "mass":
                                q0[:,k].sum()
                        })

                    # ----------------------
                    # Compare local geometry
                    # and true predictive rank
                    # ----------------------

                    Pg = global_projectors(
                        C,avg
                    )

                    Pu = projectors(
                        U,uniform
                    )

                    Pd = projectors(
                        U,dynamic
                    )

                    Wg,_ = reconstruct(
                        W0,Pg,omega
                    )

                    Wu,_ = reconstruct(
                        W0,Pu,omega
                    )

                    Wd,_ = reconstruct(
                        W0,Pd,omega
                    )

                    # Actual global-rank matched
                    # local reconstruction controls.

                    Wur = truncate_global_rank(
                        Wu,omega,avg
                    )

                    Wdr = truncate_global_rank(
                        Wd,omega,avg
                    )

                    models = {
                        "Global":Wg,
                        "LocalUniform":Wu,
                        "LocalDynamic":Wd,
                        "LocalUniformRankMatched":Wur,
                        "LocalDynamicRankMatched":Wdr
                    }

                    # Global is the direct weighted
                    # best rank-r approximation
                    # to the original teacher.

                    e0 = edge_energy(
                        contrasts(Wg-W0),
                        omega
                    )

                    for candidate in [Wur,Wdr]:

                        e1 = edge_energy(
                            contrasts(candidate-W0),
                            omega
                        )

                        assert e1>=e0-tol

                    for method,W in models.items():

                        evaluate(
                            W,W0,b,y,h,q0,
                            hr0,omega,seed,
                            source,weight,alpha,
                            avg,method
                        )

                print(
                    seed,source,weight,
                    "alpha",alpha,
                    "DONE",
                    flush=True
                )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(theory_records).to_csv(
            OUT/"theory.csv",
            index=False
        )

        pd.DataFrame(allocation_records).to_csv(
            OUT/"allocation.csv",
            index=False
        )

        pd.DataFrame(identity_records).to_csv(
            OUT/"identity_audit.csv",
            index=False
        )

# ==========================================
# 10. Theorem summary
# ==========================================

theory = pd.DataFrame(theory_records)

ts = theory.groupby([
    "source","weight","alpha","budget"
]).agg(
    Gamma=("Gamma","mean"),

    positive_gap_fraction=(
        "Gamma",
        lambda x:np.mean(x>1e-8)
    ),

    spectral_gain=(
        "spectral_gain","mean"
    ),

    relative_gain=(
        "relative_gain","mean"
    ),

    rank_std=("rank_std","mean"),

    transferred_rank=(
        "transferred_rank","mean"
    ),

    bound=(
        "perturbation_bound","mean"
    ),

    bound_ratio=("bound_ratio","mean")
).reset_index()

ts.to_csv(
    OUT/"theory_summary.csv",
    index=False
)

print("\n===== E48 EQUAL THEOREM AUDIT =====")

print(
    pd.DataFrame(identity_records)
    .to_string(index=False)
)

print("\n===== E48 HETEROGENEITY TRANSITION =====")

print(
    ts[
        (ts.source=="CrossFrozen")
        &(ts.budget.isin([2,4,8]))
    ].round(6).to_string(index=False)
)

# ==========================================
# 11. Earliest sampled heterogeneity onset
# ==========================================

print("\n===== E48 HETEROGENEITY ONSET =====")

onset = []

for (source,seed,budget),g in theory[
    theory.weight=="Interpolation"
].groupby(["source","seed","budget"]):

    positive = g[
        g.spectral_gain>1e-8
    ]

    onset.append({

        "source":source,
        "seed":seed,
        "budget":budget,

        "first_positive_alpha":
            positive.alpha.min()
            if len(positive)
            else np.nan
    })

onset = pd.DataFrame(onset)

onset.to_csv(
    OUT/"onset.csv",
    index=False
)

print(
    onset.to_string(index=False)
)

# ==========================================
# 12. Fair predictive-complexity comparison
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby([
    "source","weight","alpha",
    "budget","method"
]).agg(

    ARI=("ARI","mean"),

    ARI_std=("ARI","std"),

    RawARI=("RawARI","mean"),

    NMI=("NMI","mean"),

    teacher_ARI=("teacher_ARI","mean"),

    actual_rank=("actual_rank","mean"),

    predictive_dof=(
        "predictive_dof","mean"
    ),

    relation_error=(
        "relation_error","mean"
    ),

    clusters=("clusters","min"),

    raw_clusters=("raw_clusters","min")

).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

final = summary[
    (summary.alpha==1.)
    &(summary.budget.isin([2,4,8,12]))
]

print("\n===== E48 ACTUAL RANK MATCH =====")

print(
    final.round(5)
    .to_string(index=False)
)

p = final.pivot(
    index=[
        "source","weight","budget"
    ],
    columns="method",
    values="ARI"
)

p["LocalGain"] = (
    p.LocalDynamic-p.Global
)

p["TrueRankMatchedGain"] = (
    p.LocalDynamicRankMatched
    -p.Global
)

p["DynamicVsUniformMatched"] = (
    p.LocalDynamicRankMatched
    -p.LocalUniformRankMatched
)

p.to_csv(
    OUT/"fair_rank_gains.csv"
)

print("\n===== E48 FAIR CAPACITY GAINS =====")

print(
    p.round(5).to_string()
)

print("\nFinished:",OUT)

