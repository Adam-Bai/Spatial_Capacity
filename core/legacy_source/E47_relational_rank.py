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

AVG = 8
BUDGET = K*AVG
STEPS = 64

MAX_RANK = K-1

SEEDS = [42,123,2026]
RANKS = [1,2,4,8,12,19]

SHUFFLES = 3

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

OUT = Path("results/E47_relational_rank") / (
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
# 2. Import exact previous implementation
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
    ["load_dims","baseline_dims"]
)

import_functions(
    "scripts/E46_basis_invariance_stable.py",
    [
        "stable_posterior",
        "stable_statistics",
        "stable_allocate",
        "stable_fit",
        "haar"
    ]
)

import_functions(
    "scripts/E44_relational_capacity.py",
    ["fixed_hybrid"]
)

# ==========================================
# 3. Posterior utilities
# ==========================================

def softmax(z):

    return np.exp(
        z-logsumexp(
            z,axis=1,keepdims=True
        )
    )


def center(W):

    return W-W.mean(
        axis=0,keepdims=True
    )


def contrasts(W):

    return (
        W[:,None,:]
        -W[None,:,:]
    )


def rank_stats(W):

    W = center(W)

    s = np.linalg.svd(
        W,compute_uv=False
    )

    energy = s*s

    if energy.sum()<=1e-30:

        return 0,0.,0

    p = energy/energy.sum()

    p0 = p[p>0]

    erank = np.exp(
        -np.sum(p0*np.log(p0))
    )

    rank95 = (
        np.searchsorted(
            np.cumsum(p),.95
        )+1
    )

    rank = np.sum(
        s>max(s[0]*1e-9,1e-12)
    )

    return rank,erank,rank95

# ==========================================
# 4. Relationship weights
# ==========================================

def relation_weights(q,mode):

    off = ~np.eye(K,dtype=bool)

    if mode=="Equal":

        omega = off.astype(float)

    elif mode=="Overlap":

        # Soft posterior overlap.
        # No pathology information.

        omega = q.T@q/N

        np.fill_diagonal(omega,0.)

        # Positive symmetric floor.
        # Ensures connected relation graph.

        floor = .05*omega[off].mean()

        omega += max(
            floor,1e-12
        )*off

    else:

        raise ValueError(mode)

    omega = (
        omega+omega.T
    )/2

    # Sum of unordered edge weights = 1.

    omega /= np.triu(
        omega,1
    ).sum()

    assert np.allclose(
        omega,omega.T
    )

    assert (omega[off]>0).all()

    return omega

# ==========================================
# 5. Local discriminative relation spectra
# ==========================================

def relation_matrices(W,omega):

    V = contrasts(W)

    C = np.einsum(
        "kl,kld,kle->kde",
        omega,V,V,
        optimize=True
    )

    return (
        C+C.transpose(0,2,1)
    )/2


def eigensystem(C):

    values,U = np.linalg.eigh(C)

    order = np.argsort(
        -values,axis=-1
    )

    values = np.take_along_axis(
        values,order,axis=-1
    )

    U = np.take_along_axis(
        U,order[:,None,:],
        axis=2
    )

    assert values.min()>-1e-7

    return np.maximum(values,0.),U

# ==========================================
# 6. Exact spectral capacity allocation
# ==========================================

def allocate(values,avg):

    dims = np.ones(K,dtype=int)

    extra = K*avg-K

    remaining = values[
        :,1:MAX_RANK
    ]

    order = np.argsort(
        -remaining.ravel(),
        kind="stable"
    )

    for index in order[:extra]:

        k = (
            int(index)//(MAX_RANK-1)
        )

        dims[k] += 1

    assert dims.sum()==K*avg

    assert (dims>=1).all()

    assert (dims<=MAX_RANK).all()

    return dims


def projectors(U,dims):

    P = np.zeros(
        (K,DMAX,DMAX)
    )

    for k,d in enumerate(dims):

        Uk = U[k,:,:d]

        P[k] = Uk@Uk.T

    assert np.allclose(
        P@P,P,atol=1e-8
    )

    return P


def global_projectors(C,rank):

    values,U = np.linalg.eigh(
        C.sum(axis=0)
    )

    Uk = U[:,np.argsort(
        -values
    )[:rank]]

    P = Uk@Uk.T

    return np.repeat(
        P[None,:,:],K,axis=0
    )

# ==========================================
# 7. Weighted relation reconstruction
# ==========================================

def edge_energy(V,omega):

    return .5*np.sum(
        omega*np.sum(V*V,axis=2)
    )


def reconstruct(W,P,omega):

    V = contrasts(W)

    # A[k,l] = P_k (w_k-w_l)
    # Row-vector representation.

    A = np.einsum(
        "kld,kde->kle",
        V,P,
        optimize=True
    )

    # Symmetric pairwise projections.

    B = .5*(
        A-A.transpose(1,0,2)
    )

    assert np.allclose(
        B,-B.transpose(1,0,2)
    )

    # Weighted graph Laplacian.

    L = (
        np.diag(omega.sum(axis=1))
        -omega
    )

    F = np.einsum(
        "kl,kld->kd",
        omega,B
    )

    # Fix the common-logit gauge.
    #
    # Sum_k W_hat[k] = 0.

    W_hat = np.linalg.solve(
        L+np.ones((K,K))/K,
        F
    )

    assert np.allclose(
        W_hat.sum(axis=0),
        0.,
        atol=1e-8
    )

    V_hat = contrasts(W_hat)

    # Local projection loss.

    E = np.sum(
        omega*np.sum(
            (V-A)**2,axis=2
        )
    )

    # Error before consistency projection.

    pre_error = edge_energy(
        B-V,omega
    )

    # Error after consistency projection.

    relation_error = edge_energy(
        V_hat-V,omega
    )

    # Discarded inconsistent edge component.

    cycle_error = edge_energy(
        B-V_hat,omega
    )

    tol = 1e-8*max(1.,E)

    # Convexity bound.
    assert pre_error<=.5*E+tol

    # Weighted orthogonal projection.
    assert relation_error<=pre_error+tol

    # Exact Pythagorean identity.
    assert abs(
        pre_error-relation_error-cycle_error
    )<tol

    return W_hat,{
        "local_tail":E,
        "pre_relation_error":pre_error,
        "relation_error":relation_error,
        "cycle_error":cycle_error,
        "bound":.5*E
    }

# ==========================================
# 8. Source models
# ==========================================

def make_sources(y,qr,seed):

    full = stable_fit(
        y,qr,
        dims=np.full(K,DMAX)
    )

    cross_dims = baseline_dims(
        seed
    )["CrossBank"]

    cross = stable_fit(
        y,qr,
        dims=cross_dims
    )

    return {
        "Full32":full,
        "CrossFrozen":cross
    }


def source_geometry(base):

    W = base["W"].copy()

    b = (
        base["logpi"]
        -.5*np.sum(W*W,axis=1)
    )

    return center(W),b-b.mean()

# ==========================================
# 9. Prediction audit
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
allocation_records = []
spectrum_records = []
rotation_records = []


def evaluate(
    y,W,W0,b,h,
    q0,hr0,dims,errors,
    seed,source,weight,
    method,avg,rep
):

    q = softmax(
        y@W.T+b
    )

    hr = (q+h)/2

    pred = hr.argmax(axis=1)

    raw = q.argmax(axis=1)

    raw0 = q0.argmax(axis=1)

    pred0 = hr0.argmax(axis=1)

    rank,erank,rank95 = (
        rank_stats(W)
    )

    # Conservative raw decision
    # preservation certificate.

    z0 = y@W0.T+b

    top = np.partition(
        z0,-2,axis=1
    )[:,-2:]

    margin = (
        top.max(axis=1)
        -top.min(axis=1)
    )

    difference = contrasts(
        W-W0
    )

    max_direction_error = np.max(
        np.linalg.norm(
            difference,axis=2
        )
    )

    cert = margin > (
        np.linalg.norm(y,axis=1)
        *max_direction_error
    )

    # Verify the certificate.
    assert not np.any(
        cert&(raw!=raw0)
    )

    # Subspace manifold dimensions.
    # Not total parameter counts.

    grassmann = int(
        np.sum(dims*(DMAX-dims))
    )

    if method=="Global":

        grassmann = int(
            avg*(DMAX-avg)
        )

    row = {
        "seed":seed,
        "source":source,
        "weight":weight,
        "method":method,
        "budget":avg,
        "rep":rep,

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

        "AMI":
            adjusted_mutual_info_score(
                labels,pred
            ),

        "clusters":
            len(np.unique(pred)),

        "raw_clusters":
            len(np.unique(raw)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "raw_min_size":
            np.bincount(
                raw,minlength=K
            ).min(),

        "teacher_ARI":
            adjusted_rand_score(
                pred0,pred
            ),

        "raw_teacher_ARI":
            adjusted_rand_score(
                raw0,raw
            ),

        "raw_preserved":
            np.mean(raw==raw0),

        "HR_preserved":
            np.mean(pred==pred0),

        "certified_fraction":
            np.mean(cert),

        "posterior_L1":
            np.abs(q-q0)
            .sum(axis=1).mean(),

        "mean_rank":dims.mean(),

        "rank_std":dims.std(),

        "spot_rank":
            (q0@dims).mean(),

        "final_spot_rank":
            (q@dims).mean(),

        "global_rank":rank,

        "effective_rank":erank,

        "rank95":rank95,

        "grassmann_dof":grassmann,

        **errors
    }

    records.append(row)

    np.savez_compressed(
        OUT/
        f"{source}_{weight}_{method}_"
        f"B{avg}_R{rep}_{seed}.npz",
        barcode=ids,
        posterior=hr,
        raw_posterior=q,
        prediction=pred,
        dimensions=dims,
        W=W,
        b=b
    )

    for k in range(K):

        allocation_records.append({
            "seed":seed,
            "source":source,
            "weight":weight,
            "method":method,
            "budget":avg,
            "rep":rep,
            "component":k,
            "rank":dims[k],
            "mass":q0[:,k].sum()
        })

    print(
        seed,source,weight,method,
        "B",avg,
        "ARI",round(row["ARI"],5),
        "Tail",round(row["local_tail"],5),
        "K",row["clusters"],
        flush=True
    )

    return row

# ==========================================
# 10. Construct rank configurations
# ==========================================

def configurations(C,values,U,avg,seed):

    uniform = np.full(
        K,avg,dtype=int
    )

    dynamic = allocate(
        values,avg
    )

    yield (
        "Global",-1,
        uniform,
        global_projectors(C,avg)
    )

    yield (
        "LocalUniform",-1,
        uniform,
        projectors(U,uniform)
    )

    yield (
        "LocalDynamic",-1,
        dynamic,
        projectors(U,dynamic)
    )

    if np.unique(dynamic).size>1:

        for rep in range(SHUFFLES):

            rng = np.random.default_rng(
                seed+47000+avg*10+rep
            )

            d = rng.permutation(dynamic)

            yield (
                "LocalShuffle",rep,
                d,
                projectors(U,d)
            )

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
                "OldRNA64_multiscale",
                seed
            ),
            seed
        )

        y = whiten(x,qr)

        assert y.shape==(N,DMAX)

        sources = make_sources(
            y,qr,seed
        )

        rotations = {
            "Original":np.eye(DMAX),
            "Haar0":haar(seed+46000),
            "Haar1":haar(seed+47000)
        }

        for source,base in sources.items():

            W0,b = source_geometry(base)

            q0 = softmax(
                y@W0.T+b
            )

            assert np.allclose(
                q0,base["q"],
                atol=1e-9
            )

            h = fixed_hybrid(qh,q0)

            hr0 = (q0+h)/2

            print(
                "\nSOURCE",seed,source,
                "ARI",
                adjusted_rand_score(
                    labels,
                    hr0.argmax(axis=1)
                ),
                flush=True
            )

            evaluate(
                y,W0,W0,b,h,q0,hr0,
                np.zeros(K,dtype=int),
                {
                    "local_tail":0.,
                    "pre_relation_error":0.,
                    "relation_error":0.,
                    "cycle_error":0.,
                    "bound":0.
                },
                seed,source,"None",
                "Source",0,-1
            )

            for weight in [
                "Equal","Overlap"
            ]:

                omega = relation_weights(
                    hr0,weight
                )

                original = {}

                for basis,O in (
                    rotations.items()
                ):

                    # Rotate data and source
                    # discriminants together.

                    z = y@O

                    Wrot = W0@O

                    assert np.allclose(
                        z@Wrot.T,
                        y@W0.T,
                        atol=1e-8
                    )

                    C = relation_matrices(
                        Wrot,omega
                    )

                    values,U = eigensystem(C)

                    if basis=="Original":

                        for k in range(K):

                            for j in range(DMAX):

                                spectrum_records.append({
                                    "seed":seed,
                                    "source":source,
                                    "weight":weight,
                                    "component":k,
                                    "direction":j+1,
                                    "eigenvalue":
                                        values[k,j],
                                    "mass":
                                        q0[:,k].sum()
                                })

                    for avg in RANKS:

                        tails = {}

                        configs = configurations(
                            C,values,U,
                            avg,seed
                        )

                        for name,rep,dims,P in configs:

                            W,errors = reconstruct(
                                Wrot,P,omega
                            )

                            # Exact spectral-tail identity
                            # for local principal subspaces.

                            if name!="Global":

                                expected = sum(
                                    values[k,dims[k]:].sum()
                                    for k in range(K)
                                )

                                assert np.isclose(
                                    expected,
                                    errors["local_tail"],
                                    atol=1e-7,
                                    rtol=1e-8
                                )

                            if name!="LocalShuffle":

                                tails[name] = (
                                    errors["local_tail"]
                                )

                            q = softmax(
                                z@W.T+b
                            )

                            if avg==MAX_RANK:

                                # All source linear
                                # contrasts must fit in
                                # K-1 dimensions.

                                assert np.allclose(
                                    q,q0,
                                    atol=1e-7
                                )

                            key = (
                                name,avg,rep
                            )

                            if basis=="Original":

                                original[key] = {
                                    "W":W.copy(),
                                    "q":q.copy(),
                                    "dims":dims.copy(),
                                    "values":values.copy()
                                }

                                evaluate(
                                    y,W,W0,b,h,
                                    q0,hr0,dims,
                                    errors,
                                    seed,source,
                                    weight,name,
                                    avg,rep
                                )

                            else:

                                ref = original[key]

                                qerror = np.max(
                                    np.abs(
                                        q-ref["q"]
                                    )
                                )

                                werror = np.max(
                                    np.abs(
                                        W@O.T-ref["W"]
                                    )
                                )

                                eigerror = np.max(
                                    np.abs(
                                        values
                                        -ref["values"]
                                    )
                                )

                                rotation_records.append({
                                    "seed":seed,
                                    "source":source,
                                    "weight":weight,
                                    "basis":basis,
                                    "method":name,
                                    "budget":avg,
                                    "rep":rep,

                                    "same_dims":
                                        np.array_equal(
                                            dims,
                                            ref["dims"]
                                        ),

                                    "eigen_error":
                                        eigerror,

                                    "W_error":
                                        werror,

                                    "posterior_error":
                                        qerror,

                                    "partition_agreement":
                                        adjusted_rand_score(
                                            (
                                                q+h
                                            ).argmax(axis=1),
                                            (
                                                ref["q"]+h
                                            ).argmax(axis=1)
                                        )
                                })

                        # Verify global optimality
                        # of dynamic spectral allocation.

                        assert (
                            tails["LocalDynamic"]
                            <=tails["LocalUniform"]+1e-7
                        )

                        assert (
                            tails["LocalUniform"]
                            <=tails["Global"]+1e-7
                        )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(
            spectrum_records
        ).to_csv(
            OUT/"spectrum.csv",
            index=False
        )

        pd.DataFrame(
            allocation_records
        ).to_csv(
            OUT/"allocation.csv",
            index=False
        )

        pd.DataFrame(
            rotation_records
        ).to_csv(
            OUT/"rotation_audit.csv",
            index=False
        )

# ==========================================
# 12. Summary
# ==========================================

df = pd.DataFrame(records)

# Average shuffle replicates within each
# seed before calculating seed-level SD.

metrics = [
    "ARI","RawARI","NMI",
    "clusters","raw_clusters",
    "min_size","raw_min_size",
    "teacher_ARI",
    "raw_teacher_ARI",
    "raw_preserved",
    "certified_fraction",
    "posterior_L1",
    "spot_rank",
    "rank_std",
    "global_rank",
    "effective_rank",
    "grassmann_dof",
    "local_tail",
    "relation_error",
    "cycle_error"
]

keys = [
    "source","weight",
    "method","budget"
]

seed_summary = df.groupby(
    ["seed"]+keys
)[metrics].mean().reset_index()

summary = seed_summary.groupby(
    keys
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    teacher_ARI=("teacher_ARI","mean"),
    raw_preserved=("raw_preserved","mean"),
    certified=("certified_fraction","mean"),
    posterior_L1=("posterior_L1","mean"),
    spot_rank=("spot_rank","mean"),
    rank_std=("rank_std","mean"),
    global_rank=("global_rank","mean"),
    local_tail=("local_tail","mean"),
    relation_error=("relation_error","mean"),
    cycle_error=("cycle_error","mean"),
    grassmann_dof=("grassmann_dof","mean")
).reset_index()

# True minimum across all runs,
# including individual shuffled controls.

minimums = df.groupby(
    keys
).agg(
    clusters=("clusters","min"),
    raw_clusters=("raw_clusters","min"),
    min_size=("min_size","min")
).reset_index()

summary = summary.merge(
    minimums,on=keys
)

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E47 RELATIONAL RANK =====")

print(
    summary.sort_values(
        ["source","ARI"],
        ascending=[True,False]
    ).round(5).to_string(index=False)
)

# ==========================================
# 13. Capacity comparisons
# ==========================================

nonbase = summary[
    summary.method!="Source"
]

pivot = nonbase.pivot(
    index=["source","weight","budget"],
    columns="method",
    values="ARI"
)

pivot["LocalGeometryGain"] = (
    pivot.LocalUniform-pivot.Global
)

pivot["DynamicRankGain"] = (
    pivot.LocalDynamic-pivot.LocalUniform
)

pivot["AllocationGain"] = (
    pivot.LocalDynamic-pivot.LocalShuffle
)

print("\n===== E47 CAPACITY GAINS =====")

print(
    pivot.round(5).to_string()
)

pivot.to_csv(
    OUT/"capacity_gains.csv"
)

# ==========================================
# 14. Rotation invariance audit
# ==========================================

rot = pd.DataFrame(
    rotation_records
)

print("\n===== E47 ROTATION INVARIANCE =====")

print(
    rot.groupby(
        ["source","method"]
    ).agg(
        dimension_agreement=(
            "same_dims","mean"
        ),
        max_eigen_error=(
            "eigen_error","max"
        ),
        max_W_error=(
            "W_error","max"
        ),
        max_posterior_error=(
            "posterior_error","max"
        ),
        min_partition_agreement=(
            "partition_agreement","min"
        )
    ).to_string()
)

print("\n===== E47 FULL 20 CLUSTERS =====")

print(
    summary[
        (summary.clusters==K)
        &(summary.raw_clusters==K)
    ].sort_values(
        "ARI",ascending=False
    ).head(25).round(5)
    .to_string(index=False)
)

print("\nFinished:",OUT)

