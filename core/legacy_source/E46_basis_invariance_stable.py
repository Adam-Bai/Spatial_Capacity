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

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E46_basis_invariance_stable") / (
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
# 2. Reuse exact previous implementation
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

import_functions(
    "scripts/E40_marginal_capacity.py",
    [
        "load_dims","baseline_dims",
        "statistics","parameters",
        "posterior","fit"
    ]
)

base_fit = fit

# ==========================================
# 3. Orthogonal coordinate systems
# ==========================================

def haar(seed):

    rng = np.random.default_rng(seed)

    A = rng.normal(
        size=(DMAX,DMAX)
    )

    O,R = np.linalg.qr(A)

    sign = np.sign(np.diag(R))
    sign[sign==0] = 1.

    return O*sign[None,:]


def between_basis(y,q,equal=False):

    nk = q.sum(axis=0)

    mu = (q.T@y)/nk[:,None]

    if equal:

        weight = np.full(K,1./K)

    else:

        weight = nk/nk.sum()

    center = weight@mu

    A = mu-center

    C = (
        A.T*weight
    )@A

    C = (C+C.T)/2

    eig,O = np.linalg.eigh(C)

    order = np.argsort(-eig)

    return O[:,order],eig[order]


def make_bases(y,q,seed):

    weighted,ew = between_basis(
        y,q,equal=False
    )

    equal,ee = between_basis(
        y,q,equal=True
    )

    return {

        "Original":
            np.eye(DMAX),

        "Haar0":
            haar(seed+46000),

        "Haar1":
            haar(seed+47000),

        "BetweenWeighted":
            weighted,

        "BetweenEqual":
            equal
    }

# ==========================================
# 4. Same-capacity mean model
# ==========================================

def stable_posterior(y,W,logpi):

    logits = (
        y @ W.T
        - .5*(W*W).sum(axis=1)[None,:]
        + logpi[None,:]
    )

    lse = logsumexp(
        logits,axis=1
    )

    logq = logits-lse[:,None]

    assert np.isfinite(logq).all()

    return (
        np.exp(logq),
        logq,
        logits,
        lse.mean()
    )


def stable_statistics(y,logq):

    # Never compute component means by
    # dividing by underflowed probabilities.

    lognk = logsumexp(
        logq,axis=0
    )

    assert np.isfinite(lognk).all()

    weights = np.exp(
        logq-lognk[None,:]
    )

    assert np.allclose(
        weights.sum(axis=0),
        1.,
        atol=1e-8
    )

    mu = weights.T @ y

    assert np.isfinite(mu).all()

    # Within-component coordinate order.
    order = np.argsort(
        -mu**2,
        axis=1,
        kind="stable"
    )

    sorted_mu = np.take_along_axis(
        mu,order,axis=1
    )

    # Compare marginal gains in log space:
    #
    # log(g_kj)
    # = log(N_k) + 2log(abs(mu_kj)) - log(2)

    with np.errstate(divide="ignore"):

        loggain = (
            lognk[:,None]
            + 2*np.log(np.abs(sorted_mu))
            - np.log(2.)
        )

    return lognk,mu,order,loggain


def stable_allocate(loggain):

    dims = np.full(
        K,4,dtype=int
    )

    # Only consider coordinates outside
    # the mandatory first four.

    remaining = loggain[:,4:]

    order = np.argsort(
        -remaining.ravel(),
        kind="stable"
    )

    extra = K*AVG-4*K

    for index in order[:extra]:

        k = int(index)//(DMAX-4)

        dims[k] += 1

    assert dims.sum()==K*AVG
    assert (dims>=4).all()
    assert (dims<=DMAX).all()

    return dims


def stable_fit(y,q0,dims=None):

    q0 = np.asarray(
        q0,dtype=np.float64
    )

    assert (q0>=0).all()

    assert (
        q0.sum(axis=0)>0
    ).all()

    logq = np.full_like(
        q0,-np.inf
    )

    np.log(
        q0,
        out=logq,
        where=q0>0
    )

    logq -= logsumexp(
        logq,axis=1,keepdims=True
    )

    history = []
    mass_history = []

    for t in range(STEPS):

        lognk,mu,order,g = (
            stable_statistics(y,logq)
        )

        if dims is None:

            d = stable_allocate(g)

        else:

            d = np.asarray(
                dims,dtype=int
            ).copy()

        mask = np.zeros(
            (K,DMAX),dtype=bool
        )

        for k in range(K):

            mask[k,order[k,:d[k]]] = True

        assert np.array_equal(
            mask.sum(axis=1),d
        )

        W = mu*mask

        logpi = (
            lognk-logsumexp(lognk)
        )

        q,logq,logits,ll = (
            stable_posterior(
                y,W,logpi
            )
        )

        if history:

            assert ll>=history[-1]-1e-7, (
                "Likelihood decreased",
                t,
                history[-1],
                ll
            )

        history.append(ll)

        mass_history.append(
            logsumexp(logq,axis=0)
        )

    final_log_mass = logsumexp(
        logq,axis=0
    )

    counts = np.bincount(
        logq.argmax(axis=1),
        minlength=K
    )

    underflow = int(
        (q.sum(axis=0)==0).sum()
    )

    soft_extinct = int(
        (final_log_mass<0.).sum()
    )

    return {

        "q":q,

        "logq":logq,

        "W":W,

        "pi":np.exp(logpi),

        "logpi":logpi,

        "mask":mask,

        "dims":d,

        "ll":ll,

        "logits":logits,

        "history":np.asarray(history),

        "mass_history":
            np.asarray(mass_history),

        "min_log_mass":
            float(final_log_mass.min()),

        "underflow_components":
            underflow,

        "soft_extinct_components":
            soft_extinct,

        "raw_clusters":
            int((counts>0).sum()),

        "raw_min_size":
            int(counts.min())
    }


def fit_fixed(y,q0,dims):

    return stable_fit(
        y,q0,dims=dims
    )


def dynamic_dims(g):

    # Exact global allocation for sorted
    # coordinate gains, minimum 4 per class.

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    mask[:,:4] = True

    eligible = g.copy()
    eligible[:,:4] = -np.inf

    order = np.argsort(
        -eligible.ravel(),
        kind="stable"
    )

    extra = K*AVG-4*K

    for index in order[:extra]:

        k,j = divmod(
            int(index),DMAX
        )

        mask[k,j] = True

    dims = mask.sum(axis=1)

    assert dims.sum()==K*AVG
    assert (dims>=4).all()

    return dims


def fit_dynamic(y,q0):

    return stable_fit(
        y,q0,dims=None
    )

# ==========================================
# 5. Freeze the original capacity banks
# ==========================================

def get_banks(seed):

    R = []
    M = []

    for arm,bank in [
        ("Random",R),
        ("Matched",M)
    ]:

        for j in range(16):

            name = f"{arm}{j:02d}"

            bank.append((
                name,
                load_dims(name,seed)
            ))

    return R,M


def cross_select(candidates,references):

    score = []

    for a in candidates:

        values = []

        for b in references:

            if np.array_equal(
                a["dims"],b["dims"]
            ):

                continue

            values.append(
                adjusted_rand_score(
                    a["pred"],b["pred"]
                )
            )

        assert len(values)>0

        score.append(
            np.mean(values)
        )

    index = int(np.argmax(score))

    return (
        candidates[index],
        np.asarray(score)
    )

# ==========================================
# 6. Invariant discriminant spectrum
# ==========================================

def rank_stats(W):

    Wc = W-W.mean(
        axis=0,keepdims=True
    )

    s = np.linalg.svd(
        Wc,compute_uv=False
    )

    energy = s*s

    p = energy/max(
        energy.sum(),1e-30
    )

    positive = p>0

    effective_rank = np.exp(
        -np.sum(
            p[positive]
            *np.log(p[positive])
        )
    )

    return {

        "rank":
            np.linalg.matrix_rank(Wc),

        "rank95":
            np.searchsorted(
                np.cumsum(p),.95
            )+1,

        "effective_rank":
            effective_rank
    }

# ==========================================
# 7. Fit complete capacity banks
# ==========================================

def fit_bank(y,qr,qh,bank,cache):

    output = []

    for name,dims in bank:

        key = tuple(dims.tolist())

        if key not in cache:

            cache[key] = fit_fixed(
                y,qr,dims
            )

        result = cache[key]

        hr = vote(qh,result["q"])

        output.append({

            "name":name,
            "dims":dims,
            "result":result,
            "posterior":hr,
            "pred":hr.argmax(axis=1)
        })

    return output

# ==========================================
# 8. Evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

records = []
expert_records = []
rotation_records = []


def evaluate(
    basis,name,result,qh,qr,seed,
    selected="",agreement=np.nan
):

    q = result["q"]
    dims = result["dims"]

    hr = vote(qh,q)

    pred = hr.argmax(axis=1)

    row = {

        "seed":seed,
        "basis":basis,
        "method":name,

        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,q.argmax(axis=1)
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

        "mean_dim":
            dims.mean(),

        "dim_std":
            dims.std(),

        "spot_dim":
            (q@dims).mean(),

        "initial_spot_dim":
            (qr@dims).mean(),

        
"LL":result["ll"],

        "raw_clusters":
            result["raw_clusters"],

        "raw_min_size":
            result["raw_min_size"],

        "min_log_mass":
            result["min_log_mass"],

        "underflow_components":
            result["underflow_components"],

        "soft_extinct_components":
            result["soft_extinct_components"],


        "selected":selected,

        "agreement":agreement,

        **rank_stats(result["W"])
    }

    records.append(row)

    np.savez_compressed(
        OUT/f"{basis}_{name}_{seed}.npz",
        barcode=ids,
        posterior=hr,
        raw_posterior=q,
        prediction=pred,
        dimensions=dims,
        W=result["W"],
        mask=result["mask"]
    )

    print(
        seed,basis,name,
        "ARI",round(row["ARI"],5),
        "Rank95",row["rank95"],
        "SpotDim",round(row["spot_dim"],3),
        flush=True
    )

# ==========================================
# 9. Main experiment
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

        assert y.shape==(N,DMAX)

        bases = make_bases(
            y,qr,seed
        )

        R,M = get_banks(seed)

        original_dims = baseline_dims(seed)

        # Full 32-dimensional model:
        # exact orthogonal invariance control.

        full_original = fit_fixed(
            y,qr,
            np.full(K,DMAX)
        )

        for basis,O in bases.items():

            assert np.allclose(
                O.T@O,np.eye(DMAX),
                atol=1e-10
            )

            z = y@O

            # Information geometry preserved.

            gram_error = np.max(
                np.abs(
                    z@z.T-y@y.T
                )
            )

            assert gram_error<1e-8

            # Transform full model parameters
            # without fitting.

            q_rot,_,_,ll_rot = stable_posterior(
                z,
                full_original["W"]@O,
                full_original["logpi"]
            )

            exact_error = np.max(
                np.abs(
                    q_rot-full_original["q"]
                )
            )

            assert exact_error<1e-8

            # --------------------------------
            # A. Uniform capacities
            # --------------------------------

            models = {}

            for d in [8,10,12,16,32]:

                result = fit_fixed(
                    z,qr,
                    np.full(K,d)
                )

                models[f"Uniform{d}"] = (
                    result,"",np.nan
                )

            full = models["Uniform32"][0]

            rotation_records.append({

                "seed":seed,
                "basis":basis,

                "gram_error":gram_error,

                "exact_posterior_error":
                    exact_error,

                "refit_posterior_error":
                    np.max(
                        np.abs(
                            full["q"]
                            -full_original["q"]
                        )
                    ),

                "full_partition_agreement":
                    adjusted_rand_score(
                        full["q"].argmax(axis=1),
                        full_original["q"]
                        .argmax(axis=1)
                    ),

                "full_LL_gap":
                    full["ll"]
                    -full_original["ll"]
            })

            # --------------------------------
            # B. Dynamic dimensions
            # --------------------------------

            models["DynamicNative"] = (
                fit_dynamic(z,qr),
                "",
                np.nan
            )

            models["DynamicLocked"] = (
                fit_fixed(
                    z,qr,
                    original_dims["Dynamic"]
                ),
                "",
                np.nan
            )

            # Original winning capacity
            # allocation transferred unchanged.

            models["CrossLocked"] = (
                fit_fixed(
                    z,qr,
                    original_dims["CrossBank"]
                ),
                "",
                np.nan
            )

            # --------------------------------
            # C. Same random/matched banks
            # --------------------------------

            cache = {}

            RB = fit_bank(
                z,qr,qh,R,cache
            )

            MB = fit_bank(
                z,qr,qh,M,cache
            )

            selected,scores = cross_select(
                RB,MB
            )

            models["CrossReselect"] = (
                selected["result"],
                selected["name"],
                scores.max()
            )

            # All selections completed.
            # Pathology evaluation only below.

            for name,(result,chosen,score) in (
                models.items()
            ):

                evaluate(
                    basis,name,result,
                    qh,qr,seed,
                    chosen,score
                )

            for arm,bank in [
                ("Random",RB),
                ("Matched",MB)
            ]:

                for expert in bank:

                    result = expert["result"]

                    expert_records.append({

                        "seed":seed,
                        "basis":basis,
                        "arm":arm,
                        "expert":expert["name"],

                        "ARI":
                            adjusted_rand_score(
                                labels,
                                expert["pred"]
                            ),

                        "spot_dim":
                            (
                                result["q"]
                                @expert["dims"]
                            ).mean(),

                        
"LL":result["ll"],

                        "raw_clusters":
                            result["raw_clusters"],

                        "raw_min_size":
                            result["raw_min_size"],

                        "min_log_mass":
                            result["min_log_mass"],

                        "underflow_components":
                            result["underflow_components"],

                        "soft_extinct_components":
                            result["soft_extinct_components"]
                    })

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",index=False
            )

            pd.DataFrame(
                expert_records
            ).to_csv(
                OUT/"experts.csv",index=False
            )

            pd.DataFrame(
                rotation_records
            ).to_csv(
                OUT/"rotation_audit.csv",
                index=False
            )

# ==========================================
# 10. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby([
    "basis","method"
]).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    mean_dim=("mean_dim","mean"),
    spot_dim=("spot_dim","mean"),
    effective_rank=("effective_rank","mean"),
    rank95=("rank95","mean"),
    LL=("LL","mean")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E46 BASIS COMPARISON =====")

pivot = summary.pivot(
    index="basis",
    columns="method",
    values="ARI"
)

print(
    pivot.round(5).to_string()
)

# ==========================================
# 11. Basis-conditioned dynamic gains
# ==========================================

gains = pd.DataFrame({

    "DynamicGain":
        pivot.DynamicNative
        -pivot.Uniform8,

    "LockedGain":
        pivot.DynamicLocked
        -pivot.Uniform8,

    "CrossGain":
        pivot.CrossReselect
        -pivot.Uniform8,

    "ReselectionGain":
        pivot.CrossReselect
        -pivot.CrossLocked,

    "CrossVsFull":
        pivot.CrossReselect
        -pivot.Uniform32
})

gains.to_csv(
    OUT/"basis_gains.csv"
)

print("\n===== E46 CAPACITY GAINS =====")

print(
    gains.round(5).to_string()
)

# ==========================================
# 12. Complete expert distributions
# ==========================================

experts = pd.DataFrame(
    expert_records
)

print("\n===== E46 EXPERT DISTRIBUTIONS =====")

print(
    experts.groupby(
        ["basis","arm"]
    ).agg(
        mean_ARI=("ARI","mean"),
        std_ARI=("ARI","std"),
        min_ARI=("ARI","min"),
        max_ARI=("ARI","max"),
        spot_dim=("spot_dim","mean"),
        LL=("LL","mean")
    ).round(5).to_string()
)

# ==========================================
# 13. Uniform model rotation check
# ==========================================

print("\n===== E46 ROTATION INVARIANCE =====")

print(
    pd.DataFrame(rotation_records)
    .to_string(index=False)
)

print("\n===== E46 FULL 20 CLUSTERS =====")

print(
    summary[
        summary.clusters==K
    ].sort_values(
        "ARI",ascending=False
    ).head(20).round(5).to_string(index=False)
)


print("\n===== E46 COMPONENT COLLAPSE AUDIT =====")

print(
    experts.groupby(
        ["basis","arm"]
    ).agg(
        raw_clusters_min=(
            "raw_clusters","min"
        ),
        raw_clusters_mean=(
            "raw_clusters","mean"
        ),
        underflow_rate=(
            "underflow_components",
            lambda x:np.mean(x>0)
        ),
        mean_extinct_components=(
            "soft_extinct_components","mean"
        ),
        worst_log_mass=(
            "min_log_mass","min"
        )
    ).round(5).to_string()
)

print("\n===== E46 SELECTED MODEL COLLAPSE =====")

print(
    df.groupby(
        ["basis","method"]
    ).agg(
        raw_clusters=(
            "raw_clusters","min"
        ),
        underflow_components=(
            "underflow_components","mean"
        ),
        soft_extinct_components=(
            "soft_extinct_components","mean"
        ),
        min_log_mass=(
            "min_log_mass","min"
        )
    ).round(5).to_string()
)


print("\nFinished:",OUT)

