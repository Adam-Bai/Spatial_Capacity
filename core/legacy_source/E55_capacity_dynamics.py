import ast
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np
import pandas as pd

from scipy import sparse
from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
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

AVG = 8
BUDGET = K*AVG

STEPS = 64
TOTAL_STEPS = 192

HVG = 2000
PCA_DIM = 64

SEEDS = [42,123,2026]

SHUFFLES = 4

CHECKPOINTS = [
    1,8,16,32,64,80,96,128,192
]

DATA = Path("data/external/BRCA1")

E51 = Path(
    "results/E51_spatial_capacity/"
    "20261129_145749"
)

E53 = Path(
    "results/E53_direct_evidence/"
    "20261130_115020"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E55_capacity_dynamics") / (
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
# 2. Reuse previous exact implementations
# ==========================================

def import_functions(path,names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name in names
    ]

    assert {
        n.name for n in nodes
    } == set(names)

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
    "scripts/E46_basis_invariance_stable.py",
    [
        "stable_posterior",
        "stable_statistics",
        "stable_allocate"
    ]
)

import_functions(
    "scripts/E52_molecular_capacity.py",
    [
        "load_counts",
        "split_counts",
        "rms_scale",
        "make_features",
        "gmm_q",
        "fuse",
        "whiten",
        "choose2"
    ]
)

import_functions(
    "scripts/E53_direct_evidence.py",
    [
        "kernel_statistics",
        "kernel_score"
    ]
)

X = load_counts()

# ==========================================
# 3. Same physical spatial graph
# ==========================================

sp = pd.read_csv(
    E51/"spots.csv.gz",
    dtype={"barcode":str}
)

sp = sp[
    (sp.seed==42)
    &(sp.source=="CrossFrozen")
    &(sp.policy=="Uniform")
]

assert not sp.barcode.duplicated().any()

xy = sp.set_index(
    "barcode"
).loc[ids,["x","y"]].to_numpy()

dist,idx = cKDTree(xy).query(
    xy,k=7
)

spacing = np.median(dist[:,1])

rows = np.repeat(np.arange(N),6)
cols = idx[:,1:].ravel()

keep = (
    dist[:,1:].ravel()
    <=1.35*spacing
)

G = sparse.csr_matrix(
    (
        np.ones(keep.sum()),
        (rows[keep],cols[keep])
    ),
    shape=(N,N)
)

G = G.maximum(G.T)
G = G+sparse.eye(N,format="csr")

degree = np.asarray(
    G.sum(axis=1)
).ravel()

P = sparse.diags(1./degree)@G

# ==========================================
# 4. Stable EM state initialization
# ==========================================

def initialize(q0):

    logq = np.full_like(
        q0,-np.inf,dtype=float
    )

    np.log(
        q0,out=logq,
        where=q0>0
    )

    logq -= logsumexp(
        logq,axis=1,keepdims=True
    )

    return logq

# ==========================================
# 5. Capacity-conditioned EM operator
# ==========================================

def transition(y,logq,dims=None):

    lognk,mu,order,g = (
        stable_statistics(y,logq)
    )

    if dims is None:

        d = stable_allocate(g)

    else:

        d = np.asarray(
            dims,dtype=int
        ).copy()

    assert d.sum()==BUDGET
    assert (d>=4).all()
    assert (d<=DMAX).all()

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    for k in range(K):

        mask[k,order[k,:d[k]]] = True

    W = mu*mask

    logpi = (
        lognk-logsumexp(lognk)
    )

    q,newlogq,logits,ll = (
        stable_posterior(
            y,W,logpi
        )
    )

    return {
        "q":q,
        "logq":newlogq,
        "W":W,
        "mask":mask,
        "logpi":logpi,
        "dims":d,
        "ll":ll
    }

# ==========================================
# 6. Run one capacity trajectory
# ==========================================

def run_path(y,q0,schedule=None):

    logq = initialize(q0)

    trajectory = []
    snapshots = {}
    history = []

    final_dims = None

    for t in range(1,TOTAL_STEPS+1):

        if t<=STEPS:

            if schedule is None:

                d = None

            else:

                d = schedule[t-1]

        else:

            # All models share the same
            # final capacity after step 64.

            d = final_dims

        oldq = np.exp(logq)

        result = transition(
            y,logq,d
        )

        logq = result["logq"]

        trajectory.append(
            result["dims"].copy()
        )

        residual = np.abs(
            result["q"]-oldq
        ).sum(axis=1).mean()

        ll_change = (
            result["ll"]-history[-1]["LL"]
            if history else np.nan
        )

        # Native dynamic EM and the
        # common fixed-capacity tail
        # should be monotone in likelihood.

        if history:

            if schedule is None or t>STEPS:

                assert ll_change>=-1e-7, (
                    t,ll_change
                )

        history.append({
            "step":t,
            "LL":result["ll"],
            "LL_change":ll_change,
            "EM_residual":residual,
            "min_log_mass":
                logsumexp(
                    logq,axis=0
                ).min()
        })

        if t==STEPS:

            final_dims = (
                result["dims"].copy()
            )

        if t in CHECKPOINTS:

            snapshots[t] = {
                **result,
                "EM_residual":residual,
                "LL_change":ll_change
            }

    return {
        "trajectory":
            np.asarray(trajectory),
        "snapshots":snapshots,
        "history":history
    }

# ==========================================
# 7. Same-exposure trajectory interventions
# ==========================================

def make_schedules(native,seed):

    original = native[
        "trajectory"
    ][:STEPS].copy()

    dstar = original[-1].copy()

    schedules = {
        "Replay":original.copy()
    }

    # Reverse the first 63 updates.
    # The final capacity is untouched.

    reverse = original.copy()
    reverse[:-1] = original[:-1][::-1]

    schedules["Reverse"] = reverse

    for rep in range(SHUFFLES):

        rng = np.random.default_rng(
            seed+55000+rep
        )

        shuffle = original.copy()

        shuffle[:-1] = original[
            rng.permutation(STEPS-1)
        ]

        schedules[
            f"Shuffle{rep}"
        ] = shuffle

    schedules["ColdFinal"] = (
        np.repeat(
            dstar[None,:],
            STEPS,axis=0
        )
    )

    uniform = schedules[
        "ColdFinal"
    ].copy()

    uniform[:STEPS//2] = AVG

    schedules[
        "UniformThenFinal"
    ] = uniform

    for name,s in schedules.items():

        assert np.array_equal(
            s[-1],dstar
        )

        assert (
            s.sum(axis=1)==BUDGET
        ).all()

        if (
            name=="Replay"
            or name=="Reverse"
            or name.startswith("Shuffle")
        ):

            # Strong control:
            # same complete multiset
            # of capacity vectors.

            assert sorted(
                map(tuple,s)
            ) == sorted(
                map(tuple,original)
            )

            # Same cumulative exposure
            # for every component.

            assert np.array_equal(
                s.sum(axis=0),
                original.sum(axis=0)
            )

    return schedules

# ==========================================
# 8. Direct noncommutativity audit
# ==========================================

def commutator_audit(y,q0,native):

    path = native["trajectory"][:STEPS]

    # Select the two most different
    # observed capacity configurations.

    distances = np.abs(
        path[:,None,:]
        -path[None,:,:]
    ).sum(axis=2)

    a,b = np.unravel_index(
        distances.argmax(),
        distances.shape
    )

    da = path[a]
    db = path[b]

    logq = initialize(q0)

    qa = transition(y,logq,da)
    qab = transition(
        y,qa["logq"],db
    )

    qb = transition(y,logq,db)
    qba = transition(
        y,qb["logq"],da
    )

    return {
        "step_a":a+1,
        "step_b":b+1,

        "capacity_L1":
            np.abs(da-db).sum(),

        "commutator_L1":
            np.abs(
                qab["q"]-qba["q"]
            ).sum(axis=1).mean(),

        "partition_agreement":
            adjusted_rand_score(
                qab["q"].argmax(axis=1),
                qba["q"].argmax(axis=1)
            )
    }

# ==========================================
# 9. Prediction heads
# ==========================================

def fixed_mapping(qh,q):

    rows,cols = linear_sum_assignment(
        -(qh.T@q)
    )

    order = np.empty(K,dtype=int)
    order[rows] = cols

    return order


def fixed_fuse(qh,q,order):

    return (
        qh+q[:,order]
    )/2


def aligned_distance(q,reference):

    rows,cols = linear_sum_assignment(
        -(reference.T@q)
    )

    order = np.empty(K,dtype=int)
    order[rows] = cols

    return np.abs(
        reference-q[:,order]
    ).sum(axis=1).mean()

# ==========================================
# 10. Evaluation
# ==========================================

records = []
histories = []
commutators = []
selection_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(
            X,seed
        )

        FA = make_features(XA,seed)
        FB = make_features(XB,seed+1)

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)
        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        kernelB = kernel_statistics(
            FB["RNA"]
        )

        # ------------------------------
        # A. Original adaptive trajectory
        # ------------------------------

        native = run_path(
            y,q0,schedule=None
        )

        native64 = native[
            "snapshots"
        ][STEPS]

        # Exact replay of E53 Dynamic8.

        with np.load(
            E53/f"Dynamic8_{seed}.npz"
        ) as f:

            assert np.array_equal(
                f["barcode"].astype(str),
                ids
            )

            assert np.array_equal(
                native64["dims"],
                f["dimensions"]
            )

            assert np.allclose(
                native64["q"],
                f["raw_posterior"],
                atol=1e-8
            )

            assert np.array_equal(
                fuse(
                    qh,native64["q"]
                ).argmax(axis=1),
                f["prediction"]
            )

        print(
            seed,"E53 native replay passed",
            flush=True
        )

        schedules = make_schedules(
            native,seed
        )

        models = {"Native":native}

        # ------------------------------
        # B. Intervene on capacity order
        # ------------------------------

        for name,schedule in schedules.items():

            result = run_path(
                y,q0,schedule
            )

            models[name] = result

            if name=="Replay":

                for t in CHECKPOINTS:

                    assert np.allclose(
                        result[
                            "snapshots"
                        ][t]["q"],

                        native[
                            "snapshots"
                        ][t]["q"],

                        atol=1e-9
                    )

            print(
                seed,name,
                "LL64",
                result["snapshots"][64]["ll"],
                "LL192",
                result["snapshots"][192]["ll"],
                flush=True
            )

        # Verify the common final capacity.

        for name,model in models.items():

            assert np.array_equal(
                model["trajectory"][63:],
                native["trajectory"][63:]
            )

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",

                barcode=ids,

                trajectory=
                    model["trajectory"],

                raw_posterior_64=
                    model["snapshots"][64]["q"],

                raw_posterior_192=
                    model["snapshots"][192]["q"]
            )

        # Fixed alignment audit:
        # eliminates changing Hungarian
        # fusion maps as an explanation.

        order = fixed_mapping(
            qh,native64["q"]
        )

        # ------------------------------
        # C. Select path by B kernel only
        # ------------------------------

        candidates = [
            name for name in models
            if name!="Replay"
        ]

        chosen = {}

        for t in [64,192]:

            scores = {}

            for name in candidates:

                q = models[name][
                    "snapshots"
                ][t]["q"]

                pred = fuse(
                    qh,q
                ).argmax(axis=1)

                complete = (
                    len(np.unique(pred))==K
                    and len(np.unique(
                        q.argmax(axis=1)
                    ))==K
                )

                scores[name] = (
                    kernel_score(
                        pred,kernelB
                    )
                    if complete else -np.inf
                )

            best = max(
                scores,key=scores.get
            )

            assert np.isfinite(
                scores[best]
            )

            chosen[t] = best

        # Selection frozen.
        # C and pathology labels enter now.

        FC = make_features(XC,seed+2)

        kernelC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()
        assert len(np.unique(labels))==K

        commutators.append({
            "seed":seed,

            **commutator_audit(
                y,q0,native
            )
        })

        # ------------------------------
        # D. Path and convergence audit
        # ------------------------------

        for name,model in models.items():

            exposure = model[
                "trajectory"
            ][:64].sum(axis=0)

            native_exposure = native[
                "trajectory"
            ][:64].sum(axis=0)

            for item in model["history"]:

                histories.append({
                    "seed":seed,
                    "method":name,
                    **item
                })

            for t,state in (
                model["snapshots"].items()
            ):

                q = state["q"]

                ref = native[
                    "snapshots"
                ][t]

                qr = ref["q"]

                pred = fuse(
                    qh,q
                ).argmax(axis=1)

                fpred = fixed_fuse(
                    qh,q,order
                ).argmax(axis=1)

                native_pred = fuse(
                    qh,qr
                ).argmax(axis=1)

                raw = q.argmax(axis=1)

                records.append({

                    "seed":seed,
                    "method":name,
                    "step":t,

                    "ARI":
                        adjusted_rand_score(
                            labels,pred
                        ),

                    "FixedAlignARI":
                        adjusted_rand_score(
                            labels,fpred
                        ),

                    "RawARI":
                        adjusted_rand_score(
                            labels,raw
                        ),

                    "NMI":
                        normalized_mutual_info_score(
                            labels,pred
                        ),

                    "HR_K":
                        len(np.unique(pred)),

                    "Raw_K":
                        len(np.unique(raw)),

                    "B_Kernel":
                        kernel_score(
                            pred,kernelB
                        ),

                    "C_Kernel":
                        kernel_score(
                            pred,kernelC
                        ),

                    "LL":state["ll"],

                    "LL_gap":
                        state["ll"]-ref["ll"],

                    "EM_residual":
                        state["EM_residual"],

                    "PosteriorL1":
                        np.abs(q-qr)
                        .sum(axis=1).mean(),

                    "AlignedPosteriorL1":
                        aligned_distance(q,qr),

                    "TeacherAgreement":
                        adjusted_rand_score(
                            native_pred,pred
                        ),

                    "SpotDim":
                        (q@state["dims"]).mean(),

                    "ExposureDifference":
                        np.abs(
                            exposure
                            -native_exposure
                        ).sum()
                })

        for t,name in chosen.items():

            row = next(
                r for r in records
                if r["seed"]==seed
                and r["step"]==t
                and r["method"]==name
            )

            selection_records.append({
                **row,
                "selected_path":name
            })

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(histories).to_csv(
            OUT/"trajectory.csv",
            index=False
        )

        pd.DataFrame(commutators).to_csv(
            OUT/"commutator.csv",
            index=False
        )

        pd.DataFrame(selection_records).to_csv(
            OUT/"selection.csv",
            index=False
        )

# ==========================================
# 11. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby([
    "method","step"
]).agg(

    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    FixedAlignARI=("FixedAlignARI","mean"),

    HR_K=("HR_K","min"),
    Raw_K=("Raw_K","min"),

    B_Kernel=("B_Kernel","mean"),
    C_Kernel=("C_Kernel","mean"),

    LL=("LL","mean"),
    LL_gap=("LL_gap","mean"),

    Residual=("EM_residual","mean"),

    PosteriorL1=("PosteriorL1","mean"),

    AlignedL1=(
        "AlignedPosteriorL1","mean"
    ),

    TeacherAgreement=(
        "TeacherAgreement","mean"
    ),

    ExposureDifference=(
        "ExposureDifference","mean"
    )

).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E55 CAPACITY PATH RESULTS =====")

print(
    summary[
        summary.step.isin([64,128,192])
    ].round(6).to_string(index=False)
)

print("\n===== E55 NONCOMMUTATIVITY =====")

print(
    pd.DataFrame(commutators)
    .round(6).to_string(index=False)
)

print("\n===== E55 ARI TRAJECTORIES =====")

print(
    summary.pivot(
        index="method",
        columns="step",
        values="ARI"
    ).round(5).to_string()
)

print("\n===== E55 POSTERIOR PATH PERSISTENCE =====")

print(
    summary.pivot(
        index="method",
        columns="step",
        values="AlignedL1"
    ).round(6).to_string()
)

print("\n===== E55 KERNEL PATH SELECTION =====")

print(
    pd.DataFrame(selection_records)[
        [
            "seed","step",
            "selected_path","ARI","RawARI",
            "B_Kernel","C_Kernel",
            "EM_residual"
        ]
    ].round(6).to_string(index=False)
)

print("\nFinished:",OUT)

