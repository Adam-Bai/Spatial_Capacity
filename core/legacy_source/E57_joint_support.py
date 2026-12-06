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
from scipy.stats import spearmanr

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
BUDGET = K * AVG
STEPS = 64

MAX_STEPS = 512
TOL = 1e-10

HVG = 2000
PCA_DIM = 64

OLD_SEEDS = [42,123,2026]
NEW_SEEDS = [314,2718,1618]

SEEDS = OLD_SEEDS + NEW_SEEDS

ROUNDS = 4
POOL = 64
REFITS = 8

INITIAL_TOL = .25
FINAL_TOL = .35

MIN_DIM = 4
MAX_DIM = 32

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

OUT = Path("results/E57_joint_support") / (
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
# 2. Import verified previous functions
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
    "scripts/E46_basis_invariance_stable.py",
    [
        "stable_posterior",
        "stable_statistics",
        "stable_allocate",
        "stable_fit"
    ]
)

import_functions(
    "scripts/E52_molecular_capacity.py",
    [
        "load_counts","split_counts",
        "rms_scale","make_features",
        "gmm_q","fuse","whiten","choose2"
    ]
)

import_functions(
    "scripts/E53_direct_evidence.py",
    [
        "kernel_statistics",
        "kernel_score"
    ]
)

import_functions(
    "scripts/E55_capacity_dynamics.py",
    [
        "initialize",
        "fixed_mapping",
        "fixed_fuse"
    ]
)

import_functions(
    "scripts/E56_em_attractors.py",
    [
        "distance",
        "fixed_step",
        "fit_support"
    ]
)

X = load_counts()

# ==========================================
# 3. Original spatial graph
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

dist,idx = cKDTree(xy).query(xy,k=7)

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
# 4. Support and capacity utilities
# ==========================================

def dimensions(state):

    return state["mask"].sum(axis=1)


def spot_cost(state):

    return float(
        (state["q"]@dimensions(state)).mean()
    )


def initial_cost(mask,mass):

    return float(mass@mask.sum(axis=1))


def predictions(state,qh):

    raw = state["q"].argmax(axis=1)
    hr = fuse(qh,state["q"]).argmax(axis=1)

    return raw,hr


def complete(state,qh):

    raw,hr = predictions(state,qh)

    return (
        len(np.unique(raw))==K
        and len(np.unique(hr))==K
    )


def score(state,qh,kernel):

    _,hr = predictions(state,qh)

    return kernel_score(hr,kernel)


def mask_key(mask):

    return mask.tobytes()


def feasible(state,qh,mass,root):

    d = dimensions(state)

    return (
        state.get("converged",False)

        and d.sum()==BUDGET

        and d.min()>=MIN_DIM

        and d.max()<=MAX_DIM

        and complete(state,qh)

        and abs(
            initial_cost(state["mask"],mass)
            -initial_cost(root["mask"],mass)
        )<=INITIAL_TOL+1e-12

        and abs(
            spot_cost(state)-spot_cost(root)
        )<=FINAL_TOL+1e-12
    )

# ==========================================
# 5. Exact M-step coordinate gains
# ==========================================

def sufficient_statistics(y,state):

    lognk,mu,order,g = stable_statistics(
        y,state["logq"]
    )

    nk = np.exp(lognk)

    # Per-spot expected complete-data gain.

    gain = (
        .5*nk[:,None]*mu**2/N
    )

    logpi = (
        lognk-logsumexp(lognk)
    )

    return mu,logpi,gain

# ==========================================
# 6. Enumerate feasible support swaps
# ==========================================

def swap_candidates(
    state,mass,root,gain,within_only
):

    mask = state["mask"]
    d = dimensions(state)

    active = np.flatnonzero(mask.ravel())
    inactive = np.flatnonzero(~mask.ravel())

    removed = np.repeat(
        active,len(inactive)
    )

    added = np.tile(
        inactive,len(active)
    )

    ka = removed//DMAX
    kb = added//DMAX

    within = ka==kb

    valid = (
        within
        | (
            (d[ka]>MIN_DIM)
            &(d[kb]<MAX_DIM)
        )
    )

    if within_only:

        valid &= within

    # Match initial posterior-weighted
    # capacity to the root.

    newcost = (
        initial_cost(mask,mass)
        -mass[ka]+mass[kb]
    )

    target = initial_cost(
        root["mask"],mass
    )

    valid &= (
        np.abs(newcost-target)
        <=INITIAL_TOL+1e-12
    )

    removed = removed[valid]
    added = added[valid]
    within = within[valid]

    flatgain = gain.ravel()

    barrier = (
        flatgain[removed]
        -flatgain[added]
    )

    return pd.DataFrame({
        "removed":removed,
        "added":added,
        "within":within,
        "barrier":barrier
    })

# ==========================================
# 7. Equal-budget proposal pools
# ==========================================

def sample_group(
    candidates,count,rng,
    state,seen
):

    candidates = candidates.sort_values(
        "barrier",kind="stable"
    )

    order = candidates.index.to_numpy()

    first = count//2

    # Half low-barrier proposals,
    # half randomly sampled proposals.

    chosen = []

    def add_from(index,count_needed):

        accepted = 0

        for i in index:

            row = candidates.loc[i]

            mask = state["mask"].copy()

            mask.ravel()[
                int(row.removed)
            ] = False

            mask.ravel()[
                int(row.added)
            ] = True

            key = mask_key(mask)

            if key in seen:

                continue

            seen.add(key)

            chosen.append({
                "mask":mask,
                "removed":int(row.removed),
                "added":int(row.added),
                "within":bool(row.within),
                "barrier":float(row.barrier)
            })

            accepted += 1

            if accepted>=count_needed:
                break

    add_from(order,first)

    remaining = count-len(chosen)

    if remaining>0:

        add_from(
            rng.permutation(order),
            remaining
        )

    assert len(chosen)==count, (
        "Insufficient unique proposals",
        len(chosen),count
    )

    return chosen


def make_pool(
    state,root,mass,gain,
    within_only,rng,seen
):

    candidates = swap_candidates(
        state,mass,root,
        gain,within_only
    )

    if within_only:

        return sample_group(
            candidates,POOL,rng,
            state,seen
        )

    a = sample_group(
        candidates[candidates.within],
        POOL//2,rng,state,seen
    )

    b = sample_group(
        candidates[~candidates.within],
        POOL//2,rng,state,seen
    )

    return a+b

# ==========================================
# 8. One-step kernel screening
# ==========================================

def screen(
    y,state,proposal,
    mu,logpi,qh,kernelB
):

    W = mu*proposal["mask"]

    q,logq,logits,ll = stable_posterior(
        y,W,logpi
    )

    pred = fuse(qh,q).argmax(axis=1)

    proposal["screen_score"] = (
        kernel_score(pred,kernelB)
    )

    proposal["screen_LL"] = ll

    # Verify the exact EM identity.
    #
    # Delta LL = Delta Q + KL
    #
    # Up to numerical fixed-point error.

    kl = np.sum(
        state["q"]*
        (state["logq"]-logq)
    )/N

    predicted_change = (
        -proposal["barrier"]+kl
    )

    actual_change = ll-state["ll"]

    error = abs(
        actual_change-predicted_change
    )

    assert error<1e-6, (
        "EM identity mismatch",
        error
    )

    proposal["identity_error"] = error

    return proposal

# ==========================================
# 9. Joint support optimization
# ==========================================

def search(
    method,y,qh,mass,
    root,kernelB,seed
):

    current = root

    seen = {
        mask_key(root["mask"])
    }

    traces = []
    audits = []

    current_score = score(
        root,qh,kernelB
    )

    within_only = (
        method=="WithinKernel"
    )

    for step in range(1,ROUNDS+1):

        rng = np.random.default_rng(
            seed+57000+step
        )

        mu,logpi,gain = (
            sufficient_statistics(
                y,current
            )
        )

        proposals = make_pool(
            current,root,mass,
            gain,within_only,rng,seen
        )

        proposals = [

            screen(
                y,current,p,
                mu,logpi,qh,kernelB
            )

            for p in proposals
        ]

        # Different proposal ranking.
        # Same complete fitting budget.

        if method in [
            "WithinKernel",
            "JointKernel"
        ]:

            shortlist = sorted(
                proposals,
                key=lambda p:
                    p["screen_score"],
                reverse=True
            )[:REFITS]

        elif method=="JointBarrier":

            shortlist = sorted(
                proposals,
                key=lambda p:p["barrier"]
            )[:REFITS]

        elif method=="JointRandom":

            shortlist = [

                proposals[i]

                for i in rng.permutation(
                    len(proposals)
                )[:REFITS]
            ]

        else:

            raise ValueError(method)

        assert len(shortlist)==REFITS

        best = current
        best_score = current_score
        best_move = None

        for j,p in enumerate(shortlist):

            # Freeze the proposed support.
            # Refit continuous parameters.

            state = fit_support(
                y,current["q"],p["mask"]
            )

            assert np.array_equal(
                state["mask"],p["mask"]
            )

            valid = feasible(
                state,qh,mass,root
            )

            final_score = score(
                state,qh,kernelB
            )

            raw,pred = predictions(
                state,qh
            )

            audits.append({
                "seed":seed,
                "method":method,
                "round":step,
                "candidate":j,

                "within":p["within"],

                "removed_component":
                    p["removed"]//DMAX,

                "removed_coordinate":
                    p["removed"]%DMAX,

                "added_component":
                    p["added"]//DMAX,

                "added_coordinate":
                    p["added"]%DMAX,

                "barrier":p["barrier"],

                "screen_score":
                    p["screen_score"],

                "B_Kernel":final_score,

                "LL":state["ll"],

                "valid":valid,

                "converged":
                    state["converged"],

                "spot_dim":
                    spot_cost(state),

                "prediction":pred,

                "raw_prediction":raw
            })

            if valid and (
                final_score>best_score+1e-12
            ):

                best = state
                best_score = final_score
                best_move = p

        accepted = best is not current

        traces.append({
            "seed":seed,
            "method":method,
            "round":step,

            "screened":len(proposals),

            "refitted":len(shortlist),

            "accepted":accepted,

            "cross_transfer":
                bool(
                    accepted
                    and not best_move["within"]
                ),

            "B_Kernel":best_score,

            "kernel_gain":
                best_score-current_score,

            "spot_dim":spot_cost(best),

            "changed_coordinates":
                np.logical_xor(
                    best["mask"],
                    root["mask"]
                ).sum(),

            "dimension_L1":
                np.abs(
                    dimensions(best)
                    -dimensions(root)
                ).sum(),

            "max_identity_error":
                max(
                    p["identity_error"]
                    for p in proposals
                )
        })

        print(
            seed,method,
            "Round",step,
            "Accepted",accepted,
            "Cross",traces[-1]["cross_transfer"],
            "B",round(best_score,7),
            "DimL1",traces[-1]["dimension_L1"],
            flush=True
        )

        current = best
        current_score = best_score

    return current,traces,audits

# ==========================================
# 10. Final evaluation
# ==========================================

def evaluate(
    state,root,qh,order,
    labels,kernelB,kernelC,
    mass,seed,method
):

    raw,pred = predictions(
        state,qh
    )

    fpred = fixed_fuse(
        qh,state["q"],order
    ).argmax(axis=1)

    d = dimensions(state)

    return {
        "seed":seed,

        "split":
            "Development"
            if seed in OLD_SEEDS
            else "Fresh",

        "method":method,

        "ARI":adjusted_rand_score(
            labels,pred
        ),

        "RawARI":adjusted_rand_score(
            labels,raw
        ),

        "FixedAlignARI":
            adjusted_rand_score(
                labels,fpred
            ),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "HR_K":len(np.unique(pred)),

        "Raw_K":len(np.unique(raw)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "B_Kernel":
            kernel_score(pred,kernelB),

        "C_Kernel":
            kernel_score(pred,kernelC),

        "LL":state["ll"],

        "total_dim":d.sum(),

        "spot_dim":spot_cost(state),

        "initial_spot_dim":
            initial_cost(state["mask"],mass),

        "dim_std":d.std(),

        "dimension_L1":
            np.abs(
                d-dimensions(root)
            ).sum(),

        "changed_coordinates":
            np.logical_xor(
                state["mask"],
                root["mask"]
            ).sum(),

        "changed_components":
            np.any(
                state["mask"]!=root["mask"],
                axis=1
            ).sum(),

        "converged":
            state.get("converged",np.nan),

        "residual":
            state.get("residual",np.nan)
    }

# ==========================================
# 11. Main
# ==========================================

records = []
trace_records = []
candidate_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(X,seed)

        FA = make_features(XA,seed)
        FB = make_features(XB,seed+1)

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)
        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        mass = q0.mean(axis=0)

        kernelB = kernel_statistics(
            FB["RNA"]
        )

        native = stable_fit(
            y,q0,dims=None
        )

        # Development replay audit.

        if seed in OLD_SEEDS:

            with np.load(
                E53/f"Dynamic8_{seed}.npz"
            ) as f:

                assert np.array_equal(
                    f["barcode"].astype(str),
                    ids
                )

                assert np.array_equal(
                    native["dims"],
                    f["dimensions"]
                )

                assert np.allclose(
                    native["q"],
                    f["raw_posterior"],
                    atol=1e-8
                )

        # Freeze and converge native support.

        root = fit_support(
            y,native["q"],native["mask"]
        )

        assert root["converged"]

        assert feasible(
            root,qh,mass,root
        ), (
            "Native root is not complete",
            seed
        )

        order = fixed_mapping(
            qh,root["q"]
        )

        uniform = stable_fit(
            y,q0,
            dims=np.full(K,AVG)
        )

        cold = stable_fit(
            y,q0,
            dims=dimensions(root)
        )

        selected = {
            "Uniform8":uniform,
            "ColdFinal":cold,
            "Native":root
        }

        audits = []

        for method in [
            "WithinKernel",
            "JointKernel",
            "JointBarrier",
            "JointRandom"
        ]:

            state,trace,audit = search(
                method,y,qh,mass,
                root,kernelB,seed
            )

            selected[method] = state

            trace_records.extend(trace)
            audits.extend(audit)

        # Release the learned support.
        # Keep the learned dimensions but
        # restore ordinary adaptive top-d EM.

        joint = selected["JointKernel"]

        released = stable_fit(
            y,joint["q"],
            dims=dimensions(joint)
        )

        selected["JointRelease64"] = released

        # All selections frozen.
        # C and pathology enter only here.

        FC = make_features(XC,seed+2)

        kernelC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()
        assert len(np.unique(labels))==K

        for row in audits:

            pred = row.pop("prediction")
            raw = row.pop("raw_prediction")

            row["ARI"] = adjusted_rand_score(
                labels,pred
            )

            row["RawARI"] = adjusted_rand_score(
                labels,raw
            )

            row["C_Kernel"] = kernel_score(
                pred,kernelC
            )

            row["split"] = (
                "Development"
                if seed in OLD_SEEDS
                else "Fresh"
            )

            candidate_records.append(row)

        for name,state in selected.items():

            row = evaluate(
                state,root,qh,order,
                labels,kernelB,kernelC,
                mass,seed,name
            )

            records.append(row)

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                posterior=fuse(qh,state["q"]),
                raw_posterior=state["q"],
                prediction=predictions(
                    state,qh
                )[1],
                dimensions=dimensions(state),
                mask=state["mask"],
                W=state["W"]
            )

            print(
                "FINAL",seed,name,
                "ARI",round(row["ARI"],6),
                "RawARI",round(row["RawARI"],6),
                "K",row["HR_K"],
                "RawK",row["Raw_K"],
                "B",round(row["B_Kernel"],7),
                "C",round(row["C_Kernel"],7),
                "DimL1",row["dimension_L1"],
                flush=True
            )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",index=False
        )

        pd.DataFrame(trace_records).to_csv(
            OUT/"search_trace.csv",index=False
        )

        pd.DataFrame(candidate_records).to_csv(
            OUT/"candidates.csv",index=False
        )

# ==========================================
# 12. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["split","method"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    FixedAlignARI=("FixedAlignARI","mean"),
    NMI=("NMI","mean"),
    HR_K=("HR_K","min"),
    Raw_K=("Raw_K","min"),
    min_size=("min_size","min"),
    spot_dim=("spot_dim","mean"),
    dimension_L1=("dimension_L1","mean"),
    changed_coordinates=(
        "changed_coordinates","mean"
    ),
    B_Kernel=("B_Kernel","mean"),
    C_Kernel=("C_Kernel","mean"),
    LL=("LL","mean")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E57 JOINT SUPPORT LEARNING =====")

print(
    summary.round(6).to_string(index=False)
)

# ==========================================
# 13. Paired mechanism effects
# ==========================================

p = df.pivot(
    index=["split","seed"],
    columns="method",
    values="ARI"
)

p["SupportGain"] = (
    p.WithinKernel-p.Native
)

p["DimensionGain"] = (
    p.JointKernel-p.WithinKernel
)

p["JointGain"] = (
    p.JointKernel-p.Native
)

p["KernelVsRandom"] = (
    p.JointKernel-p.JointRandom
)

p["KernelVsBarrier"] = (
    p.JointKernel-p.JointBarrier
)

p["ReleaseEffect"] = (
    p.JointRelease64-p.JointKernel
)

p.to_csv(
    OUT/"paired_gains.csv"
)

print("\n===== E57 PAIRED GAINS =====")

print(p.round(6).to_string())

print("\n===== E57 MEAN PAIRED GAINS =====")

print(
    p.groupby(level="split")
    .mean().round(6).to_string()
)

# ==========================================
# 14. Proposal utility correlations
# ==========================================

cand = pd.DataFrame(candidate_records)

corr = []

def rho(a,b):

    if len(a)<3:
        return np.nan

    if np.std(a)==0 or np.std(b)==0:
        return np.nan

    return spearmanr(a,b).statistic

for keys,g in cand[
    cand.valid
].groupby(
    ["split","seed","method"]
):

    split,seed,method = keys

    corr.append({
        "split":split,
        "seed":seed,
        "method":method,
        "candidates":len(g),

        "Screen_Final":
            rho(g.screen_score,g.B_Kernel),

        "Screen_ARI":
            rho(g.screen_score,g.ARI),

        "Kernel_ARI":
            rho(g.B_Kernel,g.ARI),

        "Kernel_Audit":
            rho(g.B_Kernel,g.C_Kernel),

        "Barrier_ARI":
            rho(-g.barrier,g.ARI)
    })

corr = pd.DataFrame(corr)

corr.to_csv(
    OUT/"correlations.csv",index=False
)

print("\n===== E57 PROPOSAL CORRELATIONS =====")

if len(corr):

    print(
        corr.groupby(
            ["split","method"]
        ).mean(
            numeric_only=True
        ).drop(
            columns="seed"
        ).round(6).to_string()
    )

# ==========================================
# 15. Accepted moves
# ==========================================

trace = pd.DataFrame(trace_records)

trace["split"] = np.where(
    trace.seed.isin(OLD_SEEDS),
    "Development",
    "Fresh"
)

print("\n===== E57 ACCEPTED MOVES =====")

print(
    trace.groupby(
        ["split","method"]
    ).agg(
        screened=("screened","sum"),
        refitted=("refitted","sum"),
        accepted=("accepted","sum"),
        cross_transfers=(
            "cross_transfer","sum"
        ),
        max_identity_error=(
            "max_identity_error","max"
        )
    ).to_string()
)

print("\nFinished:",OUT)

