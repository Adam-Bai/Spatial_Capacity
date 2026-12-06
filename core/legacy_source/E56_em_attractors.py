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
from sklearn.metrics import adjusted_rand_score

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

HVG = 2000
PCA_DIM = 64

SEEDS = [42,123,2026]

METHODS = [
    "Native",
    "ColdFinal",
    "Reverse",
    "Shuffle2",
    "UniformThenFinal"
]

MAX_STEPS = 512
TOL = 1e-10

ALPHAS = np.linspace(0.,1.,21)

DATA = Path("data/external/BRCA1")

E51 = Path(
    "results/E51_spatial_capacity/"
    "20261129_145749"
)

E55 = Path(
    "results/E55_capacity_dynamics/"
    "20261130_141115"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E56_em_attractors") / (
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
# 2. Previous exact implementations
# ==========================================

def import_functions(path,names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes}==set(names)

    exec(
        compile(
            ast.Module(
                body=nodes,type_ignores=[]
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
        "load_counts","split_counts",
        "rms_scale","make_features",
        "gmm_q","fuse","whiten"
    ]
)

import_functions(
    "scripts/E55_capacity_dynamics.py",
    [
        "initialize",
        "transition",
        "aligned_distance"
    ]
)

X = load_counts()

# ==========================================
# 3. Identical spatial graph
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
# 4. Numerical distances
# ==========================================

def distance(q1,q2):

    return np.abs(
        q1-q2
    ).sum(axis=1).mean()


def support_jaccard(a,b):

    return (
        np.logical_and(a,b).sum()
        /np.logical_or(a,b).sum()
    )


def support_gap(y,q,mask):

    _,mu,_,_ = stable_statistics(
        y,initialize(q)
    )

    values = mu**2

    gaps = []

    for k in range(K):

        selected = values[k,mask[k]]
        omitted = values[k,~mask[k]]

        if len(omitted)==0:

            gaps.append(np.inf)

        else:

            gaps.append(
                selected.min()-omitted.max()
            )

    return np.asarray(gaps)

# ==========================================
# 5. Load E55 endpoint states
# ==========================================

def load_endpoint(name,seed,y):

    path = E55/f"{name}_{seed}.npz"

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        q = f["raw_posterior_192"].copy()

        dims = f["trajectory"][-1].copy()

    result = transition(
        y,initialize(q),dims
    )

    replay_error = distance(
        q,result["q"]
    )

    assert replay_error<1e-5, (
        "E55 endpoint replay mismatch",
        name,seed,replay_error
    )

    result["replay_error"] = (
        replay_error
    )

    return result

# ==========================================
# 6. Fixed-support EM
# ==========================================

def fixed_step(y,logq,mask):

    lognk,mu,_,_ = (
        stable_statistics(y,logq)
    )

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

        "logpi":logpi,

        "ll":ll,

        "mask":mask.copy()
    }


def fit_support(y,q0,mask):

    logq = initialize(q0)

    previous_ll = None

    for step in range(1,MAX_STEPS+1):

        old = np.exp(logq)

        result = fixed_step(
            y,logq,mask
        )

        logq = result["logq"]

        residual = distance(
            result["q"],old
        )

        max_residual = np.max(
            np.abs(result["q"]-old)
        )

        if previous_ll is not None:

            assert (
                result["ll"]
                >=previous_ll-1e-7
            )

        previous_ll = result["ll"]

        if (
            step>=2
            and residual<TOL
            and max_residual<1e-8
        ):

            break

    result["steps"] = step
    result["residual"] = residual

    result["max_residual"] = (
        max_residual
    )

    result["converged"] = (
        residual<TOL
        and max_residual<1e-8
    )

    return result

# ==========================================
# 7. Parameter coordinates
# ==========================================

def parameter_layout(mask):

    layout = []

    start = K-1

    for k in range(K):

        active = np.flatnonzero(
            mask[k]
        )

        index = np.arange(
            start,start+len(active)
        )

        layout.append(
            (active,index)
        )

        start += len(active)

    return layout,start


def pack_theta(state,layout):

    eta = (
        state["logpi"][:-1]
        -state["logpi"][-1]
    )

    weights = [

        state["W"][k,active]

        for k,(active,index)
        in enumerate(layout)
    ]

    return np.concatenate(
        [eta]+weights
    )


def unpack_theta(theta,layout):

    eta = np.r_[
        theta[:K-1],0.
    ]

    logpi = eta-logsumexp(eta)

    W = np.zeros(
        (K,DMAX)
    )

    for k,(active,index) in (
        enumerate(layout)
    ):

        W[k,active] = theta[index]

    return W,logpi


def parameter_update(
    theta,y,mask,layout
):

    W,logpi = unpack_theta(
        theta,layout
    )

    q,logq,_,_ = stable_posterior(
        y,W,logpi
    )

    state = fixed_step(
        y,logq,mask
    )

    return pack_theta(
        state,layout
    )

# ==========================================
# 8. Complete and missing information
# ==========================================

def information_matrices(y,state):

    q = state["q"]
    W = state["W"]

    pi = np.exp(
        state["logpi"]
    )

    nk = q.sum(axis=0)

    mask = state["mask"]

    layout,p = parameter_layout(mask)

    assert p==BUDGET+K-1

    # Complete information matrix.

    Ic = np.zeros((p,p))

    v = pi[:-1]

    Ic[:K-1,:K-1] = (
        N*(np.diag(v)-np.outer(v,v))
    )

    for k,(active,index) in (
        enumerate(layout)
    ):

        Ic[index,index] = nk[k]

    # Missing information:
    #
    # sum_i Cov_{z_i | y_i}
    #       [complete-data score]
    #
    # A common score offset may be
    # removed without changing covariance.

    expected = np.zeros((N,p))
    second = np.zeros((p,p))

    for k,(active,index) in (
        enumerate(layout)
    ):

        residual = (
            y[:,active]
            -W[k,active]
        )

        if k<K-1:

            idx = np.r_[
                k,index
            ]

            score = np.column_stack([
                np.ones(N),
                residual
            ])

        else:

            idx = index
            score = residual

        weighted = (
            q[:,k,None]*score
        )

        expected[:,idx] = weighted

        second[np.ix_(idx,idx)] = (
            score.T@weighted
        )

    Im = (
        second-expected.T@expected
    )

    Im = (Im+Im.T)/2

    return Ic,Im,layout

# ==========================================
# 9. EM Jacobian and stability
# ==========================================

def jacobian_audit(y,state,seed):

    Ic,Im,layout = (
        information_matrices(
            y,state
        )
    )

    # Symmetric matrix similar to
    # Ic^{-1} Im:
    #
    # B = Ic^{-1/2} Im Ic^{-1/2}
    #
    # Cholesky form avoids explicitly
    # forming a matrix inverse.

    L = np.linalg.cholesky(Ic)

    temp = solve_triangular(
        L,Im,lower=True
    )

    B = solve_triangular(
        L,temp.T,lower=True
    ).T

    B = (B+B.T)/2

    eigenvalues = np.linalg.eigvalsh(B)

    spectral_radius = np.max(
        np.abs(eigenvalues)
    )

    # Direct parameter-space Jacobian.

    J = np.linalg.solve(Ic,Im)

    # Verify the analytical Jacobian
    # against finite differences.

    theta = pack_theta(
        state,layout
    )

    update = parameter_update(
        theta,y,state["mask"],layout
    )

    parameter_residual = np.linalg.norm(
        update-theta
    )

    rng = np.random.default_rng(
        seed+56000
    )

    errors = []

    for _ in range(4):

        direction = rng.normal(
            size=len(theta)
        )

        direction /= np.linalg.norm(
            direction
        )

        eps = 1e-5

        plus = parameter_update(
            theta+eps*direction,
            y,state["mask"],layout
        )

        minus = parameter_update(
            theta-eps*direction,
            y,state["mask"],layout
        )

        fd = (
            plus-minus
        )/(2*eps)

        analytic = J@direction

        error = np.linalg.norm(
            fd-analytic
        )/max(
            np.linalg.norm(fd),
            np.linalg.norm(analytic),
            1e-12
        )

        errors.append(error)

    gaps = support_gap(
        y,state["q"],state["mask"]
    )

    return {

        "spectral_radius":
            spectral_radius,

        "lambda_min":
            eigenvalues.min(),

        "lambda_max":
            eigenvalues.max(),

        "information_gap":
            1.-eigenvalues.max(),

        "min_observed_information":
            np.linalg.eigvalsh(
                Ic-Im
            ).min(),

        "min_complete_information":
            np.linalg.eigvalsh(
                Ic
            ).min(),

        "parameter_residual":
            parameter_residual,

        "finite_difference_error":
            max(errors),

        "support_gap":
            gaps.min(),

        "support_locally_constant":
            bool(gaps.min()>1e-10),

        "locally_contracting_spectrum":
            bool(spectral_radius<1.-1e-8),

        "near_unit_eigenvalues":
            int(
                (
                    np.abs(
                        eigenvalues-1.
                    )<.01
                ).sum()
            )

    },eigenvalues

# ==========================================
# 10. Evaluation utilities
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K


def evaluate(state,qh,native):

    q = state["q"]

    pred = fuse(
        qh,q
    ).argmax(axis=1)

    raw = q.argmax(axis=1)

    return {

        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,raw
            ),

        "RawK":
            len(np.unique(raw)),

        "HRK":
            len(np.unique(pred)),

        "LL":state["ll"],

        "L1_native":
            distance(q,native["q"]),

        "AlignedL1_native":
            aligned_distance(
                q,native["q"]
            ),

        "Residual":
            state.get("residual",np.nan),

        "MaxResidual":
            state.get(
                "max_residual",np.nan
            ),

        "Steps":
            state.get("steps",0),

        "Converged":
            state.get("converged",False)
    }

# ==========================================
# 11. Main experiment
# ==========================================

support_records = []
cross_records = []
jacobian_records = []
basin_records = []
fixed_pair_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(
            X,seed
        )

        FA = make_features(XA,seed)

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)
        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        endpoints = {

            name:load_endpoint(
                name,seed,y
            )

            for name in METHODS
        }

        native = endpoints["Native"]
        dims = native["dims"]

        for name,state in (
            endpoints.items()
        ):

            assert np.array_equal(
                state["dims"],dims
            )

        # ----------------------------------
        # A. Support-set audit
        # ----------------------------------

        for name,state in (
            endpoints.items()
        ):

            mask = state["mask"]

            gap = support_gap(
                y,state["q"],mask
            )

            support_records.append({

                "seed":seed,
                "method":name,

                "same_support":
                    np.array_equal(
                        mask,
                        native["mask"]
                    ),

                "support_jaccard":
                    support_jaccard(
                        mask,
                        native["mask"]
                    ),

                "changed_coordinates":
                    np.logical_xor(
                        mask,
                        native["mask"]
                    ).sum(),

                "changed_components":
                    np.any(
                        mask!=native["mask"],
                        axis=1
                    ).sum(),

                "minimum_support_gap":
                    gap.min(),

                "endpoint_residual":
                    state["replay_error"],

                **evaluate(
                    state,qh,native
                )
            })

        # ----------------------------------
        # B. Cross-support experiment
        # ----------------------------------

        cross = {}

        for support_name,support_state in (
            endpoints.items()
        ):

            mask = support_state["mask"]

            for start_name,start_state in (
                endpoints.items()
            ):

                state = fit_support(
                    y,start_state["q"],
                    mask
                )

                cross[
                    support_name,start_name
                ] = state

                adaptive = transition(
                    y,
                    initialize(state["q"]),
                    dims
                )

                cross_records.append({

                    "seed":seed,

                    "support":support_name,

                    "start":start_name,

                    "adaptive_residual":
                        distance(
                            adaptive["q"],
                            state["q"]
                        ),

                    **evaluate(
                        state,qh,native
                    )
                })

                print(
                    seed,
                    "Support",support_name,
                    "Start",start_name,

                    "LL",
                    round(state["ll"],7),

                    "Residual",
                    "%.3e"%state["residual"],

                    "Converged",
                    state["converged"],

                    flush=True
                )

        # ----------------------------------
        # C. Distinct solutions with
        #    exactly the same support
        # ----------------------------------

        for support_name in METHODS:

            for i,a in enumerate(METHODS):

                for b in METHODS[i+1:]:

                    A = cross[support_name,a]
                    B = cross[support_name,b]

                    fixed_pair_records.append({

                        "seed":seed,

                        "support":
                            support_name,

                        "start_a":a,

                        "start_b":b,

                        "both_converged":
                            A["converged"]
                            and B["converged"],

                        "posterior_L1":
                            distance(
                                A["q"],B["q"]
                            ),

                        "aligned_L1":
                            aligned_distance(
                                A["q"],B["q"]
                            ),

                        "absolute_LL_gap":
                            abs(
                                A["ll"]
                                -B["ll"]
                            )
                    })

        # ----------------------------------
        # D. Jacobian audit for diagonal
        #    and Native-mask / Cold-start
        # ----------------------------------

        audit_keys = [
            (name,name)
            for name in METHODS
        ]

        audit_keys += [
            ("Native","ColdFinal"),
            ("ColdFinal","Native")
        ]

        for support_name,start_name in (
            audit_keys
        ):

            state = cross[
                support_name,start_name
            ]

            met,eigs = jacobian_audit(
                y,state,seed
            )

            jacobian_records.append({

                "seed":seed,

                "support":support_name,

                "start":start_name,

                "converged":
                    state["converged"],

                **met
            })

            np.save(
                OUT/
                f"JacobianSpectrum_"
                f"{support_name}_"
                f"{start_name}_{seed}.npy",

                eigs
            )

            print(
                seed,
                "JACOBIAN",
                support_name,start_name,

                "Rho",
                round(
                    met["spectral_radius"],8
                ),

                "SupportGap",
                "%.3e"%met["support_gap"],

                "FDerror",
                "%.3e"%
                met["finite_difference_error"],

                flush=True
            )

        # ----------------------------------
        # E. Basin scan along posterior
        #    interpolation Native / Cold
        # ----------------------------------

        qA = endpoints["Native"]["q"]

        qB = endpoints["ColdFinal"]["q"]

        for support_name in [
            "Native","ColdFinal"
        ]:

            mask = endpoints[
                support_name
            ]["mask"]

            endA = cross[
                support_name,"Native"
            ]

            endB = cross[
                support_name,"ColdFinal"
            ]

            separation = distance(
                endA["q"],endB["q"]
            )

            for alpha in ALPHAS:

                initial = (
                    (1.-alpha)*qA
                    +alpha*qB
                )

                state = fit_support(
                    y,initial,mask
                )

                da = distance(
                    state["q"],endA["q"]
                )

                db = distance(
                    state["q"],endB["q"]
                )

                if separation<1e-6:

                    basin = (
                        "Shared"
                        if min(da,db)<1e-6
                        else "Other"
                    )

                elif min(da,db)>1e-6:

                    basin = "Other"

                else:

                    basin = (
                        "Native"
                        if da<=db
                        else "ColdFinal"
                    )

                basin_records.append({

                    "seed":seed,

                    "support":
                        support_name,

                    "alpha":alpha,

                    "basin":basin,

                    "distance_A":da,

                    "distance_B":db,

                    "endpoint_separation":
                        separation,

                    **evaluate(
                        state,qh,native
                    )
                })

                print(
                    seed,
                    "BASIN",
                    support_name,

                    "Alpha",
                    round(alpha,3),

                    basin,

                    flush=True
                )

        # Save every completed seed.

        for filename,rows in [

            ("support_audit.csv",
             support_records),

            ("cross_support.csv",
             cross_records),

            ("jacobian.csv",
             jacobian_records),

            ("fixed_pairs.csv",
             fixed_pair_records),

            ("basin_scan.csv",
             basin_records)

        ]:

            pd.DataFrame(rows).to_csv(
                OUT/filename,index=False
            )

# ==========================================
# 12. Final summaries
# ==========================================

support = pd.DataFrame(
    support_records
)

cross = pd.DataFrame(
    cross_records
)

jacobian = pd.DataFrame(
    jacobian_records
)

pairs = pd.DataFrame(
    fixed_pair_records
)

basin = pd.DataFrame(
    basin_records
)

print("\n===== E56 SUPPORT AUDIT =====")

print(
    support.groupby("method").agg(

        SameSupport=("same_support","mean"),

        Jaccard=("support_jaccard","mean"),

        ChangedCoordinates=(
            "changed_coordinates","mean"
        ),

        ChangedComponents=(
            "changed_components","mean"
        ),

        MinGap=(
            "minimum_support_gap","min"
        ),

        ARI=("ARI","mean"),

        AlignedL1=(
            "AlignedL1_native","mean"
        )

    ).round(8).to_string()
)

print("\n===== E56 CROSS-SUPPORT ARI =====")

print(
    cross.groupby(
        ["support","start"]
    ).ARI.mean().unstack()
    .round(6).to_string()
)

print("\n===== E56 CROSS-SUPPORT DISTANCE =====")

print(
    cross.groupby(
        ["support","start"]
    ).AlignedL1_native.mean().unstack()
    .round(8).to_string()
)

print("\n===== E56 CROSS-SUPPORT CONVERGENCE =====")

print(
    cross.groupby("support").agg(

        converged=("Converged","sum"),

        runs=("Converged","size"),

        max_residual=("Residual","max"),

        max_adaptive_residual=(
            "adaptive_residual","max"
        )

    ).to_string()
)

print("\n===== E56 SAME SUPPORT MULTISTABILITY =====")

valid = pairs[
    pairs.both_converged
].copy()

valid["distinct"] = (
    valid.aligned_L1>1e-5
)

print(
    valid.groupby(
        ["seed","support"]
    ).agg(

        pairs=("distinct","size"),

        distinct_pairs=("distinct","sum"),

        max_distance=("aligned_L1","max"),

        max_LL_gap=("absolute_LL_gap","max")

    ).round(8).to_string()
)

print("\n===== E56 JACOBIAN AUDIT =====")

print(
    jacobian[
        [
            "seed",
            "support",
            "start",
            "converged",
            "spectral_radius",
            "information_gap",
            "support_gap",
            "parameter_residual",
            "finite_difference_error",
            "near_unit_eigenvalues"
        ]
    ].to_string(index=False)
)

print("\n===== E56 BASIN SCAN =====")

print(
    basin.groupby(
        ["seed","support","basin"]
    ).size().unstack(
        fill_value=0
    ).to_string()
)

print("\nFinished:",OUT)

