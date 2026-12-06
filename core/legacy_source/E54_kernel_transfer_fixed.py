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
BUDGET = K*AVG
STEPS = 64

HVG = 2000
PCA_DIM = 64

SEEDS = [42,123,2026]

MIN_DIM = 4
MAX_DIM = 32

ROUNDS = 5
PROPOSALS = 12

INITIAL_TOL = .25
FINAL_TOL = .35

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

OUT = Path("results/E54_kernel_transfer_fixed") / (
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
# 2. Reuse exact implementations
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
        "stable_allocate",
        "stable_fit"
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
        "choose2",
        "relation_mcc",
        "pack",
        "fit_candidate"
    ]
)

import_functions(
    "scripts/E53_direct_evidence.py",
    [
        "kernel_statistics",
        "kernel_score",
        "complete"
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

spacing = np.median(
    dist[:,1]
)

rows = np.repeat(
    np.arange(N),6
)

cols = idx[:,1:].ravel()

keep = (
    dist[:,1:].ravel()
    <=1.35*spacing
)

G = sparse.csr_matrix(
    (
        np.ones(keep.sum()),
        (
            rows[keep],
            cols[keep]
        )
    ),
    shape=(N,N)
)

G = G.maximum(G.T)

G = G+sparse.eye(
    N,format="csr"
)

degree = np.asarray(
    G.sum(axis=1)
).ravel()

P = sparse.diags(
    1./degree
)@G

# ==========================================
# 4. Capacity constraints
# ==========================================

def key(d):

    return tuple(
        np.asarray(d,dtype=int)
        .tolist()
    )


def initial_cost(d,mass):

    return float(mass@d)


def final_cost(model):

    return float(
        (
            model["raw"]
            @model["dims"]
        ).mean()
    )


def initial_feasible(
    d,mass,target
):

    return (

        d.sum()==BUDGET

        and d.min()>=MIN_DIM

        and d.max()<=MAX_DIM

        and abs(
            initial_cost(d,mass)
            -target
        )<=INITIAL_TOL+1e-12
    )


def neighbors(d,mass,target):

    result = []

    for a in range(K):

        if d[a]<=MIN_DIM:
            continue

        for b in range(K):

            if a==b:
                continue

            if d[b]>=MAX_DIM:
                continue

            new = d.copy()

            new[a] -= 1
            new[b] += 1

            if initial_feasible(
                new,mass,target
            ):

                result.append(
                    (new,a,b)
                )

    return result

# ==========================================
# 5. Kernel-guided objective
# ==========================================

def score_model(
    model,kernelB,root_cost
):

    model["B_KernelRNA"] = (
        kernel_score(
            model["pred"],
            kernelB
        )
    )

    model["spot_dim"] = (
        final_cost(model)
    )

    model["valid"] = (

        complete(model)

        and abs(
            model["spot_dim"]
            -root_cost
        )<=FINAL_TOL+1e-12
    )

    return model


def objective(model):

    if not model["valid"]:

        return -np.inf

    return model["B_KernelRNA"]

# ==========================================
# 6. Local proposal generator
# ==========================================

def local_proposals(
    current,mass,target,seen,
    count,rng
):

    pool = [

        (d,a,b)

        for d,a,b in neighbors(
            current,mass,target
        )

        if key(d) not in seen
    ]

    if not pool:

        return []

    ix = rng.permutation(
        len(pool)
    )[:count]

    return [
        pool[j] for j in ix
    ]

# ==========================================
# 7. Random search proposal generator
# ==========================================

def random_proposals(
    root,mass,target,seen,
    count,rng
):

    output = []

    visited = set(seen)

    for _ in range(10000):

        if len(output)>=count:
            break

        d = root.copy()

        # Random radius between one
        # and five valid rank transfers.

        radius = int(
            rng.integers(1,6)
        )

        for _ in range(radius):

            pool = neighbors(
                d,mass,target
            )

            if not pool:
                break

            d,_,_ = pool[
                rng.integers(len(pool))
            ]

        k = key(d)

        if k in visited:
            continue

        visited.add(k)

        output.append(
            (d,-1,-1)
        )

    return output

# ==========================================
# 8. Search on B only
# ==========================================

def search(
    arm,root,y,q0,qh,
    kernelB,seed,
    counts=None
):

    rng = np.random.default_rng(

        seed+54000

        if arm=="KernelLocal"

        else seed+55000
    )

    mass = q0.mean(axis=0)

    root_dims = root["dims"]

    target = initial_cost(
        root_dims,mass
    )

    root_cost = root["spot_dim"]

    current = root

    seen = {key(root_dims)}

    visited = []
    trace = []
    evaluated_counts = []

    for step in range(ROUNDS):

        old = current

        if arm=="KernelLocal":

            proposals = local_proposals(

                current["dims"],

                mass,target,seen,

                PROPOSALS,rng
            )

        else:

            proposals = random_proposals(

                root_dims,

                mass,target,seen,

                counts[step],rng
            )

            assert len(proposals)==counts[step]

        candidates = []

        for j,(d,a,b) in enumerate(
            proposals
        ):

            assert initial_feasible(
                d,mass,target
            )

            assert key(d) not in seen

            seen.add(key(d))

            model = fit_candidate(

                f"{arm}_S{step+1}_C{j}",

                y,q0,qh,d
            )

            model = score_model(
                model,kernelB,root_cost
            )

            model["arm"] = arm
            model["step"] = step+1

            model["removed"] = a
            model["added"] = b

            candidates.append(model)
            visited.append(model)

        # Select only by held-out B kernel.
        # Root/current remains a candidate.

        if candidates:

            current = max(
                [current]+candidates,
                key=objective
            )

        assert objective(current)>=(
            objective(old)-1e-12
        )

        accepted = current is not old

        evaluated_counts.append(
            len(candidates)
        )

        trace.append({

            "seed":seed,
            "arm":arm,
            "step":step+1,

            "evaluated":
                len(candidates),

            "valid":
                sum(
                    m["valid"]
                    for m in candidates
                ),

            "accepted":accepted,

            "selected":
                current["name"],

            "B_KernelRNA":
                current["B_KernelRNA"],

            "score_gain":
                current["B_KernelRNA"]
                -old["B_KernelRNA"],

            "spot_dim":
                current["spot_dim"],

            "rank_std":
                current["dims"].std(),

            "rank_transfers_from_root":
                np.abs(
                    current["dims"]
                    -root_dims
                ).sum()/2
        })

        print(
            seed,arm,
            "Round",step+1,
            "Evaluated",len(candidates),
            "Valid",trace[-1]["valid"],
            "B",round(
                current["B_KernelRNA"],7
            ),
            "Accepted",accepted,
            flush=True
        )

    return (
        current,
        visited,
        trace,
        evaluated_counts
    )

# ==========================================
# 9. Diagnostic metrics
# ==========================================

def rho(a,b):

    if len(a)<3:
        return np.nan

    if np.std(a)==0 or np.std(b)==0:
        return np.nan

    return spearmanr(
        a,b
    ).statistic


def relation_statistics(pred):

    counts = np.bincount(
        pred,minlength=K
    )

    return {

        "pair_fraction":
            choose2(counts).sum()/M,

        "max_fraction":
            counts.max()/N,

        "min_size":
            counts.min(),

        "clusters":
            np.count_nonzero(counts)
    }


def evaluate(
    model,labels,kernelC,mass
):

    pred = model["pred"]

    raw = model["raw"].argmax(
        axis=1
    )

    d = model["dims"]

    met = {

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

        "TrueMCC":
            relation_mcc(
                pred,labels
            ),

        "B_KernelRNA":
            model["B_KernelRNA"],

        "C_KernelRNA":
            kernel_score(
                pred,kernelC
            ),

        "raw_clusters":
            len(np.unique(raw)),

        "raw_min_size":
            np.bincount(
                raw,minlength=K
            ).min(),

        "valid":
            model["valid"],

        "spot_dim":
            final_cost(model),

        "initial_spot_dim":
            initial_cost(d,mass),

        "dim_std":
            d.std(),

        "total_dim":
            d.sum(),

        "LL":
            model["LL"],

        **relation_statistics(pred)
    }

    # Verify the exact relationship
    # between ARI and pairwise MCC.

    a = met["pair_fraction"]*M

    b = choose2(
        np.bincount(
            labels,minlength=K
        )
    ).sum()

    denominator = (
        .5*(a+b)-a*b/M
    )

    if denominator>1e-12:

        factor = np.sqrt(
            a*(1.-a/M)
            *b*(1.-b/M)
        )/denominator

        assert factor<=1.+1e-10

        assert abs(
            met["ARI"]
            -factor*met["TrueMCC"]
        )<1e-10

        met["ARI_MCC_factor"] = (
            factor
        )

    return met

# ==========================================
# 10. Main experiment
# ==========================================

records = []
visited_records = []
traces = []
allocation_records = []
correlations = []
matched_records = []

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

        mass = q0.mean(axis=0)

        kernelB = kernel_statistics(
            FB["RNA"]
        )

        # ------------------------------
        # Replay frozen E53 starting model
        # ------------------------------

        with np.load(
            E53/f"B_KernelRNA_K20_{seed}.npz"
        ) as f:

            assert np.array_equal(
                f["barcode"].astype(str),
                ids
            )

            dims = f[
                "dimensions"
            ].copy()

            expected = f[
                "prediction"
            ].copy()

        assert dims.sum()==BUDGET

        # Recover the actual E53 selected expert.
        old_metrics = pd.read_csv(
            E53/"metrics.csv"
        )

        selection = old_metrics[
            (old_metrics.seed==seed)
            &(old_metrics.method=="B_KernelRNA_K20")
        ]

        assert len(selection)==1

        selected_expert = str(
            selection.iloc[0]["selected"]
        )

        print(
            "E53 selected expert:",
            selected_expert,
            flush=True
        )

        # Cold fixed-capacity control.
        fixed_root = fit_candidate(
            "KernelFixedStart",
            y,q0,qh,dims
        )

        if selected_expert=="Dynamic8":

            # Replay the original dynamic EM path.
            result = stable_fit(
                y,q0,dims=None
            )

            assert np.array_equal(
                result["dims"],dims
            ),"Dynamic capacity replay mismatch"

            root = pack(
                "KernelStart",
                result,qh,result["dims"]
            )

        else:

            root = dict(fixed_root)
            root["name"] = "KernelStart"

        print(
            "Fixed replay agreement:",
            adjusted_rand_score(
                expected,fixed_root["pred"]
            ),
            flush=True
        )

        print(
            "Corrected replay agreement:",
            adjusted_rand_score(
                expected,root["pred"]
            ),
            flush=True
        )

        print(
            "Replay mismatched spots:",
            np.count_nonzero(
                root["pred"]!=expected
            ),
            flush=True
        )

        assert np.array_equal(
            root["pred"],
            expected
        ),"E53 corrected replay mismatch"

        # Verify posterior replay, not only labels.
        with np.load(
            E53/f"B_KernelRNA_K20_{seed}.npz"
        ) as f:

            raw_error = np.max(
                np.abs(
                    root["raw"]
                    -f["raw_posterior"]
                )
            )

            hr_error = np.max(
                np.abs(
                    root["hr"]
                    -f["posterior"]
                )
            )

        print(
            "Raw posterior replay error:",
            raw_error,
            "HR posterior replay error:",
            hr_error,
            flush=True
        )

        assert raw_error<1e-7
        assert hr_error<1e-7

        root = score_model(
            root,
            kernelB,
            final_cost(root)
        )

        assert root["valid"]

        fixed_root = score_model(
            fixed_root,
            kernelB,
            final_cost(root)
        )

        print(
            "Fixed capacity control valid:",
            fixed_root["valid"],
            flush=True
        )

        print(
            "\nROOT",seed,
            "Dimensions",dims.tolist(),
            "B",root["B_KernelRNA"],
            "Cost",root["spot_dim"],
            flush=True
        )

        # ------------------------------
        # Equal evaluation budget
        # ------------------------------

        local,lv,lt,counts = search(
            "KernelLocal",
            root,y,q0,qh,
            kernelB,seed
        )

        random,rv,rt,rcounts = search(
            "KernelRandom",
            root,y,q0,qh,
            kernelB,seed,
            counts=counts
        )

        assert counts==rcounts

        traces.extend(lt+rt)

        selected = {

            "KernelStart":root,

            "KernelFixedStart":fixed_root,

            "KernelLocal":local,

            "KernelRandom":random
        }

        # All unsupervised selections frozen.
        # C and labels enter only now.

        FC = make_features(
            XC,seed+2
        )

        kernelC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert len(
            np.unique(labels)
        )==K

        assert (labels>=0).all()

        # ------------------------------
        # Complete visited candidate audit
        # ------------------------------

        audit = []

        for model in [root]+lv+rv:

            met = evaluate(
                model,labels,kernelC,mass
            )

            row = {

                "seed":seed,

                "candidate":
                    model["name"],

                "arm":
                    model.get(
                        "arm","Root"
                    ),

                "step":
                    model.get("step",0),

                "removed":
                    model.get("removed",-1),

                "added":
                    model.get("added",-1),

                **met
            }

            visited_records.append(row)
            audit.append(row)

        # Retrospective oracle:
        # never feeds back into search.

        oracle = max(

            [
                m for m in [root]+lv+rv
                if m["valid"]
            ],

            key=lambda m:
                adjusted_rand_score(
                    labels,m["pred"]
                )
        )

        selected[
            "OracleVisited"
        ] = oracle

        # ------------------------------
        # Selected model summaries
        # ------------------------------

        oldbank = pd.read_csv(
            E53/"bank_audit.csv"
        )

        fixed = oldbank[
            (oldbank.seed==seed)
            &oldbank.expert.str.startswith(
                "Uniform"
            )
        ].copy()

        assert len(fixed)>0

        for method,model in selected.items():

            met = evaluate(
                model,labels,kernelC,mass
            )

            records.append({

                "seed":seed,
                "method":method,

                "selected":
                    model["name"],

                "supervised_diagnostic":
                    method=="OracleVisited",

                **met
            })

            # Descriptive capacity match.

            nearest = fixed.loc[
                (
                    fixed.mean_dim
                    -met["spot_dim"]
                ).abs().idxmin()
            ]

            matched_records.append({

                "seed":seed,
                "method":method,

                "spot_dim":
                    met["spot_dim"],

                "uniform_dim":
                    nearest.mean_dim,

                "capacity_gap":
                    met["spot_dim"]
                    -nearest.mean_dim,

                "ARI":
                    met["ARI"],

                "uniform_ARI":
                    nearest.ARI,

                "gain":
                    met["ARI"]
                    -nearest.ARI
            })

            np.savez_compressed(

                OUT/f"{method}_{seed}.npz",

                barcode=ids,

                prediction=model["pred"],

                posterior=model["hr"],

                raw_posterior=model["raw"],

                dimensions=model["dims"]
            )

            for k,d in enumerate(
                model["dims"]
            ):

                allocation_records.append({

                    "seed":seed,
                    "method":method,
                    "component":k,

                    "dimension":d,

                    "initial_mass":
                        mass[k]*N
                })

            print(
                "FINAL",seed,method,

                "ARI",
                round(met["ARI"],5),

                "B",
                round(
                    met["B_KernelRNA"],6
                ),

                "C",
                round(
                    met["C_KernelRNA"],6
                ),

                "Cost",
                round(met["spot_dim"],4),

                flush=True
            )

        # ------------------------------
        # Utility correlation on unseen
        # capacity configurations
        # ------------------------------

        audit = pd.DataFrame(audit)

        for arm in [
            "KernelLocal",
            "KernelRandom"
        ]:

            g = audit[
                audit.arm==arm
            ]

            for subset,part in [

                ("All",g),

                ("Valid",g[g.valid])
            ]:

                correlations.append({

                    "seed":seed,

                    "arm":arm,

                    "subset":subset,

                    "candidates":
                        len(part),

                    "B_ARI_rho":
                        rho(
                            part.B_KernelRNA,
                            part.ARI
                        ),

                    "B_C_rho":
                        rho(
                            part.B_KernelRNA,
                            part.C_KernelRNA
                        ),

                    "B_TrueMCC_rho":
                        rho(
                            part.B_KernelRNA,
                            part.TrueMCC
                        ),

                    "B_pairfraction_rho":
                        rho(
                            part.B_KernelRNA,
                            part.pair_fraction
                        ),

                    "B_spotdim_rho":
                        rho(
                            part.B_KernelRNA,
                            part.spot_dim
                        )
                })

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(
            visited_records
        ).to_csv(
            OUT/"visited.csv",
            index=False
        )

        pd.DataFrame(traces).to_csv(
            OUT/"search_trace.csv",
            index=False
        )

        pd.DataFrame(
            allocation_records
        ).to_csv(
            OUT/"allocation.csv",
            index=False
        )

        pd.DataFrame(
            correlations
        ).to_csv(
            OUT/"correlations.csv",
            index=False
        )

        pd.DataFrame(
            matched_records
        ).to_csv(
            OUT/"matched_capacity.csv",
            index=False
        )

# ==========================================
# 11. Final summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    "method"
).agg(

    ARI=("ARI","mean"),

    ARI_std=("ARI","std"),

    RawARI=("RawARI","mean"),

    NMI=("NMI","mean"),

    clusters=("clusters","min"),

    raw_clusters=(
        "raw_clusters","min"
    ),

    min_size=("min_size","min"),

    raw_min_size=(
        "raw_min_size","min"
    ),

    spot_dim=("spot_dim","mean"),

    dim_std=("dim_std","mean"),

    B_Kernel=("B_KernelRNA","mean"),

    C_Kernel=("C_KernelRNA","mean"),

    TrueMCC=("TrueMCC","mean"),

    pair_fraction=(
        "pair_fraction","mean"
    ),

    LL=("LL","mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E54 KERNEL CAPACITY SEARCH =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

# ==========================================
# 12. Paired improvements
# ==========================================

p = df.pivot(
    index="seed",
    columns="method",
    values="ARI"
)

p["DynamicPathGain"] = (
    p.KernelStart-p.KernelFixedStart
)

p["LocalGain"] = (
    p.KernelLocal-p.KernelStart
)

p["RandomGain"] = (
    p.KernelRandom-p.KernelStart
)

p["LocalVsRandom"] = (
    p.KernelLocal-p.KernelRandom
)

p["RemainingOracleGap"] = (
    p.OracleVisited-p.KernelLocal
)

p.to_csv(
    OUT/"paired_gains.csv"
)

print("\n===== E54 PAIRED CAPACITY GAINS =====")

print(
    p.round(5).to_string()
)

# ==========================================
# 13. New capacity utility correlations
# ==========================================

print("\n===== E54 NEW CAPACITY CORRELATIONS =====")

print(
    pd.DataFrame(
        correlations
    ).groupby(
        ["arm","subset"]
    ).mean(
        numeric_only=True
    ).drop(
        columns="seed"
    ).round(5).to_string()
)

# ==========================================
# 14. Search trajectory
# ==========================================

print("\n===== E54 SEARCH TRAJECTORY =====")

print(
    pd.DataFrame(traces).groupby(
        ["arm","step"]
    ).agg(

        evaluated=("evaluated","sum"),

        valid=("valid","sum"),

        accepted=("accepted","sum"),

        B_Kernel=("B_KernelRNA","mean"),

        transfers=(
            "rank_transfers_from_root",
            "mean"
        )

    ).round(5).to_string()
)

# ==========================================
# 15. Matched capacity comparison
# ==========================================

print("\n===== E54 MATCHED CAPACITY =====")

print(
    pd.DataFrame(
        matched_records
    ).groupby("method").mean(
        numeric_only=True
    ).drop(
        columns="seed"
    ).round(5).to_string()
)

print("\nFinished:",OUT)

