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

HVG = 2000
PCA_DIM = 64

BANK_SIZE = 16
POOL_SIZE = 1024

SEEDS = [42,123,2026]

UNIFORM_DIMS = [
    4,6,7,8,9,10,11,12,
    13,14,16,20,24,32
]

# Fixed before seeing pathology evaluation.
TAU_COUNT = 1000.

DATA = Path("data/external/BRCA1")

E51 = Path(
    "results/E51_spatial_capacity/"
    "20261129_145749"
)

E52 = Path(
    "results/E52_molecular_capacity/"
    "20261129_150539"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E53_direct_evidence") / (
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
# 2. Reuse E52 and stable EM functions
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
        "load_counts",
        "split_counts",
        "rms_scale",
        "make_features",
        "gmm_q",
        "fuse",
        "whiten",
        "reference_partitions",
        "choose2",
        "relation_mcc",
        "agreement",
        "make_dimension_bank",
        "pack",
        "fit_candidate",
        "rho"
    ]
)

X = load_counts()

# ==========================================
# 3. Exact E52 spatial graph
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
# 4. Continuous relational kernel
# ==========================================

def kernel_statistics(z):

    z = np.asarray(z,dtype=float)

    z = z-z.mean(axis=0)

    # Equalize PCA coordinate variances.
    # No pathology information used.

    std = np.sqrt(
        np.mean(z*z,axis=0)
    )

    z = z/np.maximum(std,1e-12)

    norm2 = np.sum(z*z,axis=1)

    # Sum of off-diagonal kernel entries.

    b = .5*(
        np.sum(z.sum(axis=0)**2)
        -norm2.sum()
    )

    # Sum of squared off-diagonal entries.

    ss = .5*(
        np.sum((z.T@z)**2)
        -np.sum(norm2**2)
    )

    return {
        "z":z,
        "norm2":norm2.sum(),
        "b":b,
        "ss":ss
    }


def kernel_score(pred,stats):

    z = stats["z"]

    counts = np.bincount(
        pred,minlength=K
    )

    a = choose2(counts).sum()

    sums = np.zeros(
        (K,z.shape[1])
    )

    np.add.at(sums,pred,z)

    c = .5*(
        np.sum(sums*sums)
        -stats["norm2"]
    )

    b = stats["b"]
    ss = stats["ss"]

    numerator = c-a*b/M

    den = np.sqrt(
        max(a-a*a/M,0.)
        *max(ss-b*b/M,0.)
    )

    if den<=1e-12:
        return 0.

    return numerator/den

# ==========================================
# 5. Held-out molecular prediction
# ==========================================

def background_profile(XA):

    counts = np.asarray(
        XA.sum(axis=0),
        dtype=float
    ).ravel()

    counts += .5

    return counts/counts.sum()


def fit_profiles(XA,pred,p0):

    H = sparse.csr_matrix(
        (
            np.ones(N),
            (pred,np.arange(N))
        ),
        shape=(K,N)
    )

    counts = (H@XA).toarray()

    rates = (
        counts
        +TAU_COUNT*p0[None,:]
    )

    rates /= rates.sum(
        axis=1,keepdims=True
    )

    logratio = (
        np.log(rates)
        -np.log(p0)[None,:]
    )

    assert np.isfinite(logratio).all()

    return logratio


def prepare_counts(V):

    coo = V.tocoo()

    depth = np.asarray(
        V.sum(axis=1)
    ).ravel()

    return {
        "row":coo.row,
        "col":coo.col,
        "data":coo.data.astype(float),
        "depth":depth
    }


def count_score(pred,logratio,view):

    rr = view["row"]
    cc = view["col"]

    weight = (
        view["data"]
        *logratio[pred[rr],cc]
    )

    gain = np.bincount(
        rr,weights=weight,minlength=N
    )

    depth = view["depth"]

    valid = depth>0

    # Equal weight per nonempty spot.
    spot_score = np.mean(
        gain[valid]/depth[valid]
    )

    # Equal weight per observed molecule.
    umi_score = (
        gain.sum()/depth.sum()
    )

    return spot_score,umi_score

# ==========================================
# 6. Complete K20 constraint
# ==========================================

def complete(model):

    return (
        len(np.unique(model["pred"]))==K
        and len(np.unique(
            model["raw"].argmax(axis=1)
        ))==K
    )


def evidence_score(
    model,refs,kernels,count_view,prefix
):

    pred = model["pred"]

    all_refs = (
        refs["RNA"]+refs["Multi"]
    )

    model[prefix+"_ARI"] = agreement(
        pred,all_refs,"ARI"
    )

    model[prefix+"_MCC"] = agreement(
        pred,all_refs,"MCC"
    )

    model[prefix+"_RNA"] = agreement(
        pred,refs["RNA"],"MCC"
    )

    model[prefix+"_Multi"] = agreement(
        pred,refs["Multi"],"MCC"
    )

    for kind in ["RNA","Multi"]:

        model[prefix+"_Kernel"+kind] = (
            kernel_score(pred,kernels[kind])
        )

    spot,umi = count_score(
        pred,
        model["logratio"],
        count_view
    )

    model[prefix+"_CountSpot"] = spot
    model[prefix+"_CountUMI"] = umi

# ==========================================
# 7. Evaluation utilities
# ==========================================

SCORES = [
    "A_Medoid",
    "B_ARI",
    "B_MCC",
    "B_RNA",
    "B_Multi",
    "B_KernelRNA",
    "B_KernelMulti",
    "B_CountSpot",
    "B_CountUMI"
]

records = []
bank_records = []
correlations = []
matched_records = []
replay_records = []

# ==========================================
# 8. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(X,seed)

        FA = make_features(XA,seed)
        FB = make_features(XB,seed+1)

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)
        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        # ------------------------------
        # A. Same dynamic capacity bank
        # ------------------------------

        result = stable_fit(
            y,q0,dims=None
        )

        dims = result["dims"]

        assert dims.sum()==BUDGET

        dynamic = pack(
            "Dynamic8",result,qh,dims
        )

        frozen = fit_candidate(
            "Frozen8",y,q0,qh,dims
        )

        bank = [frozen]

        for name,d in make_dimension_bank(
            dims,q0,seed
        ):

            bank.append(
                fit_candidate(
                    name,y,q0,qh,d
                )
            )

        for i,model in enumerate(bank):

            others = [
                m["pred"]
                for j,m in enumerate(bank)
                if i!=j
            ]

            model["A_Medoid"] = agreement(
                model["pred"],others,"ARI"
            )

        # Fixed capacity curve.
        # Used only for fair comparison.

        uniform = {}

        for d in UNIFORM_DIMS:

            uniform[d] = fit_candidate(
                f"Uniform{d}",y,q0,qh,
                np.full(K,d)
            )

        # Additional equal-total-budget
        # candidates for guarded selection.

        expanded = bank+[
            dynamic,uniform[8]
        ]

        all_models = (
            bank+[dynamic]
            +list(uniform.values())
        )

        for model in [
            dynamic,uniform[8]
        ]:

            model["A_Medoid"] = agreement(
                model["pred"],
                [m["pred"] for m in bank],
                "ARI"
            )

        # ------------------------------
        # B. Evidence for capacity choice
        # ------------------------------

        refsB = reference_partitions(
            FB,seed+100
        )

        kernelsB = {
            name:kernel_statistics(z)
            for name,z in FB.items()
        }

        countB = prepare_counts(XB)
        p0 = background_profile(XA)

        for model in all_models:

            model["logratio"] = fit_profiles(
                XA,model["pred"],p0
            )

            evidence_score(
                model,refsB,
                kernelsB,countB,"B"
            )

        valid = [
            m for m in expanded
            if complete(m)
        ]

        assert len(valid)>0

        print(
            seed,
            "Bank",len(bank),
            "Complete candidates",len(valid),
            flush=True
        )

        selected = {
            "Dynamic8":dynamic,
            "Frozen8":frozen,
            "Uniform8":uniform[8],
            "Full32":uniform[32]
        }

        for score in SCORES:

            # Original E52 candidate bank.

            selected[score] = max(
                bank,key=lambda m:m[score]
            )

            # Same bank with K20 constraint.
            # Include uniform and dynamic8.

            selected[score+"_K20"] = max(
                valid,key=lambda m:m[score]
            )

        # All selections now frozen.

        # ------------------------------
        # C. Independent split audit
        # ------------------------------

        FC = make_features(XC,seed+2)

        refsC = reference_partitions(
            FC,seed+200
        )

        kernelsC = {
            name:kernel_statistics(z)
            for name,z in FC.items()
        }

        countC = prepare_counts(XC)

        for model in all_models:

            evidence_score(
                model,refsC,
                kernelsC,countC,"C"
            )

            # Free large profile matrices.
            del model["logratio"]

        # ------------------------------
        # D. Pathology evaluation only
        # ------------------------------

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()
        assert len(np.unique(labels))==K

        def metrics(model):

            pred = model["pred"]
            raw = model["raw"].argmax(axis=1)
            d = model["dims"]

            return {

                "ARI":adjusted_rand_score(
                    labels,pred
                ),

                "RawARI":adjusted_rand_score(
                    labels,raw
                ),

                "NMI":normalized_mutual_info_score(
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

                "complete":complete(model),

                "mean_dim":d.mean(),

                "dim_std":d.std(),

                "spot_dim":
                    (model["raw"]@d).mean(),

                "initial_spot_dim":
                    (q0@d).mean(),

                "LL":model["LL"],

                **{
                    key:value
                    for key,value in model.items()
                    if key.startswith(("B_","C_"))
                    or key=="A_Medoid"
                }
            }

        # ------------------------------
        # E. Exact replay audit
        # ------------------------------

        old = pd.read_csv(
            E52/"bank_audit.csv"
        )

        old = old[
            old.seed==seed
        ].set_index("expert")

        for model in bank:

            met = metrics(model)

            replay_records.append({
                "seed":seed,
                "expert":model["name"],

                "ARI_difference":
                    met["ARI"]
                    -old.loc[
                        model["name"],"ARI"
                    ]
            })

        # ------------------------------
        # F. Selected model evaluation
        # ------------------------------

        for name,model in selected.items():

            met = metrics(model)

            records.append({
                "seed":seed,
                "method":name,
                "selected":model["name"],
                **met
            })

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",

                barcode=ids,

                prediction=model["pred"],

                posterior=model["hr"],

                raw_posterior=model["raw"],

                dimensions=model["dims"]
            )

            print(
                seed,name,
                model["name"],
                "ARI",round(met["ARI"],5),
                "K",met["clusters"],
                "RawK",met["raw_clusters"],
                "SpotDim",round(
                    met["spot_dim"],3
                ),
                flush=True
            )

            # Match to nearest fixed capacity.
            # Descriptive post-fit comparison.

            if name in [
                "Dynamic8",
                "A_Medoid_K20",
                "B_RNA_K20",
                "B_KernelRNA_K20",
                "B_CountSpot_K20",
                "B_CountUMI_K20"
            ]:

                cost = met["spot_dim"]

                d = min(
                    UNIFORM_DIMS,
                    key=lambda x:abs(x-cost)
                )

                u = metrics(uniform[d])

                matched_records.append({

                    "seed":seed,
                    "method":name,

                    "spot_dim":cost,

                    "matched_uniform":d,

                    "capacity_gap":cost-d,

                    "ARI":met["ARI"],

                    "uniform_ARI":u["ARI"],

                    "gain":
                        met["ARI"]-u["ARI"]
                })

        # ------------------------------
        # G. Complete bank audit
        # ------------------------------

        local = []

        for model in all_models:

            row = {
                "seed":seed,
                "expert":model["name"],
                "in_original_bank":
                    any(
                        model is b
                        for b in bank
                    ),
                **metrics(model)
            }

            bank_records.append(row)

            if row["in_original_bank"]:
                local.append(row)

        df = pd.DataFrame(local)

        for subset,part in [
            ("All",df),
            ("Complete",df[df.complete])
        ]:

            for score in SCORES:

                audit_key = score.replace(
                    "B_","C_",1
                )

                correlations.append({

                    "seed":seed,
                    "subset":subset,
                    "score":score,

                    "size":len(part),

                    "rho_ARI":
                        rho(
                            part[score],
                            part.ARI
                        ),

                    "rho_RawARI":
                        rho(
                            part[score],
                            part.RawARI
                        ),

                    "rho_audit":
                        rho(
                            part[score],
                            part[audit_key]
                        )
                        if score.startswith("B_")
                        else np.nan
                })

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",index=False
        )

        pd.DataFrame(bank_records).to_csv(
            OUT/"bank_audit.csv",index=False
        )

        pd.DataFrame(correlations).to_csv(
            OUT/"correlations.csv",index=False
        )

        pd.DataFrame(matched_records).to_csv(
            OUT/"matched_capacity.csv",index=False
        )

        pd.DataFrame(replay_records).to_csv(
            OUT/"replay.csv",index=False
        )

# ==========================================
# 9. Final summaries
# ==========================================

df = pd.DataFrame(records)
bank = pd.DataFrame(bank_records)

summary = df.groupby("method").agg(

    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),

    clusters=("clusters","min"),
    raw_clusters=("raw_clusters","min"),
    min_size=("min_size","min"),

    spot_dim=("spot_dim","mean"),

    B_RNA=("B_RNA","mean"),
    C_RNA=("C_RNA","mean"),

    B_Kernel=("B_KernelRNA","mean"),
    C_Kernel=("C_KernelRNA","mean"),

    B_Count=("B_CountSpot","mean"),
    C_Count=("C_CountSpot","mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E53 DIRECT EVIDENCE =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

print("\n===== E53 EVIDENCE CORRELATIONS =====")

print(
    pd.DataFrame(correlations).groupby(
        ["subset","score"]
    )[
        ["rho_ARI","rho_RawARI","rho_audit"]
    ].mean().round(5).to_string()
)

print("\n===== E53 UNIFORM CAPACITY CURVE =====")

print(
    bank[
        bank.expert.str.startswith("Uniform")
    ].groupby("mean_dim").agg(

        ARI=("ARI","mean"),
        RawARI=("RawARI","mean"),
        NMI=("NMI","mean"),
        clusters=("clusters","min"),
        raw_clusters=("raw_clusters","min")

    ).round(5).to_string()
)

print("\n===== E53 MATCHED CAPACITY GAINS =====")

print(
    pd.DataFrame(matched_records).groupby(
        "method"
    )[
        [
            "spot_dim",
            "matched_uniform",
            "capacity_gap",
            "ARI",
            "uniform_ARI",
            "gain"
        ]
    ].mean().round(5).to_string()
)

print("\n===== E53 ORACLE DIAGNOSTIC =====")

orig = bank[bank.in_original_bank]

print(
    pd.DataFrame({

        "OracleAll":
            orig.groupby("seed").ARI.max(),

        "OracleComplete":
            orig[orig.complete]
            .groupby("seed").ARI.max()

    }).round(5).to_string()
)

print("\n===== E53 REPLAY AUDIT =====")

print(
    pd.DataFrame(replay_records).groupby(
        "seed"
    ).ARI_difference.agg(
        max_abs=lambda x:np.abs(x).max()
    ).to_string()
)

print("\nFinished:",OUT)

