import ast
import h5py

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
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

OUT = Path("results/E32_pseudobulk") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

SEEDS = [42,123,2026]

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)

N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Reuse E30 RNA preprocessing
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
    "scripts/E30_rna_dominant.py",
    [
        "reorder",
        "load_rna",
        "nested_pca",
        "rms"
    ]
)


def load_q(method,k,seed):

    path = E30 / (
        f"{method}_K{k}_{seed}.npz"
    )

    with np.load(
        path,allow_pickle=True
    ) as f:

        q = reorder(
            f["posterior"],
            f["barcode"]
        )

    assert q.shape == (N,k)

    assert (q >= 0).all()
    assert (q.sum(axis=1) > 0).all()

    return q/q.sum(axis=1,keepdims=True)


# ==========================================
# 3. Original gene count matrix
# ==========================================

H5 = Path(
    "data/external/BRCA1/"
    "filtered_feature_bc_matrix.h5"
)

with h5py.File(H5,"r") as f:

    m = f["matrix"]

    shape = tuple(m["shape"][:])

    X = sp.csc_matrix(
        (
            m["data"][:],
            m["indices"][:],
            m["indptr"][:]
        ),
        shape=shape
    )

    bc = m["barcodes"][:].astype(str)

    feature_type = (
        m["features"]["feature_type"][:]
        .astype(str)
    )

    genes = (
        m["features"]["name"][:]
        .astype(str)
    )

idx = pd.Index(bc).get_indexer(ids)

assert (idx>=0).all()

X = X[:,idx].astype(np.float64)

X.eliminate_zeros()

# Keep only gene-expression features.
# Require detection in at least 1% of spots.

keep = (
    (feature_type=="Gene Expression")
    &
    (X.getnnz(axis=1)>=np.ceil(.01*N))
)

X = X[keep,:].tocsc()

genes = genes[keep]

assert X.shape[1]==N

library = np.asarray(
    X.sum(axis=0)
).ravel()

assert (library>0).all()

# Per-spot log-normalized expression
# for the mean-log aggregation control.

Xlog = X @ sp.diags(
    1e4/library
)

Xlog.data = np.log1p(Xlog.data)

print("RNA count matrix:",X.shape)
print("Eligible genes:",len(genes))


# ==========================================
# 4. Multi-initialization GMM
# ==========================================

def fit_gmm(z,k,seed):

    z = rms(z)

    model = GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=5,
        max_iter=300,
        random_state=seed
    ).fit(z)

    return (
        model.predict_proba(z),
        model.score(z)
    )


def align(anchor,q):

    rows,cols = linear_sum_assignment(
        -(anchor.T@q)
    )

    aligned = np.zeros_like(q)

    aligned[:,rows] = q[:,cols]

    return aligned


def vote(qs,anchor=None):

    if anchor is None:

        anchor = qs[0]

    return np.mean(
        [
            align(anchor,q)
            for q in qs
        ],
        axis=0
    )


def medoid(qs):

    pred = [
        q.argmax(axis=1)
        for q in qs
    ]

    similarity = np.array([
        [
            adjusted_rand_score(a,b)
            for b in pred
        ]
        for a in pred
    ])

    i = np.argmax(
        similarity.mean(axis=1)
    )

    return qs[i]


def ensemble(z,baseline,seed):

    qs = [baseline]

    likelihood = []

    for offset in [10000,20000,30000]:

        q,ll = fit_gmm(
            z,20,seed+offset
        )

        qs.append(q)

        likelihood.append(ll)

    best = qs[
        1+np.argmax(likelihood)
    ]

    return {
        "vote":vote(qs),
        "medoid":medoid(qs),
        "bestLL":best
    }


# ==========================================
# 5. Region-level transcriptome
# ==========================================

def region_expression(groups,mode):

    _,groups = np.unique(
        groups,return_inverse=True
    )

    R = groups.max()+1

    assert R == 20

    membership = np.eye(R)[groups]

    counts = membership.sum(axis=0)

    if mode=="Bulk":

        bulk = np.asarray(
            X @ membership
        ).T

        Z = np.log1p(
            1e4*bulk
            /np.maximum(
                bulk.sum(axis=1,keepdims=True),
                1e-12
            )
        )

    elif mode=="MeanLog":

        Z = np.asarray(
            Xlog @ membership
        ).T

        Z /= counts[:,None]

    else:

        raise ValueError(mode)

    # Identify genes varying across
    # discovered regions, not true labels.

    variability = Z.var(axis=0)

    top = np.argsort(
        variability
    )[-min(1000,Z.shape[1]):]

    Z = Z[:,top]

    Z = (
        Z-Z.mean(axis=0)
    )/np.maximum(
        Z.std(axis=0),.1
    )

    return Z,counts,groups


def region_embedding(groups,mode):

    Z,counts,groups = (
        region_expression(groups,mode)
    )

    Z = PCA(
        n_components=8,
        svd_solver="full"
    ).fit_transform(Z)

    return normalize(Z),counts,groups


def aggregate(q,groups):

    return np.stack([
        q[groups==r].mean(axis=0)
        for r in range(20)
    ])


def region_kmeans(z,counts,groups,seed,
                  weighted=False):

    km = KMeans(
        n_clusters=4,
        n_init=50,
        random_state=seed
    )

    pred = km.fit(
        z,
        sample_weight=counts if weighted else None
    ).labels_

    return pred[groups]


def region_ward(z,groups):

    pred = AgglomerativeClustering(
        n_clusters=4,
        linkage="ward"
    ).fit_predict(z)

    return pred[groups]


# ==========================================
# 6. Evaluation only
# ==========================================

records = []


def evaluate(name,pred,k,seed):

    column = (
        "annot_type" if k==4
        else "fine_annot_type"
    )

    y = pd.Categorical(meta[column]).codes

    assert (y>=0).all()
    assert len(np.unique(y))==k

    row = {
        "method":name,
        "K":k,
        "seed":seed,
        "ARI":adjusted_rand_score(y,pred),
        "NMI":normalized_mutual_info_score(y,pred),
        "AMI":adjusted_mutual_info_score(y,pred),
        "clusters":len(np.unique(pred))
    }

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_K{k}_{seed}.npz",
        barcode=ids,
        prediction=pred
    )

    print(
        seed,
        f"K{k}",
        name,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        flush=True
    )


# ==========================================
# 7. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED",seed,"=====",
            flush=True
        )

        h = nested_pca(
            load_rna(
                "HybridRNA_multiscale",seed
            ),
            seed
        )[:,:16]

        r = nested_pca(
            load_rna(
                "OldRNA64_multiscale",seed
            ),
            seed
        )[:,:8]

        qh = load_q(
            "Hybrid16",20,seed
        )

        qr = load_q(
            "RawMulti8",20,seed
        )

        # ------------------------------
        # A. Reproduce E31 consensus
        # ------------------------------

        qhr = vote([qh,qr])

        fine_bank = {
            "Hybrid16":qh,
            "RawMulti8":qr,
            "HR_Vote":qhr
        }

        # ------------------------------
        # B. Additional independent fits
        # ------------------------------

        eh = ensemble(h,qh,seed)
        er = ensemble(r,qr,seed)

        for key in [
            "vote","medoid","bestLL"
        ]:

            fine_bank[
                "Hybrid_"+key
            ] = eh[key]

            fine_bank[
                "Raw_"+key
            ] = er[key]

            fine_bank[
                "HR_"+key
            ] = vote([
                eh[key],er[key]
            ])

        for name,q in fine_bank.items():

            evaluate(
                name,q.argmax(axis=1),
                20,seed
            )

        # ------------------------------
        # C. Existing coarse experts
        # ------------------------------

        q4a = load_q(
            "LegacyDual32",4,seed
        )

        q4b = load_q(
            "Random4096_32",4,seed
        )

        q4c = vote([q4a,q4b])

        coarse_bank = {
            "Legacy":q4a,
            "LongToken":q4b,
            "Consensus":q4c
        }

        for name,q in coarse_bank.items():

            evaluate(
                name+"_Direct",
                q.argmax(axis=1),
                4,seed
            )

        # ------------------------------
        # D. Fixed fine partitions
        # ------------------------------

        partitions = {
            "Hybrid":qh.argmax(axis=1),

            "HR":qhr.argmax(axis=1),

            "Ensemble":fine_bank[
                "HR_vote"
            ].argmax(axis=1)
        }

        for part,groups in partitions.items():

            _,groups = np.unique(
                groups,return_inverse=True
            )

            if len(np.unique(groups))!=20:

                print(
                    "Skipping collapsed partition:",
                    part
                )

                continue

            # Semantic posterior baseline.

            for name,q in coarse_bank.items():

                Q = aggregate(q,groups)

                evaluate(
                    f"{part}_{name}_Region",
                    Q.argmax(axis=1)[groups],
                    4,seed
                )

            Q = aggregate(q4c,groups)

            # Hellinger representation of
            # region posterior distributions.

            semantic = np.sqrt(
                np.maximum(Q,0)
            )

            # --------------------------
            # E. Independent gene evidence
            # --------------------------

            for mode in [
                "Bulk","MeanLog"
            ]:

                Z,counts,groups = (
                    region_embedding(
                        groups,mode
                    )
                )

                name = f"{part}_{mode}"

                # Gene-expression only.

                evaluate(
                    name+"_KM",
                    region_kmeans(
                        Z,counts,groups,seed
                    ),
                    4,seed
                )

                evaluate(
                    name+"_WeightedKM",
                    region_kmeans(
                        Z,counts,groups,seed,
                        weighted=True
                    ),
                    4,seed
                )

                evaluate(
                    name+"_Ward",
                    region_ward(
                        Z,groups
                    ),
                    4,seed
                )

                # Gene-expression evidence
                # combined with semantic evidence.

                for w in [.5,1.0,2.0]:

                    F = normalize(
                        np.column_stack([
                            Z,w*semantic
                        ])
                    )

                    evaluate(
                        f"{name}_Semantic{w}",
                        region_kmeans(
                            F,counts,
                            groups,seed
                        ),
                        4,seed
                    )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

# ==========================================
# 8. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["K","method"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

for k in [4,20]:

    print(f"\n===== E32 K{k} TOP 25 =====")

    print(
        summary[summary.K==k]
        .sort_values(
            "ARI",ascending=False
        )
        .head(25)
        .round(5)
        .to_string(index=False)
    )

print("\nFinished:",OUT)

