
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

ROOT = Path("results/E23_scgpt")

OUT = Path("results/E23_evaluation") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True,exist_ok=False)

SEEDS = [42,123,2026]

records = []

# ========================================
# 1. Locate complete embeddings
# ========================================

def locate(sample,n):

    for p in sorted(
        ROOT.glob(
            f"{sample}_*/audit_complete.json"
        ),
        reverse=True
    ):

        with p.open() as f:
            info = json.load(f)

        if (
            info["spots"] == n
            and info["max_length"] == 4096
        ):
            return p.parent

    raise RuntimeError(
        f"No complete E23 results: {sample}"
    )


M2 = locate("M2",1848)
BRCA = locate("BRCA1",3798)

M2_E14 = Path(
    "results/E14_rna_all/"
    "M2_20261126_115514"
)

brca_runs = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/summary.csv"
    )
)

assert brca_runs

BRCA_E14 = brca_runs[-1].parent

print("M2 E23:",M2)
print("BRCA1 E23:",BRCA)

# ========================================
# 2. Load evaluation labels
# ========================================

src = Path("scripts/E08_graph.py").read_text()

marker = "for seed in SEEDS:"

assert src.count(marker) == 1

prefix = src.split(marker,1)[0]

prefix = prefix.replace(
    "results/E08_graph",
    "results/E23_evaluation/_m2_context"
)

ctx = {
    "__name__":"__main__",
    "__file__":"scripts/E08_graph.py"
}

exec(
    compile(prefix,"M2_context","exec"),
    ctx
)

m2_ids = np.asarray(
    ctx["barcodes"]
).astype(str)

m2_y = np.asarray(ctx["y"])

m2_valid = np.asarray(
    ctx["valid"]
).astype(bool)

del ctx

brca = pd.read_csv(
    BRCA_E14 / "aligned_metadata.csv",
    dtype={"barcode":str}
)

brca_ids = brca.barcode.to_numpy()

cy = pd.Categorical(
    brca.annot_type
).codes

fy = pd.Categorical(
    brca.fine_annot_type
).codes

DATASETS = [
    (
        "M2",M2,M2_E14,m2_ids,
        [("M2_K4",m2_y,m2_valid,4)]
    ),
    (
        "BRCA1",BRCA,BRCA_E14,brca_ids,
        [
            ("BRCA1_K4",cy,cy>=0,4),
            ("BRCA1_K20",fy,fy>=0,20)
        ]
    )
]

# ========================================
# 3. Common utilities
# ========================================

def unit(x):

    return x / np.maximum(
        np.linalg.norm(
            x,axis=1,keepdims=True
        ),
        1e-12
    )


def load_embedding(path,ids):

    with np.load(
        path,allow_pickle=False
    ) as f:

        z = f["embedding"]
        bc = f["barcode"].astype(str)

    assert len(set(bc)) == len(bc)
    assert set(bc) == set(ids)

    order = pd.Index(bc).get_indexer(ids)

    assert (order>=0).all()

    return unit(
        z[order].astype(np.float32)
    )


def adjacency(edges,n):

    a,b = edges.T

    A = sp.csr_matrix(
        (
            np.ones(2*len(a)),
            (np.r_[a,b],np.r_[b,a])
        ),
        shape=(n,n)
    )

    A.setdiag(0)
    A.eliminate_zeros()

    return A


def spatial_graph(source,ids):

    # Preserve the original E14 graph.

    edges = np.load(
        source / "spatial_edges.npy",
        allow_pickle=False
    )

    with np.load(
        source /
        "OldRNA64_42_features.npz",
        allow_pickle=False
    ) as f:

        old_ids = f["barcode"].astype(str)

    order = pd.Index(ids).get_indexer(
        old_ids
    )

    assert (order>=0).all()

    edges = order[edges]

    return adjacency(
        edges,len(ids)
    )


def expression_graph(z,k=10):

    z = unit(z)

    n = len(z)

    blocks = []

    for start in range(0,n,256):

        ii = np.arange(
            start,min(start+256,n)
        )

        sim = np.maximum(
            z[ii] @ z.T,0
        )

        sim[
            np.arange(len(ii)),ii
        ] = -np.inf

        neighbors = np.argpartition(
            -sim,
            kth=k-1,
            axis=1
        )[:,:k]

        directed = np.column_stack([
            np.repeat(ii,k),
            neighbors.ravel()
        ])

        blocks.append(
            np.sort(directed,axis=1)
        )

    edges = np.unique(
        np.concatenate(blocks),
        axis=0
    )

    return adjacency(edges,n)


def rw(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    A = A + sp.diags(
        (degree==0).astype(float)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return (
        sp.diags(
            1/np.maximum(degree,1e-12)
        ) @ A
    ).tocsr()


def scaled(A):

    return A/max(
        float(A.sum())/A.shape[0],
        1e-12
    )


def dual_features(z,As,Ag):

    return unit(
        np.column_stack([
            unit(z),
            unit(rw(As)@z),
            unit(rw(Ag)@z)
        ])
    )


def spectral(A,k,seed):

    A = A.maximum(A.T).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    D = sp.diags(
        1/np.sqrt(
            np.maximum(degree,1e-12)
        )
    )

    _,U = eigsh(
        D@A@D,
        k=k,
        which="LA",
        tol=1e-8,
        v0=np.random.default_rng(
            seed
        ).normal(size=A.shape[0])
    )

    return KMeans(
        n_clusters=k,
        n_init=30,
        random_state=seed
    ).fit_predict(unit(U))


def gmm(z,k,seed):

    z = PCA(
        n_components=32,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)

    z /= max(
        np.sqrt(np.mean(z*z)),
        1e-12
    )

    return GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit_predict(z)


def evaluate(
    task,config,head,seed,
    pred,y,valid
):

    row = {
        "task":task,
        "config":config,
        "head":head,
        "seed":seed,
        "ARI":adjusted_rand_score(
            y[valid],pred[valid]
        ),
        "NMI":normalized_mutual_info_score(
            y[valid],pred[valid]
        ),
        "AMI":adjusted_mutual_info_score(
            y[valid],pred[valid]
        )
    }

    records.append(row)

    print(
        task,config,head,
        f"ARI={row['ARI']:.4f}",
        f"NMI={row['NMI']:.4f}",
        flush=True
    )


# ========================================
# 4. Evaluate every configuration
# ========================================

with threadpool_limits(limits=4):

    for sample,source,e14,ids,tasks in DATASETS:

        As = spatial_graph(e14,ids)

        paths = sorted(
            source.glob("*.npz")
        )

        # Include the actual historical E13
        # embedding as a reproducibility control.

        if sample == "M2":

            old = Path(
                "results/E13_scgpt/"
                "M2_20261125_211249/"
                "rna_embeddings.npz"
            )

        else:

            candidates = sorted(
                Path(
                    "results/E13_scgpt_brca1"
                ).glob(
                    "BRCA1_*/rna_embeddings.npz"
                ),
                reverse=True
            )

            old = None

            for p in candidates:

                with np.load(
                    p,allow_pickle=False
                ) as f:

                    if f["embedding"].shape == (
                        len(ids),512
                    ):

                        old = p
                        break

        jobs = [
            (p.stem,p)
            for p in paths
        ]

        if old is not None and old.exists():

            jobs.insert(
                0,("OriginalE13",old)
            )

            z0 = load_embedding(old,ids)

            z1 = load_embedding(
                source / "Legacy1200_CLS.npz",
                ids
            )

            print(
                "\n===== LEGACY REPRODUCTION ====="
            )

            print(
                "Dataset:",sample
            )

            print(
                "Mean cosine:",
                (z0*z1).sum(axis=1).mean()
            )

            print(
                "Max absolute difference:",
                np.abs(z0-z1).max()
            )

        for config,path in jobs:

            print(
                "\n=====",sample,config,"=====",
                flush=True
            )

            z = load_embedding(
                path,ids
            )

            Ag = expression_graph(z)

            Ar = (
                .5*scaled(As)
                +.5*scaled(Ag)
            ).tocsr()

            zd = dual_features(
                z,As,Ag
            )

            for task,y,valid,k in tasks:

                for seed in SEEDS:

                    predictions = {
                        "GMM":
                            gmm(z,k,seed),

                        "DualGMM":
                            gmm(zd,k,seed),

                        "DualSpectral":
                            spectral(Ar,k,seed)
                    }

                    for head,pred in predictions.items():

                        evaluate(
                            task,config,
                            head,seed,
                            pred,y,valid
                        )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )


# ========================================
# 5. Summaries
# ========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["task","config","head"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean")
).reset_index()

summary = summary.sort_values(
    ["task","ARI"],
    ascending=[True,False]
)

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E23 ALL CONFIGURATIONS =====")

print(
    summary.round(4).to_string(index=False)
)

print("\n===== E23 TOP 10 PER TASK =====")

print(
    summary.groupby("task")
    .head(10)
    .round(4).to_string(index=False)
)

print("\nFinished:",OUT)

