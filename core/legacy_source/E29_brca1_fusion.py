import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

D = 64

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

OUT = Path("results/E29_brca1_fusion") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

VIS = Path(
    "results/E29_brca1_visual/multiscale_features.npz"
)

SCGPT = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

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
# 1. Reuse original E15 feature functions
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
            str(path),
            "exec"
        ),
        globals()
    )


import_functions(
    "scripts/E23_evaluate.py",
    [
        "unit",
        "load_embedding",
        "adjacency",
        "spatial_graph",
        "expression_graph",
        "scaled"
    ]
)

# Reuse rather than redefine the original
# E15 normalization and fusion functions.

import_functions(
    "scripts/E15_spectral_fusion.py",
    ["project","fuse"]
)

print("\n===== Original E15 implementation =====")

tree = ast.parse(
    Path("scripts/E15_spectral_fusion.py").read_text()
)

for node in tree.body:

    if isinstance(node,ast.FunctionDef):

        if node.name in ["project","fuse"]:

            print(ast.unparse(node))

# ==========================================
# 2. Alignment utilities
# ==========================================

def reorder(z,bc):

    bc = np.asarray(bc).astype(str)

    assert len(set(bc)) == N
    assert set(bc) == set(ids)

    order = pd.Index(bc).get_indexer(ids)

    assert (order >= 0).all()

    z = z[order]

    assert np.isfinite(z).all()

    return z


with np.load(
    VIS,allow_pickle=False
) as f:

    H = reorder(
        f["features"],
        f["barcode"]
    )

    assert np.array_equal(
        f["scales_um"],
        [55,100,200,400,800]
    )

assert H.shape == (N,5,1024)


def load_rna(method,seed):

    path = E14 / (
        f"{method}_{seed}_features.npz"
    )

    with np.load(
        path,allow_pickle=True
    ) as f:

        return reorder(
            f["embedding"],
            f["barcode"]
        )


# ==========================================
# 3. Load fixed E14 graphs
# ==========================================

with np.load(
    E14 / "OldRNA64_42_features.npz",
    allow_pickle=True
) as f:

    graph_bc = f["barcode"].astype(str)

assert len(set(graph_bc)) == N
assert set(graph_bc) == set(ids)

index_map = pd.Index(ids).get_indexer(
    graph_bc
)

assert (index_map >= 0).all()


def load_graph(filename):

    e = np.load(E14 / filename)

    assert e.ndim == 2

    if e.shape[1] != 2:

        e = e.T

    assert e.shape[1] == 2

    assert e.min() >= 0
    assert e.max() < N

    e = index_map[e.astype(int)]

    return adjacency(e,N)


As = scaled(
    spatial_graph(E14,ids)
)

Ah = scaled(
    load_graph("expression_edges.npy")
)

An = scaled(
    load_graph("nb_edges.npy")
)

Ag = scaled(
    load_graph("scgpt_edges.npy")
)

A_HVG = .5*As+.5*Ah

A_NB = .5*As+.5*An

A_scGPT = .5*As+.5*Ag

z4096 = load_embedding(
    SCGPT / "Random4096_CLS.npz",
    ids
)

A_scGPT4096 = (
    .5*As
    + .5*scaled(
        expression_graph(z4096,k=10)
    )
)

# ==========================================
# 4. Spectral representation
# ==========================================

def spectral_embedding(A,dim,seed):

    A = A.tocsr()

    d = np.asarray(
        A.sum(axis=1)
    ).ravel()

    D = sp.diags(
        1/np.sqrt(
            np.maximum(d,1e-12)
        )
    )

    S = D@A@D

    val,vec = eigsh(
        S,
        k=dim,
        which="LA",
        tol=1e-8,
        v0=np.random.default_rng(
            seed
        ).normal(size=N)
    )

    vec = vec[
        :,np.argsort(val)[::-1]
    ]

    return unit(vec)


# ==========================================
# 5. GMM head: fixed settings
# ==========================================

def cluster(z,k,seed):

    d = min(32,z.shape[1],N-1)

    x = PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)

    x /= max(
        np.sqrt(np.mean(x*x)),
        1e-12
    )

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    )

    pred = gmm.fit_predict(x)

    return pred,gmm.predict_proba(x)


# ==========================================
# 6. Labels used only for evaluation
# ==========================================

LABELS = {
    4:pd.Categorical(meta.annot_type).codes,
    20:pd.Categorical(meta.fine_annot_type).codes
}

for k,y in LABELS.items():

    assert (y >= 0).all()
    assert len(np.unique(y)) == k


def evaluate(name,z,k,seed):

    pred,posterior = cluster(
        z,k,seed
    )

    y = LABELS[k]

    np.savez_compressed(
        OUT/f"{name}_K{k}_{seed}.npz",
        barcode=ids,
        prediction=pred,
        posterior=posterior
    )

    return {
        "method":name,
        "K":k,
        "seed":seed,
        "ARI":adjusted_rand_score(y,pred),
        "NMI":normalized_mutual_info_score(y,pred),
        "AMI":adjusted_mutual_info_score(y,pred),
        "clusters":len(np.unique(pred))
    }


# ==========================================
# 7. Main multimodal benchmark
# ==========================================

records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        h55,h100,h200,h400,h800 = [
            project(H[:,j,:],seed)
            for j in range(5)
        ]

        context = fuse(
            h200,h400,h800
        )

        local = fuse(
            h55,h100,h200
        )

        full = fuse(
            h55,h100,h200,h400,h800
        )

        raw = load_rna(
            "OldRNA64",seed
        )

        hybrid = load_rna(
            "HybridRNA_multiscale",seed
        )

        nb = load_rna(
            "NB64_multiscale",seed
        )

        zr = project(raw,seed)

        zh = project(hybrid,seed)

        H4 = spectral_embedding(
            A_HVG,4,seed
        )

        NB4 = spectral_embedding(
            A_NB,4,seed
        )

        G4 = spectral_embedding(
            A_scGPT,4,seed
        )

        G4096 = spectral_embedding(
            A_scGPT4096,4,seed
        )

        S4 = spectral_embedding(
            As,4,seed
        )

        METHODS = {

            "HE_local":local,

            "HE_context":context,

            "HE_all":full,

            "HE_RNA":fuse(
                context,.25*zr
            ),

            # Frozen strongest M2 architecture.
            "HE_HVGSpectral":fuse(
                context,.50*H4
            ),

            "HE_NBSpectral":fuse(
                context,.50*NB4
            ),

            "HE_scGPTSpectral":fuse(
                context,.50*G4
            ),

            "HE_scGPT4096Spectral":fuse(
                context,.50*G4096
            ),

            "HE_SpatialSpectral":fuse(
                context,.50*S4
            ),

            "HE_HybridRNA":fuse(
                context,.50*zh
            ),

            "RNA_OldRNA64":raw,

            "RNA_Hybrid":hybrid,

            "RNA_NB":nb
        }

        # Separate task-scaled spectral ablation.
        # Not the frozen E15 architecture.

        for k in [4,20]:

            Hk = spectral_embedding(
                A_HVG,k,seed
            )

            for name,z in METHODS.items():

                row = evaluate(
                    name,z,k,seed
                )

                records.append(row)

                print(
                    seed,
                    "K",k,
                    name,
                    "ARI",
                    round(row["ARI"],5),
                    "NMI",
                    round(row["NMI"],5),
                    flush=True
                )

            # Spectral-only controls use KMeans
            # on the K-dimensional embedding.

            for name,A in [

                ("Spatial_only",As),

                ("RNA_HVG_spectral",A_HVG),

                ("RNA_scGPT_spectral",A_scGPT),

                ("RNA_scGPT4096_spectral",A_scGPT4096)

            ]:

                z = spectral_embedding(
                    A,k,seed
                )

                pred = KMeans(
                    n_clusters=k,
                    n_init=30,
                    random_state=seed
                ).fit_predict(z)

                y = LABELS[k]

                records.append({
                    "method":name,
                    "K":k,
                    "seed":seed,
                    "ARI":adjusted_rand_score(y,pred),
                    "NMI":normalized_mutual_info_score(y,pred),
                    "AMI":adjusted_mutual_info_score(y,pred),
                    "clusters":len(np.unique(pred))
                })

            records.append(
                evaluate(
                    "HE_HVGSpectral_taskdim",
                    fuse(context,.50*Hk),
                    k,
                    seed
                )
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
    clusters=("clusters","min")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

for k in [4,20]:

    print(
        f"\n===== BRCA1 K{k} ====="
    )

    print(
        summary[summary.K==k]
        .sort_values("ARI",ascending=False)
        .round(5)
        .to_string(index=False)
    )

print("\nFinished:",OUT)
