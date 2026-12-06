
# ==========================================
# E14-BRCA1
# Comprehensive RNA-only benchmark
# ==========================================

import os
import json
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

ROOT = Path("data/external/BRCA1")

LEVEL = os.environ.get(
    "BRCA_LEVEL", "coarse"
)

assert LEVEL in ["coarse", "fine"]

LABEL_COLUMN = {
    "coarse": "annot_type",
    "fine": "fine_annot_type"
}[LEVEL]

K = {
    "coarse": 4,
    "fine": 20
}[LEVEL]

SEEDS = [42, 123, 2026]

OUT = (
    Path("results/E14_brca1")
    / (
        f"BRCA1_{LEVEL}_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )
)

OUT.mkdir(
    parents=True,
    exist_ok=False
)

records = []
regional = []

print("\n===== BRCA1 BENCHMARK =====")
print("Label level:", LEVEL)
print("Clusters:", K)


# ==========================================
# 1. Load raw RNA counts
# ==========================================

def decode_strings(values):

    return np.array([
        v.decode() if isinstance(v, bytes)
        else str(v)
        for v in values
    ])


with h5py.File(
    ROOT / "filtered_feature_bc_matrix.h5",
    "r"
) as f:

    m = f["matrix"]

    X = sp.csc_matrix(
        (
            m["data"][:],
            m["indices"][:],
            m["indptr"][:]
        ),
        shape=tuple(m["shape"][:])
    )

    barcodes = decode_strings(
        m["barcodes"][:]
    )

    genes = decode_strings(
        m["features/name"][:]
    )

    gene_ids = decode_strings(
        m["features/id"][:]
    )

    if "feature_type" in m["features"]:

        types = decode_strings(
            m["features/feature_type"][:]
        )

        keep = (
            types == "Gene Expression"
        )

        X = X[keep, :]
        genes = genes[keep]
        gene_ids = gene_ids[keep]

X = X.T.tocsr().astype(np.float32)

X.sum_duplicates()
X.eliminate_zeros()

N = X.shape[0]

assert N == 3798, X.shape
assert len(barcodes) == N
assert len(set(barcodes)) == N

assert np.isfinite(X.data).all()
assert (X.data >= 0).all()

assert np.all(
    X.data == np.floor(X.data)
)

umi = np.asarray(
    X.sum(axis=1)
).ravel()

assert (umi > 0).all()

print("\nRaw counts:", X.shape)
print("Mean UMI:", umi.mean())
print("Median UMI:", np.median(umi))


# ==========================================
# 2. Load and align spatial coordinates
# ==========================================

spatial = ROOT / "spatial"

pos_path = spatial / (
    "tissue_positions_list.csv"
)

if pos_path.exists():

    pos = pd.read_csv(
        pos_path,
        header=None
    )

    pos.columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres"
    ]

else:

    pos_path = spatial / (
        "tissue_positions.csv"
    )

    assert pos_path.exists(), pos_path

    pos = pd.read_csv(pos_path)

pos["barcode"] = (
    pos["barcode"].astype(str).str.strip()
)

assert pos.barcode.is_unique

pos = pos.set_index("barcode")

assert set(barcodes).issubset(
    set(pos.index)
)

meta = pos.loc[barcodes].reset_index()

meta["fullres_x"] = pd.to_numeric(
    meta["pxl_col_in_fullres"]
)

meta["fullres_y"] = pd.to_numeric(
    meta["pxl_row_in_fullres"]
)

for col in ["array_row", "array_col"]:

    meta[col] = pd.to_numeric(meta[col])

assert np.isfinite(
    meta[
        [
            "fullres_x",
            "fullres_y",
            "array_row",
            "array_col"
        ]
    ].to_numpy()
).all()

assert np.array_equal(
    meta.barcode.to_numpy(),
    barcodes
)

print("Coordinate alignment: PASS")


# ==========================================
# 3. Load SEDR reference annotations
# ==========================================

ann = pd.read_csv(
    ROOT / "metadata.tsv",
    sep="\t",
    dtype=str
)

assert {
    "ID",
    "annot_type",
    "fine_annot_type"
}.issubset(ann.columns)

ann["ID"] = ann["ID"].str.strip()

assert ann.ID.is_unique

ann = ann.set_index("ID")

assert set(barcodes).issubset(
    set(ann.index)
)

ann = ann.loc[barcodes]

labels = ann[LABEL_COLUMN].str.strip()

valid = (
    labels.notna()
    & labels.ne("")
).to_numpy()

assert valid.sum() == N

classes = sorted(
    labels[valid].unique()
)

assert len(classes) == K, classes

y = pd.Categorical(
    labels,
    categories=classes
).codes

print("\n===== REFERENCE LABELS =====")

print(
    labels.value_counts().to_string()
)

print("Valid spots:", valid.sum())
print("Number of classes:", len(classes))

meta["annot_type"] = (
    ann["annot_type"].to_numpy()
)

meta["fine_annot_type"] = (
    ann["fine_annot_type"].to_numpy()
)

meta["umi"] = umi

meta.to_csv(
    OUT / "aligned_metadata.csv",
    index=False
)


# ==========================================
# 4. Interface / interior evaluation
# ==========================================

lattice_coords = np.column_stack([
    meta.array_col.to_numpy() / 2.0,

    meta.array_row.to_numpy()
    * np.sqrt(3.0) / 2.0
])

pairs = cKDTree(
    lattice_coords
).query_pairs(
    r=1.01,
    output_type="ndarray"
)

a = np.concatenate([
    pairs[:, 0],
    pairs[:, 1]
])

b = np.concatenate([
    pairs[:, 1],
    pairs[:, 0]
])

keep = valid[a] & valid[b]

a = a[keep]
b = b[keep]

degree = np.bincount(
    a, minlength=N
)

different = np.bincount(
    a,
    weights=(y[a] != y[b]).astype(float),
    minlength=N
)

interface = (
    valid
    & (degree >= 3)
    & (different > 0)
)

interior = (
    valid
    & (degree >= 3)
    & (different == 0)
)

print("\n===== REGION AUDIT =====")

print("Interface:", interface.sum())
print("Interior:", interior.sum())


# ==========================================
# 5. Historical RNA PCA baseline
# ==========================================

logcounts_old = (
    sp.diags(10000.0 / umi)
    @ X
).tocsr()

logcounts_old.data = np.log1p(
    logcounts_old.data
)

mu_old = np.asarray(
    logcounts_old.mean(axis=0)
).ravel()

var_old = np.maximum(
    np.asarray(
        logcounts_old.power(2).mean(axis=0)
    ).ravel() - mu_old ** 2,
    0.0
)

idx_old = np.argsort(
    -var_old,
    kind="mergesort"
)[:3000]

RNA = logcounts_old[
    :, idx_old
].toarray().astype(np.float32)

del logcounts_old

print("Historical RNA matrix:", RNA.shape)


# ==========================================
# 6. Unified 64-dimensional projection
# ==========================================

def project(features, seed):

    features = np.asarray(
        features,
        dtype=np.float32
    )

    d = min(
        64,
        features.shape[1],
        features.shape[0] - 1
    )

    z = PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(features)

    norm = np.linalg.norm(
        z, axis=1, keepdims=True
    )

    return (
        z / np.maximum(norm, 1e-8)
    ).astype(np.float32)


# ==========================================
# 7. Spectral clustering
# ==========================================

def spectral_cluster(A, seed):

    A = A.maximum(A.T).astype(
        np.float64
    ).tocsr()

    components = connected_components(
        A, directed=False
    )[0]

    if components > K:

        print(
            "WARNING: graph components",
            components,
            "> K =", K
        )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    inv = np.zeros_like(degree)

    nonzero = degree > 0

    inv[nonzero] = (
        degree[nonzero] ** -0.5
    )

    D = sp.diags(inv)

    T = D @ A @ D

    rng = np.random.default_rng(seed)

    eigenvalues, U = eigsh(
        T,
        k=K,
        which="LA",
        tol=1e-8,
        v0=rng.normal(size=N)
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    U = U[:, order]

    U /= np.maximum(
        np.linalg.norm(
            U,
            axis=1,
            keepdims=True
        ),
        1e-8
    )

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(U)

    return pred.astype(np.int64)


# ==========================================
# 8. Evaluation only
# ==========================================

def evaluate(name, pred, seed):

    pred = np.asarray(pred)

    assert pred.shape == (N,)

    pred = pred.astype(np.int64)

    assert (
        (pred >= 0) & (pred < K)
    ).all()

    ari = adjusted_rand_score(
        y[valid], pred[valid]
    )

    nmi = normalized_mutual_info_score(
        y[valid], pred[valid]
    )

    ami = adjusted_mutual_info_score(
        y[valid], pred[valid]
    )

    # Hungarian label matching is only
    # used for evaluation, not fitting.

    contingency = np.zeros(
        (K, K),
        dtype=np.int64
    )

    np.add.at(
        contingency,
        (y[valid], pred[valid]),
        1
    )

    rows, cols = linear_sum_assignment(
        -contingency
    )

    mapping = np.full(
        K, -1,
        dtype=np.int64
    )

    mapping[cols] = rows

    matched = mapping[pred]

    correct = matched == y

    accuracy = correct[valid].mean()

    acc_interface = (
        correct[interface].mean()
        if interface.any()
        else np.nan
    )

    acc_interior = (
        correct[interior].mean()
        if interior.any()
        else np.nan
    )

    records.append({
        "method": name,
        "seed": seed,
        "ARI": ari,
        "NMI": nmi,
        "AMI": ami,
        "accuracy": accuracy,
        "interface_accuracy": acc_interface,
        "interior_accuracy": acc_interior
    })

    # Per-region evaluation

    for j, label in enumerate(classes):

        truth = valid & (y == j)

        predicted = valid & (
            matched == j
        )

        tp = (
            truth & predicted
        ).sum()

        precision = (
            tp / max(predicted.sum(), 1)
        )

        recall = (
            tp / max(truth.sum(), 1)
        )

        f1 = (
            2 * precision * recall
            / max(precision + recall, 1e-12)
        )

        regional.append({
            "method": name,
            "seed": seed,
            "label": label,
            "spots": truth.sum(),
            "precision": precision,
            "recall": recall,
            "F1": f1
        })

    np.savez_compressed(
        OUT / f"{name}_{seed}_prediction.npz",
        barcode=barcodes,
        cluster=pred
    )

    # Save incrementally to avoid losing
    # completed results if a later model fails.

    pd.DataFrame(records).to_csv(
        OUT / "metrics.csv",
        index=False
    )

    print(
        f"{name:36s} "
        f"ARI={ari:.4f} "
        f"NMI={nmi:.4f}",
        flush=True
    )



# ===== ORIGINAL E14 RNA MODELS =====

# ==========================================

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy import sparse as sp
from scipy.spatial import cKDTree

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seeds", nargs="+", type=int,
    default=[42, 123, 2026]
)

parser.add_argument(
    "--threads", type=int, default=4
)

parser.add_argument(
    "--epochs", type=int, default=150
)

parser.add_argument(
    "--skip-gcn", action="store_true"
)

args = parser.parse_args()

torch.set_num_threads(args.threads)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

HVG = 3000
PCA_DIM = 512
GRAPH_DIM = 64

SPATIAL_K = 15
EXPRESSION_K = 10

print("\n===== E14 RNA ALL BRANCHES =====")
print("Device:", DEVICE)
print("Seeds:", args.seeds)


# ==========================================
# 1. Common utilities
# ==========================================

def unit(x):

    x = np.asarray(x, dtype=np.float32)

    norm = np.linalg.norm(
        x, axis=1, keepdims=True
    )

    return x / np.maximum(
        norm, 1e-8
    )


def rms_scale(x):

    x = np.asarray(x, dtype=np.float32)

    return x / max(
        np.sqrt(np.mean(x * x)),
        1e-8
    )


def zscore_gene(x):

    x = np.asarray(x, dtype=np.float32)

    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)

    sd[sd < 1e-8] = 1.0

    z = (x - mu) / sd

    assert np.isfinite(z).all()

    return z


def combine(*views):

    return unit(
        np.concatenate(views, axis=1)
    )


# ==========================================
# 2. Verify original RNA count matrix
# ==========================================

counts = sp.csr_matrix(
    X, dtype=np.float32
)

counts.sum_duplicates()
counts.eliminate_zeros()

assert counts.shape[0] == N
assert np.isfinite(counts.data).all()
assert (counts.data >= 0).all()

assert np.allclose(
    counts.data,
    np.round(counts.data)
), "Input must be raw integer counts"

totals = np.asarray(
    counts.sum(axis=1)
).ravel()

assert (totals > 0).all()

print("\nOriginal counts:", counts.shape)


# ==========================================
# 3. Load scGPT
# ==========================================

SCGPT_PATH = Path(os.environ["BRCA_SCGPT"])

with np.load(
    SCGPT_PATH,
    allow_pickle=False
) as f:

    G = f["embedding"].astype(np.float32)

    scgpt_barcodes = f["barcode"].astype(str)

assert G.shape == (N, 512)

assert len(set(scgpt_barcodes)) == N

order = pd.Index(
    scgpt_barcodes
).get_indexer(
    np.asarray(barcodes).astype(str)
)

assert (order >= 0).all()

G = G[order]

assert np.isfinite(G).all()

print("scGPT:", G.shape)
print("Barcode alignment: PASS")


# ==========================================
# 4. Uploaded RNA preprocessing
# CP10K + log1p + HVG + gene z-score
# ==========================================

detected = np.asarray(
    (counts > 0).sum(axis=0)
).ravel()

eligible = np.flatnonzero(
    detected >= max(
        1, int(np.ceil(0.01 * N))
    )
)

logcounts = (
    sp.diags(10000.0 / totals)
    @ counts
).tocsr()

logcounts.data = np.log1p(
    logcounts.data
)

candidate = logcounts[:, eligible]

gene_mean = np.asarray(
    candidate.mean(axis=0)
).ravel()

gene_var = np.maximum(
    np.asarray(
        candidate.power(2).mean(axis=0)
    ).ravel() - gene_mean ** 2,
    0.0
)

selected = eligible[
    np.argsort(
        -gene_var,
        kind="mergesort"
    )[:HVG]
]

RNA_LOG = logcounts[
    :, selected
].toarray().astype(np.float32)

RNA_STD = zscore_gene(RNA_LOG)

print("\n===== HVG PREPROCESSING =====")
print("Eligible genes:", len(eligible))
print("Selected HVGs:", len(selected))
print("Standardized RNA:", RNA_STD.shape)


# ==========================================
# 5. Original randomized PCA512
# ==========================================

def uploaded_pca(features):

    n, g = features.shape

    rank = min(
        PCA_DIM, n - 1, g
    )

    sketch = min(
        rank + 32, n, g
    )

    rng = np.random.default_rng(0)

    omega = rng.standard_normal(
        (g, sketch)
    ).astype(np.float32)

    y = features @ omega

    for _ in range(2):

        q, _ = np.linalg.qr(
            y, mode="reduced"
        )

        y = features @ (
            features.T @ q
        )

    q, _ = np.linalg.qr(
        y, mode="reduced"
    )

    u, singular, _ = np.linalg.svd(
        q.T @ features,
        full_matrices=False
    )

    scores = (
        q @ u[:, :rank]
    ) * singular[:rank]

    return rms_scale(scores)


with threadpool_limits(
    limits=args.threads
):

    RNA_PCA512 = uploaded_pca(
        RNA_STD
    )

print("Uploaded PCA:", RNA_PCA512.shape)

np.save(
    OUT / "uploaded_hvg_indices.npy",
    selected
)

np.savez_compressed(
    OUT / "uploaded_pca512.npz",
    barcode=np.asarray(barcodes).astype(str),
    embedding=RNA_PCA512
)


# ==========================================
# 6. Negative binomial Pearson residuals
# ==========================================

def nb_residual_features():

    THETA = 100.0

    gene_total = np.asarray(
        counts.sum(axis=0)
    ).ravel()

    p = gene_total / totals.sum()

    variance = np.zeros(
        len(eligible),
        dtype=np.float64
    )

    clip = np.sqrt(N)

    # Calculate residual variance in chunks

    for start in range(
        0, len(eligible), 256
    ):

        ids = eligible[
            start:start + 256
        ]

        observed = counts[
            :, ids
        ].toarray()

        mu = (
            totals[:, None]
            * p[ids][None, :]
        )

        residual = (
            observed - mu
        ) / np.sqrt(
            mu + mu ** 2 / THETA + 1e-8
        )

        residual = np.clip(
            residual, -clip, clip
        )

        variance[
            start:start + len(ids)
        ] = residual.var(axis=0)

    ids = eligible[
        np.argsort(
            -variance
        )[:HVG]
    ]

    observed = counts[
        :, ids
    ].toarray()

    mu = (
        totals[:, None]
        * p[ids][None, :]
    )

    residual = (
        observed - mu
    ) / np.sqrt(
        mu + mu ** 2 / THETA + 1e-8
    )

    residual = np.clip(
        residual, -clip, clip
    ).astype(np.float32)

    assert np.isfinite(residual).all()

    return residual, ids


RNA_NB, nb_indices = (
    nb_residual_features()
)

print("NB residual:", RNA_NB.shape)

np.save(
    OUT / "nb_hvg_indices.npy",
    nb_indices
)


# ==========================================
# 7. Spatial coordinates
# ==========================================

if {
    "fullres_x", "fullres_y"
}.issubset(meta.columns):

    xy = meta[
        ["fullres_x", "fullres_y"]
    ].to_numpy(dtype=np.float64)

    print("Coordinates: full-resolution pixels")

else:

    xy = np.column_stack([
        meta.array_col.to_numpy() / 2,
        meta.array_row.to_numpy()
        * np.sqrt(3) / 2
    ])

    print("Coordinates: Visium hexagonal lattice")

assert xy.shape == (N, 2)
assert np.isfinite(xy).all()


# Lattice coordinates for multiscale radii

lattice = np.column_stack([
    meta.array_col.to_numpy() / 2,
    meta.array_row.to_numpy()
    * np.sqrt(3) / 2
])


# ==========================================
# 8. Exact uploaded dual graph
# ==========================================

def spatial_edges(coords, k):

    _, neighbors = cKDTree(
        coords
    ).query(
        coords,
        k=k + 1,
        workers=1
    )

    edges = {
        tuple(sorted((i, int(j))))
        for i, row in enumerate(neighbors)
        for j in row
        if i != j
    }

    return np.asarray(
        sorted(edges),
        dtype=np.int64
    ).reshape(-1, 2)


def expression_edges(
    features, k, block_size=256
):

    z = unit(features)

    n = len(z)

    blocks = []

    for start in range(
        0, n, block_size
    ):

        sources = np.arange(
            start,
            min(start + block_size, n)
        )

        sim = np.maximum(
            z[sources] @ z.T,
            0.0
        )

        sim[
            np.arange(len(sources)),
            sources
        ] = -np.inf

        targets = np.argpartition(
            -sim,
            kth=k - 1,
            axis=1
        )[:, :k]

        for row, ids in enumerate(targets):

            targets[row] = ids[
                np.lexsort(
                    (ids, -sim[row, ids])
                )
            ]

        directed = np.column_stack([
            np.repeat(sources, k),
            targets.ravel()
        ])

        blocks.append(
            np.sort(directed, axis=1)
        )

    return np.unique(
        np.concatenate(blocks),
        axis=0
    ).astype(np.int64)


def make_adjacency(edges):

    row = np.concatenate([
        edges[:, 0],
        edges[:, 1]
    ])

    col = np.concatenate([
        edges[:, 1],
        edges[:, 0]
    ])

    return sp.csr_matrix(
        (
            np.ones(
                len(row),
                dtype=np.float32
            ),
            (row, col)
        ),
        shape=(N, N)
    )


def row_stochastic(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    # Retain own features for isolated nodes

    A = A + sp.diags(
        (degree == 0).astype(np.float32)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return (
        sp.diags(
            1.0 / np.maximum(degree, 1e-8)
        ) @ A
    ).tocsr()


def radius_adjacency(radius):

    edges = cKDTree(
        lattice
    ).query_pairs(
        radius,
        output_type="ndarray"
    )

    return make_adjacency(edges)


with threadpool_limits(
    limits=args.threads
):

    edges_s = spatial_edges(
        xy, SPATIAL_K
    )

    edges_e = expression_edges(
        RNA_STD, EXPRESSION_K
    )

    edges_g = expression_edges(
        G, EXPRESSION_K
    )

    edges_nb = expression_edges(
        RNA_NB, EXPRESSION_K
    )


A_s = make_adjacency(edges_s)
A_e = make_adjacency(edges_e)
A_g = make_adjacency(edges_g)
A_nb = make_adjacency(edges_nb)

W_s = row_stochastic(A_s)
W_e = row_stochastic(A_e)
W_g = row_stochastic(A_g)
W_nb = row_stochastic(A_nb)

W1 = row_stochastic(
    radius_adjacency(1.01)
)

W3 = row_stochastic(
    radius_adjacency(3.01)
)

print("\n===== GRAPH AUDIT =====")
print("Spatial edges:", len(edges_s))
print("HVG expression edges:", len(edges_e))
print("scGPT expression edges:", len(edges_g))
print("NB expression edges:", len(edges_nb))

np.save(
    OUT / "spatial_edges.npy",
    edges_s
)

np.save(
    OUT / "expression_edges.npy",
    edges_e
)

np.save(
    OUT / "scgpt_edges.npy",
    edges_g
)

np.save(
    OUT / "nb_edges.npy",
    edges_nb
)


# ==========================================
# 9. Non-trainable RNA graph representations
# ==========================================

def spatial_view(z, W):

    return combine(
        unit(z),
        unit(W @ z)
    )


def dual_view(z, We):

    spatial = W_s @ z
    expression = We @ z

    return combine(
        unit(z),
        unit(spatial),
        unit(expression)
    )


def multi_view(z):

    local = W1 @ z
    context = W3 @ z

    gradient = z - local

    return combine(
        unit(z),
        unit(local),
        unit(context),
        unit(gradient)
    )


# ==========================================
# 10. Trainable no-gate GCN
# ==========================================

def torch_sparse(A):

    coo = A.tocoo()

    indices = torch.from_numpy(
        np.vstack([
            coo.row,
            coo.col
        ]).astype(np.int64)
    )

    values = torch.from_numpy(
        coo.data.astype(np.float32)
    )

    return torch.sparse_coo_tensor(
        indices,
        values,
        size=coo.shape,
        device=DEVICE
    ).coalesce()


class NoGateGCN(nn.Module):

    def __init__(self, din, graphs):

        super().__init__()

        self.graphs = graphs

        self.input_layer = nn.Linear(
            din, 128
        )

        self.layer1 = nn.Linear(
            128, 128
        )

        self.layer2 = nn.Linear(
            128, 64
        )

        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, din)
        )

        self.norm = nn.LayerNorm(128)

    def propagate(self, h):

        if not self.graphs:

            return h

        views = [
            torch.sparse.mm(A, h)
            for A in self.graphs
        ]

        message = torch.stack(
            views
        ).mean(dim=0)

        # Fixed self/neighbor mixture.
        # No learnable gate.

        return 0.5 * h + 0.5 * message

    def encode(self, x):

        h = F.gelu(
            self.input_layer(x)
        )

        h = self.propagate(h)

        h = self.norm(
            F.gelu(
                self.layer1(h)
            )
        )

        h = self.propagate(h)

        return self.layer2(h)

    def forward(self, x):

        z = self.encode(x)

        return z, self.decoder(z)


def train_gcn(features, graphs, seed):

    torch.manual_seed(seed)

    x = torch.as_tensor(
        rms_scale(features),
        dtype=torch.float32,
        device=DEVICE
    )

    graph_tensors = [
        torch_sparse(A)
        for A in graphs
    ]

    model = NoGateGCN(
        x.shape[1],
        graph_tensors
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    for epoch in range(args.epochs):

        model.train()

        # Mask 30% of feature entries.
        # Predict masked features without labels.

        mask = (
            torch.rand_like(x) < 0.30
        )

        corrupted = x.masked_fill(
            mask, 0.0
        )

        z, reconstruction = model(
            corrupted
        )

        loss = (
            reconstruction[mask] -
            x[mask]
        ).square().mean()

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()

        if (
            (epoch + 1) % 50 == 0
            or epoch == 0
        ):

            print(
                f"Epoch {epoch + 1:03d} "
                f"loss={loss.item():.6f}",
                flush=True
            )

    model.eval()

    with torch.inference_mode():

        z = model.encode(
            x
        ).cpu().numpy()

    assert np.isfinite(z).all()

    return unit(z)


# ==========================================
# 11. Unified clustering
# ==========================================

def evaluate_representation(
    name, features, seed
):

    features = np.asarray(
        features,
        dtype=np.float32
    )

    assert features.shape[0] == N
    assert np.isfinite(features).all()

    # -------------------------------
    # K-means
    # -------------------------------

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(features)

    evaluate(
        name + "_KM",
        pred,
        seed
    )

    # -------------------------------
    # GMM with tied covariance
    # Same protocol as E09
    # -------------------------------

    d = min(
        32,
        features.shape[1],
        len(features) - 1
    )

    Z = PCA(
        n_components=d,
        random_state=seed,
        svd_solver="randomized"
    ).fit_transform(features)

    Z = rms_scale(Z)

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(Z)

    evaluate(
        name + "_GMM",
        model.predict(Z),
        seed
    )

    np.savez_compressed(
        OUT / f"{name}_{seed}_features.npz",
        barcode=np.asarray(barcodes).astype(str),
        embedding=features
    )


def scaled_graph(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return A / max(
        degree.mean(),
        1e-8
    )


# ==========================================
# 12. Main benchmark
# ==========================================

with threadpool_limits(
    limits=args.threads
):

    for seed in args.seeds:

        print(
            "\n===== SEED", seed, "=====",
            flush=True
        )

        # --------------------------
        # Original historical RNA
        # --------------------------

        old = project(
            RNA, seed
        )

        # --------------------------
        # Uploaded PCA representations
        # --------------------------

        log64 = project(
            RNA_LOG, seed
        )

        hvg64 = unit(
            RNA_PCA512[:, :64]
        )

        hvg128 = unit(
            RNA_PCA512[:, :128]
        )

        hvg256 = unit(
            RNA_PCA512[:, :256]
        )

        hvg512 = unit(
            RNA_PCA512
        )

        # --------------------------
        # NB RNA
        # --------------------------

        nb64 = project(
            RNA_NB, seed
        )

        # --------------------------
        # scGPT RNA
        # --------------------------

        g64 = project(
            G, seed
        )

        g512 = unit(G)

        # --------------------------
        # RNA hybrid
        # --------------------------

        hybrid = combine(
            hvg64, g64
        )

        hybrid_multi = combine(
            multi_view(hvg64),
            multi_view(g64)
        )

        representations = {

            # Historical baseline

            "OldRNA64":
                old,

            # Preprocessing comparison

            "LogHVG64":
                log64,

            "ZscoreHVG64":
                hvg64,

            "ZscoreHVG128":
                hvg128,

            "ZscoreHVG256":
                hvg256,

            "ZscoreHVG512":
                hvg512,

            "UploadedPCA512_RMS":
                RNA_PCA512,

            # NB branch

            "NB64":
                nb64,

            "NB64_multiscale":
                multi_view(nb64),

            "NB64_dual":
                dual_view(nb64, W_nb),

            # Original RNA multiscale

            "OldRNA64_multiscale":
                multi_view(old),

            # Uploaded no-gate dual graph

            "HVG64_spatial":
                spatial_view(hvg64, W_s),

            "HVG64_expression":
                spatial_view(hvg64, W_e),

            "HVG64_dual":
                dual_view(hvg64, W_e),

            "HVG512_dual":
                dual_view(hvg512, W_e),

            "HVG64_multiscale":
                multi_view(hvg64),

            # scGPT branch

            "scGPT64":
                g64,

            "scGPT512":
                g512,

            "scGPT64_spatial":
                spatial_view(g64, W_s),

            "scGPT64_expression":
                spatial_view(g64, W_g),

            "scGPT64_dual_HVGgraph":
                dual_view(g64, W_e),

            "scGPT64_dual_ownGraph":
                dual_view(g64, W_g),

            "scGPT512_dual":
                dual_view(g512, W_g),

            "scGPT64_multiscale":
                multi_view(g64),

            # Hybrid RNA

            "HybridRNA":
                hybrid,

            "HybridRNA_multiscale":
                hybrid_multi,

            "HybridRNA_dual":
                combine(
                    dual_view(hvg64, W_e),
                    dual_view(g64, W_g)
                )
        }

        for name, features in representations.items():

            evaluate_representation(
                name,
                features,
                seed
            )

        # --------------------------
        # Graph-only spectral controls
        # --------------------------

        spectral_graphs = {

            "Spatial_spectral":
                A_s,

            "HVG_spectral":
                A_e,

            "scGPT_spectral":
                A_g,

            "NB_spectral":
                A_nb,

            "HVG_dual_spectral":
                0.5 * scaled_graph(A_s)
                + 0.5 * scaled_graph(A_e),

            "scGPT_dual_spectral":
                0.5 * scaled_graph(A_s)
                + 0.5 * scaled_graph(A_g)
        }

        for name, A in spectral_graphs.items():

            raw = spectral_cluster(A.tocsr(), seed)
            pred = None
            try:
                arr = np.asarray(raw)
                if arr.shape == (N,) and arr.dtype.kind in 'iu':
                    pred = arr
            except (ValueError, TypeError):
                pass
            if pred is None:
                candidates = []
                for item in raw:
                    arr = np.asarray(item)
                    if arr.shape == (N,) and arr.dtype.kind in 'iu':
                        if len(np.unique(arr)) == K:
                            candidates.append(arr)
                assert len(candidates) == 1, 'Unexpected spectral output'
                pred = candidates[0]
            pred = np.asarray(pred, dtype=np.int64)
            assert pred.shape == (N,)

            evaluate(
                name,
                pred,
                seed
            )

        # --------------------------
        # Trainable deep RNA branches
        # --------------------------

        if not args.skip_gcn:

            deep_experiments = [

                (
                    "Teacher512_AE",
                    RNA_PCA512,
                    []
                ),

                (
                    "Teacher512_GCN_spatial",
                    RNA_PCA512,
                    [W_s]
                ),

                (
                    "Teacher512_GCN_expression",
                    RNA_PCA512,
                    [W_e]
                ),

                (
                    "Teacher512_GCN_dual",
                    RNA_PCA512,
                    [W_s, W_e]
                ),

                (
                    "Teacher512_GCN_dual_L2",
                    hvg512,
                    [W_s, W_e]
                ),


                (
                    "HVG_maskedAE",
                    hvg64,
                    []
                ),

                (
                    "HVG_GCN_spatial",
                    hvg64,
                    [W_s]
                ),

                (
                    "HVG_GCN_expression",
                    hvg64,
                    [W_e]
                ),

                (
                    "HVG_GCN_dual",
                    hvg64,
                    [W_s, W_e]
                ),

                (
                    "NB_GCN_dual",
                    nb64,
                    [W_s, W_nb]
                ),

                (
                    "scGPT_maskedAE",
                    g64,
                    []
                ),

                (
                    "scGPT_GCN_dual_HVGgraph",
                    g64,
                    [W_s, W_e]
                ),

                (
                    "scGPT_GCN_dual_ownGraph",
                    g64,
                    [W_s, W_g]
                ),

                (
                    "HybridRNA_GCN_dual",
                    hybrid,
                    [W_s, W_e, W_g]
                )
            ]

            for name, features, graphs in deep_experiments:

                print(
                    "\nTraining:", name,
                    flush=True
                )

                z = train_gcn(
                    features,
                    graphs,
                    seed
                )

                evaluate_representation(
                    name,
                    z,
                    seed
                )

        pd.DataFrame(records).to_csv(
            OUT / "metrics.csv",
            index=False
        )


# ==========================================
# 13. Final results
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUT / "metrics.csv",
    index=False
)

pd.DataFrame(regional).to_csv(
    OUT / "regional_metrics.csv",
    index=False
)

summary = df.groupby(
    "method"
).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean"),
    AMI=("AMI", "mean"),
    interface=("interface_accuracy", "mean"),
    interior=("interior_accuracy", "mean")
).sort_values(
    "ARI",
    ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E14 ALL RNA BRANCHES =====")

print(
    summary.round(4).to_string()
)

print("\n===== TOP 15 RNA MODELS =====")

print(
    summary.head(15).round(4).to_string()
)

print("\n===== BEST RNA MODEL =====")
print(summary.index[0])
print(summary.iloc[0].round(4))

print("\nFinished:", OUT)

