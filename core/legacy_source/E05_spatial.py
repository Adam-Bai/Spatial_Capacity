import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path
from datetime import datetime
import argparse
import gzip

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    precision_recall_fscore_support
)

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# 0. Experiment configuration
# ==========================================

parser = argparse.ArgumentParser()
parser.add_argument("--sample", default="M2")
parser.add_argument("--epochs", type=int, default=80)
parser.add_argument("--seeds", nargs="+", type=int,
                    default=[42, 123, 2026])
args = parser.parse_args()

DIMS = [8, 16, 32, 64, 128, 256]
HVG = 3000
KNN = 15

ROOT = Path("data/geo/raw")

OUT = Path("results/E05_spatial") / (
    args.sample + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Output:", OUT)

# ==========================================
# 1. Load RNA and metadata
# ==========================================

path = next(
    ROOT.glob(
        f"*_{args.sample}_filtered_feature_bc_matrix.h5"
    )
)

prefix = path.name.replace(
    "_filtered_feature_bc_matrix.h5", ""
)

with h5py.File(path, "r") as f:

    m = f["matrix"]

    X = csc_matrix(
        (
            m["data"][:],
            m["indices"][:],
            m["indptr"][:]
        ),
        shape=tuple(m["shape"][:])
    )

    genes = np.array([
        g.decode() for g in m["features/name"][:]
    ])

    barcodes = [
        b.decode() for b in m["barcodes"][:]
    ]

    if "feature_type" in m["features"]:

        types = np.array([
            g.decode()
            for g in m["features/feature_type"][:]
        ])

        keep = types == "Gene Expression"
        X = X[keep, :]
        genes = genes[keep]

X = X.T.tocsr().astype(np.float32)
X.sum_duplicates()
X.eliminate_zeros()

umi = np.asarray(X.sum(axis=1)).ravel()

X = X.multiply(
    (1e4 / np.maximum(umi, 1))[:, None]
).tocsr()

X.data = np.log1p(X.data)

mean = np.asarray(X.mean(axis=0)).ravel()

var = (
    np.asarray(X.power(2).mean(axis=0)).ravel()
    - mean ** 2
)

idx = np.argsort(var, kind="stable")[-HVG:][::-1]

X = X[:, idx].toarray().astype(np.float32)

center = X.mean(axis=0)
X -= center

np.save(OUT / "hvg_names.npy", genes[idx])
np.save(OUT / "hvg_center.npy", center)

meta = pd.DataFrame({
    "barcode": barcodes,
    "umi": umi
})

# Handle both real gzip and plain text
def read_auto(path, **kwargs):

    with open(path, "rb") as f:
        magic = f.read(2)

    opener = gzip.open if magic == b"\x1f\x8b" else open

    with opener(path, "rt") as f:
        return pd.read_csv(f, **kwargs)

ann = read_auto(
    ROOT / f"{prefix}_pathologist_annotations.csv.gz",
    keep_default_na=False
).rename(columns={"Barcode": "barcode"})

pos = read_auto(
    ROOT / f"{prefix}_tissue_positions_list.csv.gz",
    header=None
)

if str(pos.iloc[0, 0]).lower() == "barcode":
    pos = pos.iloc[1:].copy()

pos.columns = [
    "barcode", "in_tissue",
    "array_row", "array_col",
    "pixel_row", "pixel_col"
]

for c in pos.columns[1:]:
    pos[c] = pd.to_numeric(pos[c], errors="raise")

meta = meta.merge(
    ann, on="barcode", validate="one_to_one"
)

meta = meta.merge(
    pos, on="barcode", validate="one_to_one"
)

assert meta.barcode.tolist() == barcodes

meta["label"] = (
    meta["Annotations"]
    .str.strip()
    .str.casefold()
    .str.replace("tumour", "tumor")
    .str.replace("artefacts", "artifacts")
)

valid = (
    ~meta.label.isin(["", "artifacts"])
    & ~meta.label.str.contains(r"\*|\?", regex=True)
).to_numpy()

classes = sorted(meta.loc[valid, "label"].unique())
K = len(classes)

assert K >= 2

y = pd.Categorical(
    meta.label,
    categories=classes
).codes.astype(int)

print("RNA shape:", X.shape)
print("Valid spots:", valid.sum())
print("Classes:", classes)

# ==========================================
# 2. Define spatial interior / boundary
# ==========================================

coords = meta[
    ["array_row", "array_col"]
].to_numpy(dtype=int)

lookup = {
    tuple(p): i for i, p in enumerate(coords)
}

# Visium hexagonal lattice
offsets = [
    (0, -2), (0, 2),
    (-1, -1), (-1, 1),
    (1, -1), (1, 1)
]

zones = np.full(
    len(meta), "undetermined", dtype=object
)

for i, (r, c) in enumerate(coords):

    if not valid[i]:
        continue

    neighbors = []

    for dr, dc in offsets:

        j = lookup.get((r + dr, c + dc))

        if j is not None and valid[j]:
            neighbors.append(j)

    if len(neighbors) < 3:
        continue

    same = np.all(y[neighbors] == y[i])

    zones[i] = "interior" if same else "interface"

meta["zone"] = zones

meta.to_csv(OUT / "spot_metadata.csv", index=False)

print("\nSpatial strata:")
print(pd.crosstab(
    meta.loc[valid, "label"],
    meta.loc[valid, "zone"]
).to_string())

# ==========================================

from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix, diags
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score

# Visium physical lattice
xy = np.column_stack([
    meta.array_col,
    meta.array_row * np.sqrt(3)
])

D = cdist(xy, xy)

# First-order spatial adjacency
A = csr_matrix(
    ((D > 0) & (D <= 2.01)).astype(np.float32)
)

I = diags(np.ones(len(X)))

A = A + I

P = diags(
    1 / np.asarray(A.sum(axis=1)).ravel()
) @ A

records = []

for seed in args.seeds:

    # RNA representation
    Z = PCA(
        n_components=64,
        random_state=seed,
        svd_solver="randomized"
    ).fit_transform(X)

    # Multiscale spatial evidence
    Z1 = P @ Z
    Z2 = P @ Z1
    Z3 = P @ Z2
    Z5 = P @ (P @ Z3)

    # Local expression gradients
    G = Z - Z1

    def scale(a):

        a = a - a.mean(axis=0)
        return a / max(
            np.sqrt(np.mean(a ** 2)), 1e-8
        )

    representations = {
        "RNA": Z,

        "Spatial_1hop": Z1,

        "Spatial_3hop": Z3,

        "Spatial_5hop": Z5,

        "Multiscale_Equal": np.column_stack([
            scale(Z),
            scale(Z1),
            scale(Z3),
            scale(Z5)
        ]),

        "Multiscale_Spatial": np.column_stack([
            0.5 * scale(Z),
            scale(Z1),
            scale(Z3),
            scale(Z5)
        ]),

        "Multiscale_Boundary": np.column_stack([
            scale(Z),
            scale(Z1),
            scale(Z3),
            0.5 * scale(G)
        ]),

        "RNA_Cosine": normalize(Z),

        "Spatial_Cosine": normalize(Z3),

        # Diagnostic: spatial position alone
        "Coordinates_Only": scale(xy)
    }

    for name, H in representations.items():

        for algorithm in ["kmeans", "gmm"]:

            if algorithm == "kmeans":

                pred = KMeans(
                    n_clusters=K,
                    n_init=20,
                    random_state=seed
                ).fit_predict(H)

            else:

                pred = GaussianMixture(
                    n_components=K,
                    covariance_type="diag",
                    reg_covar=1e-4,
                    n_init=5,
                    random_state=seed
                ).fit_predict(H)

            ari = adjusted_rand_score(
                y[valid], pred[valid]
            )

            nmi = normalized_mutual_info_score(
                y[valid], pred[valid]
            )

            sil = silhouette_score(H, pred)

            records.append({
                "seed": seed,
                "representation": name,
                "algorithm": algorithm,
                "ARI": ari,
                "NMI": nmi,
                "silhouette": sil
            })

            print(
                f"{name:24s} {algorithm:8s} "
                f"ARI={ari:.4f} NMI={nmi:.4f}",
                flush=True
            )

            np.save(
                OUT / f"{name}_{algorithm}_{seed}.npy",
                pred
            )

df = pd.DataFrame(records)

df.to_csv(
    OUT / "spatial_metrics.csv", index=False
)

summary = df.groupby(
    ["representation", "algorithm"]
)[["ARI", "NMI", "silhouette"]].mean()

summary.to_csv(OUT / "summary.csv")

print("\n===== SPATIAL BASELINES =====")
print(summary.round(4).to_string())
print("\nFinished:", OUT)
