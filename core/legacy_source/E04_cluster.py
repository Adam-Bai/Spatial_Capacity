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

OUT = Path("results/E04_cluster") / (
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
# 3. Nested Masked Autoencoder
# ==========================================

class NestedAE(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 256)
        )

        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, input_dim)
        )

    def compress(self, z, d):

        mask = (
            torch.arange(256, device=z.device) < d
        ).to(z.dtype)

        return z * mask


def train_ae(X, seed):

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = NestedAE(X.shape[1]).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    data = torch.tensor(
        X, dtype=torch.float32, device=device
    )

    model.train()

    for epoch in range(args.epochs):

        perm = torch.randperm(
            len(data), device=device
        )

        losses = []

        for idx in perm.split(128):

            target = data[idx]

            mask = (
                torch.rand_like(target) > 0.15
            ).float()

            z = model.encoder(target * mask)

            d = int(rng.choice(DIMS[:-1]))

            full = model.decoder(z)

            small = model.decoder(
                model.compress(z, d)
            )

            loss = (
                F.mse_loss(full, target)
                + F.mse_loss(small, target)
            )

            optim.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optim.step()

            losses.append(loss.item())

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch+1}: "
                f"loss={np.mean(losses):.5f}",
                flush=True
            )

    model.eval()

    with torch.no_grad():
        Z = model.encoder(data).cpu().numpy()

    torch.save(
        model.state_dict(),
        OUT / f"nested_ae_seed{seed}.pt"
    )

    return Z

# ==========================================

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.spatial import cKDTree

SOURCE = Path(
    "results/E02_region/M2_20261125_151605"
)

CONFIGS = [
    (8, 16, 32),
    (16, 32, 64),
    (32, 64, 128),
    (64, 128, 256)
]

T = 20
MASK_RATE = 0.15

N = len(X)

records = []
regional_records = []
node_records = []

groups = (
    (meta.array_row // 12).astype(str)
    + "_"
    + (meta.array_col // 12).astype(str)
).to_numpy()

coords = np.column_stack([
    meta.array_col,
    meta.array_row * np.sqrt(3)
])

qc = np.column_stack([
    np.log1p(umi),
    np.log1p(
        ((X + center) > 1e-6).sum(axis=1)
    )
])

data = torch.as_tensor(
    X, dtype=torch.float32, device=device
)


# =====================================
# 1. Cluster alignment
# =====================================

def align_clusters(pred, reference):

    cm = np.zeros((K, K), dtype=int)

    np.add.at(cm, (reference, pred), 1)

    rr, cc = linear_sum_assignment(-cm)

    mapping = np.empty(K, dtype=int)
    mapping[cc] = rr

    return mapping[pred]


# =====================================
# 2. Evaluation
# =====================================

def evaluate(pred):

    return {
        "ARI": adjusted_rand_score(
            y[valid], pred[valid]
        ),
        "NMI": normalized_mutual_info_score(
            y[valid], pred[valid]
        ),
        "AMI": adjusted_mutual_info_score(
            y[valid], pred[valid]
        )
    }


# =====================================
# 3. Spatial cross-fitting of controller
# =====================================

def crossfit(features, target, nonlinear=False):

    result = np.zeros(N)

    for tr, te in GroupKFold(
        n_splits=5
    ).split(features, groups=groups):

        dist, _ = cKDTree(coords[te]).query(
            coords[tr]
        )

        tr = tr[dist > 4.0]

        assert len(tr) >= 50

        if nonlinear:

            model = HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=7,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=42
            )

        else:

            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=30.0)
            )

        model.fit(features[tr], target[tr])

        result[te] = model.predict(
            features[te]
        )

    return result


# =====================================
# 4. Main experiment
# =====================================

for seed in args.seeds:

    rng = np.random.default_rng(seed)

    torch.manual_seed(seed)

    ckpt = SOURCE / f"nested_ae_seed{seed}.pt"

    assert ckpt.exists(), ckpt

    model = NestedAE(X.shape[1]).to(device)

    model.load_state_dict(
        torch.load(
            ckpt,
            map_location=device
        )
    )

    model.eval()

    with torch.no_grad():

        Z = model.encoder(data).cpu().numpy()

    models = {}
    clean = {}
    stability = {}
    margins = {}

    # Fit one clustering model per width
    for d in DIMS:

        km = KMeans(
            n_clusters=K,
            n_init=20,
            random_state=seed
        ).fit(Z[:, :d])

        models[d] = km
        clean[d] = km.labels_

        stability[d] = np.zeros(N)

        distances = np.sort(
            km.transform(Z[:, :d]),
            axis=1
        )

        margins[d] = (
            distances[:, 1] - distances[:, 0]
        ) / np.maximum(
            distances[:, 1], 1e-8
        )

    # Shared perturbations across all dimensions
    for t in range(T):

        with torch.no_grad():

            mask = (
                torch.rand_like(data) > MASK_RATE
            ).float()

            Zt = model.encoder(
                data * mask
            ).cpu().numpy()

        for d in DIMS:

            pred = models[d].predict(
                Zt[:, :d]
            )

            stability[d] += (
                pred == clean[d]
            ) / T

    # =====================================
    # 5. Exact-budget dynamic allocation
    # =====================================

    for low, fixed, high in CONFIGS:

        reference = clean[fixed]

        p_low = align_clusters(
            clean[low], reference
        )

        p_high = align_clusters(
            clean[high], reference
        )

        # Label-free stability gain
        gain = (
            stability[high] - stability[low]
        )

        # Controller uses only low-width information
        features = np.column_stack([
            Z[:, :low],
            qc,
            stability[low],
            margins[low]
        ])

        pred_qc = crossfit(qc, gain)

        pred_ridge = crossfit(features, gain)

        pred_nonlinear = crossfit(
            features, gain, nonlinear=True
        )

        n_high = N // 3

        candidates = rng.permutation(N)[
            :3*n_high
        ]

        def allocate(scores):

            dims = np.full(N, fixed)

            dims[candidates] = low

            selected = candidates[
                np.argsort(
                    -scores[candidates],
                    kind="stable"
                )[:n_high]
            ]

            dims[selected] = high

            assert dims.sum() == N * fixed

            pred = np.where(
                dims == high,
                p_high,
                np.where(
                    dims == low,
                    p_low,
                    reference
                )
            )

            return dims, pred

        policies = {
            "umi": qc[:, 0],
            "low_uncertainty": 1 - stability[low],
            "qc_ridge": pred_qc,
            "latent_ridge": pred_ridge,
            "latent_nonlinear": pred_nonlinear,
            "stability_oracle": gain
        }

        fixed_metrics = evaluate(reference)

        records.append({
            "seed": seed,
            "budget": fixed,
            "policy": "fixed",
            **fixed_metrics
        })

        random_metrics = []

        for _ in range(50):

            _, p = allocate(
                rng.random(N)
            )

            random_metrics.append(
                evaluate(p)
            )

        records.append({
            "seed": seed,
            "budget": fixed,
            "policy": "random",
            **pd.DataFrame(
                random_metrics
            ).mean().to_dict()
        })

        for policy, score in policies.items():

            dims, pred = allocate(score)

            metrics = evaluate(pred)

            records.append({
                "seed": seed,
                "budget": fixed,
                "policy": policy,
                **metrics
            })

            # Region F1: labels used for scoring only
            matched_valid = align_clusters(
                pred[valid], y[valid]
            )

            _, recall, f1, support = (
                precision_recall_fscore_support(
                    y[valid],
                    matched_valid,
                    labels=np.arange(K),
                    zero_division=0
                )
            )

            for k, label in enumerate(classes):

                sel = valid & (y == k)

                regional_records.append({
                    "seed": seed,
                    "budget": fixed,
                    "policy": policy,
                    "label": label,
                    "mean_dimension": dims[sel].mean(),
                    "F1": f1[k],
                    "recall": recall[k],
                    "support": support[k]
                })

            node_records.append(pd.DataFrame({
                "barcode": barcodes,
                "seed": seed,
                "budget": fixed,
                "policy": policy,
                "dimension": dims,
                "cluster": pred,
                "stability_gain": gain,
                "routing_score": score
            }))

            print(
                f"seed={seed} "
                f"budget={fixed} "
                f"{policy:20s} "
                f"ARI={metrics['ARI']:.4f} "
                f"NMI={metrics['NMI']:.4f}",
                flush=True
            )


# =====================================
# 6. Results
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    OUT / "cluster_metrics.csv", index=False
)

pd.DataFrame(regional_records).to_csv(
    OUT / "regional_metrics.csv", index=False
)

pd.concat(node_records).to_csv(
    OUT / "node_allocation.csv", index=False
)

summary = df.groupby(
    ["budget", "policy"]
)[["ARI", "NMI", "AMI"]].mean()

summary.to_csv(
    OUT / "cluster_summary.csv"
)

for metric in ["ARI", "NMI", "AMI"]:

    print(f"\n===== {metric} =====")

    print(
        summary[metric].unstack()
        .round(4).to_string()
    )

print("\nFinished:", OUT)
