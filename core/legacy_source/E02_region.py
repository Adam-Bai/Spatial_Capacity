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

OUT = Path("results/E02_region") / (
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
# 4. Nearest-neighbor structure
# ==========================================

def knn(Z):

    indices = NearestNeighbors(
        n_neighbors=KNN + 1
    ).fit(Z).kneighbors(
        Z, return_distance=False
    )

    return np.array([
        row[row != i][:KNN]
        for i, row in enumerate(indices)
    ])


def neighborhood_overlap(a, b):

    return np.array([
        np.isin(x, z).mean()
        for x, z in zip(a, b)
    ])

# ==========================================
# 5. Regional evaluation
# ==========================================

global_rows = []
class_rows = []
spot_frames = []

for seed in args.seeds:

    for method in ["pca", "nested_ae"]:

        print(
            f"\n===== {method}, seed={seed} =====",
            flush=True
        )

        if method == "pca":

            model = PCA(
                n_components=256,
                svd_solver="randomized",
                random_state=seed
            )

            Z = model.fit_transform(X)

        else:

            Z = train_ae(X, seed)

        assert np.isfinite(Z).all()

        np.savez_compressed(
            OUT / f"{method}_seed{seed}.npz",
            embedding=Z,
            barcode=np.array(barcodes)
        )

        # Reference: full 256-dimensional space
        full_neighbors = knn(Z)

        for d in DIMS:

            z = Z[:, :d]

            pred = KMeans(
                n_clusters=K,
                n_init=20,
                random_state=seed
            ).fit_predict(z)

            ari = adjusted_rand_score(
                y[valid], pred[valid]
            )

            nmi = normalized_mutual_info_score(
                y[valid], pred[valid]
            )

            ami = adjusted_mutual_info_score(
                y[valid], pred[valid]
            )

            # Hungarian matching:
            # evaluation only, never used for training
            cm = np.zeros((K, K), dtype=int)

            np.add.at(
                cm, (y[valid], pred[valid]), 1
            )

            rr, cc = linear_sum_assignment(-cm)

            mapping = np.empty(K, dtype=int)
            mapping[cc] = rr

            matched = mapping[pred]

            precision, recall, f1, support = (
                precision_recall_fscore_support(
                    y[valid],
                    matched[valid],
                    labels=np.arange(K),
                    zero_division=0
                )
            )

            # Structure preservation among all spots
            local = knn(z)

            overlap = neighborhood_overlap(
                local, full_neighbors
            )

            # Label purity among annotated spots
            # Diagnostic only
            local_valid = knn(z[valid])

            yv = y[valid]

            purity = np.full(len(meta), np.nan)

            purity[valid] = (
                yv[local_valid] == yv[:, None]
            ).mean(axis=1)

            correct = np.full(len(meta), np.nan)

            correct[valid] = (
                matched[valid] == y[valid]
            ).astype(float)

            global_rows.append({
                "method": method,
                "seed": seed,
                "dimension": d,
                "ARI": ari,
                "NMI": nmi,
                "AMI": ami,
                "macro_F1": f1.mean()
            })

            for k, label in enumerate(classes):

                mask = valid & (y == k)

                class_rows.append({
                    "method": method,
                    "seed": seed,
                    "dimension": d,
                    "label": label,
                    "support": support[k],
                    "precision": precision[k],
                    "recall": recall[k],
                    "F1": f1[k],
                    "knn_purity": np.nanmean(purity[mask]),
                    "knn_overlap": overlap[mask].mean()
                })

            spot_frames.append(pd.DataFrame({
                "method": method,
                "seed": seed,
                "dimension": d,
                "barcode": barcodes,
                "label": meta.label,
                "zone": zones,
                "umi": umi,
                "correct": correct,
                "knn_purity": purity,
                "knn_overlap": overlap
            }))

            print(
                f"d={d:3d} "
                f"ARI={ari:.4f} "
                f"NMI={nmi:.4f} "
                f"Macro-F1={f1.mean():.4f}",
                flush=True
            )

# ==========================================
# 6. Save and summarize
# ==========================================

gdf = pd.DataFrame(global_rows)
cdf = pd.DataFrame(class_rows)
sdf = pd.concat(spot_frames, ignore_index=True)

gdf.to_csv(
    OUT / "global_metrics.csv", index=False
)

cdf.to_csv(
    OUT / "region_metrics.csv", index=False
)

sdf.to_csv(
    OUT / "spot_metrics.csv", index=False
)

regional = cdf.groupby(
    ["method", "label", "dimension"]
)[["F1", "recall", "knn_purity", "knn_overlap"]].mean()

regional.to_csv(OUT / "region_summary.csv")

# Interior versus interface
zone_summary = sdf[
    sdf.zone.isin(["interior", "interface"])
].groupby(
    ["method", "label", "zone", "dimension"]
).agg(
    recall=("correct", "mean"),
    purity=("knn_purity", "mean"),
    overlap=("knn_overlap", "mean"),
    n_spots=("barcode", "nunique")
)

zone_summary.to_csv(
    OUT / "interior_interface_summary.csv"
)

# Retrospective region-specific saturation dimension
# This is an evaluation diagnostic, not a training target.
sat = []

for (method, label), group in cdf.groupby(
    ["method", "label"]
):

    curve = group.groupby("dimension").F1.mean()

    best = curve.max()

    eligible = curve[curve >= best - 0.02]

    sat.append({
        "method": method,
        "label": label,
        "best_F1": best,
        "best_dimension": int(curve.idxmax()),
        "saturation_dimension": int(eligible.index.min())
    })

sat = pd.DataFrame(sat)

sat.to_csv(
    OUT / "region_saturation.csv", index=False
)

# Spot-level structural preservation dimension
# Require >=80% overlap at this and all larger dimensions.
piv = sdf.pivot(
    index=["method", "seed", "barcode"],
    columns="dimension",
    values="knn_overlap"
)[DIMS]

a = piv.to_numpy()

suffix_min = np.minimum.accumulate(
    a[:, ::-1], axis=1
)[:, ::-1]

needed = np.asarray(DIMS)[
    (suffix_min >= 0.8).argmax(axis=1)
]

dmap = piv.reset_index()[
    ["method", "seed", "barcode"]
]

dmap["structural_dimension"] = needed

dmap = dmap.merge(
    meta[[
        "barcode", "label", "zone", "umi",
        "array_row", "array_col"
    ]],
    on="barcode",
    validate="many_to_one"
)

dmap.to_csv(
    OUT / "spot_dimension_map.csv", index=False
)

# ==========================================
# 7. Generate plots
# ==========================================

for method, group in cdf.groupby("method"):

    fig, ax = plt.subplots(figsize=(8, 5))

    for label, sub in group.groupby("label"):

        curve = sub.groupby("dimension").F1.mean()

        ax.plot(
            curve.index, curve.values,
            marker="o", label=label
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS, labels=DIMS)
    ax.set_xlabel("Representation dimension")
    ax.set_ylabel("Region F1")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{method}_region_F1.png", dpi=220
    )

    plt.close(fig)

    dm = dmap[dmap.method == method].groupby(
        "barcode"
    ).structural_dimension.median()

    plot_df = meta.join(dm, on="barcode")

    fig, ax = plt.subplots(figsize=(8, 7))

    sc = ax.scatter(
        plot_df.array_col,
        plot_df.array_row * np.sqrt(3),
        c=np.log2(plot_df.structural_dimension),
        cmap="viridis",
        vmin=3, vmax=8,
        s=18
    )

    cb = fig.colorbar(sc, ax=ax)

    cb.set_ticks(
        np.log2(DIMS), labels=DIMS
    )

    cb.set_label("Structural preservation dimension")

    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        f"{args.sample}: {method}"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / f"{method}_dimension_map.png",
        dpi=220
    )

    plt.close(fig)

print("\n===== GLOBAL METRICS =====")
print(
    gdf.groupby(
        ["method", "dimension"]
    )[["ARI", "NMI", "macro_F1"]]
    .mean().round(4).to_string()
)

print("\n===== REGION F1 =====")
print(
    cdf.groupby(
        ["method", "label", "dimension"]
    ).F1.mean().unstack().round(4).to_string()
)

print("\n===== REGION SATURATION =====")
print(sat.round(4).to_string(index=False))

print("\n===== INTERIOR / INTERFACE =====")
print(
    zone_summary.round(4).to_string()
)

print("\nFinished:", OUT)
