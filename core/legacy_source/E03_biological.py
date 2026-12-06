import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path
from datetime import datetime
import argparse
import gzip

import numpy as np
import pandas as pd
import h5py

from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================================
# 0. Configuration
# ======================================

parser = argparse.ArgumentParser()

parser.add_argument("--sample", default="M2")
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--seeds", nargs="+", type=int,
                    default=[42, 123])
parser.add_argument("--hvg", type=int, default=3000)
parser.add_argument("--bio-weight", type=float, default=1.0)

args = parser.parse_args()

DIMS = [8, 16, 32, 64, 128, 256]
EPSILON = 0.05
MIN_SKILL = 0.10

ROOT = Path("data/geo/raw")

OUT = Path("results/E03_biological") / (
    args.sample + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Output:", OUT)

# ======================================
# 1. Biological programs
# ======================================

PROGRAMS = {
    "epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19"
    ],
    "basal": [
        "KRT5", "KRT14", "KRT17", "TP63"
    ],
    "proliferation": [
        "MKI67", "TOP2A", "PCNA", "CCNB1"
    ],
    "fibroblast": [
        "COL1A1", "COL1A2", "DCN", "LUM"
    ],
    "mesenchymal": [
        "VIM", "FN1", "ZEB1", "SNAI2"
    ],
    "T_cell": [
        "CD3D", "CD3E", "TRAC", "CD8A"
    ],
    "B_cell": [
        "MS4A1", "CD79A", "CD79B", "CD19"
    ],
    "myeloid": [
        "LYZ", "CD68", "CD163", "CSF1R"
    ],
    "adipocyte": [
        "ADIPOQ", "PLIN1", "FABP4", "LEP"
    ],
    "endothelial": [
        "PECAM1", "VWF", "CLDN5", "FLT1"
    ]
}

NAMES = list(PROGRAMS)

PANEL = sorted({
    gene
    for genes in PROGRAMS.values()
    for gene in genes
})

PROFILES = {
    "balanced": np.ones(10),
    "epithelial_prolif": np.array([
        3,3,3,1,1,1,1,1,1,1
    ]),
    "microenvironment": np.array([
        1,1,1,3,3,3,3,3,1,3
    ])
}

PROFILES = {
    name: w / w.sum()
    for name, w in PROFILES.items()
}

# ======================================
# 2. Read raw expression
# ======================================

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

# ======================================
# 3. Construct hidden biological targets
# ======================================

targets = []

for program, markers in PROGRAMS.items():

    available = [g for g in markers if g in genes]

    if len(available) < 2:
        raise RuntimeError(
            f"Insufficient markers: {program}"
        )

    values = []

    for gene in available:

        idx = np.flatnonzero(genes == gene)

        counts = np.asarray(
            X[:, idx].sum(axis=1)
        ).ravel()

        score = np.log1p(
            1e4 * counts / np.maximum(umi, 1)
        )

        values.append(score)

    targets.append(
        np.column_stack(values).mean(axis=1)
    )

    print(program, "markers:", available)

B = np.column_stack(targets).astype(np.float32)

# Remove all target marker genes from input
keep = ~np.isin(genes, PANEL)

X = X[:, keep].tocsr()
genes = genes[keep]

assert not np.isin(genes, PANEL).any()

input_umi = np.asarray(
    X.sum(axis=1)
).ravel()

X = X.multiply(
    (1e4 / np.maximum(input_umi, 1))[:, None]
).tocsr()

X.data = np.log1p(X.data)

print("Input shape:", X.shape)
print("Hidden marker panel:", len(PANEL))
print("Biological target shape:", B.shape)

# ======================================
# 4. Spatial metadata
# ======================================

def read_auto(path, **kwargs):

    with open(path, "rb") as f:
        magic = f.read(2)

    opener = (
        gzip.open if magic == b"\x1f\x8b" else open
    )

    with opener(path, "rt") as f:
        return pd.read_csv(f, **kwargs)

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

ann = read_auto(
    ROOT / f"{prefix}_pathologist_annotations.csv.gz",
    keep_default_na=False
).rename(columns={"Barcode": "barcode"})

meta = pd.DataFrame({
    "barcode": barcodes,
    "umi": umi
})

meta = meta.merge(
    pos, on="barcode", validate="one_to_one"
)

meta = meta.merge(
    ann, on="barcode", validate="one_to_one"
)

assert meta.barcode.tolist() == barcodes

meta["label"] = (
    meta.Annotations.str.strip().str.casefold()
    .str.replace("tumour", "tumor")
    .str.replace("artefacts", "artifacts")
)

# Labels used only in final diagnostic summaries
meta["valid_label"] = (
    ~meta.label.isin(["", "artifacts"])
    & ~meta.label.str.contains(r"\*|\?", regex=True)
)

groups = (
    (meta.array_row // 12).astype(str)
    + "_"
    + (meta.array_col // 12).astype(str)
)

coords = np.column_stack([
    meta.array_col.to_numpy(),
    meta.array_row.to_numpy() * np.sqrt(3)
])

meta["spatial_group"] = groups

splitter = GroupKFold(n_splits=args.folds)

splits = list(
    splitter.split(meta, groups=groups)
)

# ======================================
# 5. Deep nested model
# ======================================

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

        self.bio_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, len(NAMES))
        )

    def compress(self, z, d):

        mask = (
            torch.arange(256, device=z.device) < d
        ).to(z.dtype)

        return z * mask


def train_model(x_train, b_train, seed, method):

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = NestedAE(x_train.shape[1]).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    xt = torch.as_tensor(
        x_train, dtype=torch.float32, device=device
    )

    bt = torch.as_tensor(
        b_train, dtype=torch.float32, device=device
    )

    model.train()

    for epoch in range(args.epochs):

        perm = torch.randperm(
            len(xt), device=device
        )

        losses = []

        for idx in perm.split(128):

            x = xt[idx]
            b = bt[idx]

            mask = (
                torch.rand_like(x) > 0.15
            ).float()

            z = model.encoder(x * mask)

            d = int(rng.choice(DIMS[:-1]))
            small = model.compress(z, d)

            loss = (
                F.mse_loss(model.decoder(z), x)
                + F.mse_loss(model.decoder(small), x)
            )

            if method == "bio_nested_ae":

                loss = loss + args.bio_weight * (
                    F.mse_loss(model.bio_head(z), b)
                    + F.mse_loss(model.bio_head(small), b)
                )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()

            losses.append(loss.item())

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch+1}: "
                f"loss={np.mean(losses):.5f}",
                flush=True
            )

    return model.eval()


def encode(model, x):

    with torch.no_grad():

        return model.encoder(
            torch.as_tensor(
                x,
                dtype=torch.float32,
                device=device
            )
        ).cpu().numpy()

# ======================================
# 6. Spatial blocked evaluation
# ======================================

frames = []
fold_records = []

for seed in args.seeds:

    for fold, (train, test) in enumerate(splits):

        # Remove training spots within two
        # lattice spacings of held-out spots.
        dist, _ = cKDTree(coords[test]).query(
            coords[train]
        )

        train = train[dist > 4.0]

        if len(train) < 100:
            raise RuntimeError(
                "Too few training spots after buffer"
            )

        print(
            f"\nSeed {seed}, fold {fold}: "
            f"train={len(train)}, test={len(test)}",
            flush=True
        )

        fold_records.append({
            "seed": seed,
            "fold": fold,
            "train_spots": len(train),
            "test_spots": len(test)
        })

        # HVG selection on training spots only
        xtr_sparse = X[train]

        mean = np.asarray(
            xtr_sparse.mean(axis=0)
        ).ravel()

        var = (
            np.asarray(
                xtr_sparse.power(2).mean(axis=0)
            ).ravel() - mean ** 2
        )

        idx = np.argsort(var)[-args.hvg:][::-1]

        x_train = X[train][:, idx].toarray()
        x_test = X[test][:, idx].toarray()

        center = x_train.mean(axis=0)

        x_train -= center
        x_test -= center

        # Standardize targets using training data only
        b_mean = B[train].mean(axis=0)

        b_std = np.maximum(
            B[train].std(axis=0), 0.1
        )

        b_train = (B[train] - b_mean) / b_std
        b_test = (B[test] - b_mean) / b_std

        # Mean prediction is zero after normalization
        baseline = b_test ** 2

        for method in ["nested_ae", "bio_nested_ae"]:

            print("\n", method, flush=True)

            model = train_model(
                x_train,
                b_train,
                seed,
                method
            )

            z_train = encode(model, x_train)
            z_test = encode(model, x_test)

            if not np.isfinite(z_test).all():
                raise RuntimeError("Invalid embedding")

            for d in DIMS:

                # Same probe class for both models
                ztr = z_train[:, :d]
                zte = z_test[:, :d]

                zm = ztr.mean(axis=0)
                zs = np.maximum(ztr.std(axis=0), 1e-6)

                ztr = (ztr - zm) / zs
                zte = (zte - zm) / zs

                probe = Ridge(alpha=10.0)

                probe.fit(ztr, b_train)

                pred = probe.predict(zte)

                errors = (pred - b_test) ** 2

                frame = pd.DataFrame({
                    "barcode": np.array(barcodes)[test],
                    "method": method,
                    "seed": seed,
                    "fold": fold,
                    "dimension": d
                })

                for k, name in enumerate(NAMES):

                    frame[f"err_{name}"] = errors[:, k]

                    frame[f"base_{name}"] = baseline[:, k]

                frames.append(frame)

                skill = (
                    1 - errors.mean()
                    / max(baseline.mean(), 1e-8)
                )

                print(
                    f"d={d:3d} "
                    f"bio_skill={skill:.4f}",
                    flush=True
                )

            del model

# ======================================
# 7. Biological task losses
# ======================================

raw = pd.concat(frames, ignore_index=True)

raw = raw.merge(
    meta[[
        "barcode", "label", "valid_label",
        "umi", "array_row", "array_col"
    ]],
    on="barcode",
    validate="many_to_one"
)

raw.to_csv(
    OUT / "program_prediction_errors.csv",
    index=False
)

pd.DataFrame(fold_records).to_csv(
    OUT / "spatial_folds.csv", index=False
)

err_cols = ["err_" + x for x in NAMES]
base_cols = ["base_" + x for x in NAMES]

profile_frames = []

for name, weights in PROFILES.items():

    df = raw[[
        "barcode", "method", "seed", "fold",
        "dimension", "label", "valid_label",
        "umi", "array_row", "array_col"
    ]].copy()

    df["task"] = name

    df["loss"] = raw[err_cols].to_numpy() @ weights

    df["baseline"] = (
        raw[base_cols].to_numpy() @ weights
    )

    profile_frames.append(df)

scores = pd.concat(profile_frames, ignore_index=True)

scores.to_csv(
    OUT / "biological_task_losses.csv",
    index=False
)

# ======================================
# 8. Region-level dimension curves
# ======================================

valid = scores[scores.valid_label].copy()

region = valid.groupby(
    ["method", "task", "label", "dimension"]
).agg(
    loss=("loss", "mean"),
    baseline=("baseline", "mean"),
    spots=("barcode", "nunique")
).reset_index()

region["skill"] = (
    1 - region.loss
    / region.baseline.clip(lower=1e-8)
)

region.to_csv(
    OUT / "region_biological_curves.csv",
    index=False
)

# ======================================
# 9. Spot-level task value and dimension
# ======================================

spot = scores.groupby(
    ["method", "task", "barcode", "dimension"]
)[["loss", "baseline"]].mean().reset_index()

records = []

for (method, task, barcode), sub in spot.groupby(
    ["method", "task", "barcode"]
):

    sub = sub.sort_values("dimension")

    losses = sub.loss.to_numpy()
    baseline = sub.baseline.mean()

    best_loss = losses.min()

    best_skill = (
        1 - best_loss / max(baseline, 1e-8)
    )

    value = baseline - losses[-1]

    eligible = np.flatnonzero(
        losses <= best_loss + EPSILON
    )

    resolved = (
        baseline > 1e-6
        and best_skill >= MIN_SKILL
    )

    dimension = (
        DIMS[eligible[0]]
        if resolved else np.nan
    )

    records.append({
        "method": method,
        "task": task,
        "barcode": barcode,
        "biological_value_256": value,
        "best_loss": best_loss,
        "best_skill": best_skill,
        "required_dimension": dimension,
        "resolved": resolved
    })

dmap = pd.DataFrame(records).merge(
    meta,
    on="barcode",
    validate="many_to_one"
)

dmap.to_csv(
    OUT / "biological_dimension_map.csv",
    index=False
)

# ======================================
# 10. Regional summaries
# ======================================

summary = dmap[dmap.valid_label].groupby(
    ["method", "task", "label"]
).agg(
    median_value=("biological_value_256", "median"),
    median_dimension=("required_dimension", "median"),
    resolved_fraction=("resolved", "mean"),
    spots=("barcode", "size")
).reset_index()

summary.to_csv(
    OUT / "regional_summary.csv", index=False
)

# Exploratory UMI-matched strata
dv = dmap[dmap.valid_label].copy()

dv["umi_stratum"] = pd.qcut(
    dv.umi,
    q=4,
    duplicates="drop"
)

dv.groupby(
    ["method", "task", "label", "umi_stratum"],
    observed=True
).agg(
    median_value=("biological_value_256", "median"),
    median_dimension=("required_dimension", "median"),
    resolved_fraction=("resolved", "mean"),
    spots=("barcode", "size")
).to_csv(
    OUT / "umi_stratified_summary.csv"
)

# ======================================
# 11. Program-level predictive skill
# ======================================

program_summary = raw.groupby(
    ["method", "dimension"]
)[err_cols + base_cols].mean()

program_skill = pd.DataFrame(
    index=program_summary.index
)

for name in NAMES:

    program_skill[name] = (
        1 - program_summary["err_" + name]
        / program_summary["base_" + name].clip(lower=1e-8)
    )

program_skill.to_csv(
    OUT / "program_skill.csv"
)

# ======================================
# 12. Visualization
# ======================================

for method in dmap.method.unique():

    for task in PROFILES:

        sub = dmap[
            (dmap.method == method)
            & (dmap.task == task)
        ]

        fig, axes = plt.subplots(
            1, 2, figsize=(13, 6)
        )

        val = sub.biological_value_256.to_numpy()

        vmax = max(
            np.percentile(np.abs(val), 95), 1e-6
        )

        im = axes[0].scatter(
            sub.array_col,
            sub.array_row * np.sqrt(3),
            c=val,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            s=18
        )

        fig.colorbar(
            im, ax=axes[0],
            label="Predictive evidence value"
        )

        axes[0].set_title("Biological evidence value")

        resolved = sub[sub.resolved]
        unresolved = sub[~sub.resolved]

        axes[1].scatter(
            unresolved.array_col,
            unresolved.array_row * np.sqrt(3),
            color="lightgray",
            s=18
        )

        im = axes[1].scatter(
            resolved.array_col,
            resolved.array_row * np.sqrt(3),
            c=np.log2(resolved.required_dimension),
            cmap="viridis",
            vmin=3,
            vmax=8,
            s=18
        )

        cb = fig.colorbar(im, ax=axes[1])

        cb.set_ticks(
            np.log2(DIMS), labels=DIMS
        )

        axes[1].set_title(
            "Retrospective required dimension"
        )

        for ax in axes:
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.axis("off")

        fig.tight_layout()

        fig.savefig(
            OUT / f"{method}_{task}_maps.png",
            dpi=200
        )

        plt.close(fig)

print("\n===== REGIONAL SUMMARY =====")
print(summary.round(4).to_string(index=False))

print("\n===== PROGRAM SKILL =====")
print(program_skill.round(4).to_string())

print("\nFinished:", OUT)
