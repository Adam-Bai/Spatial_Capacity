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

OUT = Path("results/E04_controller") / (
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

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr

CONFIGS = [
    (8, 16, 32),
    (16, 32, 64),
    (32, 64, 128),
    (64, 128, 256)
]

records = []
node_records = []
split_records = []

groups_np = np.asarray(groups)

# QC features without hidden target genes
qc_features = np.column_stack([
    np.log1p(input_umi),
    np.log1p(X.getnnz(axis=1))
])

def get_errors(model, xfit, xcal, xtest,
               bfit, bcal, btest):

    zfit = encode(model, xfit)
    zcal = encode(model, xcal)
    ztest = encode(model, xtest)

    ecal = {}
    etest = {}

    for d in DIMS:

        scaler = StandardScaler()

        a = scaler.fit_transform(zfit[:, :d])
        c = scaler.transform(zcal[:, :d])
        t = scaler.transform(ztest[:, :d])

        probe = Ridge(alpha=10.0)
        probe.fit(a, bfit)

        ecal[d] = (probe.predict(c) - bcal) ** 2
        etest[d] = (probe.predict(t) - btest) ** 2

    return zcal, ztest, ecal, etest


for seed in args.seeds:

    for fold, (outer_train, test) in enumerate(splits):

        rng = np.random.default_rng(
            seed + 1000 * fold
        )

        # Spatial buffer against test set
        dist, _ = cKDTree(coords[test]).query(
            coords[outer_train]
        )

        outer_train = outer_train[dist > 4.0]

        # Split remaining data into fitting and calibration
        splitter2 = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=seed + fold
        )

        a, b = next(splitter2.split(
            outer_train,
            groups=groups_np[outer_train]
        ))

        fit = outer_train[a]
        cal = outer_train[b]

        # Additional spatial buffer against calibration
        dist, _ = cKDTree(coords[cal]).query(
            coords[fit]
        )

        fit = fit[dist > 4.0]

        if min(len(fit), len(cal), len(test)) < 50:
            raise RuntimeError(
                "Insufficient spatial split size"
            )

        assert not set(fit) & set(cal)
        assert not set(fit) & set(test)
        assert not set(cal) & set(test)

        print(
            f"\nSeed={seed} Fold={fold} "
            f"fit={len(fit)} "
            f"cal={len(cal)} "
            f"test={len(test)}",
            flush=True
        )

        split_records.append({
            "seed": seed,
            "fold": fold,
            "fit": len(fit),
            "calibration": len(cal),
            "test": len(test)
        })

        # HVG selection on fitting set only
        xs = X[fit]

        mean = np.asarray(xs.mean(axis=0)).ravel()

        var = (
            np.asarray(
                xs.power(2).mean(axis=0)
            ).ravel() - mean ** 2
        )

        ix = np.argsort(var)[-args.hvg:][::-1]

        xfit = X[fit][:, ix].toarray()
        xcal = X[cal][:, ix].toarray()
        xtest = X[test][:, ix].toarray()

        center = xfit.mean(axis=0)

        xfit -= center
        xcal -= center
        xtest -= center

        # Target standardization on fitting data only
        bm = B[fit].mean(axis=0)
        bs = np.maximum(
            B[fit].std(axis=0), 0.1
        )

        bfit = (B[fit] - bm) / bs
        bcal = (B[cal] - bm) / bs
        btest = (B[test] - bm) / bs

        qcal = qc_features[cal]
        qtest = qc_features[test]

        N = len(test)

        # Exact budget matching:
        # reserve remainder nodes at fixed width
        permutation = rng.permutation(N)

        n_high = N // 3

        candidates = permutation[:3*n_high]

        for method in ["nested_ae", "bio_nested_ae"]:

            model = train_model(
                xfit, bfit, seed, method
            )

            zcal, ztest, ec, et = get_errors(
                model, xfit, xcal, xtest,
                bfit, bcal, btest
            )

            for task, weights in PROFILES.items():

                for low, fixed, high in CONFIGS:

                    LC = ec[low] @ weights
                    HC = ec[high] @ weights

                    gain_cal = LC - HC

                    LT = et[low] @ weights
                    FT = et[fixed] @ weights
                    HT = et[high] @ weights

                    gain_test = LT - HT

                    # Controller 1: QC only
                    qc_model = make_pipeline(
                        StandardScaler(),
                        Ridge(alpha=10.0)
                    )

                    qc_model.fit(
                        qcal, gain_cal
                    )

                    pred_qc = qc_model.predict(qtest)

                    # Controller 2: only low-width latent + QC
                    fc = np.column_stack([
                        zcal[:, :low], qcal
                    ])

                    ft = np.column_stack([
                        ztest[:, :low], qtest
                    ])

                    latent_model = make_pipeline(
                        StandardScaler(),
                        Ridge(alpha=10.0)
                    )

                    latent_model.fit(
                        fc, gain_cal
                    )

                    pred_latent = latent_model.predict(ft)

                    policies = {
                        "umi": qtest[:, 0],
                        "learned_qc": pred_qc,
                        "learned_latent": pred_latent,
                        "oracle": gain_test
                    }

                    def allocate(scores):

                        dims = np.full(N, fixed)

                        dims[candidates] = low

                        chosen = candidates[
                            np.argsort(
                                -scores[candidates],
                                kind="stable"
                            )[:n_high]
                        ]

                        dims[chosen] = high

                        loss = np.where(
                            dims == high,
                            HT,
                            np.where(
                                dims == low, LT, FT
                            )
                        )

                        assert dims.sum() == N * fixed

                        return dims, loss

                    def save_record(policy, loss, rho=np.nan):

                        records.append({
                            "seed": seed,
                            "fold": fold,
                            "method": method,
                            "task": task,
                            "budget": fixed,
                            "policy": policy,
                            "spots": N,
                            "loss_sum": loss.sum(),
                            "fixed_loss_sum": FT.sum(),
                            "mean_dimension": fixed,
                            "gain_spearman": rho
                        })

                    save_record("fixed", FT)

                    random_results = []

                    for _ in range(50):

                        _, random_loss = allocate(
                            rng.random(N)
                        )

                        random_results.append(
                            random_loss
                        )

                    save_record(
                        "random",
                        np.mean(random_results, axis=0)
                    )

                    for policy, scores in policies.items():

                        dims, loss = allocate(scores)

                        rho = (
                            spearmanr(
                                scores, gain_test
                            ).statistic
                        )

                        save_record(
                            policy, loss, rho
                        )

                        if policy in [
                            "learned_latent",
                            "oracle"
                        ]:

                            node_records.append(
                                pd.DataFrame({
                                    "barcode":
                                        np.array(barcodes)[test],
                                    "seed": seed,
                                    "fold": fold,
                                    "method": method,
                                    "task": task,
                                    "budget": fixed,
                                    "policy": policy,
                                    "dimension": dims,
                                    "predicted_gain": scores,
                                    "true_gain": gain_test
                                })
                            )

                    print(
                        method, task,
                        f"budget={fixed}",
                        f"gain_rho="
                        f"{spearmanr(pred_latent, gain_test).statistic:.3f}",
                        flush=True
                    )

            del model

# ======================================
# Save results
# ======================================

df = pd.DataFrame(records)

df.to_csv(
    OUT / "fold_allocation.csv",
    index=False
)

pd.DataFrame(split_records).to_csv(
    OUT / "split_audit.csv",
    index=False
)

pd.concat(node_records).to_csv(
    OUT / "node_allocation.csv",
    index=False
)

summary = df.groupby(
    ["method", "task", "budget", "policy"]
).agg(
    loss_sum=("loss_sum", "sum"),
    fixed_loss_sum=("fixed_loss_sum", "sum"),
    spots=("spots", "sum"),
    gain_spearman=("gain_spearman", "mean")
).reset_index()

summary["improvement_pct"] = 100 * (
    1 - summary.loss_sum /
    summary.fixed_loss_sum.clip(lower=1e-8)
)

summary.to_csv(
    OUT / "controller_summary.csv",
    index=False
)

print("\n===== LOSS IMPROVEMENT (%) =====")

print(summary.pivot(
    index=["method", "task", "budget"],
    columns="policy",
    values="improvement_pct"
).round(3).to_string())

print("\n===== GAIN PREDICTION SPEARMAN =====")

print(summary.pivot(
    index=["method", "task", "budget"],
    columns="policy",
    values="gain_spearman"
).round(3).to_string())

print("\nFinished:", OUT)

