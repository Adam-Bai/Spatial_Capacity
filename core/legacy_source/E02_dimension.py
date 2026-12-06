import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from pathlib import Path
import argparse
import re
import time

import h5py
import numpy as np
import pandas as pd

from scipy.sparse import csc_matrix
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)
from sklearn.preprocessing import StandardScaler

ROOT = Path("data/geo/raw")

DIMS = [8, 16, 32, 64, 128, 256]
HVG = 3000

parser = argparse.ArgumentParser()
parser.add_argument(
    "--method",
    choices=["pca", "nested_ae"],
    required=True
)
parser.add_argument("--epochs", type=int, default=80)
parser.add_argument("--seeds", nargs="+", type=int,
                    default=[42, 123, 2026])
parser.add_argument("--samples", nargs="+", default=None)
args = parser.parse_args()

OUT = Path("results/E02_dimension") / args.method
OUT.mkdir(parents=True, exist_ok=True)

CKPT = Path("checkpoints/E02_dimension")
CKPT.mkdir(parents=True, exist_ok=True)

QC = pd.read_csv(
    "results/E01_qc/spot_qc.csv",
    keep_default_na=False
)


# ==========================================
# 1. RNA expression preprocessing
# ==========================================

def load_sample(path):

    sample = path.name.split("_")[1]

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
                v.decode()
                for v in m["features/feature_type"][:]
            ])

            keep = types == "Gene Expression"

            X = X[keep, :]
            genes = genes[keep]

    # Spots x Genes
    X = X.T.tocsr().astype(np.float32)

    X.sum_duplicates()
    X.eliminate_zeros()

    # Library-size normalization
    library = np.asarray(X.sum(axis=1)).ravel()

    scale = 1e4 / np.maximum(library, 1)

    X = X.multiply(scale[:, None]).tocsr()
    X.data = np.log1p(X.data)

    # Unsupervised variance-based gene selection
    mean = np.asarray(X.mean(axis=0)).ravel()

    var = (
        np.asarray(X.power(2).mean(axis=0)).ravel()
        - mean ** 2
    )

    gene_idx = np.argsort(var)[-HVG:][::-1]

    X = X[:, gene_idx].toarray().astype(np.float32)

    center = X.mean(axis=0)

    X -= center

    # Metadata alignment
    meta = pd.DataFrame({
        "sample": sample,
        "barcode": barcodes
    })

    meta = meta.merge(
        QC[["sample", "barcode", "label_normalized"]],
        on=["sample", "barcode"],
        how="left",
        validate="one_to_one"
    )

    assert len(meta) == len(X)
    assert not meta["label_normalized"].isna().any()

    return sample, X, meta, genes[gene_idx], center


# ==========================================
# 2. PCA nested representations
# ==========================================

def train_pca(X, seed):

    model = PCA(
        n_components=max(DIMS),
        svd_solver="randomized",
        random_state=seed
    )

    Z = model.fit_transform(X)

    return Z.astype(np.float32)


# ==========================================
# 3. Nested Masked Autoencoder
# ==========================================

def train_nested_ae(X, seed, sample, genes, center):

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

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

        def forward(self, x, d):

            z = self.encoder(x)

            return self.decoder(
                self.compress(z, d)
            )

    model = NestedAE(X.shape[1]).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    data = torch.as_tensor(
        X, dtype=torch.float32, device=device
    )

    rng = np.random.default_rng(seed)

    model.train()

    history = []

    for epoch in range(args.epochs):

        permutation = torch.randperm(
            len(data), device=device
        )

        losses = []

        for idx in permutation.split(128):

            target = data[idx]

            mask = (
                torch.rand_like(target) > 0.15
            ).float()

            corrupted = target * mask

            # The same representation supports
            # different effective dimensions.
            d = int(rng.choice(DIMS[:-1]))

            z = model.encoder(corrupted)

            rec_full = model.decoder(z)

            rec_small = model.decoder(
                model.compress(z, d)
            )

            loss_full = F.mse_loss(rec_full, target)

            loss_small = F.mse_loss(rec_small, target)

            loss = loss_full + loss_small

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()

            losses.append(loss.item())

        epoch_loss = float(np.mean(losses))

        history.append(epoch_loss)

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch+1}/{args.epochs} "
                f"Loss={epoch_loss:.5f}",
                flush=True
            )

    model.eval()

    with torch.no_grad():
        Z = model.encoder(data).cpu().numpy()

    # Preserve teacher checkpoints for E02-C
    if seed == args.seeds[0]:

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "genes": genes.tolist(),
                "center": center.tolist(),
                "dims": DIMS,
                "history": history
            },
            CKPT / f"{sample}_nested_ae.pt"
        )

    return Z


# ==========================================
# 4. Label evaluation
# ==========================================

def evaluate(Z, meta, seed):

    labels = (
        meta["label_normalized"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .str.replace("tumour", "tumor")
        .str.replace("artefacts", "artifacts")
    )

    valid = (
        ~labels.isin(["", "artifacts"])
        & ~labels.str.contains(r"\*|\?", regex=True)
    )

    K = int(labels[valid].nunique())

    # ARI/NMI on single-class slices
    # are not informative for this experiment.
    if K < 2:

        print("Single-class slice: metrics skipped.")

        return []

    records = []

    for d in DIMS:

        Z_d = Z[:, :d]

        for scaling in ["raw", "standardized"]:

            if scaling == "standardized":

                features = StandardScaler().fit_transform(Z_d)

            else:

                features = Z_d

            pred = KMeans(
                n_clusters=K,
                n_init=10,
                random_state=seed
            ).fit_predict(features)

            y = labels[valid].to_numpy()
            p = pred[valid.to_numpy()]

            ari = adjusted_rand_score(y, p)

            nmi = normalized_mutual_info_score(y, p)

            ami = adjusted_mutual_info_score(y, p)

            records.append({
                "dimension": d,
                "scaling": scaling,
                "seed": seed,
                "n_classes": K,
                "n_valid": int(valid.sum()),
                "ARI": ari,
                "NMI": nmi,
                "AMI": ami
            })

            if scaling == "raw":

                print(
                    f"d={d:3d} "
                    f"ARI={ari:.4f} "
                    f"NMI={nmi:.4f}",
                    flush=True
                )

    return records


# ==========================================
# 5. Main experiment
# ==========================================

files = sorted(
    ROOT.glob("*_filtered_feature_bc_matrix.h5"),
    key=lambda p: int(
        re.search(r"_M(\d+)_", p.name)[1]
    )
)

results = []

for path in files:

    sample = path.name.split("_")[1]

    if args.samples and sample not in args.samples:
        continue

    print(f"\n========== {sample} ==========", flush=True)

    sample, X, meta, genes, center = load_sample(path)

    print("Expression shape:", X.shape)

    for seed in args.seeds:

        print(f"\nSeed: {seed}", flush=True)

        start = time.time()

        if args.method == "pca":

            Z = train_pca(X, seed)

        else:

            Z = train_nested_ae(
                X, seed, sample, genes, center
            )

        elapsed = time.time() - start

        if not np.isfinite(Z).all():
            raise RuntimeError(
                f"Non-finite embedding: {sample}, {seed}"
            )

        if seed == args.seeds[0]:

            np.savez_compressed(
                OUT / f"{sample}_embedding.npz",
                embedding=Z,
                barcode=meta["barcode"].to_numpy(dtype=str)
            )

        records = evaluate(Z, meta, seed)

        for record in records:

            record["sample"] = sample
            record["method"] = args.method
            record["embedding_time_sec"] = elapsed

        results.extend(records)

        pd.DataFrame(results).to_csv(
            OUT / "dimension_metrics.csv",
            index=False
        )

if results:

    df = pd.DataFrame(results)

    # Equal-weight slice aggregation
    per_sample = df.groupby(
        ["sample", "scaling", "dimension"]
    )[["ARI", "NMI", "AMI"]].mean()

    summary = per_sample.groupby(
        ["scaling", "dimension"]
    ).agg(["mean", "std"])

    summary.to_csv(OUT / "dimension_summary.csv")

    per_sample.to_csv(
        OUT / "sample_dimension_summary.csv"
    )

    print("\n========== OVERALL SUMMARY ==========")
    print(summary.round(4).to_string())

print("\nE02 finished.")
