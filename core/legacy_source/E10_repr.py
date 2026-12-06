import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path
from datetime import datetime
import gzip

import h5py
import numpy as np
import pandas as pd

from scipy.sparse import csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    precision_recall_fscore_support
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================================
# 0. Configuration
# ======================================

SAMPLE = "M2"
SEEDS = [42, 123, 2026]
K = 4
D = 64

ROOT = Path("data/geo/raw")

SOURCE = Path(
    "results/E05_histology/M2_20261125_161926"
)

OUT = Path("results/E10_repr") / (
    SAMPLE + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

# ======================================
# 1. Load RNA counts
# ======================================

path = next(ROOT.glob(
    f"*_{SAMPLE}_filtered_feature_bc_matrix.h5"
))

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

    barcodes = np.array([
        b.decode() for b in m["barcodes"][:]
    ])

    if "feature_type" in m["features"]:

        types = np.array([
            g.decode()
            for g in m["features/feature_type"][:]
        ])

        X = X[types == "Gene Expression", :]

X = X.T.tocsr().astype(np.float32)

X.sum_duplicates()
X.eliminate_zeros()

umi = np.asarray(
    X.sum(axis=1)
).ravel()

N = len(barcodes)

print("RNA:", X.shape)

# Preserve all spots
Xlog = X.multiply(
    (1e4 / np.maximum(umi, 1))[:, None]
).tocsr()

Xlog.data = np.log1p(Xlog.data)

mu = np.asarray(
    Xlog.mean(axis=0)
).ravel()

var = (
    np.asarray(
        Xlog.power(2).mean(axis=0)
    ).ravel() - mu ** 2
)

hvg = np.argsort(var)[-3000:]

RNA = Xlog[:, hvg].toarray()

# ======================================
# 2. Load and align histology
# ======================================

with np.load(
    SOURCE / "multiscale_features.npz",
    allow_pickle=False
) as data:

    H = data["embedding"]
    image_barcodes = data["barcode"].astype(str)
    scales = data["scales"]

assert len(set(image_barcodes)) == N
assert set(image_barcodes) == set(barcodes)

order = pd.Index(image_barcodes).get_indexer(
    barcodes
)

assert (order >= 0).all()

H = H[order]

assert H.shape == (N, 3, 1024)
assert scales.tolist() == [55, 100, 200]
assert np.isfinite(H).all()

print("Histology:", H.shape)
print("Barcode alignment: PASS")

# ======================================
# 3. Spatial positions and labels
# ======================================

def read_auto(path, **kwargs):

    with open(path, "rb") as f:
        magic = f.read(2)

    opener = (
        gzip.open if magic == b"\x1f\x8b"
        else open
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
    pos[c] = pd.to_numeric(pos[c])

ann = read_auto(
    ROOT / f"{prefix}_pathologist_annotations.csv.gz",
    keep_default_na=False
)

ann.columns = [
    str(c).strip().lower()
    for c in ann.columns
]

meta = pd.DataFrame({
    "barcode": barcodes,
    "umi": umi
})

meta = meta.merge(
    pos,
    on="barcode",
    validate="one_to_one"
)

meta = meta.merge(
    ann,
    on="barcode",
    validate="one_to_one"
)

assert meta.barcode.tolist() == barcodes.tolist()

meta["label"] = (
    meta.annotations.astype(str)
    .str.strip()
    .str.casefold()
    .str.replace("tumour", "tumor")
    .str.replace("artefacts", "artifacts")
)

valid = (
    ~meta.label.isin(["", "blank", "artifacts"])
    & ~meta.label.str.contains(r"\*|\?", regex=True)
).to_numpy()

classes = sorted(
    meta.loc[valid, "label"].unique()
)

assert len(classes) == K, classes
assert valid.sum() == 1630, valid.sum()

y = pd.Categorical(
    meta.label,
    categories=classes
).codes

print("Valid spots:", valid.sum())
print("Classes:", classes)

# ======================================
# 4. Physical adjacency
# ======================================

lookup = {
    (r.array_row, r.array_col): i
    for i, r in meta.iterrows()
}

edges_i = []
edges_j = []

for i, r in meta.iterrows():

    for dr, dc in [
        (0, 2), (0, -2),
        (1, 1), (1, -1),
        (-1, 1), (-1, -1)
    ]:

        j = lookup.get((
            r.array_row + dr,
            r.array_col + dc
        ))

        if j is not None:

            edges_i.append(i)
            edges_j.append(j)

ei = np.asarray(edges_i)
ej = np.asarray(edges_j)

print("Spatial directed edges:", len(ei))

# Interface labels are only for evaluation
different = np.zeros(N, dtype=int)
neighbors = np.zeros(N, dtype=int)

keep = valid[ei] & valid[ej]

np.add.at(neighbors, ei[keep], 1)

np.add.at(
    different,
    ei[keep],
    (y[ei[keep]] != y[ej[keep]]).astype(int)
)

meta["zone"] = "undetermined"

meta.loc[
    valid & (neighbors >= 3) & (different == 0),
    "zone"
] = "interior"

meta.loc[
    valid & (neighbors >= 3) & (different > 0),
    "zone"
] = "interface"

meta.to_csv(
    OUT / "spot_metadata.csv",
    index=False
)

# ======================================
# 5. Feature representations
# ======================================

def project(x, seed):

    z = PCA(
        n_components=D,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(x)

    return normalize(z).astype(np.float32)


def fuse(*arrays):

    # Equal block weighting before concatenation
    return normalize(
        np.column_stack(arrays)
    )


# UMI preserved as an optional input channel.
# Never used to exclude spots or prescribe dimensions.

u = np.log1p(umi)

mad = np.median(
    np.abs(u - np.median(u))
)

u = (
    u - np.median(u)
) / max(1.4826 * mad, 1e-6)

u = np.clip(u, -3, 3) / 3

# ======================================
# 6. Graph construction
# ======================================

def knn_graph(z, k=15):

    nn = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean"
    ).fit(z)

    dist, idx = nn.kneighbors(z)

    rr, cc, dd = [], [], []

    for i in range(N):

        sel = idx[i] != i

        js = idx[i][sel][:k]
        ds = dist[i][sel][:k]

        rr.extend([i] * len(js))
        cc.extend(js.tolist())
        dd.extend(ds.tolist())

    rr = np.asarray(rr)
    cc = np.asarray(cc)
    dd = np.asarray(dd)

    bandwidth = np.zeros(N)

    np.maximum.at(
        bandwidth, rr, dd
    )

    weights = np.exp(
        -(dd ** 2) /
        np.maximum(
            bandwidth[rr] * bandwidth[cc],
            1e-8
        )
    )

    A = csr_matrix(
        (weights, (rr, cc)),
        shape=(N, N)
    )

    return A.maximum(A.T)


def spatial_graph(z):

    distance = (
        (z[ei] - z[ej]) ** 2
    ).sum(axis=1)

    tau = max(
        np.median(distance), 1e-8
    )

    weights = np.exp(-distance / tau)

    return csr_matrix(
        (weights, (ei, ej)),
        shape=(N, N)
    )


def graph_scale(A):

    return A / max(
        float(A.sum()) / N, 1e-8
    )


def spectral_cluster(A, seed):

    A = A.maximum(A.T).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    inv = diags(
        1 / np.sqrt(np.maximum(degree, 1e-8))
    )

    S = inv @ A @ inv

    _, vectors = eigsh(
        S,
        k=K,
        which="LA",
        tol=1e-5,
        v0=np.random.default_rng(seed).normal(size=N)
    )

    embedding = normalize(vectors)

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(embedding)

    return pred, embedding


# ======================================
# 7. Evaluation
# ======================================

records = []
regional = []

def evaluate(name, pred, seed):

    ari = adjusted_rand_score(
        y[valid], pred[valid]
    )

    nmi = normalized_mutual_info_score(
        y[valid], pred[valid]
    )

    ami = adjusted_mutual_info_score(
        y[valid], pred[valid]
    )

    # Match cluster identities for region F1 only
    cm = np.zeros((K, K), dtype=int)

    np.add.at(
        cm,
        (y[valid], pred[valid]),
        1
    )

    rr, cc = linear_sum_assignment(-cm)

    mapping = np.empty(K, dtype=int)
    mapping[cc] = rr

    matched = mapping[pred]

    _, recall, f1, _ = (
        precision_recall_fscore_support(
            y[valid],
            matched[valid],
            labels=np.arange(K),
            zero_division=0
        )
    )

    interface = meta.zone.eq(
        "interface"
    ).to_numpy()

    interior = meta.zone.eq(
        "interior"
    ).to_numpy()

    records.append({
        "method": name,
        "seed": seed,
        "ARI": ari,
        "NMI": nmi,
        "AMI": ami,
        "interface_accuracy":
            (matched[interface] == y[interface]).mean(),
        "interior_accuracy":
            (matched[interior] == y[interior]).mean()
    })

    for k, label in enumerate(classes):

        regional.append({
            "method": name,
            "seed": seed,
            "label": label,
            "F1": f1[k],
            "recall": recall[k]
        })

    np.savez_compressed(
        OUT / f"{name}_{seed}.npz",
        barcode=barcodes,
        cluster=pred
    )

    print(
        f"{name:30s} "
        f"ARI={ari:.4f} "
        f"NMI={nmi:.4f}",
        flush=True
    )


# ======================================

# ======================================
# Load additional pathology context
# ======================================

extra = None

for path in sorted(
    Path("results/E08_context").glob(
        "M2_*/multiscale_features.npz"
    ),
    reverse=True
):

    with np.load(path, allow_pickle=False) as data:

        if data["embedding"].shape == (N, 2, 1024):

            extra = data["embedding"].copy()

            extra_barcodes = data[
                "barcode"
            ].astype(str)

            extra_scales = data["scales"]

            break

assert extra is not None
assert extra_scales.tolist() == [400, 800]

assert len(set(extra_barcodes)) == N
assert set(extra_barcodes) == set(barcodes)

order = pd.Index(extra_barcodes).get_indexer(
    barcodes
)

extra = extra[order]

assert np.isfinite(extra).all()

print("Additional histology:", extra.shape)

# ======================================
# Graph diagnostic
# ======================================

edge_records = []

def audit_graph(name, A, seed):

    coo = A.tocoo()

    mask = (
        valid[coo.row]
        & valid[coo.col]
        & (coo.row != coo.col)
    )

    a = coo.row[mask]
    b = coo.col[mask]
    w = coo.data[mask]

    same = y[a] == y[b]

    purity = (
        w[same].sum()
        / max(w.sum(), 1e-8)
    )

    edge_records.append({
        "method": name,
        "seed": seed,
        "weighted_edge_purity": purity
    })


# ======================================
# Multiscale representations
# ======================================


# ==========================================
# E10-A: Bidirectional Relative Prediction
# ==========================================

import argparse
import torch
import torch.nn as nn

from scipy.spatial import cKDTree

from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.utils.extmath import randomized_svd

parser = argparse.ArgumentParser()

parser.add_argument(
    "--epochs", type=int, default=100
)

parser.add_argument(
    "--seeds", nargs="+", type=int,
    default=[42]
)

parser.add_argument(
    "--predictors", nargs="+",
    choices=["ridge", "mlp", "shuffle"],
    default=["ridge", "mlp", "shuffle"]
)

parser.add_argument(
    "--save-score", action="store_true"
)

args = parser.parse_args()

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

torch.set_num_threads(4)

PRED_DIM = 32
REPR_DIM = 32
NFOLDS = 4

# 800 um square patch:
# conservative non-overlap distance
# assuming 100 um Visium spot pitch

BUFFER = 8 * np.sqrt(2)

print("\n===== E10 RePR-inspired =====")
print("Device:", DEVICE)
print("Predictor dimension:", PRED_DIM)
print("Representation dimension:", REPR_DIM)
print("Spatial buffer:", BUFFER)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 1. Spatial cross-fitting
# ==========================================

coords = np.column_stack([
    meta.array_col.to_numpy() / 2,
    meta.array_row.to_numpy() * np.sqrt(3) / 2
])

fold_id = KMeans(
    n_clusters=NFOLDS,
    n_init=30,
    random_state=42
).fit_predict(coords)

splits = []

for fold in range(NFOLDS):

    test = np.flatnonzero(
        fold_id == fold
    )

    others = np.flatnonzero(
        fold_id != fold
    )

    distance, _ = cKDTree(
        coords[test]
    ).query(coords[others])

    # Remove training locations with
    # potentially overlapping image patches.

    train = others[
        distance > BUFFER
    ]

    assert len(train) >= 100, (
        "Insufficient training spots",
        fold, len(train)
    )

    # Spatial calibration subset

    xy = coords[train]

    axis = np.argmax(
        xy.std(axis=0)
    )

    order = np.argsort(
        xy[:, axis]
    )

    n_cal = max(
        20, int(0.2 * len(train))
    )

    cal = train[order[-n_cal:]]
    fit = train[order[:-n_cal]]

    assert len(fit) >= 80

    splits.append(
        (fit, cal, test)
    )

    print(
        f"Fold {fold}: "
        f"fit={len(fit)} "
        f"cal={len(cal)} "
        f"test={len(test)} "
        f"excluded={N-len(train)-len(test)}",
        flush=True
    )

meta["repr_fold"] = fold_id

meta.to_csv(
    OUT / "spot_metadata.csv",
    index=False
)


# ==========================================
# 2. Common feature coordinates
# ==========================================

def reduce_features(x, seed):

    z = PCA(
        n_components=PRED_DIM,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(x)

    z = z.astype(np.float32)

    z /= max(
        np.sqrt(np.mean(z ** 2)),
        1e-8
    )

    return z


# ==========================================
# 3. Conditional generative predictor
# ==========================================

class ConditionalMLP(nn.Module):

    def __init__(self, din, dout):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(din, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.GELU(),

            nn.Linear(64, dout)
        )

    def forward(self, x):

        return self.network(x)


def conditional_predict(
    X, Y, fit, cal, test,
    kind, seed
):

    rng = np.random.default_rng(seed)

    xm = X[fit].mean(axis=0)

    xs = X[fit].std(axis=0).clip(
        1e-4
    )

    ym = Y[fit].mean(axis=0)

    ys = Y[fit].std(axis=0).clip(
        1e-4
    )

    Xs = (X - xm) / xs
    Ys = (Y - ym) / ys

    target_idx = fit.copy()

    if kind == "shuffle":

        target_idx = rng.permutation(
            target_idx
        )

    # ------------------------------
    # Ridge conditional mean
    # ------------------------------

    if kind in ["ridge", "shuffle"]:

        model = Ridge(
            alpha=20.0
        )

        model.fit(
            Xs[fit],
            Ys[target_idx]
        )

        cal_mean = model.predict(
            Xs[cal]
        )

        test_mean = model.predict(
            Xs[test]
        )

    # ------------------------------
    # Neural conditional mean
    # ------------------------------

    else:

        torch.manual_seed(seed)

        model = ConditionalMLP(
            X.shape[1],
            Y.shape[1]
        ).to(DEVICE)

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=2e-3,
            weight_decay=1e-3
        )

        x = torch.as_tensor(
            Xs[fit],
            dtype=torch.float32,
            device=DEVICE
        )

        y = torch.as_tensor(
            Ys[target_idx],
            dtype=torch.float32,
            device=DEVICE
        )

        for epoch in range(
            args.epochs
        ):

            model.train()

            opt.zero_grad(
                set_to_none=True
            )

            pred = model(x)

            loss = (
                (pred - y) ** 2
            ).mean()

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            opt.step()

        model.eval()

        def predict(idx):

            a = torch.as_tensor(
                Xs[idx],
                dtype=torch.float32,
                device=DEVICE
            )

            with torch.inference_mode():

                return model(a).cpu().numpy()

        cal_mean = predict(cal)
        test_mean = predict(test)

        del model, opt

    # Restore common target coordinates

    cal_mean = cal_mean * ys + ym

    test_mean = test_mean * ys + ym

    # ------------------------------
    # Calibrated Gaussian uncertainty
    # ------------------------------

    base_var = Y[fit].var(
        axis=0
    ).clip(1e-5)

    cond_var = (
        (Y[cal] - cal_mean) ** 2
    ).mean(axis=0)

    marginal_var = (
        (Y[cal] - ym) ** 2
    ).mean(axis=0)

    # Variance shrinkage prevents
    # overconfident density estimates

    cond_var = (
        0.85 * cond_var
        + 0.15 * base_var
    ).clip(1e-5)

    marginal_var = (
        0.85 * marginal_var
        + 0.15 * base_var
    ).clip(1e-5)

    return (
        test_mean.astype(np.float32),
        cond_var.astype(np.float32),
        ym.astype(np.float32),
        marginal_var.astype(np.float32)
    )


# ==========================================
# 4. Relative prediction score matrix
# ==========================================

def log_density_matrix(
    means, variance, targets
):

    inv = 1.0 / variance

    cross = (
        means * inv
    ) @ targets.T

    left = (
        means ** 2 * inv
    ).sum(axis=1)

    right = (
        targets ** 2 * inv
    ).sum(axis=1)

    return (
        cross
        - 0.5 * left[:, None]
        - 0.5 * right[None, :]
        - 0.5 * np.log(variance).sum()
    )


information_records = []


def relative_prediction(
    X, Y, kind, direction, seed
):

    score = np.zeros(
        (N, N),
        dtype=np.float32
    )

    prediction = np.zeros_like(Y)

    for fold, (fit, cal, test) in enumerate(
        splits
    ):

        means, variance, mu0, var0 = (
            conditional_predict(
                X, Y,
                fit, cal, test,
                kind,
                seed + fold
            )
        )

        prediction[test] = means

        conditional = log_density_matrix(
            means, variance, Y
        )

        marginal = log_density_matrix(
            mu0[None, :], var0, Y
        )

        score[test] = (
            conditional - marginal
        )

        # Actual paired observations

        paired = score[test, test]

        # Within-fold mismatched observations

        rng = np.random.default_rng(
            seed + fold + 1000
        )

        perm = rng.permutation(
            len(test)
        )

        wrong = np.empty(
            len(test), dtype=int
        )

        wrong[perm] = test[
            np.roll(perm, 1)
        ]

        unpaired = score[test, wrong]

        gain = paired.mean()

        contrast = (
            paired - unpaired
        ).mean()

        information_records.append({
            "seed": seed,
            "predictor": kind,
            "direction": direction,
            "fold": fold,
            "spots": len(test),
            "paired_gain": float(gain),
            "unpaired_gain": float(
                unpaired.mean()
            ),
            "paired_gain_per_dim":
                float(gain / Y.shape[1]),
            "pairing_contrast":
                float(contrast),
            "positive_fraction":
                float((paired > 0).mean())
        })

        print(
            f"{kind:7s} "
            f"{direction:5s} "
            f"fold={fold} "
            f"gain={gain:.4f} "
            f"contrast={contrast:.4f}",
            flush=True
        )

    assert np.isfinite(score).all()
    assert np.isfinite(prediction).all()

    return score, prediction


# ==========================================
# 5. Bidirectional information factorization
# ==========================================

def factorize_information(
    forward, backward, seed
):

    # RNA rows, histology columns

    S = 0.5 * (
        forward + backward.T
    )

    # Double centering

    S -= S.mean(
        axis=0, keepdims=True
    )

    S -= S.mean(
        axis=1, keepdims=True
    )

    U, singular, Vt = randomized_svd(
        S,
        n_components=REPR_DIM,
        n_iter=7,
        random_state=seed
    )

    root = np.sqrt(
        np.maximum(singular, 0)
    )

    Zr = U * root[None, :]

    Zh = Vt.T * root[None, :]

    shared = fuse(
        normalize(Zr),
        normalize(Zh)
    )

    return (
        S,
        shared,
        Zr,
        Zh,
        singular
    )


# ==========================================
# 6. Common GMM evaluation
# ==========================================

def evaluate_gmm(name, features, seed):

    z = PCA(
        n_components=32,
        random_state=seed,
        svd_solver="randomized"
    ).fit_transform(features)

    z = z / max(
        np.sqrt(np.mean(z ** 2)),
        1e-8
    )

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    pred = model.predict(z)

    evaluate(
        name,
        pred,
        seed
    )


# ==========================================
# 7. Main experiments
# ==========================================

spectrum_records = []

for seed in args.seeds:

    print(
        f"\n===== SEED {seed} =====",
        flush=True
    )

    zr = project(RNA, seed)

    h55 = project(H[:, 0], seed)
    h100 = project(H[:, 1], seed)
    h200 = project(H[:, 2], seed)

    h400 = project(extra[:, 0], seed)
    h800 = project(extra[:, 1], seed)

    # Strong E09 context representation

    context = fuse(
        h200, h400, h800
    )

    # Original E09 weak RNA baseline

    base = fuse(
        context, 0.25 * zr
    )

    evaluate_gmm(
        "E09_baseline",
        base,
        seed
    )

    evaluate_gmm(
        "Context_only",
        context,
        seed
    )

    # Common coordinates for
    # cross-fitted conditional prediction

    R = reduce_features(zr, seed)

    Hctx = reduce_features(
        context, seed
    )

    for kind in args.predictors:

        print(
            f"\n===== Predictor {kind} =====",
            flush=True
        )

        RH, predicted_H = (
            relative_prediction(
                R, Hctx,
                kind,
                "R2H",
                seed
            )
        )

        HR, predicted_R = (
            relative_prediction(
                Hctx, R,
                kind,
                "H2R",
                seed + 500
            )
        )

        S, shared, Zr, Zh, singular = (
            factorize_information(
                RH, HR, seed
            )
        )

        # ----------------------------------
        # A. Shared information only
        # ----------------------------------

        evaluate_gmm(
            f"{kind}_RePR_only",
            shared,
            seed
        )

        # ----------------------------------
        # B. Shared + private information
        # ----------------------------------

        combined = fuse(
            base,
            0.5 * shared
        )

        evaluate_gmm(
            f"{kind}_RePR_private",
            combined,
            seed
        )

        # ----------------------------------
        # C. Direct prediction control
        # No PMI matrix factorization
        # ----------------------------------

        direct = fuse(
            normalize(predicted_H),
            normalize(predicted_R)
        )

        evaluate_gmm(
            f"{kind}_direct_prediction",
            direct,
            seed
        )

        evaluate_gmm(
            f"{kind}_direct_private",
            fuse(base, 0.5 * direct),
            seed
        )

        # Save representations for E10-B MoE

        np.savez_compressed(
            OUT / f"{kind}_{seed}_repr.npz",

            barcode=barcodes,

            fold=fold_id,

            RNA=R,
            histology=Hctx,

            repr_rna=Zr,
            repr_histology=Zh,

            shared=shared,
            private=base,

            predicted_R=predicted_R,
            predicted_H=predicted_H,

            gain_R2H=np.diag(RH),
            gain_H2R=np.diag(HR),

            singular_values=singular
        )

        if args.save_score:

            np.savez_compressed(
                OUT / f"{kind}_{seed}_scores.npz",
                barcode=barcodes,
                R2H=RH,
                H2R=HR,
                centered_score=S
            )

        for k, s in enumerate(singular):

            spectrum_records.append({
                "seed": seed,
                "predictor": kind,
                "component": k + 1,
                "singular_value": float(s)
            })

        del RH, HR, S

        pd.DataFrame(
            information_records
        ).to_csv(
            OUT / "information_metrics.csv",
            index=False
        )

        pd.DataFrame(records).to_csv(
            OUT / "metrics.csv",
            index=False
        )


# ==========================================
# 8. Final summaries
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

pd.DataFrame(
    spectrum_records
).to_csv(
    OUT / "information_spectrum.csv",
    index=False
)

info = pd.DataFrame(
    information_records
)

info.to_csv(
    OUT / "information_metrics.csv",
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
    "ARI", ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

info_summary = info.groupby(
    ["predictor", "direction"]
).agg(
    paired_gain=("paired_gain", "mean"),
    pairing_contrast=("pairing_contrast", "mean"),
    positive_fraction=("positive_fraction", "mean")
)

info_summary.to_csv(
    OUT / "information_summary.csv"
)

print("\n===== E10 INFORMATION =====")

print(
    info_summary.round(4).to_string()
)

print("\n===== E10 REPR CLUSTERING =====")

print(
    summary.round(4).to_string()
)

print("\nFinished:", OUT)

