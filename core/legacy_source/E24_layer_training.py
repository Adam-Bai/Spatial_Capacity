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

OUT = Path("results/E24_layer_training") / (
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
# E15: Spectral Molecular-Histology Fusion
# ==========================================

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment

from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

SOURCE = Path(
    "results/E14_rna_all/"
    "M2_20261126_115514"
)

assert SOURCE.exists(), SOURCE

print("\n===== E15 SPECTRAL FUSION =====")


# ==========================================
# 1. Load exact E14 graph structures
# ==========================================

def load_graph(filename):

    edges = np.load(
        SOURCE / filename,
        allow_pickle=False
    )

    assert edges.ndim == 2
    assert edges.shape[1] == 2
    assert edges.min() >= 0
    assert edges.max() < N

    rows = np.concatenate([
        edges[:, 0],
        edges[:, 1]
    ])

    cols = np.concatenate([
        edges[:, 1],
        edges[:, 0]
    ])

    A = sp.csr_matrix(
        (
            np.ones(len(rows)),
            (rows, cols)
        ),
        shape=(N, N)
    )

    A.setdiag(0)
    A.eliminate_zeros()

    return A


def scale_graph(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return A / max(
        degree.mean(), 1e-8
    )


As = load_graph(
    "spatial_edges.npy"
)

Ag = load_graph(
    "scgpt_edges.npy"
)

Ae = load_graph(
    "expression_edges.npy"
)

An = load_graph(
    "nb_edges.npy"
)

Ar = (
    0.5 * scale_graph(As)
    + 0.5 * scale_graph(Ag)
).tocsr()

Ahvg = (
    0.5 * scale_graph(As)
    + 0.5 * scale_graph(Ae)
).tocsr()

Anb = (
    0.5 * scale_graph(As)
    + 0.5 * scale_graph(An)
).tocsr()

print("Spatial edges:", As.nnz // 2)
print("scGPT edges:", Ag.nnz // 2)
print("HVG edges:", Ae.nnz // 2)
print("NB edges:", An.nnz // 2)


# ==========================================
# 2. Spectral embedding
# ==========================================

def unit(x):

    return x / np.maximum(
        np.linalg.norm(
            x, axis=1, keepdims=True
        ),
        1e-12
    )


def spectral_embedding(A, dim, seed):

    A = A.maximum(A.T).astype(
        np.float64
    ).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    inv = np.zeros_like(degree)

    valid_degree = degree > 0

    inv[valid_degree] = (
        degree[valid_degree] ** -0.5
    )

    D = sp.diags(inv)

    T = D @ A @ D

    rng = np.random.default_rng(seed)

    eigenvalues, eigenvectors = eigsh(
        T,
        k=dim,
        which="LA",
        v0=rng.normal(size=N),
        tol=1e-8
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = eigenvalues[order]

    eigenvectors = eigenvectors[:, order]

    return (
        unit(eigenvectors).astype(np.float32),
        eigenvalues
    )


def spectral_eval(
    name, A, seed, dim=4
):

    Z, values = spectral_embedding(
        A, dim, seed
    )

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(Z)

    evaluate(
        name,
        np.asarray(pred),
        seed
    )

    return Z, values, pred


# ==========================================
# 3. Load saved NB representation
# ==========================================

def load_features(name, seed):

    path = SOURCE / (
        f"{name}_{seed}_features.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as f:

        z = f["embedding"]
        ids = f["barcode"].astype(str)

    assert len(ids) == N
    assert len(set(ids)) == N

    order = pd.Index(ids).get_indexer(
        np.asarray(barcodes).astype(str)
    )

    assert (order >= 0).all()

    z = z[order]

    assert np.isfinite(z).all()

    return unit(z)


# ==========================================
# 4. Common GMM evaluation
# ==========================================

def evaluate_gmm(
    name, features, seed
):

    z = PCA(
        n_components=min(
            32,
            features.shape[1],
            N - 1
        ),
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(features)

    z /= max(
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
        np.asarray(pred),
        seed
    )

    np.savez_compressed(
        OUT / f"{name}_{seed}_features.npz",
        barcode=np.asarray(barcodes).astype(str),
        embedding=features,
        posterior=model.predict_proba(z)
    )

    return pred


# ==========================================
# 5. Label-based complementarity audit
# Evaluation only, never used in fitting
# ==========================================

def matched_correctness(pred):

    true = np.asarray(y)[valid]

    predicted = np.asarray(pred)[valid]

    _, true_id = np.unique(
        true, return_inverse=True
    )

    _, pred_id = np.unique(
        predicted, return_inverse=True
    )

    table = np.zeros(
        (
            true_id.max() + 1,
            pred_id.max() + 1
        ),
        dtype=np.int64
    )

    np.add.at(
        table,
        (true_id, pred_id),
        1
    )

    rr, cc = linear_sum_assignment(
        -table
    )

    mapping = np.full(
        table.shape[1], -1
    )

    mapping[cc] = rr

    return (
        mapping[pred_id] == true_id
    )


audit_records = []
spectrum_records = []


# ==========================================
# 6. Main experiments
# ==========================================


# ==========================================
# E19: Region-adaptive Variable-width
# Multimodal Graph Transformer
# ==========================================

import argparse
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import adjusted_rand_score

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seeds", nargs="+", type=int,
    default=[42, 123, 2026]
)

parser.add_argument(
    "--epochs", type=int, default=240
)

parser.add_argument(
    "--views",
    choices=["core", "all"],
    default="all"
)

parser.add_argument(
    "--layers", type=int, default=2
)

parser.add_argument(
    "--threads", type=int, default=4
)

parser.add_argument(
    "--top-candidates", type=int,
    default=12
)

args = parser.parse_args()

torch.set_num_threads(args.threads)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

D = 128
HEADS = 4
BOTTLENECK = 2

WIDTHS = [16, 32, 64, 96, 128]
BUDGETS = [32, 64, 96]

SHUFFLES = 5

E15 = Path(
    "results/E15_spectral_fusion/"
    "M2_20261126_120121"
)

audit = []
region_audit = []
policy_audit = []

print("\n===== E19 REGION TRANSFORMER =====")
print("Device:", DEVICE)
print("Views:", args.views)
print("Widths:", WIDTHS)
print("Layers:", args.layers)

assert E15.exists()

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ==========================================
# 1. Graph node alignment
# ==========================================

with np.load(
    SOURCE / "uploaded_pca512.npz",
    allow_pickle=False
) as f:

    assert np.array_equal(
        f["barcode"].astype(str),
        np.asarray(barcodes).astype(str)
    )

print("Graph node alignment: PASS")


# ==========================================
# 2. Sparse graph propagation
# ==========================================

def torch_graph(A):

    A = A.tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    A = A + sp.diags(
        (degree == 0).astype(float)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    A = (
        sp.diags(1.0 / degree) @ A
    ).tocoo()

    indices = torch.as_tensor(
        np.vstack([A.row, A.col]),
        dtype=torch.long,
        device=DEVICE
    )

    values = torch.as_tensor(
        A.data,
        dtype=torch.float32,
        device=DEVICE
    )

    return torch.sparse_coo_tensor(
        indices,
        values,
        size=A.shape
    ).coalesce()


WS = torch_graph(As)
WE = torch_graph(Ae)

print("Spatial graph:", WS.shape)
print("Expression graph:", WE.shape)


# ==========================================
# 3. Prefix channel masks
# ==========================================

def prefix_mask(x, width):

    w = width

    while w.ndim < x.ndim - 1:

        w = w.unsqueeze(-1)

    index = torch.arange(
        x.shape[-1],
        device=x.device
    )

    mask = (
        index < w.unsqueeze(-1)
    )

    return mask.to(x.dtype)


def apply_width(x, width):

    return x * prefix_mask(
        x, width
    )


class WidthRMSNorm(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(dim)
        )

    def forward(self, x, width):

        mask = prefix_mask(
            x, width
        )

        x = x * mask

        variance = (
            x.square().sum(
                dim=-1,
                keepdim=True
            )
            / mask.sum(
                dim=-1,
                keepdim=True
            ).clamp_min(1.0)
        )

        x = (
            x
            * torch.rsqrt(
                variance + 1e-6
            )
        )

        return (
            x * self.weight * mask
        )


# ==========================================
# 4. Variable-width multi-head attention
# ==========================================

class WidthAttention(nn.Module):

    def __init__(
        self,
        dim=D,
        heads=HEADS
    ):

        super().__init__()

        assert dim % heads == 0

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        self.out = nn.Linear(
            dim, dim
        )

    def split_heads(self, x):

        b, n, _ = x.shape

        return x.reshape(
            b,
            n,
            self.heads,
            self.head_dim
        ).transpose(1, 2)

    def head_mask(self, width):

        index = torch.arange(
            self.head_dim,
            device=width.device
        )

        # Each attention head receives
        # an equal share of active channels.

        return (
            index[None, None, None, :]
            <
            (
                width[:, None, :, None]
                // self.heads
            )
        )

    def forward(
        self,
        query,
        context,
        query_width,
        context_width
    ):

        q = self.split_heads(
            self.q(query)
        )

        k = self.split_heads(
            self.k(context)
        )

        v = self.split_heads(
            self.v(context)
        )

        mq = self.head_mask(
            query_width
        )

        mk = self.head_mask(
            context_width
        )

        q = q * mq
        k = k * mk
        v = v * mk

        # Stabilize attention scale at
        # different active head widths.

        active = (
            query_width
            / self.heads
        ).clamp_min(1.0)

        scale = torch.sqrt(
            self.head_dim / active
        )

        q = q * scale[
            :, None, :, None
        ]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                0.05
                if self.training
                else 0.0
            )
        )

        out = out.transpose(
            1, 2
        ).contiguous()

        out = out.reshape(
            query.shape[0],
            query.shape[1],
            self.dim
        )

        out = self.out(out)

        return apply_width(
            out,
            query_width
        )


# ==========================================
# 5. Bottleneck multimodal fusion
# ==========================================

class MultimodalFusion(nn.Module):

    def __init__(self, input_dims):

        super().__init__()

        self.encoders = nn.ModuleList([

            nn.Linear(d, D)

            for d in input_dims
        ])

        self.modality_embedding = (
            nn.Parameter(
                torch.randn(
                    len(input_dims),
                    D
                ) * 0.02
            )
        )

        self.latents = nn.Parameter(
            torch.randn(
                BOTTLENECK,
                D
            ) * 0.02
        )

        self.cross = WidthAttention()

        self.norm1 = WidthRMSNorm(D)
        self.norm2 = WidthRMSNorm(D)

        self.ffn1 = nn.Linear(D, 2 * D)
        self.ffn2 = nn.Linear(2 * D, D)

    def forward(self, views, width):

        tokens = []

        for j, encoder in enumerate(
            self.encoders
        ):

            h = (
                encoder(views[j])
                + self.modality_embedding[j]
            )

            h = apply_width(h, width)

            tokens.append(h)

        tokens = torch.stack(
            tokens,
            dim=1
        )

        # N x modalities x D

        n = len(tokens)

        latents = (
            self.latents[None, :, :]
            .expand(n, -1, -1)
            + tokens.mean(
                dim=1,
                keepdim=True
            )
        )

        latents = apply_width(
            latents, width
        )

        qw = width[:, None].expand(
            -1, BOTTLENECK
        )

        kw = width[:, None].expand(
            -1, tokens.shape[1]
        )

        message = self.cross(
            self.norm1(latents, width),
            tokens,
            qw,
            kw
        )

        latents = apply_width(
            latents + message,
            width
        )

        h = self.ffn1(
            self.norm2(
                latents, width
            )
        )

        h = apply_width(
            F.gelu(h),
            2 * width
        )

        h = self.ffn2(h)

        latents = apply_width(
            latents + h,
            width
        )

        return latents.mean(dim=1)


# ==========================================
# 6. Variable-width GraphGPS-style block
# ==========================================

class GraphTransformerBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.norm1 = WidthRMSNorm(D)
        self.norm2 = WidthRMSNorm(D)

        # Independent graph transformations
        # preserve the teacher's dual graphs.

        self.spatial = nn.Linear(
            D, D, bias=False
        )

        self.expression = nn.Linear(
            D, D, bias=False
        )

        self.self_message = nn.Linear(
            D, D
        )

        self.global_attention = (
            WidthAttention()
        )

        self.ffn1 = nn.Linear(
            D, 2 * D
        )

        self.ffn2 = nn.Linear(
            2 * D, D
        )

        self.dropout = nn.Dropout(0.05)

    def forward(
        self,
        x,
        width,
        WS,
        WE
    ):

        h = self.norm1(
            x, width
        )

        # Local spatial graph propagation

        hs = self.spatial(
            torch.sparse.mm(WS, h)
        )

        # Local molecular graph propagation

        he = self.expression(
            torch.sparse.mm(WE, h)
        )

        # Full-slide global attention

        hg = self.global_attention(
            h.unsqueeze(0),
            h.unsqueeze(0),
            width.unsqueeze(0),
            width.unsqueeze(0)
        ).squeeze(0)

        # Fixed aggregation, no modality gate

        local = (
            self.self_message(h)
            + hs
            + he
        ) / 3.0

        update = (
            local + hg
        ) / 2.0

        x = apply_width(
            x + self.dropout(update),
            width
        )

        f = self.ffn1(
            self.norm2(x, width)
        )

        f = apply_width(
            F.gelu(f),
            2 * width
        )

        f = self.ffn2(f)

        x = apply_width(
            x + self.dropout(f),
            width
        )

        return x


# ==========================================
# 7. Complete nested-width Transformer
# ==========================================

class RegionTransformer(nn.Module):

    def __init__(self, dims):

        super().__init__()

        self.fusion = MultimodalFusion(
            dims
        )

        self.blocks = nn.ModuleList([

            GraphTransformerBlock()

            for _ in range(args.layers)
        ])

        self.final_norm = (
            WidthRMSNorm(D)
        )

        self.head = nn.Linear(
            D, K
        )

    def forward(
        self, views, width
    ):

        x = self.fusion(
            views, width
        )

        for layer in self.blocks:

            x = layer(
                x,
                width,
                WS,
                WE
            )

        z = self.final_norm(
            x, width
        )

        logits = self.head(z)

        return logits, z


# ==========================================
# 8. Load original E15 teacher posterior
# ==========================================

def load_teacher(seed):

    path = E15 / (
        f"HE_HVGSpectral_{seed}_features.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as f:

        ids = f["barcode"].astype(str)

        order = pd.Index(ids).get_indexer(
            np.asarray(barcodes).astype(str)
        )

        assert len(set(ids)) == N
        assert (order >= 0).all()

        features = f["embedding"][order]
        q = f["posterior"][order]

    assert q.shape == (N, K)
    assert np.isfinite(q).all()

    assert np.allclose(
        q.sum(axis=1),
        1.0,
        atol=1e-5
    )

    return features, q


# ==========================================
# 9. Prepare all modality tokens
# ==========================================

def scale_view(x):

    x = np.asarray(
        x, dtype=np.float32
    )

    x = x - x.mean(
        axis=0,
        keepdims=True
    )

    x /= max(
        np.sqrt(np.mean(x ** 2)),
        1e-8
    )

    assert np.isfinite(x).all()

    return torch.as_tensor(
        x,
        dtype=torch.float32,
        device=DEVICE
    )


def build_views(
    seed,
    teacher_features
):

    views = [

        project(H[:, 2], seed),

        project(extra[:, 0], seed),

        project(extra[:, 1], seed),

        # Exact E15 HVG spectral block

        teacher_features[:, -4:]
    ]

    names = [

        "Phikon200",
        "Phikon400",
        "Phikon800",
        "HVG_spectral"
    ]

    if args.views == "all":

        views.extend([

            project(H[:, 0], seed),

            project(H[:, 1], seed),

            load_features(
                "scGPT64", seed
            ),

            load_features(
                "NB64_multiscale", seed
            )
        ])

        names.extend([

            "Phikon55",
            "Phikon100",
            "scGPT",
            "NB_multiscale"
        ])

    result = [
        scale_view(v)
        for v in views
    ]

    print(
        "Modalities:",
        list(zip(
            names,
            [v.shape[1] for v in result]
        ))
    )

    return result, names


# ==========================================
# 10. Spatially separated calibration
# ==========================================

def spatial_split(seed):

    coords = np.column_stack([

        meta.array_col.to_numpy() / 2,

        meta.array_row.to_numpy()
        * np.sqrt(3) / 2
    ])

    groups = KMeans(
        n_clusters=12,
        n_init=10,
        random_state=seed
    ).fit_predict(coords)

    rng = np.random.default_rng(seed)

    order = rng.permutation(12)

    calibration = np.isin(
        groups, order[:3]
    )

    holdout = np.isin(
        groups, order[3:5]
    )

    train = ~(
        calibration | holdout
    )

    assert train.any()
    assert calibration.any()
    assert holdout.any()

    print(
        "Spatial split:",
        "train =", train.sum(),
        "calibration =", calibration.sum(),
        "holdout =", holdout.sum()
    )

    return train, calibration, holdout


# ==========================================
# 11. Nested-width training
# ==========================================

def train_model(
    views,
    teacher,
    train_mask,
    seed
):

    torch.manual_seed(seed)

    rng = np.random.default_rng(
        seed + 100
    )

    model = RegionTransformer(
        [
            v.shape[1]
            for v in views
        ]
    ).to(DEVICE)

    target = torch.as_tensor(
        teacher,
        dtype=torch.float32,
        device=DEVICE
    )

    mask = torch.as_tensor(
        train_mask,
        dtype=torch.bool,
        device=DEVICE
    )

    pseudo_region = teacher.argmax(
        axis=1
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            opt,
            T_max=args.epochs,
            eta_min=1e-5
        )
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    for epoch in range(args.epochs):

        model.train()

        mode = epoch % 5

        if mode == 0:

            # Complete width

            widths = np.full(
                N, 128
            )

        elif mode == 1:

            # Low-dimensional router

            widths = np.full(
                N, 16
            )

        elif mode == 2:

            # Uniform intermediate width

            widths = np.full(
                N,
                rng.choice(WIDTHS)
            )

        elif mode == 3:

            # Random region-specific widths

            region_widths = rng.choice(
                WIDTHS,
                size=K
            )

            widths = region_widths[
                pseudo_region
            ]

        else:

            # Random heterogeneous widths

            widths = rng.choice(
                WIDTHS,
                size=N
            )

        width = torch.as_tensor(
            widths,
            dtype=torch.long,
            device=DEVICE
        )

        logits, z = model(
            views, width
        )

        loss = F.kl_div(

            F.log_softmax(
                logits[mask],
                dim=1
            ),

            target[mask],

            reduction="batchmean"
        )

        assert torch.isfinite(loss)

        opt.zero_grad(
            set_to_none=True
        )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        opt.step()
        scheduler.step()

        if (
            epoch == 0
            or (epoch + 1) % 20 == 0
        ):

            with torch.no_grad():

                agreement = (

                    logits[mask].argmax(1)

                    == target[mask].argmax(1)

                ).float().mean().item()

            print(

                f"Epoch {epoch+1:03d} "

                f"Width={widths.mean():.1f} "

                f"KL={loss.item():.6f} "

                f"Agreement={agreement:.4f}",

                flush=True
            )

    model.eval()

    return model


# ==========================================
# 12. Mixed-width inference
# ==========================================

@torch.inference_mode()
def predict(
    model,
    views,
    widths,
    return_z=False
):

    widths = np.asarray(
        widths,
        dtype=np.int64
    )

    assert widths.shape == (N,)

    assert np.isin(
        widths, WIDTHS
    ).all()

    w = torch.as_tensor(
        widths,
        dtype=torch.long,
        device=DEVICE
    )

    logits, z = model(
        views, w
    )

    p = F.softmax(
        logits,
        dim=1
    ).cpu().numpy()

    assert np.isfinite(p).all()

    if return_z:

        return p, z.cpu().numpy()

    return p


def posterior_kl(p, q):

    p = p.astype(np.float64)
    q = q.astype(np.float64)

    return np.maximum(

        (
            p * (

                np.log(
                    np.maximum(p, 1e-30)
                )

                - np.log(
                    np.maximum(q, 1e-30)
                )
            )

        ).sum(axis=1),

        0.0
    )


def posterior_entropy(p):

    return -(
        p * np.log(
            np.maximum(p, 1e-30)
        )
    ).sum(axis=1)


# ==========================================
# 13. Region-specific width selection
# ==========================================

def choose_region_widths(

    model,

    views,

    teacher,

    router,

    calibration,

    uniform_predictions,

    budget,

    seed

):

    # No pathology labels used here.

    counts = np.bincount(
        router,
        minlength=K
    )

    region_loss = np.zeros(
        (K, len(WIDTHS))
    )

    for j, width in enumerate(WIDTHS):

        loss = posterior_kl(

            teacher,

            uniform_predictions[width]
        )

        global_loss = (
            loss[calibration].mean()
        )

        for r in range(K):

            selected = (
                calibration
                & (router == r)
            )

            if selected.any():

                region_loss[r, j] = (
                    loss[selected].mean()
                )

            else:

                region_loss[r, j] = (
                    global_loss
                )

    # Enumerate 5^4 = 625 region policies

    feasible = []

    for choice in itertools.product(

        range(len(WIDTHS)),

        repeat=K

    ):

        dims = np.array([

            WIDTHS[j]

            for j in choice
        ])

        cost = np.dot(
            counts, dims
        ) / N

        if cost > budget + 1e-8:

            continue

        estimated_loss = (

            sum(

                counts[r]

                * region_loss[r, choice[r]]

                for r in range(K)
            )

            / N
        )

        feasible.append((

            estimated_loss,

            cost,

            dims
        ))

    feasible.sort(
        key=lambda t: (t[0], t[1])
    )

    assert len(feasible) > 0

    # Validate the best candidates using
    # actual heterogeneous-width attention.

    best = None

    for _, cost, dims in feasible[
        :args.top_candidates
    ]:

        widths = dims[router]

        q = predict(
            model,
            views,
            widths
        )

        loss = posterior_kl(
            teacher, q
        )[calibration].mean()

        if (
            best is None
            or loss < best[0]
        ):

            best = (

                loss,

                cost,

                dims.copy(),

                widths.copy(),

                q.copy()
            )

    loss, cost, dims, widths, q = best

    print(

        "\nREGION POLICY",

        "budget =", budget,

        "actual =", round(cost, 3),

        "widths =", dims.tolist(),

        "counts =", counts.tolist(),

        "cal_KL =", round(loss, 6),

        flush=True
    )

    for r in range(K):

        policy_audit.append({

            "seed": seed,

            "budget": budget,

            "latent_region": r,

            "spot_count": counts[r],

            "width": dims[r],

            "calibration_count": (

                calibration
                & (router == r)

            ).sum()
        })

    return widths, q


# ==========================================
# 14. Biological region audit
# Evaluation only
# ==========================================

def region_names():

    labels = np.asarray(y)[valid]

    result = []

    known = globals().get(
        "classes", None
    )

    if known is not None:

        known = list(known)

    for v in labels:

        if (

            known is not None

            and isinstance(
                v, (int, np.integer)
            )

            and 0 <= int(v) < len(known)

        ):

            result.append(
                str(known[int(v)])
            )

        else:

            result.append(str(v))

    return np.asarray(result)


TRUE_REGION = region_names()


def report(

    name,

    q,

    widths,

    teacher,

    router,

    seed,

    calibration,

    holdout

):

    pred = q.argmax(axis=1)

    evaluate(
        name, pred, seed
    )

    kl = posterior_kl(
        teacher, q
    )

    audit.append({

        "method": name,

        "seed": seed,

        "mean_dimension":
            widths.mean(),

        "std_dimension":
            widths.std(),

        "teacher_KL":
            kl.mean(),

        "calibration_KL":
            kl[calibration].mean(),

        "holdout_KL":
            kl[holdout].mean(),

        "teacher_agreement": (

            pred
            == teacher.argmax(axis=1)

        ).mean()
    })

    if "_shuffle_r" not in name:

        true_widths = widths[valid]
        true_router = router[valid]

        for label in np.unique(
            TRUE_REGION
        ):

            idx = (
                TRUE_REGION == label
            )

            w = true_widths[idx]

            row = {

                "method": name,

                "seed": seed,

                "region": label,

                "spots": len(w),

                "mean_width": w.mean(),

                "median_width": np.median(w),

                "std_width": w.std()
            }

            for d in WIDTHS:

                row[f"fraction_{d}"] = (
                    w == d
                ).mean()

            for r in range(K):

                row[f"route_{r}"] = (

                    true_router[idx] == r

                ).mean()

            region_audit.append(row)

        np.savez_compressed(

            OUT / f"{name}_{seed}_allocation.npz",

            barcode=np.asarray(
                barcodes
            ).astype(str),

            posterior=q,

            width=widths,

            latent_region=router,

            calibration=calibration,

            holdout=holdout
        )


# ==========================================
# 15. Spatial visualization
# ==========================================

def draw_width_map(
    widths, budget, seed
):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    x = meta.array_col.to_numpy()

    yy = meta.array_row.to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    points = ax.scatter(

        x,

        -yy,

        c=widths,

        cmap="viridis",

        vmin=min(WIDTHS),

        vmax=max(WIDTHS),

        s=25
    )

    fig.colorbar(
        points,
        ax=ax,
        label="Latent width"
    )

    ax.set_title(
        f"Regional dynamic width | "
        f"budget {budget} | seed {seed}"
    )

    ax.set_aspect("equal")
    ax.axis("off")

    fig.savefig(

        OUT / (
            f"region_width_{budget}"
            f"_{seed}.png"
        ),

        dpi=250,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================

# ==========================================
# E20: Biological Regional Capacity Analysis
# ==========================================

from scipy.optimize import linear_sum_assignment

E19 = Path(
    "results/E19_region_transformer/"
    "M2_20261126_124923"
)

assert E19.exists(), E19

curve_records = []
control_records = []
width_records = []
confound_records = []

labels_full = np.full(
    N, "unlabeled", dtype=object
)

labels_full[valid] = TRUE_REGION

biological_regions = np.unique(
    TRUE_REGION
)

raw_umi = np.asarray(umi).ravel()

assert raw_umi.shape == (N,)

log_umi = np.log1p(raw_umi)


# ==========================================
# 1. Load trained E19 model
# ==========================================

def restore_model(seed, teacher_features):

    checkpoint = torch.load(
        E19 / f"model_{seed}.pt",
        map_location="cpu",
        weights_only=True
    )

    args.layers = checkpoint["layers"]

    names = checkpoint["view_names"]

    args.views = (
        "all" if "scGPT" in names
        else "core"
    )

    views, view_names = build_views(
        seed,
        teacher_features
    )

    assert view_names == names

    assert [
        v.shape[1] for v in views
    ] == checkpoint["input_dims"]

    model = RegionTransformer(
        checkpoint["input_dims"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    model.eval()

    return model, views


# ==========================================
# 2. Load original regional policies
# ==========================================

def load_policy(seed, budget):

    path = E19 / (
        f"Regional{budget}_{seed}"
        "_allocation.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as f:

        ids = f["barcode"].astype(str)

        assert np.array_equal(
            ids,
            np.asarray(barcodes).astype(str)
        )

        return {
            "width": f["width"],
            "router": f["latent_region"],
            "calibration": f["calibration"],
            "holdout": f["holdout"],
            "posterior": f["posterior"]
        }


# ==========================================
# 3. Fixed teacher-to-pathology mapping
# Evaluation only
# ==========================================

def teacher_mapping(teacher):

    pred = teacher.argmax(axis=1)

    table = np.zeros(
        (len(biological_regions), K),
        dtype=np.int64
    )

    for r, label in enumerate(
        biological_regions
    ):

        selected = (
            labels_full == label
        )

        for k in range(K):

            table[r, k] = (
                selected & (pred == k)
            ).sum()

    rows, cols = linear_sum_assignment(
        -table
    )

    mapping = np.full(
        K, "unmatched", dtype=object
    )

    mapping[cols] = (
        biological_regions[rows]
    )

    return mapping


# ==========================================
# 4. Regional width-response curves
# ==========================================

def measure_curves(
    model,
    views,
    teacher,
    seed,
    holdout
):

    mapping = teacher_mapping(
        teacher
    )

    uniform = {}

    for d in WIDTHS:

        q = predict(
            model,
            views,
            np.full(N, d)
        )

        uniform[d] = q

        loss = posterior_kl(
            teacher, q
        )

        pred = q.argmax(axis=1)

        agreement = (
            pred
            == teacher.argmax(axis=1)
        )

        correct = (
            mapping[pred]
            == labels_full
        )

        for split, mask in [

            ("all", np.ones(N, dtype=bool)),

            ("holdout", holdout)

        ]:

            for region in biological_regions:

                idx = (
                    mask
                    & (labels_full == region)
                )

                if not idx.any():
                    continue

                curve_records.append({

                    "seed": seed,

                    "split": split,

                    "region": region,

                    "width": d,

                    "spots": idx.sum(),

                    "teacher_KL":
                        loss[idx].mean(),

                    "teacher_agreement":
                        agreement[idx].mean(),

                    "region_accuracy":
                        correct[idx].mean(),

                    "entropy":
                        posterior_entropy(
                            q[idx]
                        ).mean()
                })

    return uniform


# ==========================================
# 5. Capacity-matched rank allocation
# ==========================================

def rank_allocate(widths, score):

    order = np.argsort(
        score,
        kind="stable"
    )

    result = np.empty_like(widths)

    result[order] = np.sort(
        widths
    )

    assert np.array_equal(
        np.sort(result),
        np.sort(widths)
    )

    return result


# ==========================================
# 6. Spatially correlated random control
# ==========================================

def spatial_random_score(rng):

    noise = torch.as_tensor(

        rng.normal(size=(N, 1)),

        dtype=torch.float32,

        device=DEVICE
    )

    for _ in range(5):

        noise = (
            0.3 * noise
            + 0.7 * torch.sparse.mm(
                WS, noise
            )
        )

    return noise.cpu().numpy().ravel()


# ==========================================
# 7. Narrow-width matched-budget control
# ==========================================

def narrow_width_mix(widths, rng):

    target = float(widths.mean())

    lower = max(
        d for d in WIDTHS
        if d <= target
    )

    upper = min(
        d for d in WIDTHS
        if d >= target
    )

    result = np.full(
        N, lower,
        dtype=np.int64
    )

    if upper > lower:

        count = int(np.floor(

            (
                widths.sum()
                - N * lower
            )

            / (upper - lower)
        ))

        chosen = rng.choice(
            N,
            size=count,
            replace=False
        )

        result[chosen] = upper

    assert result.sum() <= widths.sum()

    assert (
        widths.sum() - result.sum()
        < max(WIDTHS)
    )

    return result


# ==========================================
# 8. Region-balanced width policy
# ==========================================

def balanced_policy(
    model,
    views,
    teacher,
    router,
    calibration,
    uniform,
    original_width
):

    counts = np.bincount(
        router,
        minlength=K
    )

    losses = np.zeros(
        (K, len(WIDTHS))
    )

    cal_regions = []

    for r in range(K):

        idx = (
            calibration
            & (router == r)
        )

        if idx.any():
            cal_regions.append(r)

        for j, d in enumerate(WIDTHS):

            value = posterior_kl(
                teacher,
                uniform[d]
            )

            losses[r, j] = (

                value[idx].mean()

                if idx.any()

                else value[
                    calibration
                ].mean()
            )

    assert cal_regions

    total_budget = original_width.sum()

    candidates = []

    for choice in itertools.product(

        range(len(WIDTHS)),

        repeat=K

    ):

        dims = np.asarray([
            WIDTHS[j]
            for j in choice
        ])

        cost = np.dot(
            counts, dims
        )

        if cost > total_budget:
            continue

        # Each represented latent region
        # has equal importance.

        macro_loss = np.mean([

            losses[r, choice[r]]

            for r in cal_regions
        ])

        candidates.append((
            macro_loss,
            cost,
            dims
        ))

    candidates.sort(
        key=lambda t: (t[0], -t[1])
    )

    trial_widths = [

        dims[router]

        for _, _, dims

        in candidates[:args.top_candidates]
    ]

    # Include the original E19 solution
    # as an additional candidate.

    trial_widths.append(
        original_width
    )

    best = None

    for widths in trial_widths:

        q = predict(
            model,
            views,
            widths
        )

        kl = posterior_kl(
            teacher, q
        )

        score = np.mean([

            kl[
                calibration
                & (router == r)
            ].mean()

            for r in cal_regions
        ])

        if best is None or score < best[0]:

            best = (
                score,
                widths.copy(),
                q.copy()
            )

    return best[1], best[2]


# ==========================================
# 9. Unified evaluation
# ==========================================

def evaluate_control(
    name,
    q,
    widths,
    teacher,
    seed,
    holdout,
    router
):

    pred = q.argmax(axis=1)

    evaluate(
        name,
        pred,
        seed
    )

    loss = posterior_kl(
        teacher, q
    )

    macro_losses = []

    for r in range(K):

        idx = (
            holdout
            & (router == r)
        )

        if idx.any():

            macro_losses.append(
                loss[idx].mean()
            )

    control_records.append({

        "method": name,

        "seed": seed,

        "mean_dimension":
            widths.mean(),

        "std_dimension":
            widths.std(),

        "teacher_KL":
            loss.mean(),

        "holdout_KL":
            loss[holdout].mean(),

        "holdout_macro_KL":
            np.mean(macro_losses),

        "teacher_agreement": (

            pred
            == teacher.argmax(axis=1)

        ).mean()
    })

    if "_r" not in name:

        for region in biological_regions:

            idx = labels_full == region

            width_records.append({

                "seed": seed,

                "method": name,

                "region": region,

                "mean_width":
                    widths[idx].mean(),

                "std_width":
                    widths[idx].std(),

                "mean_log_UMI":
                    log_umi[idx].mean(),

                "teacher_KL":
                    loss[idx].mean()
            })


# ==========================================
# 10. Adjusted regional width analysis
# Descriptive regression, not causality
# ==========================================

def confound_audit(
    widths,
    anchor,
    router,
    seed,
    budget
):

    entropy_values = posterior_entropy(
        anchor
    )

    onehot = F.one_hot(

        torch.as_tensor(
            router,
            dtype=torch.long,
            device=DEVICE
        ),

        num_classes=K

    ).float()

    neighbors = torch.sparse.mm(
        WS, onehot
    )

    disagreement = (

        1.0 - (
            neighbors * onehot
        ).sum(dim=1)

    ).cpu().numpy()

    covariates = np.column_stack([

        log_umi[valid],

        entropy_values[valid],

        disagreement[valid]
    ])

    covariates = (

        covariates
        - covariates.mean(axis=0)

    ) / np.maximum(

        covariates.std(axis=0),

        1e-8
    )

    region_design = np.column_stack([

        (TRUE_REGION == r).astype(float)

        for r in biological_regions
    ])

    design = np.column_stack([

        region_design,

        covariates
    ])

    response = widths[valid]

    coef = np.linalg.lstsq(

        design,
        response,
        rcond=1e-8

    )[0]

    fitted = design @ coef

    residual = (
        response - fitted
    )

    r2 = 1.0 - (

        np.sum(residual ** 2)

        / max(
            np.sum(
                (
                    response
                    - response.mean()
                ) ** 2
            ),
            1e-8
        )
    )

    for r, name in enumerate(
        biological_regions
    ):

        idx = TRUE_REGION == name

        confound_records.append({

            "seed": seed,

            "budget": budget,

            "region": name,

            "raw_mean_width":
                response[idx].mean(),

            "adjusted_mean_width":
                coef[r],

            "log_UMI_coefficient":
                coef[-3],

            "entropy_coefficient":
                coef[-2],

            "spatial_disagreement_coefficient":
                coef[-1],

            "regression_R2":
                r2
        })


# ==========================================

# ==========================================
# E22: Coupled Regional Capacity Response
# ==========================================

BASE_WIDTH = 32
TOP = 12
RANDOM_TESTS = 24
REPEATS = 5

response_records = []
interaction_records = []
approximation_records = []
selection_records = []

print("\n===== E22 REGION COUPLING =====")


# ==========================================
# 1. Exact intervention evaluator
# ==========================================

class CapacityResponse:

    def __init__(
        self,
        model,
        views,
        teacher,
        router,
        calibration,
        holdout
    ):

        self.model = model
        self.views = views
        self.teacher = teacher
        self.router = router

        self.cal = calibration
        self.test = holdout

        self.counts = np.bincount(
            router, minlength=K
        )

        self.base = tuple(
            [BASE_WIDTH] * K
        )

        self.cache = {}

    def forward(self, policy):

        policy = tuple(
            int(d) for d in policy
        )

        if policy in self.cache:

            return self.cache[policy]

        widths = np.asarray(
            policy
        )[self.router]

        q = predict(
            self.model,
            self.views,
            widths
        )

        loss = posterior_kl(
            self.teacher,
            q
        )

        result = {

            "posterior": q,

            "loss": loss,

            "cal": loss[self.cal].mean(),

            "test": loss[self.test].mean(),

            "all": loss.mean(),

            "cost": widths.mean()
        }

        self.cache[policy] = result

        return result

    def single(self, r, width):

        p = list(self.base)

        p[r] = width

        return tuple(p)

    def pair(self, r, s, dr, ds):

        p = list(self.base)

        p[r] = dr
        p[s] = ds

        return tuple(p)

    def cost(self, policy):

        return float(
            np.dot(
                self.counts,
                policy
            ) / N
        )


# ==========================================
# 2. Measure first and second order effects
# ==========================================

def measure_response(system, seed):

    baseline = system.forward(
        system.base
    )

    a = {}
    b = {}

    print(
        "Measuring single-region effects...",
        flush=True
    )

    for r in range(K):

        for d in WIDTHS:

            p = system.single(r, d)

            value = system.forward(p)

            a[r, d] = (
                value["cal"]
                - baseline["cal"]
            )

    print(
        "Measuring pairwise interactions...",
        flush=True
    )

    for r in range(K):

        for s in range(r + 1, K):

            for dr in WIDTHS:

                for ds in WIDTHS:

                    p = system.pair(
                        r, s, dr, ds
                    )

                    v = system.forward(p)

                    vr = system.forward(
                        system.single(r, dr)
                    )

                    vs = system.forward(
                        system.single(s, ds)
                    )

                    gamma_cal = (
                        v["cal"]
                        - vr["cal"]
                        - vs["cal"]
                        + baseline["cal"]
                    )

                    gamma_test = (
                        v["test"]
                        - vr["test"]
                        - vs["test"]
                        + baseline["test"]
                    )

                    b[r, s, dr, ds] = (
                        gamma_cal
                    )

                    interaction_records.append({

                        "seed": seed,

                        "region_r": r,

                        "region_s": s,

                        "width_r": dr,

                        "width_s": ds,

                        "gamma_cal":
                            gamma_cal,

                        "gamma_holdout":
                            gamma_test
                    })

    print(
        "Measured policies:",
        len(system.cache),
        flush=True
    )

    return baseline["cal"], a, b


# ==========================================
# 3. Biological response matrix
# Pathology labels used only for auditing
# ==========================================

def response_matrix(
    system,
    teacher,
    seed
):

    base = system.forward(
        system.base
    )["loss"]

    # Audit names for latent regions.
    # Not used in routing.

    mapping = teacher_mapping(
        teacher
    )

    for r in range(K):

        for d in WIDTHS:

            if d == BASE_WIDTH:
                continue

            p = system.single(r, d)

            changed = system.forward(
                p
            )["loss"]

            difference = (
                changed - base
            )

            # Discrete response per dimension

            derivative = (
                difference
                / (d - BASE_WIDTH)
            )

            for split, mask in [

                (
                    "all",
                    np.ones(N, dtype=bool)
                ),

                (
                    "calibration",
                    system.cal
                ),

                (
                    "holdout",
                    system.test
                )
            ]:

                for label in biological_regions:

                    idx = (
                        mask
                        & (labels_full == label)
                    )

                    if not idx.any():
                        continue

                    response_records.append({

                        "seed": seed,

                        "split": split,

                        "affected_region":
                            label,

                        "expanded_latent_region":
                            r,

                        "expanded_region_name":
                            mapping[r],

                        "base_width":
                            BASE_WIDTH,

                        "new_width": d,

                        "J":
                            derivative[idx].mean(),

                        "loss_change":
                            difference[idx].mean(),

                        "affected_spots":
                            idx.sum()
                    })


# ==========================================
# 4. Additive and coupled approximations
# ==========================================

def approximate(
    policy,
    L0,
    a,
    b,
    coupled
):

    value = L0

    for r, d in enumerate(policy):

        value += a[r, d]

    if coupled:

        for r in range(K):

            for s in range(r + 1, K):

                value += b[
                    r, s,
                    policy[r],
                    policy[s]
                ]

    return float(value)


# ==========================================
# 5. Check approximation on unseen policies
# ==========================================

def approximation_audit(
    system,
    L0,
    a,
    b,
    seed
):

    rng = np.random.default_rng(
        seed + 8000
    )

    candidates = [

        p for p in itertools.product(
            WIDTHS, repeat=K
        )

        if sum(
            d != BASE_WIDTH
            for d in p
        ) >= 3
    ]

    order = rng.permutation(
        len(candidates)
    )[:RANDOM_TESTS]

    for j in order:

        p = candidates[j]

        actual = system.forward(p)

        additive = approximate(
            p, L0, a, b, False
        )

        coupled = approximate(
            p, L0, a, b, True
        )

        approximation_records.append({

            "seed": seed,

            "policy": str(p),

            "actual_cal":
                actual["cal"],

            "actual_holdout":
                actual["test"],

            "additive_prediction":
                additive,

            "coupled_prediction":
                coupled,

            "additive_abs_error":
                abs(
                    actual["cal"] - additive
                ),

            "coupled_abs_error":
                abs(
                    actual["cal"] - coupled
                )
        })


# ==========================================
# 6. Search capacity policies
# ==========================================

def select_policy(
    system,
    L0,
    a,
    b,
    budget,
    coupled,
    seed
):

    feasible = []

    for p in itertools.product(
        WIDTHS, repeat=K
    ):

        cost = system.cost(p)

        if cost > budget + 1e-8:
            continue

        predicted = approximate(
            p,
            L0,
            a,
            b,
            coupled
        )

        feasible.append((
            predicted,
            cost,
            p
        ))

    assert feasible

    feasible.sort(
        key=lambda t: (t[0], t[1])
    )

    # Equal exact search budget for
    # additive and coupled strategies.

    shortlist = feasible[:TOP]

    evaluated = []

    for predicted, cost, p in shortlist:

        value = system.forward(p)

        evaluated.append((

            value["cal"],

            cost,

            p,

            value["posterior"]
        ))

    best = min(
        evaluated,
        key=lambda t: (t[0], t[1])
    )

    cal_loss, cost, policy, q = best

    selection_records.append({

        "seed": seed,

        "budget": budget,

        "strategy":
            "coupled" if coupled
            else "additive",

        "actual_mean_width":
            cost,

        "policy": str(policy),

        "calibration_KL":
            cal_loss,

        "holdout_KL":
            system.forward(policy)["test"]
    })

    print(
        "Coupled" if coupled else "Additive",
        "budget:", round(budget, 3),
        "actual:", round(cost, 3),
        "policy:", policy,
        "cal_KL:", round(cal_loss, 6),
        flush=True
    )

    widths = np.asarray(
        policy
    )[system.router]

    return widths, q


# ==========================================

# ==========================================
# E23: Layer-specific regional dimensions
# ==========================================

from itertools import product, combinations

TOP = 12
EXACT_LIMIT = 256
RANDOM_TESTS = 24

layer_records = []
stage_records = []
search_records = []
error_records = []


# ==========================================
# 1. Layer-specific width inference
# ==========================================

@torch.inference_mode()
def predict_stages(model, views, widths):

    widths = np.asarray(
        widths, dtype=np.int64
    )

    stages = len(model.blocks) + 1

    assert widths.shape == (stages, N)

    assert np.isin(
        widths, WIDTHS
    ).all()

    w = torch.as_tensor(
        widths,
        dtype=torch.long,
        device=DEVICE
    )

    # Fusion-stage latent dimension
    x = model.fusion(
        views, w[0]
    )

    # Independent dimensions at each
    # Graph Transformer layer.
    for j, block in enumerate(model.blocks):

        x = apply_width(
            x, w[j + 1]
        )

        x = block(
            x,
            w[j + 1],
            WS,
            WE
        )

    z = model.final_norm(
        x, w[-1]
    )

    logits = model.head(z)

    q = F.softmax(
        logits, dim=1
    ).cpu().numpy()

    assert np.isfinite(q).all()

    return q


# ==========================================
# 2. Layer allocation search system
# ==========================================

class LayerSearch:

    def __init__(
        self,
        model,
        views,
        teacher,
        router,
        calibration,
        holdout,
        reference_width
    ):

        self.model = model
        self.views = views
        self.teacher = teacher
        self.router = router
        self.cal = calibration
        self.holdout = holdout

        self.stages = len(model.blocks) + 1

        assert self.stages == 3, (
            "E23 expects the E19 two-block model"
        )

        self.base_width = []

        for r in range(K):

            u = np.unique(
                reference_width[router == r]
            )

            assert len(u) <= 1

            d = int(u[0]) if len(u) else 16

            self.base_width.append(d)

        self.base_width = np.array(
            self.base_width
        )

        self.options = []

        for r, d in enumerate(
            self.base_width
        ):

            baseline = (
                int(d),
            ) * self.stages

            # Same TOTAL regional capacity.
            candidates = [

                p for p in product(
                    WIDTHS,
                    repeat=self.stages
                )

                if sum(p) == self.stages * d

                and p != baseline
            ]

            self.options.append(
                [baseline] + candidates
            )

        self.zero = (0,) * K

        self.cache = {}

        self.forward_count = 0

        print(
            "Baseline widths:",
            self.base_width.tolist()
        )

        print(
            "Schedules per region:",
            [len(v) for v in self.options]
        )

        print(
            "Feasible joint schedules:",
            np.prod(
                [len(v) for v in self.options]
            )
        )

    def widths(self, policy):

        matrix = np.asarray([

            self.options[r][p]

            for r, p in enumerate(policy)

        ]).T

        result = matrix[:, self.router]

        # Exact budget preservation for
        # each individual spot.
        expected = (

            self.stages
            * self.base_width[self.router]
        )

        assert np.array_equal(
            result.sum(axis=0),
            expected
        )

        return result

    def forward(self, policy):

        policy = tuple(policy)

        if policy not in self.cache:

            widths = self.widths(policy)

            q = predict_stages(
                self.model,
                self.views,
                widths
            )

            loss = posterior_kl(
                self.teacher, q
            )

            self.cache[policy] = {

                "q": q,

                "cal":
                    loss[self.cal].mean(),

                "holdout":
                    loss[self.holdout].mean()
            }

            self.forward_count += 1

        return self.cache[policy]

    def single(self, r, j):

        p = list(self.zero)
        p[r] = j

        return tuple(p)

    def pair(self, r, s, j, k):

        p = list(self.zero)

        p[r] = j
        p[s] = k

        return tuple(p)

    def policies(self):

        return list(product(*[

            range(len(v))

            for v in self.options
        ]))


# ==========================================
# 3. Measure stage-specific intervention
# ==========================================

def stage_response(system, seed, budget):

    base = system.widths(
        system.zero
    )

    base_q = system.forward(
        system.zero
    )["q"]

    base_loss = posterior_kl(
        system.teacher,
        base_q
    )

    for layer in range(system.stages):

        for r in range(K):

            d = system.base_width[r]

            larger = [
                w for w in WIDTHS
                if w > d
            ]

            if not larger:
                continue

            new_d = min(larger)

            chosen = (
                system.router == r
            )

            if not chosen.any():
                continue

            changed = base.copy()

            changed[layer, chosen] = new_d

            q = predict_stages(
                system.model,
                system.views,
                changed
            )

            loss = posterior_kl(
                system.teacher, q
            )

            response = (
                loss - base_loss
            ) / (new_d - d)

            for split, mask in [

                (
                    "calibration",
                    system.cal
                ),

                (
                    "holdout",
                    system.holdout
                )
            ]:

                for s in range(K):

                    idx = (
                        mask
                        & (system.router == s)
                    )

                    if not idx.any():
                        continue

                    stage_records.append({

                        "seed": seed,

                        "budget": budget,

                        "split": split,

                        "layer": layer,

                        "expanded_region": r,

                        "affected_region": s,

                        "old_width": d,

                        "new_width": new_d,

                        "J": response[idx].mean()
                    })


# ==========================================
# 4. First and second order approximations
# ==========================================

def fit_response(system):

    L0 = system.forward(
        system.zero
    )["cal"]

    a = {}
    b = {}

    for r in range(K):

        for j in range(
            len(system.options[r])
        ):

            a[r, j] = (

                system.forward(
                    system.single(r, j)
                )["cal"]

                - L0
            )

    for r, s in combinations(
        range(K), 2
    ):

        for j in range(
            len(system.options[r])
        ):

            for k in range(
                len(system.options[s])
            ):

                if j == 0 or k == 0:

                    b[r, s, j, k] = 0.0
                    continue

                value = system.forward(
                    system.pair(r, s, j, k)
                )["cal"]

                b[r, s, j, k] = (

                    value

                    - L0

                    - a[r, j]

                    - a[s, k]
                )

    return L0, a, b


def approximate_layer(
    p, L0, a, b, coupled
):

    value = L0 + sum(

        a[r, j]

        for r, j in enumerate(p)
    )

    if coupled:

        value += sum(

            b[r, s, p[r], p[s]]

            for r, s in combinations(
                range(K), 2
            )
        )

    return float(value)


# ==========================================
# 5. Unseen policy approximation audit
# ==========================================

def validate_response(
    system, L0, a, b, seed, budget
):

    rng = np.random.default_rng(
        seed + budget + 10000
    )

    unseen = [

        p for p in system.policies()

        if np.count_nonzero(p) >= 3
    ]

    if not unseen:

        print(
            "No higher-order feasible policies."
        )

        return

    selected = rng.choice(

        len(unseen),

        size=min(
            RANDOM_TESTS, len(unseen)
        ),

        replace=False
    )

    for index in selected:

        p = unseen[index]

        true = system.forward(p)["cal"]

        first = approximate_layer(
            p, L0, a, b, False
        )

        second = approximate_layer(
            p, L0, a, b, True
        )

        error_records.append({

            "seed": seed,

            "budget": budget,

            "policy": str(p),

            "actual": true,

            "additive_error":
                abs(first - true),

            "coupled_error":
                abs(second - true)
        })


# ==========================================
# 6. Policy search
# ==========================================

def choose_layer_policy(
    system, L0, a, b, coupled
):

    ranked = sorted(

        system.policies(),

        key=lambda p: approximate_layer(
            p, L0, a, b, coupled
        )
    )

    # Equal shortlist size.
    candidates = ranked[:TOP]

    # Always allow the original E19 policy.
    if system.zero not in candidates:

        candidates = (
            candidates[:TOP - 1]
            + [system.zero]
        )

    best = min(

        candidates,

        key=lambda p:
            system.forward(p)["cal"]
    )

    return best


# ==========================================
# 7. Evaluation and biological audit
# ==========================================

def report_layers(
    name,
    system,
    widths,
    q,
    seed
):

    # Per-spot mean across stages.
    mean_width = widths.mean(axis=0)

    evaluate_control(

        name,

        q,

        mean_width,

        system.teacher,

        seed,

        system.holdout,

        system.router
    )

    if "_r" in name:
        return

    for layer in range(system.stages):

        for region in biological_regions:

            idx = (
                labels_full == region
            )

            w = widths[layer, idx]

            layer_records.append({

                "seed": seed,

                "method": name,

                "layer": layer,

                "region": region,

                "mean_width": w.mean(),

                "std_width": w.std(),

                "median_width": np.median(w)
            })

    np.savez_compressed(

        OUT / f"{name}_{seed}.npz",

        barcode=np.asarray(
            barcodes
        ).astype(str),

        posterior=q,

        width_by_stage=widths,

        mean_width=mean_width,

        latent_region=system.router
    )


# ==========================================

# ==========================================
# E24: Train layer-aware variable-width
# regional Graph Transformers
# ==========================================

E23 = Path(
    "results/E23_layer_capacity/"
    "M2_20261126_161059"
)

assert E23.exists()

training_records = []
policy_records = []

print("\n===== E24 LAYER-AWARE TRAINING =====")


# ==========================================
# 1. Differentiable variable-stage forward
# ==========================================

def forward_stages(model, views, widths):

    widths = torch.as_tensor(
        widths,
        dtype=torch.long,
        device=DEVICE
    )

    assert widths.shape == (
        len(model.blocks) + 1, N
    )

    x = model.fusion(
        views, widths[0]
    )

    for j, block in enumerate(model.blocks):

        w = widths[j + 1]

        x = apply_width(x, w)

        x = block(
            x, w, WS, WE
        )

    z = model.final_norm(
        x, widths[-1]
    )

    logits = model.head(z)

    return logits, z


# ==========================================
# 2. Enumerate equal-capacity schedules
# ==========================================

SCHEDULES = {}

for d in WIDTHS:

    baseline = (d, d, d)

    candidates = [

        p for p in product(
            WIDTHS,
            repeat=3
        )

        if sum(p) == 3 * d
        and p != baseline
    ]

    SCHEDULES[d] = (
        candidates
        if candidates
        else [baseline]
    )

print("\nAvailable schedules:")

for d, p in SCHEDULES.items():

    print(
        d,
        "dimensions:",
        len(p),
        "schedules"
    )


# ==========================================
# 3. Matched training capacity sampler
# ==========================================

def sample_widths(
    epoch,
    router,
    rng
):

    mode = epoch % 5

    if mode == 0:

        base = np.full(N, D)

        tied = np.tile(
            base, (3, 1)
        )

        variable = tied.copy()

    elif mode == 1:

        d = int(
            rng.choice(WIDTHS)
        )

        base = np.full(N, d)

        tied = np.tile(
            base, (3, 1)
        )

        variable = tied.copy()

    else:

        regional = rng.choice(

            [32, 64, 96],

            size=K
        )

        base = regional[router]

        tied = np.tile(
            base, (3, 1)
        )

        variable = tied.copy()

        if mode in [3, 4]:

            matrix = []

            for r in range(K):

                d = int(regional[r])

                options = SCHEDULES[d]

                j = rng.integers(
                    len(options)
                )

                matrix.append(
                    options[j]
                )

            matrix = np.asarray(
                matrix
            ).T

            variable = matrix[:, router]

    assert np.array_equal(

        tied.sum(axis=0),

        variable.sum(axis=0)
    )

    return tied, variable


# ==========================================
# 4. Capacity-aware fine-tuning
# ==========================================

def train_layer_model(
    model,
    views,
    teacher,
    router,
    train_mask,
    seed,
    aware
):

    torch.manual_seed(seed)

    if DEVICE.type == "cuda":

        torch.cuda.manual_seed_all(seed)

    rng = np.random.default_rng(
        seed + 24000
    )

    target = torch.as_tensor(
        teacher,
        dtype=torch.float32,
        device=DEVICE
    )

    mask = torch.as_tensor(
        train_mask,
        dtype=torch.bool,
        device=DEVICE
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=3e-4,

        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(

            optimizer,

            T_max=args.epochs,

            eta_min=1e-5
        )
    )

    name = (
        "LayerAware"
        if aware
        else "Tied"
    )

    for epoch in range(args.epochs):

        model.train()

        tied, variable = sample_widths(
            epoch,
            router,
            rng
        )

        widths = (
            variable
            if aware
            else tied
        )

        logits, z = forward_stages(
            model,
            views,
            widths
        )

        loss = F.kl_div(

            F.log_softmax(
                logits[mask],
                dim=1
            ),

            target[mask],

            reduction="batchmean"
        )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        nn.utils.clip_grad_norm_(

            model.parameters(),

            5.0
        )

        optimizer.step()
        scheduler.step()

        with torch.no_grad():

            agreement = (

                logits[mask].argmax(1)

                == target[mask].argmax(1)

            ).float().mean().item()

        training_records.append({

            "seed": seed,

            "method": name,

            "epoch": epoch + 1,

            "loss": loss.item(),

            "agreement": agreement,

            "mean_dimension":
                widths.mean(),

            "heterogeneous_stage_fraction":

                (
                    widths.max(axis=0)
                    != widths.min(axis=0)
                ).mean()
        })

        if (
            epoch == 0
            or (epoch + 1) % 20 == 0
        ):

            print(

                name,

                f"Epoch={epoch+1:03d}",

                f"KL={loss.item():.6f}",

                f"Agreement={agreement:.4f}",

                f"Width={widths.mean():.2f}",

                flush=True
            )

    model.eval()

    return model


# ==========================================
# 5. Load frozen E23 allocation
# ==========================================

def load_e23_width(
    seed,
    budget,
    reference
):

    path = E23 / (
        f"LayerCoupled{budget}_{seed}.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as f:

        assert np.array_equal(

            f["barcode"].astype(str),

            np.asarray(barcodes).astype(str)
        )

        assert np.array_equal(

            f["latent_region"],

            reference["router"]
        )

        widths = f["width_by_stage"]

    assert widths.shape == (3, N)

    assert np.array_equal(

        widths.sum(axis=0),

        3 * reference["width"]
    )

    return widths


# ==========================================
# 6. Independent evaluation of each arm
# ==========================================

def evaluate_arm(
    tag,
    model,
    views,
    teacher,
    seed
):

    for budget in [64, 96]:

        ref = load_policy(
            seed, budget
        )

        system = LayerSearch(

            model,

            views,

            teacher,

            ref["router"],

            ref["calibration"],

            ref["holdout"],

            ref["width"]
        )

        baseline = system.widths(
            system.zero
        )

        # A. Region-specific width,
        # identical across stages.

        q = predict_stages(
            model, views, baseline
        )

        report_layers(

            f"{tag}_Regional{budget}",

            system,

            baseline,

            q,

            seed
        )

        # B. Identical E23 schedule for both
        # training strategies.

        old = load_e23_width(
            seed,
            budget,
            ref
        )

        q = predict_stages(
            model,
            views,
            old
        )

        report_layers(

            f"{tag}_E23_{budget}",

            system,

            old,

            q,

            seed
        )

        # C. Recalibrate each trained model
        # with the same search procedure.

        L0, a, b = fit_response(
            system
        )

        p = choose_layer_policy(

            system,

            L0, a, b,

            coupled=True
        )

        widths = system.widths(p)

        q = system.forward(p)["q"]

        assert np.array_equal(

            widths.sum(axis=0),

            baseline.sum(axis=0)
        )

        report_layers(

            f"{tag}_Optimized{budget}",

            system,

            widths,

            q,

            seed
        )

        policy_records.append({

            "seed": seed,

            "method": tag,

            "budget": budget,

            "schedule": str([

                system.options[r][j]

                for r, j in enumerate(p)
            ]),

            "mean_dimension":
                widths.mean(),

            "calibration_KL":
                system.forward(p)["cal"],

            "holdout_KL":
                system.forward(p)["holdout"],

            "changed_fraction":

                (widths != baseline).mean()
        })

        # D. Reverse all stage orders.

        reverse = widths[::-1].copy()

        report_layers(

            f"{tag}_Reverse{budget}",

            system,

            reverse,

            predict_stages(
                model,
                views,
                reverse
            ),

            seed
        )

        # E. Swap only the first two stages.
        # Preserve final output width.

        swap = widths[[1, 0, 2]].copy()

        assert np.array_equal(
            swap[-1], widths[-1]
        )

        report_layers(

            f"{tag}_EarlySwap{budget}",

            system,

            swap,

            predict_stages(
                model,
                views,
                swap
            ),

            seed
        )

        # F. Random stage order.
        # Preserve each spot's total capacity
        # and width multiset.

        rng = np.random.default_rng(
            seed + 25000 + budget
        )

        for rep in range(5):

            order = np.argsort(

                rng.random(widths.shape),

                axis=0
            )

            shuffled = np.take_along_axis(

                widths,

                order,

                axis=0
            )

            assert np.array_equal(

                shuffled.sum(axis=0),

                widths.sum(axis=0)
            )

            report_layers(

                f"{tag}_Shuffle{budget}_r{rep}",

                system,

                shuffled,

                predict_stages(
                    model,
                    views,
                    shuffled
                ),

                seed
            )

        # G. Uniform-width controls.

        fixed = np.full(
            (3, N),
            budget
        )

        report_layers(

            f"{tag}_Fixed{budget}",

            system,

            fixed,

            predict_stages(
                model,
                views,
                fixed
            ),

            seed
        )

        if budget == 96:

            full = np.full(
                (3, N), 128
            )

            report_layers(

                f"{tag}_Fixed128",

                system,

                full,

                predict_stages(
                    model,
                    views,
                    full
                ),

                seed
            )


# ==========================================
# 7. Main training benchmark
# ==========================================

with threadpool_limits(
    limits=args.threads
):

    for seed in args.seeds:

        print(
            "\n===== SEED",
            seed,
            "=====",
            flush=True
        )

        teacher_features, teacher = (
            load_teacher(seed)
        )

        reference = load_policy(
            seed, 64
        )

        router = reference["router"]

        train_mask = ~(

            reference["calibration"]

            | reference["holdout"]
        )

        assert train_mask.any()

        # Same starting model, same
        # training iterations and budgets.

        for aware in [False, True]:

            tag = (

                "LayerAware"

                if aware

                else "Tied"
            )

            print(
                "\nTraining:", tag
            )

            model, views = restore_model(

                seed,

                teacher_features
            )

            model = train_layer_model(

                model,

                views,

                teacher,

                router,

                train_mask,

                seed,

                aware
            )

            evaluate_arm(

                tag,

                model,

                views,

                teacher,

                seed
            )

            torch.save({

                "state_dict":
                    model.state_dict(),

                "seed": seed,

                "method": tag,

                "layers":
                    len(model.blocks),

                "input_dims": [

                    v.shape[1]

                    for v in views
                ],

                "widths": WIDTHS

            }, OUT / f"{tag}_{seed}.pt")

            del model

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

        for name, rows in {

            "metrics": records,

            "training": training_records,

            "control_audit":
                control_records,

            "policy_audit":
                policy_records,

            "layer_region_widths":
                layer_records

        }.items():

            pd.DataFrame(rows).to_csv(

                OUT / f"{name}.csv",

                index=False
            )


# ==========================================
# 8. Final comparison
# ==========================================

df = pd.DataFrame(records)
capacity = pd.DataFrame(control_records)

for table in [df, capacity]:

    table["group"] = (

        table.method.str.replace(

            r"_r\d+$",

            "",

            regex=True
        )
    )

seed_metrics = df.groupby(

    ["group", "seed"]

)[[

    "ARI",

    "NMI",

    "interface_accuracy",

    "interior_accuracy"

]].mean().reset_index()

summary = seed_metrics.groupby(

    "group"

).agg(

    ARI=("ARI", "mean"),

    ARI_std=("ARI", "std"),

    NMI=("NMI", "mean"),

    interface=(
        "interface_accuracy", "mean"
    ),

    interior=(
        "interior_accuracy", "mean"
    )
)

summary = summary.join(

    capacity.groupby("group")[[

        "mean_dimension",

        "teacher_KL",

        "holdout_KL",

        "holdout_macro_KL",

        "teacher_agreement"

    ]].mean()

).sort_values(

    "ARI",

    ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

print(
    "\n===== E24 LAYER TRAINING ====="
)

print(
    summary.round(4).to_string()
)

layers = pd.DataFrame(layer_records)

regional_summary = layers.groupby(

    ["method", "region", "layer"]

).mean_width.mean().unstack("layer")

regional_summary.to_csv(

    OUT / "layer_region_summary.csv"
)

print(
    "\n===== E24 BIOLOGICAL WIDTHS ====="
)

print(

    regional_summary[

        regional_summary.index
        .get_level_values("method")
        .str.contains("Optimized")

    ].round(3).to_string()
)

print("\nFinished:", OUT)

