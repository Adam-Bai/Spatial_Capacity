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

OUT = Path("results/E18B_preserved") / (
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
# E18: Cross-modal adaptive information
# acquisition with Gaussian conditional
# distributions and Schur complement
# ==========================================

import heapq

from itertools import product
from scipy.special import softmax, logsumexp

BLOCK = 4
BUDGETS = [4, 8, 16, 24]
MC = 64
STATIC_MC = 4096
SHUFFLES = 10

audit_records = []

# ==========================================
# 1. Verify graph node order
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
# 2. Basic information quantities
# ==========================================

def entropy(p):

    return -(
        p * np.log(
            np.maximum(p, 1e-300)
        )
    ).sum(axis=-1)


def kl_divergence(p, q):

    value = (
        p * (
            np.log(np.maximum(p, 1e-300))
            - np.log(np.maximum(q, 1e-300))
        )
    ).sum(axis=-1)

    return np.maximum(value, 0.0)


def energy_scale(x):

    x = np.asarray(x, dtype=np.float64)

    scale = np.sqrt(
        np.mean(
            (x ** 2).sum(axis=1)
        )
    )

    return x / max(scale, 1e-12)


def modality_pca(x, dim, seed):

    z = PCA(
        n_components=dim,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(x)

    return energy_scale(z)


# ==========================================
# 3. Modality-preserving GMM
# ==========================================

def fit_joint_model(z, seed):

    z = np.asarray(z, dtype=np.float64)

    z /= max(
        np.sqrt(np.mean(z ** 2)),
        1e-12
    )

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    return z, model


# ==========================================
# 4. Posterior from arbitrary coordinates
# ==========================================

def subset_posterior(x, indices, model):

    n = len(x)

    if len(indices) == 0:

        return np.broadcast_to(
            model.weights_,
            (n, K)
        ).copy()

    indices = np.asarray(
        indices, dtype=int
    )

    covariance = model.covariances_[
        np.ix_(indices, indices)
    ]

    means = model.means_[:, indices]

    L = np.linalg.cholesky(covariance)

    wx = np.linalg.solve(
        L,
        x[:, indices].T
    ).T

    wm = np.linalg.solve(
        L,
        means.T
    ).T

    logits = (
        wx @ wm.T
        - 0.5 * (
            wm ** 2
        ).sum(axis=1)[None, :]
        + np.log(model.weights_)[None, :]
    )

    return softmax(
        logits,
        axis=1
    )


# ==========================================
# 5. Conditional candidate block
# ==========================================

def conditional_block(
    model,
    observed,
    candidate
):

    mu = model.means_
    cov = model.covariances_

    observed = np.asarray(
        observed, dtype=int
    )

    candidate = np.asarray(
        candidate, dtype=int
    )

    V = cov[
        np.ix_(candidate, candidate)
    ]

    residual_means = mu[
        :, candidate
    ].copy()

    if len(observed):

        SS = cov[
            np.ix_(observed, observed)
        ]

        ST = cov[
            np.ix_(observed, candidate)
        ]

        coef = np.linalg.solve(
            SS, ST
        )

        residual_means -= (
            mu[:, observed] @ coef
        )

        V = V - ST.T @ coef

    V = 0.5 * (V + V.T)

    L = np.linalg.cholesky(V)

    whitened_means = np.linalg.solve(
        L,
        residual_means.T
    ).T

    return whitened_means


def predictive_likelihood(means, rng):

    d = means.shape[1]

    eps = rng.normal(
        size=(K, MC // 2, d)
    )

    eps = np.concatenate(
        [eps, -eps],
        axis=1
    )

    samples = (
        means[:, None, :] + eps
    )

    delta = (
        samples[:, :, None, :]
        - means[None, None, :, :]
    )

    return -0.5 * (
        delta ** 2
    ).sum(axis=-1)


def information_gain(p, likelihood):

    logp = np.log(
        np.maximum(p, 1e-300)
    )

    logits = (
        likelihood
        + logp[None, None, :]
    )

    normalizer = logsumexp(
        logits,
        axis=-1,
        keepdims=True
    )

    log_posterior = logits - normalizer

    posterior = np.exp(
        log_posterior
    )

    kl = (
        posterior * (
            log_posterior
            - logp[None, None, :]
        )
    ).sum(axis=-1)

    gain = np.dot(
        p,
        kl.mean(axis=1)
    )

    return max(
        float(gain), 0.0
    )


# ==========================================
# 6. Enumerate modality allocation states
# ==========================================

class AcquisitionSystem:

    def __init__(
        self,
        x,
        model,
        capacities,
        seed
    ):

        self.x = x
        self.model = model

        self.capacities = np.asarray(
            capacities,
            dtype=int
        )

        self.m = len(capacities)

        self.offsets = np.cumsum(
            [0] + list(capacities)
        ) * BLOCK

        self.states = list(product(
            *[
                range(c + 1)
                for c in capacities
            ]
        ))

        self.lookup = {
            state: j
            for j, state in enumerate(
                self.states
            )
        }

        self.state_array = np.asarray(
            self.states,
            dtype=int
        )

        self.total_blocks = (
            self.state_array.sum(axis=1)
        )

        self.zero = self.lookup[
            tuple([0] * self.m)
        ]

        self.full = self.lookup[
            tuple(capacities)
        ]

        self.P = np.stack([
            subset_posterior(
                x,
                self.indices(state),
                model
            )
            for state in self.states
        ])

        original = model.predict_proba(x)

        error = np.max(
            np.abs(
                self.P[self.full]
                - original
            )
        )

        print(
            "States:", len(self.states),
            "Full posterior error:", error
        )

        assert error < 1e-5

        rng = np.random.default_rng(
            seed + 500
        )

        self.transitions = []

        for sid, state in enumerate(
            self.states
        ):

            observed = self.indices(
                state
            )

            candidates = []

            for m in range(self.m):

                if state[m] >= capacities[m]:
                    continue

                candidate = np.arange(
                    self.offsets[m]
                    + BLOCK * state[m],

                    self.offsets[m]
                    + BLOCK * (state[m] + 1)
                )

                target = list(state)
                target[m] += 1

                tid = self.lookup[
                    tuple(target)
                ]

                means = conditional_block(
                    model,
                    observed,
                    candidate
                )

                likelihood = (
                    predictive_likelihood(
                        means, rng
                    )
                )

                candidates.append(
                    (tid, likelihood)
                )

            self.transitions.append(
                candidates
            )

    def indices(self, state):

        result = []

        for m, blocks in enumerate(state):

            result.extend(
                range(
                    self.offsets[m],
                    self.offsets[m]
                    + BLOCK * blocks
                )
            )

        return np.asarray(
            result,
            dtype=int
        )

    def select_next(self, sid, spot):

        # Only the CURRENT posterior is used.
        # Candidate observed values are NOT read.

        p = self.P[sid, spot]

        best_gain = -1.0
        best_target = None

        for tid, likelihood in (
            self.transitions[sid]
        ):

            gain = information_gain(
                p,
                likelihood
            )

            if gain > best_gain:

                best_gain = gain
                best_target = tid

        return (
            best_gain,
            best_target
        )

    def allocate(self, strategy, seed):

        n = len(self.x)

        current = np.full(
            n, self.zero,
            dtype=int
        )

        rng = np.random.default_rng(seed)

        # Random tie-breaking prevents
        # node-index bias at zero information.

        tie = rng.permutation(n)

        heap = []

        def push(i):

            sid = current[i]

            gain, tid = self.select_next(
                sid, i
            )

            if tid is None:
                return

            if strategy == "information":

                priority = gain

            elif strategy == "entropy":

                priority = float(
                    entropy(
                        self.P[sid, i]
                    )
                )

            else:

                raise ValueError(strategy)

            heapq.heappush(
                heap,
                (-priority, tie[i], i, tid)
            )

        for i in range(n):

            push(i)

        snapshots = {}

        total = 0

        for budget in BUDGETS:

            target = n * budget // BLOCK

            while total < target:

                _, _, i, tid = (
                    heapq.heappop(heap)
                )

                current[i] = tid

                total += 1

                push(i)

            assert (
                self.total_blocks[current].sum()
                * BLOCK
                == n * budget
            )

            snapshots[budget] = (
                current.copy()
            )

            widths = (
                self.state_array[current]
                * BLOCK
            )

            print(
                strategy,
                "budget:", budget,
                "modality means:",
                widths.mean(axis=0).round(3),
                flush=True
            )

        return snapshots

    def fixed_controls(self, seed):

        rng = np.random.default_rng(
            seed + 800
        )

        # Select strong static splits using
        # synthetic observations from the GMM.

        cls = rng.choice(
            K,
            size=STATIC_MC,
            p=self.model.weights_
        )

        L = np.linalg.cholesky(
            self.model.covariances_
        )

        samples = (
            self.model.means_[cls]
            + rng.normal(
                size=(
                    STATIC_MC,
                    self.x.shape[1]
                )
            ) @ L.T
        )

        full = self.P[self.full]

        fixed_model = {}
        fixed_fidelity = {}

        for budget in BUDGETS:

            candidates = np.flatnonzero(
                self.total_blocks * BLOCK
                == budget
            )

            entropy_scores = []
            fidelity_scores = []

            for sid in candidates:

                indices = self.indices(
                    self.states[sid]
                )

                p = subset_posterior(
                    samples,
                    indices,
                    self.model
                )

                entropy_scores.append(
                    entropy(p).mean()
                )

                fidelity_scores.append(
                    kl_divergence(
                        full,
                        self.P[sid]
                    ).mean()
                )

            # Model-based fixed allocation

            best = candidates[
                np.argmin(entropy_scores)
            ]

            fixed_model[budget] = (
                np.full(
                    len(self.x),
                    best,
                    dtype=int
                )
            )

            # Strong transductive diagnostic:
            # best fixed split by full posterior KL

            best_f = candidates[
                np.argmin(fidelity_scores)
            ]

            fixed_fidelity[budget] = (
                np.full(
                    len(self.x),
                    best_f,
                    dtype=int
                )
            )

            print(
                "Fixed budget:", budget,
                "Model:",
                self.state_array[best] * BLOCK,
                "Fidelity:",
                self.state_array[best_f] * BLOCK,
                flush=True
            )

        return (
            fixed_model,
            fixed_fidelity
        )


# ==========================================
# 7. Evaluation and capacity audit
# ==========================================

def report(
    name,
    system,
    state_ids,
    seed,
    modality_names
):

    n = len(state_ids)

    q = system.P[
        state_ids,
        np.arange(n)
    ]

    full = system.P[
        system.full
    ]

    widths = (
        system.state_array[state_ids]
        * BLOCK
    )

    dimension = widths.sum(axis=1)

    pred = q.argmax(axis=1)

    evaluate(
        name, pred, seed
    )

    row = {

        "method": name,

        "seed": seed,

        "mean_dimension":
            dimension.mean(),

        "std_dimension":
            dimension.std(),

        "mean_entropy":
            entropy(q).mean(),

        "full_posterior_KL":
            kl_divergence(
                full, q
            ).mean(),

        "full_agreement":
            (
                pred
                == full.argmax(axis=1)
            ).mean()
    }

    for m, label in enumerate(
        modality_names
    ):

        row[f"{label}_mean"] = (
            widths[:, m].mean()
        )

        row[f"{label}_std"] = (
            widths[:, m].std()
        )

        row[f"{label}_zero_fraction"] = (
            widths[:, m] == 0
        ).mean()

    audit_records.append(row)

    if "_shuffle_r" not in name:

        np.savez_compressed(
            OUT / f"{name}_{seed}_allocation.npz",

            barcode=np.asarray(
                barcodes
            ).astype(str),

            posterior=q,

            dimension=dimension,

            modality_dimension=widths,

            modalities=np.asarray(
                modality_names
            )
        )


# ==========================================
# 8. Exact global sufficient projection
# ==========================================

def sufficient_control(
    name, system, seed
):

    model = system.model
    x = system.x

    L = np.linalg.cholesky(
        model.covariances_
    )

    W = np.linalg.solve(
        L, x.T
    ).T

    M = np.linalg.solve(
        L, model.means_.T
    ).T

    contrasts = M[1:] - M[0]

    _, singular, vt = np.linalg.svd(
        contrasts,
        full_matrices=False
    )

    rank = int(
        (
            singular
            > singular[0] * 1e-10
        ).sum()
    )

    basis = vt[:rank].T

    WS = W @ basis
    MS = M @ basis

    logits = (
        WS @ MS.T
        - 0.5 * (
            MS ** 2
        ).sum(axis=1)[None, :]
        + np.log(
            model.weights_
        )[None, :]
    )

    q = softmax(
        logits, axis=1
    )

    full = system.P[
        system.full
    ]

    error = np.max(
        np.abs(q - full)
    )

    assert error < 1e-5

    evaluate(
        name,
        q.argmax(axis=1),
        seed
    )

    audit_records.append({

        "method": name,

        "seed": seed,

        # All original coordinates are used.
        "mean_dimension": x.shape[1],

        "std_dimension": 0.0,

        "output_projection_dimension": rank,

        "mean_entropy": entropy(q).mean(),

        "full_posterior_KL":
            kl_divergence(full, q).mean(),

        "full_agreement":
            (
                q.argmax(axis=1)
                == full.argmax(axis=1)
            ).mean()
    })

    print(
        name,
        "Input:", x.shape[1],
        "Output:", rank,
        "Error:", error
    )


# ==========================================
# 9. Main experiments
# ==========================================


from types import SimpleNamespace

E15 = Path(
    "results/E15_spectral_fusion/"
    "M2_20261126_120121"
)

assert E15.exists()

audit_records = []

# ==========================================
# 1. Preserve the original E15 teacher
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

        X = f["embedding"][order]

        saved_posterior = (
            f["posterior"][order]
        )

    assert np.isfinite(X).all()

    pca = PCA(
        n_components=32,
        svd_solver="randomized",
        random_state=seed
    )

    z = pca.fit_transform(X)

    rms = max(
        np.sqrt(np.mean(z ** 2)),
        1e-8
    )

    z /= rms

    teacher = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    posterior = teacher.predict_proba(z)

    evaluate(
        "E15_reproduced",
        posterior.argmax(axis=1),
        seed
    )

    print(
        "Saved posterior difference:",
        np.max(
            np.abs(
                posterior - saved_posterior
            )
        )
    )

    return (
        X,
        z,
        teacher,
        pca,
        rms,
        posterior
    )


# ==========================================
# 2. Recover modality-specific contributions
# ==========================================

def decompose_projection(
    X, z, pca, rms
):

    X = X.astype(np.float64)
    z = z.astype(np.float64)

    # Last four coordinates are the
    # teacher's HVG spectral graph features.

    graph_dim = 4

    he_norm = np.linalg.norm(
        X[:, :-graph_dim],
        axis=1
    )

    graph_norm = np.linalg.norm(
        X[:, -graph_dim:],
        axis=1
    )

    print(
        "HE block norm std:",
        he_norm.std()
    )

    print(
        "Graph block norm std:",
        graph_norm.std()
    )

    # Check that the original joint row
    # normalization has constant block scale.

    assert he_norm.std() < 1e-5
    assert graph_norm.std() < 1e-5

    Xc = X - pca.mean_.astype(
        np.float64
    )

    B = (
        pca.components_.T.astype(
            np.float64
        ) / rms
    )

    intercept = (
        z - Xc @ B
    ).mean(axis=0)

    direct_error = np.max(
        np.abs(
            Xc @ B
            + intercept - z
        )
    )

    print(
        "Direct PCA decomposition error:",
        direct_error
    )

    # Randomized PCA fit_transform may
    # differ from direct projection.
    # Recover a linear map if necessary.

    if direct_error > 1e-5:

        zmean = z.mean(axis=0)

        B = np.linalg.lstsq(
            Xc,
            z - zmean,
            rcond=1e-8
        )[0]

        intercept = (
            z - Xc @ B
        ).mean(axis=0)

    B_H = B[:-graph_dim]

    B_G = B[-graph_dim:]

    h = (
        Xc[:, :-graph_dim]
        @ B_H
        + intercept
    )

    g = Xc[:, -graph_dim:]

    recovered = h + g @ B_G

    error = np.max(
        np.abs(recovered - z)
    )

    print(
        "Recovered teacher latent error:",
        error
    )

    assert error < 1e-4, (
        "Cannot preserve original PCA scores"
    )

    return h, g, B_G


# ==========================================
# 3. Construct posterior-preserving
#    joint Gaussian model
# ==========================================

def preserve_teacher(
    h, g, B_G, teacher
):

    z = h + g @ B_G

    design = np.column_stack([
        np.ones(N),
        z
    ])

    regression = np.linalg.lstsq(
        design,
        g,
        rcond=1e-8
    )[0]

    a = regression[0]
    B = regression[1:]

    residual = (
        g - a - z @ B
    )

    Psi = (
        residual.T @ residual
        / N
    )

    Psi += (
        1e-6
        * np.eye(g.shape[1])
    )

    mu = teacher.means_.astype(
        np.float64
    )

    Sigma = teacher.covariances_.astype(
        np.float64
    )

    mu_g = a + mu @ B

    # Joint distribution of (z, g)

    joint_mu = np.concatenate([
        mu, mu_g
    ], axis=1)

    joint_cov = np.block([

        [
            Sigma,
            Sigma @ B
        ],

        [
            B.T @ Sigma,
            B.T @ Sigma @ B + Psi
        ]
    ])

    dz = z.shape[1]
    dg = g.shape[1]

    # Transform (z,g) -> (h,g)
    #
    # h = z - g @ B_G

    T = np.eye(dz + dg)

    T[dz:, :dz] = -B_G

    means = joint_mu @ T

    covariance = (
        T.T @ joint_cov @ T
    )

    covariance = 0.5 * (
        covariance + covariance.T
    )

    np.linalg.cholesky(
        covariance
    )

    weights = teacher.weights_.astype(
        np.float64
    )

    original = SimpleNamespace(
        means_=mu,
        covariances_=Sigma,
        weights_=weights
    )

    def predict_proba(x):

        z_recovered = (
            x[:, :dz]
            + x[:, dz:] @ B_G
        )

        return subset_posterior(
            z_recovered,
            np.arange(dz),
            original
        )

    joint = SimpleNamespace(

        means_=means,

        covariances_=covariance,

        weights_=weights,

        predict_proba=predict_proba
    )

    features = np.concatenate([
        h, g
    ], axis=1)

    return features, joint


# ==========================================
# 4. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED", seed, "=====",
            flush=True
        )

        (
            X,
            z,
            teacher,
            pca,
            rms,
            original_posterior
        ) = load_teacher(seed)

        h, g, B_G = (
            decompose_projection(
                X, z, pca, rms
            )
        )

        features, model = preserve_teacher(
            h, g, B_G, teacher
        )

        print(
            "HE:", h.shape,
            "Graph:", g.shape,
            "Joint:", features.shape
        )

        # 8 HE blocks + 1 graph block

        system = AcquisitionSystem(
            features,
            model,
            capacities=[8, 1],
            seed=seed
        )

        full = system.P[
            system.full
        ]

        error = np.max(
            np.abs(
                full - original_posterior
            )
        )

        agreement = (
            full.argmax(axis=1)
            == original_posterior.argmax(axis=1)
        ).mean()

        print(
            "Original teacher posterior error:",
            error
        )

        print(
            "Original teacher agreement:",
            agreement
        )

        assert error < 1e-4

        names = ["HE", "Graph"]

        report(
            "Preserved_Full36",
            system,
            np.full(
                N,
                system.full,
                dtype=int
            ),
            seed,
            names
        )

        sufficient_control(
            "Preserved_GlobalSufficient",
            system,
            seed
        )

        fixed_model, fixed_fidelity = (
            system.fixed_controls(seed)
        )

        adaptive = system.allocate(
            "information",
            seed
        )

        ent = system.allocate(
            "entropy",
            seed
        )

        rng = np.random.default_rng(
            seed + 2500
        )

        for budget in BUDGETS:

            methods = {

                "FixedModel":
                    fixed_model[budget],

                "FixedFidelity":
                    fixed_fidelity[budget],

                "Information":
                    adaptive[budget],

                "Entropy":
                    ent[budget]
            }

            for name, states in methods.items():

                report(
                    f"{name}{budget}",
                    system,
                    states,
                    seed,
                    names
                )

            for rep in range(SHUFFLES):

                shuffled = rng.permutation(
                    adaptive[budget]
                )

                report(
                    f"Shuffle{budget}"
                    f"_shuffle_r{rep:02d}",
                    system,
                    shuffled,
                    seed,
                    names
                )

        np.savez_compressed(

            OUT / f"preserved_{seed}_model.npz",

            barcode=np.asarray(
                barcodes
            ).astype(str),

            HE=h,

            Graph=g,

            graph_projection=B_G,

            features=features,

            means=model.means_,

            covariance=model.covariances_,

            weights=model.weights_,

            states=system.state_array,

            posterior_table=system.P,

            original_posterior=original_posterior
        )

        pd.DataFrame(records).to_csv(
            OUT / "metrics.csv",
            index=False
        )

        pd.DataFrame(audit_records).to_csv(
            OUT / "allocation_audit.csv",
            index=False
        )


# ==========================================
# 5. Final results
# ==========================================

df = pd.DataFrame(records)
audit = pd.DataFrame(audit_records)

pd.DataFrame(regional).to_csv(
    OUT / "regional_metrics.csv",
    index=False
)

for table in [df, audit]:

    table["group"] = (
        table.method.str.replace(
            r"_shuffle_r\d+$",
            "",
            regex=True
        )
    )

seed_metrics = df.groupby(
    ["group", "seed"]
)[
    [
        "ARI",
        "NMI",
        "AMI",
        "interface_accuracy",
        "interior_accuracy"
    ]
].mean().reset_index()

summary = seed_metrics.groupby(
    "group"
).agg(

    ARI=("ARI", "mean"),

    ARI_std=("ARI", "std"),

    NMI=("NMI", "mean"),

    AMI=("AMI", "mean"),

    interface=(
        "interface_accuracy", "mean"
    ),

    interior=(
        "interior_accuracy", "mean"
    )
)

cols = [

    "mean_dimension",

    "std_dimension",

    "mean_entropy",

    "full_posterior_KL",

    "full_agreement",

    "HE_mean",

    "Graph_mean",

    "Graph_zero_fraction"
]

summary = summary.join(

    audit.groupby("group")[cols].mean()

).sort_values(

    "ARI",
    ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

print(
    "\n===== E18B PRESERVED ALLOCATION ====="
)

print(
    summary.round(4).to_string()
)

print("\nFinished:", OUT)

