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

OUT = Path("results/E18_lookahead") / (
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
# E12: Information-driven dynamic dimension
# ==========================================

import heapq

from sklearn.mixture import GaussianMixture
from scipy.special import softmax, logsumexp
from scipy.linalg import solve_triangular

DIM = 32
BLOCK = 4
NBLOCKS = DIM // BLOCK

BUDGETS = [8, 16, 24]
MC = 64
SHUFFLES = 10

allocation_records = []
width_records = []


# ==========================================
# 1. Entropy
# ==========================================

def entropy(p):

    return -np.sum(
        p * np.log(
            np.maximum(p, 1e-300)
        ),
        axis=-1
    )


# ==========================================
# 2. Shared covariance GMM
# ==========================================

def fit_probability_model(features, seed):

    z = PCA(
        n_components=DIM,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(features)

    z /= max(
        np.sqrt(np.mean(z ** 2)), 1e-8
    )

    z = z.astype(np.float64)

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    L = np.linalg.cholesky(
        model.covariances_
    )

    W = solve_triangular(
        L,
        z.T,
        lower=True
    ).T

    means = solve_triangular(
        L,
        model.means_.T,
        lower=True
    ).T

    return z, model, W, means


# ==========================================
# 3. Prefix posterior
# ==========================================

def prefix_posteriors(W, means, pi):

    n = len(W)

    cumulative = np.zeros(
        (n, K),
        dtype=np.float64
    )

    posteriors = []

    for b in range(NBLOCKS):

        sl = slice(
            b * BLOCK,
            (b + 1) * BLOCK
        )

        delta = (
            W[:, None, sl]
            - means[None, :, sl]
        )

        cumulative -= (
            0.5 * (delta ** 2).sum(axis=2)
        )

        logits = (
            cumulative
            + np.log(pi)[None, :]
        )

        p = softmax(
            logits,
            axis=1
        )

        posteriors.append(p)

    # Shape: N x 8 x K

    return np.stack(
        posteriors, axis=1
    )


# ==========================================
# 4. Synthetic predictive likelihood
# ==========================================

def make_predictive_samples(means, seed):

    rng = np.random.default_rng(seed)

    samples = []

    for b in range(NBLOCKS):

        sl = slice(
            b * BLOCK,
            (b + 1) * BLOCK
        )

        mu = means[:, sl]

        # Antithetic Gaussian samples
        eps = rng.normal(
            size=(K, MC // 2, BLOCK)
        )

        eps = np.concatenate(
            [eps, -eps],
            axis=1
        )

        # Candidate observations
        # generated from the model,
        # NOT actual unrevealed dimensions.

        x = mu[:, None, :] + eps

        delta = (
            x[:, :, None, :]
            - mu[None, None, :, :]
        )

        loglik = (
            -0.5 *
            (delta ** 2).sum(axis=-1)
        )

        # K generating classes
        # x MC draws
        # x K evaluated classes

        samples.append(loglik)

    return samples


# ==========================================
# 5. Expected conditional information
# ==========================================

def information_gain(p, loglik):

    logp = np.log(
        np.maximum(p, 1e-300)
    )

    logits = (
        loglik
        + logp[None, None, :]
    )

    normalizer = logsumexp(
        logits,
        axis=-1,
        keepdims=True
    )

    posterior = np.exp(
        logits - normalizer
    )

    # KL(new posterior || old posterior)

    kl = (
        posterior *
        (loglik - normalizer)
    ).sum(axis=-1)

    # Average over possible observations
    # and their generating classes.

    gain = np.dot(
        p,
        kl.mean(axis=1)
    )

    return max(float(gain), 0.0)


# ==========================================
# 6. Exact-budget allocation
# ==========================================

def allocate(P, predictive, strategy):

    n = P.shape[0]

    # Every spot initially receives one block.

    blocks = np.ones(
        n,
        dtype=np.int64
    )

    heap = []

    def priority(i):

        b = blocks[i]

        p = P[i, b - 1]

        if strategy == "information":

            # Estimate gain of next block
            # from currently observed prefix.

            return information_gain(
                p,
                predictive[b]
            )

        if strategy == "entropy":

            return float(entropy(p))

        raise ValueError(strategy)

    for i in range(n):

        heapq.heappush(
            heap,
            (-priority(i), i)
        )

    snapshots = {}

    total = n

    for budget in BUDGETS:

        target = n * budget // BLOCK

        while total < target:

            _, i = heapq.heappop(heap)

            blocks[i] += 1
            total += 1

            if blocks[i] < NBLOCKS:

                heapq.heappush(
                    heap,
                    (-priority(i), i)
                )

        assert (
            blocks.sum() * BLOCK
            == n * budget
        )

        snapshots[budget] = (
            blocks.copy()
        )

        print(
            strategy,
            "budget:", budget,
            "widths:",
            dict(zip(
                *np.unique(
                    blocks * BLOCK,
                    return_counts=True
                )
            )),
            flush=True
        )

    return snapshots


# ==========================================
# 7. Evaluation
# ==========================================

def evaluate_allocation(
    name, blocks, P, seed, budget
):

    n = len(blocks)

    q = P[
        np.arange(n),
        blocks - 1
    ]

    full = P[:, -1]

    pred = q.argmax(axis=1)

    evaluate(name, pred, seed)

    dimension = blocks * BLOCK

    fidelity_kl = (
        full *
        (
            np.log(
                np.maximum(full, 1e-300)
            )
            -
            np.log(
                np.maximum(q, 1e-300)
            )
        )
    ).sum(axis=1)

    allocation_records.append({
        "method": name,
        "seed": seed,
        "budget": budget,
        "mean_dimension": dimension.mean(),
        "std_dimension": dimension.std(),
        "mean_entropy": entropy(q).mean(),
        "full_posterior_KL":
            fidelity_kl.mean(),
        "full_agreement":
            (pred == full.argmax(axis=1)).mean()
    })

    for d in range(
        BLOCK, DIM + 1, BLOCK
    ):

        width_records.append({
            "method": name,
            "seed": seed,
            "budget": budget,
            "dimension": d,
            "fraction":
                (dimension == d).mean()
        })

    np.savez_compressed(
        OUT / f"{name}_{seed}_allocation.npz",
        barcode=barcodes,
        dimension=dimension,
        posterior=q
    )


# ==========================================
# 8. Main experiment
# ==========================================


# ==========================================
# E16: Relation-aware Dynamic Dimension
# ==========================================

import time

MC = 128
BUDGETS = [8, 16, 24]
SHUFFLES = 10

relation_records = []
width_audit = []

# ==========================================
# 1. Spatial relation graph
# ==========================================

A = csr_matrix(
    (
        np.ones(len(ei), dtype=np.float64),
        (ei, ej)
    ),
    shape=(N, N)
)

A = A.maximum(A.T)
A.setdiag(0)
A.eliminate_zeros()
A.data[:] = 1.0

mean_degree = float(
    A.sum(axis=1).mean()
)

assert mean_degree > 0

# Symmetric normalization

A = (A / mean_degree).tocsr()

edges = A.tocoo()

valid_mask = np.asarray(
    valid, dtype=bool
)

labels = np.asarray(y)

edge_mask = (
    (edges.row < edges.col)
    & valid_mask[edges.row]
    & valid_mask[edges.col]
)

edge_i = edges.row[edge_mask]
edge_j = edges.col[edge_mask]

assert len(edge_i) > 0

print("\n===== E16 SPATIAL GRAPH =====")

print("Nodes:", N)
print("Mean degree:", mean_degree)
print("Valid spatial pairs:", len(edge_i))
print("Monte Carlo samples:", MC)


# ==========================================
# 2. Conditional posterior covariance
# ==========================================

def precompute_gains(P, predictive):

    V = np.zeros(
        (N, NBLOCKS, K, K),
        dtype=np.float64
    )

    information = np.zeros(
        (N, NBLOCKS),
        dtype=np.float64
    )

    chunk = 128

    for b in range(NBLOCKS - 1):

        # Current prefix contains b+1 blocks.
        # Next observation is block b+1.

        ll = predictive[b + 1]

        for start in range(0, N, chunk):

            stop = min(
                start + chunk, N
            )

            p = P[start:stop, b]

            logp = np.log(
                np.maximum(p, 1e-300)
            )

            # n x generating_class x MC
            # x evaluated_class

            logits = (
                ll[None, :, :, :]
                + logp[:, None, None, :]
            )

            norm = logsumexp(
                logits,
                axis=-1,
                keepdims=True
            )

            post = np.exp(
                logits - norm
            )

            # Posterior variation

            delta = (
                post
                - p[:, None, None, :]
            )

            # V = E[(p_new-p)(p_new-p)^T]

            cov = np.einsum(
                "nasc,nasd,na->ncd",
                delta,
                delta,
                p,
                optimize=True
            ) / MC

            V[start:stop, b] = cov

            # Node-level conditional MI

            kl = np.sum(
                post * (
                    ll[None, :, :, :]
                    - norm
                ),
                axis=-1
            )

            gain = (
                kl.mean(axis=2) * p
            ).sum(axis=1)

            information[start:stop, b] = (
                np.maximum(gain, 0)
            )

        print(
            "Predictive block:",
            b + 1,
            "->",
            b + 2,
            flush=True
        )

    assert np.isfinite(V).all()
    assert np.isfinite(information).all()

    symmetry_error = np.max(
        np.abs(
            V - V.swapaxes(-1, -2)
        )
    )

    assert symmetry_error < 1e-8

    return V, information


# ==========================================
# 3. Prefix self-information baseline
# ==========================================

def prefix_surprisal(W, means, pi):

    cumulative = np.zeros(
        (N, K),
        dtype=np.float64
    )

    values = []

    for b in range(NBLOCKS):

        sl = slice(
            b * BLOCK,
            (b + 1) * BLOCK
        )

        delta = (
            W[:, None, sl]
            - means[None, :, sl]
        )

        cumulative -= (
            0.5 * (delta ** 2).sum(axis=2)
        )

        cumulative -= (
            0.5 * BLOCK * np.log(2 * np.pi)
        )

        logp = logsumexp(
            cumulative
            + np.log(pi)[None, :],
            axis=1
        )

        # Average negative log density
        # per already observed coordinate

        values.append(
            -logp / ((b + 1) * BLOCK)
        )

    return np.stack(
        values, axis=1
    )


# ==========================================
# 4. Independent node allocation
# ==========================================

def allocate_independent(score, seed):

    blocks = np.ones(
        N, dtype=np.int64
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(N)

    snapshots = {}

    total = N

    for budget in BUDGETS:

        target = N * budget // BLOCK

        while total < target:

            priority = score[
                np.arange(N),
                blocks - 1
            ].copy()

            priority[
                blocks == NBLOCKS
            ] = -np.inf

            i = order[
                np.argmax(priority[order])
            ]

            blocks[i] += 1
            total += 1

        assert blocks.sum() * BLOCK == N * budget

        snapshots[budget] = blocks.copy()

    return snapshots


# ==========================================
# 5. Relation-aware allocation
# ==========================================

def allocate_relation(P, V, alpha, seed):

    blocks = np.ones(
        N, dtype=np.int64
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(N)

    # Initially observe only first block.

    p = P[:, 0].copy()

    outer = np.einsum(
        "ni,nj->nij", p, p
    )

    global_sum = outer.sum(axis=0)

    local_sum = (
        A @ outer.reshape(N, K*K)
    ).reshape(N, K, K)

    candidate_V = V[:, 0].copy()

    total = N

    snapshots = {}

    for budget in BUDGETS:

        target = N * budget // BLOCK

        while total < target:

            scores = np.zeros(
                N, dtype=np.float64
            )

            # ------------------------------
            # Global relationship information
            # ------------------------------

            if alpha < 1:

                global_score = (
                    np.einsum(
                        "nij,ij->n",
                        candidate_V,
                        global_sum
                    )
                    -
                    np.einsum(
                        "nij,nij->n",
                        candidate_V,
                        outer
                    )
                ) / (N - 1)

                scores += (
                    (1 - alpha)
                    * global_score
                )

            # ------------------------------
            # Local relationship information
            # ------------------------------

            if alpha > 0:

                local_score = np.einsum(
                    "nij,nij->n",
                    candidate_V,
                    local_sum
                )

                scores += (
                    alpha * local_score
                )

            scores = np.maximum(
                scores, 0.0
            )

            scores[
                blocks == NBLOCKS
            ] = -np.inf

            # Select one node and reveal
            # exactly one new dimension block.

            i = order[
                np.argmax(scores[order])
            ]

            assert blocks[i] < NBLOCKS

            old_outer = outer[i].copy()

            blocks[i] += 1
            total += 1

            b = blocks[i] - 1

            p[i] = P[i, b]

            new_outer = np.outer(
                p[i], p[i]
            )

            change = (
                new_outer - old_outer
            )

            outer[i] = new_outer

            candidate_V[i] = V[i, b]

            # Exact global update

            global_sum += change

            # Exact update of affected
            # spatial neighbors

            start = A.indptr[i]
            stop = A.indptr[i+1]

            neighbors = A.indices[
                start:stop
            ]

            weights = A.data[
                start:stop
            ]

            local_sum[neighbors] += (
                weights[:, None, None]
                * change[None, :, :]
            )

        assert blocks.sum() * BLOCK == N * budget

        snapshots[budget] = blocks.copy()

        print(
            f"Relation alpha={alpha:.1f}",
            f"budget={budget}",
            "widths:",
            dict(zip(
                *np.unique(
                    blocks * BLOCK,
                    return_counts=True
                )
            )),
            flush=True
        )

    return snapshots


# ==========================================
# 6. Efficient all-pair relation error
# ==========================================

def pair_brier(q, t):

    # Computes mean squared off-diagonal
    # difference between QQ^T and TT^T.
    # Does not materialize N x N matrices.

    q = np.asarray(
        q, dtype=np.float64
    )

    t = np.asarray(
        t, dtype=np.float64
    )

    n = len(q)

    assert n > 1

    q_norm = np.sum(
        (q.T @ q) ** 2
    )

    t_norm = np.sum(
        (t.T @ t) ** 2
    )

    cross = np.sum(
        (q.T @ t) ** 2
    )

    diagonal = np.sum(
        (
            (q ** 2).sum(axis=1)
            -
            (t ** 2).sum(axis=1)
        ) ** 2
    )

    error = (
        q_norm + t_norm
        - 2 * cross - diagonal
    ) / (n * (n - 1))

    return max(float(error), 0.0)


def pair_same_rate(onehot):

    counts = onehot.sum(axis=0)
    n = len(onehot)

    return (
        np.sum(counts * (counts - 1))
        / (n * (n - 1))
    )


# ==========================================
# 7. Evaluation and ARI identity audit
# ==========================================

def evaluate_relation(
    name, q, full,
    dimensions, seed,
    input_access=None,
    save=False
):

    pred = q.argmax(axis=1)

    evaluate(
        name, pred, seed
    )

    qv = q[valid_mask]
    fv = full[valid_mask]

    yt = labels[valid_mask].astype(int)

    truth = np.eye(K)[yt]

    hard = np.eye(K)[
        pred[valid_mask]
    ]

    # True biological pair relationships

    true_brier = pair_brier(
        qv, truth
    )

    # Full-model pair relationship fidelity

    pair_fidelity = pair_brier(
        qv, fv
    )

    # Exact pairwise hard disagreement

    e = pair_brier(
        hard, truth
    )

    a = pair_same_rate(truth)
    b = pair_same_rate(hard)

    denominator = (
        a + b - 2*a*b
    )

    actual_ari = adjusted_rand_score(
        yt, pred[valid_mask]
    )

    if denominator > 1e-12:

        ari_reconstructed = (
            1 - e / denominator
        )

        assert abs(
            actual_ari
            - ari_reconstructed
        ) < 1e-8

    # Local spatial relation errors

    edge_prob = np.sum(
        q[edge_i] * q[edge_j],
        axis=1
    )

    edge_full = np.sum(
        full[edge_i] * full[edge_j],
        axis=1
    )

    edge_truth = (
        labels[edge_i]
        == labels[edge_j]
    ).astype(float)

    # Node posterior fidelity

    kl = np.sum(
        full * (
            np.log(
                np.maximum(full, 1e-300)
            )
            -
            np.log(
                np.maximum(q, 1e-300)
            )
        ),
        axis=1
    )

    relation_records.append({

        "method": name,
        "seed": seed,

        "mean_dimension":
            dimensions.mean(),

        "std_dimension":
            dimensions.std(),

        "input_access":
            dimensions.mean()
            if input_access is None
            else input_access,

        "true_pair_brier":
            true_brier,

        "pair_fidelity":
            pair_fidelity,

        "local_true_brier":
            np.mean(
                (edge_prob-edge_truth)**2
            ),

        "local_fidelity":
            np.mean(
                (edge_prob-edge_full)**2
            ),

        "pair_disagreement":
            e,

        "posterior_KL":
            kl.mean(),

        "full_agreement":
            (
                pred == full.argmax(axis=1)
            ).mean()
    })

    if save:

        np.savez_compressed(
            OUT / f"{name}_{seed}_relation.npz",
            barcode=barcodes,
            posterior=q,
            dimension=dimensions,
            cluster=pred
        )

        for d, count in zip(
            *np.unique(
                dimensions,
                return_counts=True
            )
        ):

            width_audit.append({
                "method": name,
                "seed": seed,
                "dimension": int(d),
                "spots": int(count),
                "fraction": count / N
            })


def evaluate_blocks(
    name, blocks, P,
    seed, save=False
):

    q = P[
        np.arange(N),
        blocks - 1
    ]

    evaluate_relation(
        name,
        q,
        P[:, -1],
        blocks * BLOCK,
        seed,
        save=save
    )


# ==========================================
# 8. Exact sufficient discriminant subspace
# ==========================================

def sufficient_projection(W, means, pi):

    differences = (
        means[:-1]
        - means[-1]
    )

    _, singular, Vt = np.linalg.svd(
        differences,
        full_matrices=False
    )

    tolerance = (
        max(differences.shape)
        * np.finfo(np.float64).eps
        * singular[0]
    )

    rank = int(
        np.sum(singular > tolerance)
    )

    assert rank <= K - 1

    Q = Vt[:rank].T

    projected = W @ Q
    projected_means = means @ Q

    delta = (
        projected[:, None, :]
        -
        projected_means[None, :, :]
    )

    logits = (
        -0.5 * (delta ** 2).sum(axis=2)
        + np.log(pi)[None, :]
    )

    posterior = softmax(
        logits, axis=1
    )

    return posterior, rank


# ==========================================
# 9. Main experiment
# ==========================================


# ==========================================
# E17: Joint relational dimension allocation
# ==========================================

from numpy.polynomial.hermite import hermgauss

BLOCK = 1
NBLOCKS = DIM
BUDGETS = [2, 3, 4, 6, 8]

QUADRATURE = 64
SHUFFLES = 10

joint_records = []

# Use ALL graph edges for allocation.
# No pathology labels enter the router.

graph = A.tocoo()

mask = graph.row < graph.col

pair_i = graph.row[mask]
pair_j = graph.col[mask]
pair_w = graph.data[mask]

assert len(pair_i) > 0

print("\n===== E17 JOINT ALLOCATION =====")
print("Dimensions:", DIM)
print("Block size:", BLOCK)
print("Budgets:", BUDGETS)
print("Candidate pairs:", len(pair_i))
print("Quadrature order:", QUADRATURE)


# ==========================================
# 1. Deterministic information integration
# ==========================================

def quadrature_gains(P, means):

    nodes, weights = hermgauss(
        QUADRATURE
    )

    nodes = np.sqrt(2.0) * nodes
    weights /= np.sqrt(np.pi)

    V = np.zeros(
        (N, DIM, K, K),
        dtype=np.float64
    )

    MI = np.zeros(
        (N, DIM),
        dtype=np.float64
    )

    max_drift = 0.0

    for b in range(DIM - 1):

        mu = means[:, b + 1]

        # Conditional Gaussian observations
        # K generating classes x Q nodes

        observations = (
            mu[:, None] +
            nodes[None, :]
        )

        ll = -0.5 * (
            observations[:, :, None]
            - mu[None, None, :]
        ) ** 2

        for start in range(0, N, 128):

            stop = min(start + 128, N)

            p = P[start:stop, b]

            logits = (
                ll[None, :, :, :]
                +
                np.log(
                    np.maximum(p, 1e-300)
                )[:, None, None, :]
            )

            norm = logsumexp(
                logits,
                axis=-1,
                keepdims=True
            )

            posterior = np.exp(
                logits - norm
            )

            delta = (
                posterior
                - p[:, None, None, :]
            )

            # Numerical posterior martingale audit

            expected = np.einsum(
                "nasc,na,s->nc",
                posterior,
                p,
                weights,
                optimize=True
            )

            drift = np.max(
                np.abs(expected - p)
            )

            max_drift = max(
                max_drift, float(drift)
            )

            # Posterior variation covariance

            cov = np.einsum(
                "nasc,nasd,na,s->ncd",
                delta,
                delta,
                p,
                weights,
                optimize=True
            )

            V[start:stop, b] = cov

            # Conditional mutual information

            kl = (
                posterior
                * (ll[None, :, :, :] - norm)
            ).sum(axis=-1)

            gain = np.einsum(
                "nas,na,s->n",
                kl,
                p,
                weights,
                optimize=True
            )

            MI[start:stop, b] = (
                np.maximum(gain, 0)
            )

        print(
            f"Integrated dimension "
            f"{b+1} -> {b+2}",
            flush=True
        )

    assert np.isfinite(V).all()
    assert np.isfinite(MI).all()

    print(
        "Quadrature martingale error:",
        max_drift,
        flush=True
    )

    return V, MI, max_drift


# ==========================================
# 2. Joint acquisition
# ==========================================

def allocate_joint(
    P, V, seed,
    allow_joint=True
):

    blocks = np.ones(
        N, dtype=np.int64
    )

    rng = np.random.default_rng(seed)

    order = rng.permutation(N)

    p = P[:, 0].copy()

    outer = np.einsum(
        "ni,nj->nij", p, p
    )

    local_sum = (
        A @ outer.reshape(N, K*K)
    ).reshape(N, K, K)

    candidate_V = V[:, 0].copy()

    total = N

    snapshots = {}

    pair_steps = 0
    single_steps = 0

    synergy_total = 0.0
    predicted_total = 0.0

    def reveal(i):

        nonlocal total

        assert blocks[i] < DIM

        old_outer = outer[i].copy()

        blocks[i] += 1
        total += 1

        b = blocks[i] - 1

        p[i] = P[i, b]

        new_outer = np.outer(
            p[i], p[i]
        )

        change = (
            new_outer - old_outer
        )

        outer[i] = new_outer

        candidate_V[i] = V[i, b]

        start = A.indptr[i]
        stop = A.indptr[i+1]

        neighbors = A.indices[
            start:stop
        ]

        w = A.data[start:stop]

        local_sum[neighbors] += (
            w[:, None, None]
            * change[None, :, :]
        )

    for budget in BUDGETS:

        target = N * budget

        while total < target:

            # Single-node relationship gain

            gain = np.einsum(
                "nij,nij->n",
                candidate_V,
                local_sum
            )

            gain = np.maximum(
                gain, 0.0
            )

            gain[blocks == DIM] = -np.inf

            best = order[
                np.argmax(gain[order])
            ]

            best_single = gain[best]

            chosen_pair = None

            # ----------------------------------
            # Joint gain on every spatial edge
            # ----------------------------------

            if allow_joint and target-total >= 2:

                synergy = pair_w * np.einsum(
                    "nij,nij->n",
                    candidate_V[pair_i],
                    candidate_V[pair_j]
                )

                synergy = np.maximum(
                    synergy, 0.0
                )

                joint_gain = (
                    gain[pair_i]
                    + gain[pair_j]
                    + synergy
                )

                # Each pair costs two dimensions.
                # Compare gain per unit capacity.

                joint_per_dim = (
                    joint_gain / 2.0
                )

                j = np.argmax(
                    joint_per_dim
                )

                if joint_per_dim[j] > (
                    best_single + 1e-15
                ):

                    chosen_pair = (
                        pair_i[j],
                        pair_j[j]
                    )

                    synergy_total += (
                        synergy[j]
                    )

                    predicted_total += (
                        joint_gain[j]
                    )

            # ----------------------------------
            # Reveal observations only AFTER
            # the acquisition decision.
            # ----------------------------------

            if chosen_pair is not None:

                i, j = chosen_pair

                reveal(i)
                reveal(j)

                pair_steps += 1

            else:

                predicted_total += (
                    best_single
                )

                reveal(best)

                single_steps += 1

        assert total == target
        assert blocks.sum() == target

        snapshots[budget] = (
            blocks.copy()
        )

        name = (
            "RelationJoint"
            if allow_joint
            else "RelationSingle"
        )

        acquired = total - N

        pair_fraction = (
            2 * pair_steps
            / max(acquired, 1)
        )

        joint_records.append({

            "method": name,

            "seed": seed,

            "budget": budget,

            "pair_steps": pair_steps,

            "single_steps": single_steps,

            "pair_dimension_fraction":
                pair_fraction,

            "expected_synergy":
                synergy_total,

            "synergy_fraction":
                synergy_total /
                max(predicted_total, 1e-30),

            "dimension_std":
                blocks.std()
        })

        print(
            name,
            "budget:", budget,
            "pairs:", pair_steps,
            "pair fraction:",
            round(pair_fraction, 4),
            "synergy:",
            round(synergy_total, 6),
            flush=True
        )

    return snapshots


# ==========================================
# 3. Main experiment
# ==========================================


# ==========================================
# E18: Coordinate ordering and lookahead
# ==========================================

from scipy.stats import qmc, norm

HORIZONS = [1, 2, 4]
QMC_POWER = 7
BUDGETS = [2, 3, 4, 6, 8]
SHUFFLES = 10

lookahead_records = []
ordering_records = []


# ==========================================
# 1. Task-dependent coordinate ordering
# ==========================================

def discriminant_order(means, pi):

    center = pi @ means

    strength = np.sum(
        pi[:, None] *
        (means - center[None, :])**2,
        axis=0
    )

    order = np.argsort(
        -strength,
        kind="stable"
    )

    return order, strength


# ==========================================
# 2. Multi-coordinate information gain
# ==========================================

def lookahead_gains(P, means, MI, seed):

    scores = {
        1: MI.copy()
    }

    scores[1][:, -1] = -np.inf

    for h in HORIZONS[1:]:

        table = np.full(
            (N, DIM),
            -np.inf,
            dtype=np.float64
        )

        sampler = qmc.Sobol(
            d=h,
            scramble=True,
            seed=seed + h
        )

        u = sampler.random_base2(
            m=QMC_POWER
        )

        eps = norm.ppf(
            np.clip(
                u, 1e-12, 1-1e-12
            )
        )

        max_drift = 0.0
        max_overshoot = 0.0

        for b in range(DIM-h):

            # b is the last observed coordinate.
            # Future coordinates are not revealed.

            mu = means[
                :, b+1:b+1+h
            ]

            # Generate synthetic future observations.

            obs = (
                mu[:, None, :]
                +
                eps[None, :, :]
            )

            delta = (
                obs[:, :, None, :]
                -
                mu[None, None, :, :]
            )

            ll = -0.5 * (
                delta**2
            ).sum(axis=-1)

            for start in range(0, N, 128):

                stop = min(
                    start+128, N
                )

                p = P[start:stop, b]

                logits = (
                    ll[None, :, :, :]
                    +
                    np.log(
                        np.maximum(p, 1e-300)
                    )[:, None, None, :]
                )

                normalizer = logsumexp(
                    logits,
                    axis=-1,
                    keepdims=True
                )

                post = np.exp(
                    logits-normalizer
                )

                kl = (
                    post * (
                        ll[None, :, :, :]
                        - normalizer
                    )
                ).sum(axis=-1)

                # Expected KL of new posterior
                # relative to current posterior.

                gain = (
                    p * kl.mean(axis=2)
                ).sum(axis=1)

                expected = np.einsum(
                    "nasc,na->nc",
                    post, p
                ) / len(eps)

                drift = np.max(
                    np.abs(expected-p)
                )

                max_drift = max(
                    max_drift,
                    float(drift)
                )

                upper = entropy(p)

                overshoot = np.max(
                    gain-upper
                )

                max_overshoot = max(
                    max_overshoot,
                    float(overshoot)
                )

                gain = np.clip(
                    gain, 0.0, upper
                )

                table[start:stop, b] = (
                    gain / h
                )

        scores[h] = table

        print(
            f"Lookahead h={h}",
            f"martingale_error={max_drift:.6f}",
            f"MI_overshoot={max_overshoot:.6f}",
            flush=True
        )

        assert max_drift < 0.03, (
            "Increase QMC_POWER",
            h, max_drift
        )

    return scores


# ==========================================
# 3. Exact-budget lookahead acquisition
# ==========================================

def allocate_lookahead(
    tables, seed, ordering
):

    dims = np.ones(
        N, dtype=int
    )

    rng = np.random.default_rng(seed)

    order = rng.permutation(N)

    total = N
    snapshots = {}

    counts = {
        h: 0 for h in HORIZONS
    }

    for budget in BUDGETS:

        target = N * budget

        while total < target:

            remaining = target-total

            best_score = -np.inf
            best_i = None
            best_h = None

            for h, table in tables.items():

                if h > remaining:
                    continue

                score = table[
                    np.arange(N),
                    dims-1
                ].copy()

                score[
                    dims+h > DIM
                ] = -np.inf

                i = order[
                    np.argmax(score[order])
                ]

                if score[i] > best_score:

                    best_score = score[i]
                    best_i = i
                    best_h = h

            assert best_i is not None
            assert best_h is not None

            # Reveal only the selected block.

            dims[best_i] += best_h
            total += best_h

            counts[best_h] += 1

        assert dims.sum() == target

        snapshots[budget] = dims.copy()

        for h, count in counts.items():

            lookahead_records.append({
                "seed": seed,
                "ordering": ordering,
                "budget": budget,
                "horizon": h,
                "acquisitions": count,
                "dimension_fraction":
                    h*count/max(total-N, 1)
            })

        print(
            ordering,
            "budget:", budget,
            "acquisitions:", counts,
            "width std:",
            round(dims.std(), 4),
            flush=True
        )

    return snapshots


# ==========================================
# 4. Main experiment
# ==========================================

for seed in SEEDS:

    print(
        "\n===== SEED", seed, "=====",
        flush=True
    )

    zr = project(RNA, seed)

    context = fuse(
        project(H[:, 2], seed),
        project(extra[:, 0], seed),
        project(extra[:, 1], seed)
    )

    base = fuse(
        context, 0.25*zr
    )

    z, model, W, means = (
        fit_probability_model(
            base, seed
        )
    )

    pi = model.weights_

    reference = prefix_posteriors(
        W, means, pi
    )[:, -1]

    assert np.max(
        np.abs(
            reference-model.predict_proba(z)
        )
    ) < 1e-5

    ranking, strength = (
        discriminant_order(means, pi)
    )

    for j in range(DIM):

        ordering_records.append({
            "seed": seed,
            "original_coordinate": int(j+1),
            "discriminant_strength":
                float(strength[j]),
            "new_rank":
                int(
                    np.flatnonzero(ranking==j)[0]+1
                )
        })

    print(
        "Task-ranked coordinates:",
        ranking+1
    )

    print(
        "Discriminant strength:",
        np.round(strength[ranking], 4)
    )

    orderings = {

        "Original":
            np.arange(DIM),

        "TaskRank":
            ranking
    }

    for name, order in orderings.items():

        print(
            "\n===== ORDERING",
            name,
            "=====",
            flush=True
        )

        w = W[:, order]

        mu = means[:, order]

        P = prefix_posteriors(
            w, mu, pi
        )

        assert np.max(
            np.abs(P[:, -1]-reference)
        ) < 1e-8

        # Deterministic single-coordinate MI.

        V, MI, drift = quadrature_gains(
            P, mu
        )

        assert drift < 0.01

        tables = lookahead_gains(
            P, mu, MI, seed
        )

        routes = {

            "Entropy":
                allocate_independent(
                    entropy(P), seed
                ),

            "Information":
                allocate_independent(
                    MI, seed
                ),

            "Lookahead":
                allocate_lookahead(
                    tables, seed, name
                )
        }

        rng = np.random.default_rng(
            seed+4000
        )

        for budget in BUDGETS:

            evaluate_blocks(
                f"{name}_Fixed{budget}",
                np.full(N, budget),
                P, seed, save=True
            )

            for route, snapshots in routes.items():

                dims = snapshots[budget]

                assert dims.sum() == N*budget

                evaluate_blocks(
                    f"{name}_{route}{budget}",
                    dims,
                    P, seed, save=True
                )

                if route in [
                    "Entropy", "Lookahead"
                ]:

                    for rep in range(SHUFFLES):

                        shuffled = rng.permutation(
                            dims
                        )

                        evaluate_blocks(
                            f"{name}_Shuffle_{route}"
                            f"{budget}_r{rep:02d}",
                            shuffled,
                            P, seed
                        )

        np.savez_compressed(
            OUT / f"{name}_{seed}_model.npz",
            barcode=barcodes,
            order=order,
            means=mu,
            weights=pi,
            prefix_posteriors=P,
            strength=strength,
            gain_h1=tables[1],
            gain_h2=tables[2],
            gain_h4=tables[4]
        )

    evaluate_relation(
        "Full32",
        reference,
        reference,
        np.full(N, DIM),
        seed,
        save=True
    )

    pd.DataFrame(records).to_csv(
        OUT / "metrics.csv",
        index=False
    )


# ==========================================
# 5. Summary
# ==========================================

df = pd.DataFrame(records)

audit = pd.DataFrame(
    relation_records
)

df.to_csv(
    OUT / "metrics.csv",
    index=False
)

audit.to_csv(
    OUT / "relation_metrics.csv",
    index=False
)

pd.DataFrame(
    ordering_records
).to_csv(
    OUT / "coordinate_ordering.csv",
    index=False
)

look = pd.DataFrame(
    lookahead_records
)

look.to_csv(
    OUT / "lookahead_audit.csv",
    index=False
)

pd.DataFrame(width_audit).to_csv(
    OUT / "width_distribution.csv",
    index=False
)

df["group"] = df.method.str.replace(
    r"_r\d+$", "", regex=True
)

audit["group"] = audit.method.str.replace(
    r"_r\d+$", "", regex=True
)

seed_summary = df.groupby(
    ["group", "seed"]
)[[
    "ARI", "NMI",
    "interface_accuracy",
    "interior_accuracy"
]].mean().reset_index()

summary = seed_summary.groupby(
    "group"
).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean"),
    interface=("interface_accuracy", "mean"),
    interior=("interior_accuracy", "mean")
)

cols = [
    "mean_dimension",
    "std_dimension",
    "true_pair_brier",
    "pair_fidelity",
    "local_fidelity",
    "posterior_KL",
    "full_agreement"
]

summary = summary.join(
    audit.groupby(
        ["group", "seed"]
    )[cols].mean().groupby(
        "group"
    ).mean()
)

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E18 OVERALL =====")

print(
    summary.sort_values(
        "ARI",
        ascending=False
    ).round(6).to_string()
)

print("\n===== E18 MATCHED BUDGET =====")

for budget in BUDGETS:

    names = [
        f"{o}_{m}{budget}"
        for o in ["Original", "TaskRank"]
        for m in [
            "Fixed",
            "Entropy",
            "Information",
            "Lookahead",
            "Shuffle_Entropy",
            "Shuffle_Lookahead"
        ]
    ]

    print("\nBudget:", budget)

    print(
        summary.loc[names, [
            "ARI",
            "NMI",
            "pair_fidelity",
            "full_agreement"
        ]].round(6).to_string()
    )

print("\n===== E18 HORIZON AUDIT =====")

print(
    look.groupby(
        ["ordering", "budget", "horizon"]
    )[
        "dimension_fraction"
    ].mean().round(6).to_string()
)

print("\nFinished:", OUT)

