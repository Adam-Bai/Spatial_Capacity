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

OUT = Path("results/E17_strong_controls") / (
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

for seed in SEEDS:

    print(
        "\n===== SEED", seed, "=====",
        flush=True
    )

    zr = project(RNA, seed)

    h200 = project(H[:, 2], seed)
    h400 = project(extra[:, 0], seed)
    h800 = project(extra[:, 1], seed)

    context = fuse(
        h200, h400, h800
    )

    path = Path(
        "results/E15_spectral_fusion/"
        "M2_20261126_120121"
    ) / f"HE_HVGSpectral_{seed}_features.npz"

    with np.load(path, allow_pickle=False) as f:

        ids = f["barcode"].astype(str)

        assert len(ids) == N
        assert len(set(ids)) == N

        order = pd.Index(ids).get_indexer(
            np.asarray(barcodes).astype(str)
        )

        assert (order >= 0).all()

        base = f["embedding"][order]

    assert np.isfinite(base).all()

    print("New spectral representation:", base.shape)


    z, model, W, means = (
        fit_probability_model(
            base, seed
        )
    )

    P = prefix_posteriors(
        W, means, model.weights_
    )

    # Exact mathematical consistency:
    # complete prefix posterior should
    # reproduce original fitted GMM.

    original = model.predict_proba(z)

    error = np.max(
        np.abs(P[:, -1] - original)
    )

    print(
        "Full posterior reconstruction error:",
        error
    )

    assert error < 1e-5, error

    evaluate_allocation(
        "Full32",
        np.full(N, NBLOCKS),
        P,
        seed,
        DIM
    )


    # ======================================
    # E17-A: exact sufficient subspace
    # ======================================

    contrasts = means[1:] - means[0]

    _, singular, vt = np.linalg.svd(
        contrasts,
        full_matrices=False
    )

    rank = int(
        (singular > singular[0] * 1e-10).sum()
    )

    basis = vt[:rank].T

    z_sufficient = W @ basis
    mu_sufficient = means @ basis

    logits = (
        z_sufficient @ mu_sufficient.T
        - 0.5 * (
            mu_sufficient ** 2
        ).sum(axis=1)[None, :]
        + np.log(model.weights_)[None, :]
    )

    q_sufficient = softmax(
        logits, axis=1
    )

    sufficient_error = np.max(
        np.abs(q_sufficient - original)
    )

    print(
        "Sufficient dimension:", rank,
        "Posterior error:", sufficient_error,
        flush=True
    )

    assert sufficient_error < 1e-5

    evaluate(
        "GlobalSufficientProjection",
        q_sufficient.argmax(axis=1),
        seed
    )

    allocation_records.append({
        "method": "GlobalSufficientProjection",
        "seed": seed,
        "budget": rank,
        "mean_dimension": float(rank),
        "std_dimension": 0.0,
        "mean_entropy":
            entropy(q_sufficient).mean(),
        "full_posterior_KL": (
            original * (
                np.log(original.clip(1e-300))
                - np.log(q_sufficient.clip(1e-300))
            )
        ).sum(axis=1).mean(),
        "full_agreement": (
            q_sufficient.argmax(axis=1)
            == original.argmax(axis=1)
        ).mean()
    })

    # ======================================
    # E17-B: greedy Fisher coordinate order
    # ======================================

    covariance = model.covariances_
    pi = model.weights_

    centered_means = (
        model.means_
        - pi @ model.means_
    )

    chosen = []
    remaining = list(range(DIM))

    fisher_gains = []

    while remaining:

        scores = []

        for j in remaining:

            if chosen:

                C = covariance[
                    np.ix_(chosen, chosen)
                ]

                cross = covariance[chosen, j]

                coef = np.linalg.solve(
                    C, cross
                )

                residual = (
                    centered_means[:, j]
                    - centered_means[:, chosen]
                    @ coef
                )

                variance = (
                    covariance[j, j]
                    - cross @ coef
                )

            else:

                residual = centered_means[:, j]
                variance = covariance[j, j]

            score = (
                np.sum(pi * residual ** 2)
                / max(variance, 1e-12)
            )

            scores.append(score)

        best = int(np.argmax(scores))

        chosen.append(
            remaining.pop(best)
        )

        fisher_gains.append(
            float(scores[best])
        )

    chosen = np.asarray(chosen)

    # Reorder the ORIGINAL coordinates,
    # then perform a new Cholesky factorization.

    L_rank = np.linalg.cholesky(
        covariance[np.ix_(chosen, chosen)]
    )

    W_rank = solve_triangular(
        L_rank,
        z[:, chosen].T,
        lower=True
    ).T

    means_rank = solve_triangular(
        L_rank,
        model.means_[:, chosen].T,
        lower=True
    ).T

    P_rank = prefix_posteriors(
        W_rank,
        means_rank,
        pi
    )

    assert np.max(
        np.abs(P_rank[:, -1] - original)
    ) < 1e-5

    print("Fisher coordinate order:", chosen)

    predictive_rank = make_predictive_samples(
        means_rank,
        seed + 500
    )

    adaptive_rank = allocate(
        P_rank,
        predictive_rank,
        "information"
    )

    rng_rank = np.random.default_rng(
        seed + 3000
    )

    for budget in BUDGETS:

        fixed_rank = np.full(
            N,
            budget // BLOCK
        )

        evaluate_allocation(
            f"FisherFixed{budget}",
            fixed_rank,
            P_rank,
            seed,
            budget
        )

        evaluate_allocation(
            f"FisherInformation{budget}",
            adaptive_rank[budget],
            P_rank,
            seed,
            budget
        )

        for rep in range(SHUFFLES):

            shuffled_rank = rng_rank.permutation(
                adaptive_rank[budget]
            )

            evaluate_allocation(
                f"FisherShuffle{budget}_r{rep:02d}",
                shuffled_rank,
                P_rank,
                seed,
                budget
            )

    np.savez_compressed(
        OUT / f"fisher_audit_{seed}.npz",
        coordinate_order=chosen,
        marginal_gains=fisher_gains,
        sufficient_basis=basis,
        sufficient_dimension=rank,
        sufficient_posterior=q_sufficient
    )


    predictive = make_predictive_samples(
        means, seed + 500
    )

    info = allocate(
        P,
        predictive,
        "information"
    )

    ent = allocate(
        P,
        predictive,
        "entropy"
    )

    rng = np.random.default_rng(
        seed + 1000
    )

    for budget in BUDGETS:

        # Same average dimensional budget

        fixed = np.full(
            N,
            budget // BLOCK
        )

        evaluate_allocation(
            f"Fixed{budget}",
            fixed,
            P,
            seed,
            budget
        )

        evaluate_allocation(
            f"Information{budget}",
            info[budget],
            P,
            seed,
            budget
        )

        evaluate_allocation(
            f"Entropy{budget}",
            ent[budget],
            P,
            seed,
            budget
        )

        # Shuffle learned allocation while
        # preserving exactly the histogram
        # and average dimensional budget.

        for rep in range(SHUFFLES):

            shuffled = rng.permutation(
                info[budget]
            )

            evaluate_allocation(
                f"Shuffle{budget}_r{rep:02d}",
                shuffled,
                P,
                seed,
                budget
            )

    np.savez_compressed(
        OUT / f"probability_model_{seed}.npz",
        barcode=barcodes,
        prefix_posteriors=P,
        means=means,
        weights=model.weights_
    )


# ==========================================
# 9. Summary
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

audit = pd.DataFrame(
    allocation_records
)

audit.to_csv(
    OUT / "allocation_audit.csv",
    index=False
)

pd.DataFrame(width_records).to_csv(
    OUT / "width_distribution.csv",
    index=False
)

# Average shuffle repetitions within
# each seed before computing seed-level SD.

df["group"] = df.method.str.replace(
    r"_r\d+$", "", regex=True
)

audit["group"] = audit.method.str.replace(
    r"_r\d+$", "", regex=True
)

seed_metrics = df.groupby(
    ["group", "seed"]
)[
    [
        "ARI",
        "NMI",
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
    interface=("interface_accuracy", "mean"),
    interior=("interior_accuracy", "mean")
)

audit_summary = audit.groupby(
    "group"
)[
    [
        "mean_dimension",
        "std_dimension",
        "mean_entropy",
        "full_posterior_KL",
        "full_agreement"
    ]
].mean()

summary = summary.join(
    audit_summary
).sort_values(
    "ARI", ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E12 INFORMATION ALLOCATION =====")

print(
    summary.round(4).to_string()
)

print("\nFinished:", OUT)

