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

OUT = Path("results/E09_mixture") / (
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


from sklearn.mixture import GaussianMixture
from scipy.special import softmax, logsumexp

# ======================================
# 1. Spatial posterior refinement
# ======================================

def refine_posterior(prob, A, beta=1.0):

    A = A.maximum(A.T).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    A = A / max(
        np.median(degree[degree > 0]), 1e-8
    )

    unary = np.log(
        np.maximum(prob, 1e-10)
    )

    q = prob.copy()

    for _ in range(30):

        q_new = softmax(
            unary + beta * (A @ q),
            axis=1
        )

        q = 0.5 * q + 0.5 * q_new

    return q


# ======================================
# 2. Robust Student-t mixture
# ======================================

def student_mixture(z, seed, nu=5.0):

    n, d = z.shape

    km = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit(z)

    q = np.eye(K)[km.labels_]

    global_var = np.maximum(
        z.var(axis=0), 1e-4
    )

    means = km.cluster_centers_.copy()

    variances = np.tile(
        global_var, (K, 1)
    )

    pi = q.mean(axis=0)

    latent_weight = np.ones((n, K))

    for iteration in range(100):

        # Regularized M-step
        nk = q.sum(axis=0) + 1e-8

        pi = nk / nk.sum()

        weighted = q * latent_weight

        means = (
            weighted.T @ z
        ) / weighted.sum(
            axis=0
        ).clip(1e-8)[:, None]

        delta = (
            z[:, None, :] -
            means[None, :, :]
        )

        variances = (
            weighted[:, :, None]
            * delta ** 2
        ).sum(axis=0) / nk[:, None]

        # Shrinkage for numerical stability
        variances = (
            0.9 * variances
            + 0.1 * global_var
        )

        variances = np.maximum(
            variances, 1e-4
        )

        # E-step
        distance = (
            delta ** 2 /
            variances[None, :, :]
        ).sum(axis=2)

        log_density = (
            np.log(pi.clip(1e-10))[None, :]
            - 0.5 * np.log(
                variances
            ).sum(axis=1)[None, :]
            - 0.5 * (nu + d)
            * np.log1p(distance / nu)
        )

        log_norm = logsumexp(
            log_density,
            axis=1,
            keepdims=True
        )

        q = np.exp(
            log_density - log_norm
        )

        latent_weight = (
            (nu + d) / (nu + distance)
        )

    assert np.isfinite(q).all()

    return q


# ======================================
# 3. Main experiment
# ======================================

for seed in SEEDS:

    print("\nSEED:", seed, flush=True)

    zr = project(RNA, seed)

    h55 = project(H[:, 0], seed)
    h100 = project(H[:, 1], seed)
    h200 = project(H[:, 2], seed)

    h400 = project(extra[:, 0], seed)
    h800 = project(extra[:, 1], seed)

    # Strongest E08 representation
    context = fuse(
        h200, h400, h800
    )

    # Physical graph: local morphology
    local = fuse(
        h55, h100, h200
    )

    A = spatial_graph(local)

    # Exact original KMeans reference
    km = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit(context)

    evaluate(
        "Context_KM",
        km.labels_,
        seed
    )

    # Calibrated distance-based soft assignments
    dist = km.transform(context) ** 2

    sorted_dist = np.sort(dist, axis=1)

    temperature = max(
        np.median(
            sorted_dist[:, 1]
            - sorted_dist[:, 0]
        ),
        1e-6
    )

    prob = softmax(
        -dist / temperature,
        axis=1
    )

    q = refine_posterior(
        prob, A, beta=1.0
    )

    evaluate(
        "Context_KM_spatial",
        q.argmax(axis=1),
        seed
    )

    representations = {

        "Context": context,

        # RNA serves as complementary evidence,
        # rather than an equal-weight dominant block.
        "Context_RNA_weak": fuse(
            context, 0.25 * zr
        )
    }

    for name, features in representations.items():

        Z = PCA(
            n_components=32,
            random_state=seed,
            svd_solver="randomized"
        ).fit_transform(features)

        Z = Z / max(
            np.sqrt(np.mean(Z ** 2)),
            1e-8
        )

        # GMM covariance alternatives
        for covariance in ["diag", "tied"]:

            model = GaussianMixture(
                n_components=K,
                covariance_type=covariance,
                reg_covar=1e-3,
                n_init=10,
                max_iter=300,
                random_state=seed
            ).fit(Z)

            q = model.predict_proba(Z)

            method = (
                name + "_GMM_" + covariance
            )

            evaluate(
                method,
                q.argmax(axis=1),
                seed
            )

            refined = refine_posterior(
                q, A, beta=1.0
            )

            evaluate(
                method + "_spatial",
                refined.argmax(axis=1),
                seed
            )

        # Robust heavy-tailed model
        q = student_mixture(
            Z, seed, nu=5.0
        )

        evaluate(
            name + "_StudentT",
            q.argmax(axis=1),
            seed
        )

        refined = refine_posterior(
            q, A, beta=1.0
        )

        evaluate(
            name + "_StudentT_spatial",
            refined.argmax(axis=1),
            seed
        )


# ======================================
# 4. Results
# ======================================

df = pd.DataFrame(records)

df.to_csv(
    OUT / "metrics.csv",
    index=False
)

pd.DataFrame(regional).to_csv(
    OUT / "regional_metrics.csv",
    index=False
)

summary = df.groupby("method").agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean"),
    interface=("interface_accuracy", "mean"),
    interior=("interior_accuracy", "mean")
).sort_values(
    "ARI", ascending=False
)

summary.to_csv(OUT / "summary.csv")

print("\n===== E09 PROBABILISTIC CLUSTERING =====")
print(summary.round(4).to_string())
print("\nFinished:", OUT)

