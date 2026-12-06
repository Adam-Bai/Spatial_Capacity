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

OUT = Path("results/E14_count") / (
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
from scipy.spatial import cKDTree

# ==========================================
# 1. Load scGPT-spatial embeddings
# ==========================================

SOURCE_RNA = Path(
    "results/E13_scgpt/M2_20261125_211249"
)

with np.load(
    SOURCE_RNA / "rna_embeddings.npz",
    allow_pickle=False
) as data:

    G = data["embedding"]
    rna_barcodes = data["barcode"].astype(str)

assert G.shape == (N, 512)
assert np.isfinite(G).all()

assert len(set(rna_barcodes)) == N
assert set(rna_barcodes) == set(barcodes)

order = pd.Index(rna_barcodes).get_indexer(
    barcodes
)

assert (order >= 0).all()

G = G[order]

print("\n===== scGPT LOADED =====")

print("scGPT:", G.shape)
print("Barcode alignment: PASS")
print("Variance:", G.var(axis=0).mean())


# ==========================================
# 2. Spatial neighborhood matrices
# ==========================================

coords = np.column_stack([
    meta.array_col.to_numpy() / 2,
    meta.array_row.to_numpy() * np.sqrt(3) / 2
])

def neighborhood(radius):

    pairs = cKDTree(coords).query_pairs(
        r=radius,
        output_type="ndarray"
    )

    rows = np.concatenate([
        pairs[:, 0],
        pairs[:, 1]
    ])

    cols = np.concatenate([
        pairs[:, 1],
        pairs[:, 0]
    ])

    A = csr_matrix(
        (
            np.ones(len(rows)),
            (rows, cols)
        ),
        shape=(N, N)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    # Isolated spots retain their own features

    isolated = (degree == 0)

    A = A + diags(
        isolated.astype(float)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    W = diags(
        1.0 / degree
    ) @ A

    print(
        "Radius:", radius,
        "Mean neighbors:", degree.mean()
    )

    return W.tocsr()


W1 = neighborhood(1.01)
W3 = neighborhood(3.01)


# ==========================================
# 3. Multiscale RNA features
# ==========================================

def multiscale_rna(z, seed):

    local = project(
        np.asarray(W1 @ z),
        seed
    )

    context = project(
        np.asarray(W3 @ z),
        seed
    )

    gradient = project(
        z - np.asarray(W1 @ z),
        seed
    )

    multiscale = fuse(
        z,
        local,
        context,
        gradient
    )

    return {
        "self": z,
        "local": local,
        "context": context,
        "gradient": gradient,
        "multiscale": multiscale
    }


# ==========================================
# 4. Common clustering protocol
# ==========================================

def evaluate_gmm(name, features, seed):

    Z = PCA(
        n_components=32,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(features)

    Z = Z / max(
        np.sqrt(np.mean(Z ** 2)),
        1e-8
    )

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    ).fit(Z)

    pred = model.predict(Z)

    evaluate(
        name + "_GMM",
        pred,
        seed
    )


def evaluate_km(name, features, seed):

    pred = KMeans(
        n_clusters=K,
        n_init=30,
        random_state=seed
    ).fit_predict(features)

    evaluate(
        name + "_KM",
        pred,
        seed
    )


# ==========================================
# 5. Main experiment
# ==========================================


# ==========================================
# E14: Multiscale molecular count modeling
# ==========================================

THETA = 100.0
N_HVG = 3000
CHUNK = 512

X = X.tocsr().astype(np.float32)

X.sum_duplicates()
X.eliminate_zeros()

umi = np.asarray(
    X.sum(axis=1)
).ravel().astype(np.float64)

# Background expression probability
gene_total = np.asarray(
    X.sum(axis=0)
).ravel().astype(np.float64)

gene_prob = gene_total / max(
    gene_total.sum(), 1.0
)

detected = X.getnnz(axis=0)

# Gene-level filtering only.
# No spots are removed.

candidates = np.flatnonzero(
    detected >= 10
)

assert len(candidates) >= N_HVG

print("\n===== E14 COUNT MODEL =====")
print("Spots:", N)
print("Candidate genes:", len(candidates))
print("Dispersion:", THETA)

# ==========================================
# 1. Spatial count aggregation
# ==========================================

def binary_neighborhood(W):

    B = W.copy().tocsr()

    B.data[:] = 1.0

    # Include center spot

    B.setdiag(1.0)

    B.eliminate_zeros()

    return B.astype(np.float32)


B0 = diags(
    np.ones(N, dtype=np.float32)
).tocsr()

B1 = binary_neighborhood(W1)
B3 = binary_neighborhood(W3)

graphs = {
    "self": B0,
    "local": B1,
    "context": B3
}

# ==========================================
# 2. Multiscale Pearson residual
# ==========================================

def count_residual(B, ids):

    observed = (
        B @ X[:, ids]
    ).toarray().astype(np.float64)

    library = np.asarray(
        B @ umi
    ).ravel()

    squared_library = np.asarray(
        B @ (umi ** 2)
    ).ravel()

    p = gene_prob[ids]

    mu = (
        library[:, None]
        * p[None, :]
    )

    variance = (
        mu
        +
        squared_library[:, None]
        * p[None, :] ** 2
        / THETA
    )

    residual = (
        observed - mu
    ) / np.sqrt(
        np.maximum(variance, 1e-8)
    )

    # Avoid extreme low-count residuals

    cap = np.sqrt(N)

    residual = np.clip(
        residual, -cap, cap
    )

    assert np.isfinite(residual).all()

    return residual.astype(np.float32)


# ==========================================
# 3. Select informative genes
# ==========================================

scores = np.zeros(
    len(candidates), dtype=np.float64
)

for start in range(
    0, len(candidates), CHUNK
):

    ids = candidates[
        start:start + CHUNK
    ]

    residual = count_residual(
        B0, ids
    )

    scores[
        start:start + len(ids)
    ] = residual.var(axis=0)

    print(
        "Residual gene selection:",
        start + len(ids),
        "/",
        len(candidates),
        flush=True
    )

selected = candidates[
    np.argsort(scores)[-N_HVG:]
]

np.save(
    OUT / "selected_gene_indices.npy",
    selected
)

# Same genes at every spatial scale

residuals = {}

for name, B in graphs.items():

    residuals[name] = count_residual(
        B, selected
    )

    print(
        name,
        "shape:", residuals[name].shape,
        "variance:",
        residuals[name].var(axis=0).mean(),
        flush=True
    )


# ==========================================
# 4. scGPT tokenization audit
# ==========================================

token_audit = pd.read_csv(
    SOURCE_RNA / "tokenization_audit.csv"
)

token_audit["retention"] = (
    token_audit.retained_genes
    /
    token_audit.matched_detected_genes.clip(
        lower=1
    )
)

token_audit["umi_group"] = pd.qcut(
    token_audit.umi,
    4,
    duplicates="drop"
)

token_summary = token_audit.groupby(
    "umi_group",
    observed=True
).agg(
    median_umi=("umi", "median"),
    median_detected=(
        "matched_detected_genes", "median"
    ),
    median_retention=("retention", "median"),
    spots=("barcode", "size")
)

print("\n===== scGPT TOKEN AUDIT =====")

print(
    token_summary.round(4).to_string()
)

token_summary.to_csv(
    OUT / "token_audit_summary.csv"
)


# ==========================================
# 5. Main experiment
# ==========================================

depth_records = []

for seed in SEEDS:

    print(
        "\n===== SEED", seed, "=====",
        flush=True
    )

    # Historical RNA reference

    zr = project(RNA, seed)

    raw_multi = multiscale_rna(
        zr, seed
    )["multiscale"]

    zg = project(G, seed)

    # Count-based molecular features

    z0 = project(
        residuals["self"], seed
    )

    z1 = project(
        residuals["local"], seed
    )

    z3 = project(
        residuals["context"], seed
    )

    # Local molecular contrast

    zd = project(
        residuals["self"]
        - residuals["local"],
        seed
    )

    zm = fuse(
        z0, z1, z3, zd
    )

    # Strong histology reference

    h200 = project(H[:, 2], seed)
    h400 = project(extra[:, 0], seed)
    h800 = project(extra[:, 1], seed)

    context = fuse(
        h200, h400, h800
    )

    representations = {

        # Historical controls

        "RNA_PCA": zr,

        "RNA_PCA_multi": raw_multi,

        "scGPT": zg,

        "HE_context": context,

        "E09_baseline":
            fuse(context, 0.25 * zr),

        # New count models

        "NB_self": z0,

        "NB_local": z1,

        "NB_context": z3,

        "NB_multiscale": zm,

        # Multimodal fusion

        "HE_NB_self":
            fuse(context, 0.25 * z0),

        "HE_NB_context":
            fuse(context, 0.25 * z3),

        "HE_NB_multiscale":
            fuse(context, 0.25 * zm)
    }

    for name, z in representations.items():

        evaluate_km(name, z, seed)

        evaluate_gmm(name, z, seed)

        # Audit association with library size

        first_pc = PCA(
            n_components=1
        ).fit_transform(z).ravel()

        corr = np.corrcoef(
            first_pc,
            np.log1p(umi)
        )[0, 1]

        depth_records.append({
            "method": name,
            "seed": seed,
            "abs_pc1_umi_corr": abs(corr)
        })

        np.savez_compressed(
            OUT / f"{name}_{seed}_features.npz",
            embedding=z,
            barcode=barcodes
        )

    pd.DataFrame(records).to_csv(
        OUT / "metrics.csv",
        index=False
    )


# ==========================================
# 6. Results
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

depth = pd.DataFrame(depth_records)

depth.to_csv(
    OUT / "depth_audit.csv",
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

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E14 COUNT MODEL =====")

print(
    summary.round(4).to_string()
)

print("\n===== UMI ASSOCIATION =====")

print(
    depth.groupby("method")[
        "abs_pc1_umi_corr"
    ].mean().round(4).to_string()
)

print("\nFinished:", OUT)

