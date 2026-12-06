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

OUT = Path("results/E16_complementary") / (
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
# E16: Complementary spectral evidence
# ==========================================

from sklearn.metrics import adjusted_rand_score

# Verify graph node order using the companion
# E14 feature artifact.

with np.load(
    SOURCE / "uploaded_pca512.npz",
    allow_pickle=False
) as f:

    assert np.array_equal(
        f["barcode"].astype(str),
        np.asarray(barcodes).astype(str)
    ), "E14 graph node order mismatch"

print("Graph node alignment: PASS")

complementarity_records = []


def audit_complementarity(
    name, anchor, candidate, seed
):

    a = matched_correctness(anchor)
    b = matched_correctness(candidate)

    complementarity_records.append({

        "seed": seed,

        "method": name,

        "both_correct":
            (a & b).mean(),

        "HE_only_correct":
            (a & ~b).mean(),

        "RNA_only_correct":
            (~a & b).mean(),

        "both_wrong":
            (~a & ~b).mean(),

        "union_accuracy":
            (a | b).mean()
    })


# Remove the linear component associated
# with a spatial spectral basis.
# Diagnostic only: not a causal separation.

def spatial_residual(R, S):

    design = np.column_stack([
        np.ones(len(S)),
        S
    ])

    coefficient = np.linalg.lstsq(
        design,
        R,
        rcond=1e-6
    )[0]

    residual = R - design @ coefficient

    residual /= max(
        np.sqrt(
            np.mean(
                np.sum(residual**2, axis=1)
            )
        ),
        1e-8
    )

    return residual.astype(np.float32)


with threadpool_limits(limits=4):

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

        base = fuse(
            context, 0.25 * zr
        )

        NB = load_features(
            "NB64_multiscale",
            seed
        )

        pred_he = evaluate_gmm(
            "HE_context",
            context,
            seed
        )

        evaluate_gmm(
            "E09_baseline",
            base,
            seed
        )

        # ----------------------------------
        # 1. Exact E15 reference models
        # ----------------------------------

        V4, _, pv = spectral_eval(
            "HVG_dual_only",
            Ahvg, seed, dim=4
        )

        B4, _, pb = spectral_eval(
            "NB_dual_only",
            Anb, seed, dim=4
        )

        G4, _, pg = spectral_eval(
            "scGPT_dual_only",
            Ar, seed, dim=4
        )

        S4, _, ps = spectral_eval(
            "Spatial_only",
            As, seed, dim=4
        )

        for name, pred in [
            ("HVG", pv),
            ("NB", pb),
            ("scGPT", pg),
            ("Spatial", ps)
        ]:

            audit_complementarity(
                name,
                pred_he,
                pred,
                seed
            )

        evaluate_gmm(
            "HE_HVGSpectral",
            fuse(context, 0.50 * V4),
            seed
        )

        evaluate_gmm(
            "HE_NBSpectral",
            fuse(context, 0.50 * B4),
            seed
        )

        evaluate_gmm(
            "HE_scGPTSpectral",
            fuse(context, 0.50 * G4),
            seed
        )

        evaluate_gmm(
            "HE_NB_scGPTSpectral",
            fuse(
                context,
                0.25 * NB,
                0.50 * G4
            ),
            seed
        )

        # ----------------------------------
        # 2. Expression-only controls
        # ----------------------------------

        Ve, _ = spectral_embedding(
            Ae, 4, seed
        )

        Be, _ = spectral_embedding(
            An, 4, seed
        )

        Ge, _ = spectral_embedding(
            Ag, 4, seed
        )

        for name, Z in [
            ("HVG_expression", Ve),
            ("NB_expression", Be),
            ("scGPT_expression", Ge),
            ("Spatial", S4)
        ]:

            evaluate_gmm(
                "HE_" + name,
                fuse(context, 0.50 * Z),
                seed
            )

        # ----------------------------------
        # 3. Spectral dimensionality
        # ----------------------------------

        for dim in [4, 8, 16]:

            V, _ = spectral_embedding(
                Ahvg, dim, seed
            )

            B, _ = spectral_embedding(
                Anb, dim, seed
            )

            for weight in [0.25, 0.50, 0.75]:

                tag = int(weight * 100)

                evaluate_gmm(
                    f"HE_HVG{dim}_{tag}",
                    fuse(context, weight * V),
                    seed
                )

                evaluate_gmm(
                    f"HE_NBspec{dim}_{tag}",
                    fuse(context, weight * B),
                    seed
                )

        # ----------------------------------
        # 4. Complementary RNA branches
        # Keep total squared block weights
        # fixed relative to one RNA branch.
        # ----------------------------------

        w = 0.50 / np.sqrt(2)

        combinations = {

            "HE_HVG_NBspec":
                fuse(
                    context,
                    w * V4,
                    w * B4
                ),

            "HE_HVG_scGPT":
                fuse(
                    context,
                    w * V4,
                    w * G4
                ),

            "HE_NBspec_scGPT":
                fuse(
                    context,
                    w * B4,
                    w * G4
                ),

            "HE_HVG_NBmulti":
                fuse(
                    context,
                    w * V4,
                    w * NB
                ),

            "E09_HVG":
                fuse(
                    base,
                    0.50 * V4
                )
        }

        for name, Z in combinations.items():

            evaluate_gmm(
                name, Z, seed
            )

        # ----------------------------------
        # 5. Spatial residual diagnostics
        # ----------------------------------

        Vres = spatial_residual(
            V4, S4
        )

        Bres = spatial_residual(
            B4, S4
        )

        Gres = spatial_residual(
            G4, S4
        )

        for name, Z in [
            ("HVG", Vres),
            ("NB", Bres),
            ("scGPT", Gres)
        ]:

            evaluate_gmm(
                f"HE_{name}_residual",
                fuse(context, 0.50 * Z),
                seed
            )

        # ----------------------------------
        # 6. Matched shuffled controls
        # ----------------------------------

        rng = np.random.default_rng(
            seed + 1000
        )

        for rep in range(3):

            order = rng.permutation(N)

            for name, Z in [
                ("HVG", V4),
                ("NB", B4),
                ("scGPT", G4)
            ]:

                evaluate_gmm(
                    f"HE_{name}_shuffle_r{rep}",
                    fuse(
                        context,
                        0.50 * Z[order]
                    ),
                    seed
                )

        pd.DataFrame(records).to_csv(
            OUT / "metrics.csv",
            index=False
        )


# ==========================================
# Final results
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
    complementarity_records
)

audit.to_csv(
    OUT / "complementarity.csv",
    index=False
)

df["group"] = df.method.str.replace(
    r"_r\d+$", "", regex=True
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
    interface=("interface_accuracy", "mean"),
    interior=("interior_accuracy", "mean")
).sort_values(
    "ARI", ascending=False
)

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E16 COMPLEMENTARITY =====")

print(
    audit.drop(columns="seed")
    .groupby("method")
    .mean()
    .round(4)
    .to_string()
)

print("\n===== E16 SPECTRAL EVIDENCE =====")

print(
    summary.round(4).to_string()
)

print("\nFinished:", OUT)

