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

OUT = Path("results/E15_1_audit") / (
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


from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss
)

SEED = 42
NFOLDS = 4
BUFFER = 8 * np.sqrt(2)

labels = np.asarray(y)
valid_idx = np.flatnonzero(valid)

folds = KMeans(
    n_clusters=NFOLDS,
    n_init=30,
    random_state=SEED
).fit_predict(coords)

results = []
predictions = []

# Train-only PCA and standardization
def reduce(x, train, dim=32):

    pca = PCA(
        n_components=dim,
        svd_solver="randomized",
        random_state=SEED
    )

    pca.fit(x[train])

    z = pca.transform(x)

    scaler = StandardScaler()
    scaler.fit(z[train])

    return scaler.transform(z)


def fit_probe(z, train, test):

    model = LogisticRegression(
        C=0.1,
        max_iter=2000,
        random_state=SEED
    )

    model.fit(
        z[train], labels[train]
    )

    prob = np.full(
        (len(test), K),
        1e-8
    )

    prob[:, model.classes_] = (
        model.predict_proba(z[test])
    )

    prob /= prob.sum(
        axis=1, keepdims=True
    )

    return prob


for fold in range(NFOLDS):

    block = np.flatnonzero(
        folds == fold
    )

    test = block[valid[block]]

    candidates = valid_idx[
        folds[valid_idx] != fold
    ]

    dist, _ = cKDTree(
        coords[block]
    ).query(coords[candidates])

    train = candidates[
        dist > BUFFER
    ]

    print(
        "\nFOLD", fold,
        "train:", len(train),
        "test:", len(test),
        "train classes:",
        np.bincount(
            labels[train],
            minlength=K
        ),
        flush=True
    )

    assert len(train) > 64
    assert len(test) > 0
    assert len(np.unique(labels[train])) >= 2

    # ------------------------------
    # Training-only HVG selection
    # ------------------------------

    train_log = Xlog[train]

    mean = np.asarray(
        train_log.mean(axis=0)
    ).ravel()

    var = (
        np.asarray(
            train_log.power(2).mean(axis=0)
        ).ravel()
        - mean ** 2
    )

    genes = np.argsort(var)[-3000:]

    raw = Xlog[:, genes].toarray()

    # ------------------------------
    # Training-only NB background
    # ------------------------------

    gene_total = np.asarray(
        X[train].sum(axis=0)
    ).ravel()

    p = gene_total[genes] / max(
        gene_total.sum(), 1
    )

    mu = (
        umi[:, None] * p[None, :]
    )

    nb = (
        X[:, genes].toarray() - mu
    ) / np.sqrt(
        np.maximum(
            mu + mu ** 2 / 100,
            1e-8
        )
    )

    nb = np.clip(
        nb,
        -np.sqrt(len(train)),
        np.sqrt(len(train))
    )

    # ------------------------------
    # RNA representations
    # ------------------------------

    R = reduce(raw, train)

    B = reduce(nb, train)

    S = reduce(G, train)

    U = StandardScaler()

    depth = np.log1p(
        umi[:, None]
    )

    U.fit(depth[train])

    U = U.transform(depth)

    # ------------------------------
    # Histology representation
    # ------------------------------

    HE = np.column_stack([
        reduce(H[:, 2], train),
        reduce(extra[:, 0], train),
        reduce(extra[:, 1], train)
    ])

    # ------------------------------
    # Diagnostic comparison
    # ------------------------------

    features = {
        "Uniform": U,
        "Train_prior": U,

        "RNA_PCA_UMI":
            np.column_stack([R, U]),

        "HE_RNA_UMI":
            np.column_stack([HE, R, U]),

        "HE_scGPT_UMI":
            np.column_stack([HE, S, U]),

        "HE_RNA_all_UMI":
            np.column_stack([HE, R, B, S, U]),

        "UMI_only": U,
        "RNA_PCA": R,
        "RNA_NB": B,
        "scGPT": S,

        "RNA_NB_UMI":
            np.column_stack([B, U]),

        "RNA_all":
            np.column_stack([R, B, S]),

        "HE": HE,

        "HE_UMI":
            np.column_stack([HE, U]),

        "HE_RNA":
            np.column_stack([HE, R]),

        "HE_NB":
            np.column_stack([HE, B]),

        "HE_scGPT":
            np.column_stack([HE, S]),

        "HE_NB_UMI":
            np.column_stack([HE, B, U]),

        "HE_RNA_all":
            np.column_stack([HE, R, B, S])
    }

    for name, z in features.items():

        if name == "Uniform":

            prob = np.full(
                (len(test), K), 1.0 / K
            )

        elif name == "Train_prior":

            freq = np.bincount(
                labels[train],
                minlength=K
            ).astype(float) + 1.0

            freq /= freq.sum()

            prob = np.tile(
                freq, (len(test), 1)
            )

        else:

            prob = fit_probe(
                z, train, test
            )

        pred = prob.argmax(axis=1)

        loss = log_loss(
            labels[test],
            prob,
            labels=np.arange(K)
        )

        print(
            f"{name:18s} "
            f"ACC={accuracy_score(labels[test], pred):.4f} "
            f"NLL={loss:.4f}",
            flush=True
        )

        for j, i in enumerate(test):

            predictions.append({
                "method": name,
                "fold": fold,
                "barcode": barcodes[i],
                "label": labels[i],
                "prediction": pred[j],
                "zone": meta.zone.iloc[i],
                "supported": bool(
                    labels[i] in labels[train]
                ),
                "train_size": len(train),
                "train_class_count": int(
                    (labels[train] == labels[i]).sum()
                ),
                "nll": -np.log(
                    prob[j, labels[i]]
                )
            })


# ==================================
# Pooled out-of-fold evaluation
# ==================================

df = pd.DataFrame(predictions)

df.to_csv(
    OUT / "probe_predictions.csv",
    index=False
)

for name, g in df.groupby("method"):

    yt = g.label.to_numpy()
    yp = g.prediction.to_numpy()

    interface = g.zone.eq("interface")
    interior = g.zone.eq("interior")

    results.append({
        "method": name,

        "accuracy":
            accuracy_score(yt, yp),

        "balanced_accuracy":
            balanced_accuracy_score(yt, yp),

        "macro_F1":
            f1_score(
                yt, yp,
                average="macro"
            ),

        "ARI":
            adjusted_rand_score(yt, yp),

        "NMI":
            normalized_mutual_info_score(
                yt, yp
            ),

        "NLL":
            g.nll.mean(),

        "interface":
            (g.loc[interface, "label"] ==
             g.loc[interface, "prediction"]).mean(),

        "interior":
            (g.loc[interior, "label"] ==
             g.loc[interior, "prediction"]).mean()
    })

summary = pd.DataFrame(
    results
).set_index("method")

summary["gain_vs_HE"] = (
    summary.loc["HE", "NLL"]
    - summary["NLL"]
)

summary["gain_vs_HE_UMI"] = (
    summary.loc["HE_UMI", "NLL"]
    - summary["NLL"]
)

summary = summary.sort_values(
    "NLL"
)

summary.to_csv(
    OUT / "summary.csv"
)

print("\n===== E15 RNA INFORMATION PROBE =====")
print(summary.round(4).to_string())

print("\n===== INTERFACE INFORMATION =====")

boundary = df[
    df.zone == "interface"
].groupby(
    "method"
).nll.mean()

gain = boundary["HE"] - boundary

print(
    gain.sort_values(
        ascending=False
    ).round(4).to_string()
)

print("\nFinished:", OUT)


# ==========================================
# Additional probability and support audit
# ==========================================

print("\n===== CLASS SUPPORT AUDIT =====")

reference = df[df.method == "HE"]

support = reference.groupby(
    ["fold", "label"]
).agg(
    test_spots=("barcode", "size"),
    train_class_count=("train_class_count", "first"),
    supported=("supported", "first"),
    nll=("nll", "mean")
)

print(support.round(4).to_string())

support.to_csv(
    OUT / "class_support.csv"
)

print(
    "\nUnsupported test fraction:",
    round(
        (~reference.supported).mean(), 4
    )
)

# Separate evaluation for supported classes

rows = []

for name, g in df.groupby("method"):

    supported = g[g.supported]
    unsupported = g[~g.supported]

    rows.append({
        "method": name,
        "NLL_all": g.nll.mean(),

        "NLL_supported":
            supported.nll.mean(),

        "NLL_unsupported":
            unsupported.nll.mean(),

        "ACC_supported":
            (supported.label ==
             supported.prediction).mean(),

        "supported_spots":
            len(supported)
    })

audit = pd.DataFrame(rows).set_index(
    "method"
).sort_values("NLL_supported")

print("\n===== SUPPORTED CLASS RESULTS =====")

print(audit.round(4).to_string())

audit.to_csv(
    OUT / "supported_results.csv"
)

# ==========================================
# Matched conditional RNA information gains
# ==========================================

wide = df.pivot(
    index=[
        "fold", "barcode",
        "label", "zone", "supported"
    ],
    columns="method",
    values="nll"
).reset_index()

comparisons = [

    ("RNA_given_HE",
     "HE", "HE_RNA"),

    ("RNA_given_HE_UMI",
     "HE_UMI", "HE_RNA_UMI"),

    ("NB_given_HE_UMI",
     "HE_UMI", "HE_NB_UMI"),

    ("scGPT_given_HE_UMI",
     "HE_UMI", "HE_scGPT_UMI"),

    ("AllRNA_given_HE_UMI",
     "HE_UMI", "HE_RNA_all_UMI"),

    ("RNA_given_UMI",
     "UMI_only", "RNA_PCA_UMI")
]

gain_records = []
fold_records = []

for name, baseline, augmented in comparisons:

    gain = wide[baseline] - wide[augmented]

    supported = wide.supported

    boundary = (
        supported &
        wide.zone.eq("interface")
    )

    interior = (
        supported &
        wide.zone.eq("interior")
    )

    gain_records.append({
        "comparison": name,
        "gain_all": gain.mean(),
        "gain_supported": gain[supported].mean(),
        "gain_interface": gain[boundary].mean(),
        "gain_interior": gain[interior].mean(),

        "positive_fraction":
            (gain[supported] > 0).mean()
    })

    for fold in sorted(wide.fold.unique()):

        mask = (
            wide.fold.eq(fold) &
            supported
        )

        fold_records.append({
            "comparison": name,
            "fold": fold,
            "spots": mask.sum(),
            "gain": gain[mask].mean()
        })

gains = pd.DataFrame(gain_records)

gains = gains.set_index("comparison")

print("\n===== CONDITIONAL RNA INFORMATION =====")

print(gains.round(4).to_string())

gains.to_csv(
    OUT / "conditional_information.csv"
)

fold_gain = pd.DataFrame(fold_records)

print("\n===== FOLD STABILITY =====")

print(
    fold_gain.pivot(
        index="comparison",
        columns="fold",
        values="gain"
    ).round(4).to_string()
)

fold_gain.to_csv(
    OUT / "conditional_information_folds.csv",
    index=False
)

