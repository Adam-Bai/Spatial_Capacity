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

OUT = Path("results/E11_moe") / (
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
from sklearn.linear_model import Ridge
from scipy.special import logsumexp

EXPERT_DIM = 16
MAX_ITER = 150

# ======================================
# 1. Feature preprocessing
# ======================================

def gmm_input(x, seed):

    z = PCA(
        n_components=32,
        random_state=seed,
        svd_solver="randomized"
    ).fit_transform(x)

    return z / max(
        np.sqrt(np.mean(z ** 2)), 1e-8
    )


def expert_input(x, seed):

    z = PCA(
        n_components=EXPERT_DIM,
        random_state=seed,
        svd_solver="randomized"
    ).fit_transform(x)

    z = z.astype(np.float64)
    z -= z.mean(axis=0)

    var = z.var(axis=0)

    # Regularized covariance whitening

    z /= np.sqrt(
        var + 0.1 * var.mean() + 1e-8
    )

    return z


def fit_gmm(z, seed):

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    )

    return model.fit(z)


# ======================================
# 2. Probabilistic expert mixture
# ======================================

def fit_moe(
    prior,
    experts,
    adaptive=True
):

    n, k = prior.shape
    m = len(experts)

    log_prior = np.log(
        np.maximum(prior, 1e-12)
    )

    # Initial class-specific expert means

    q = prior.copy()

    means = [
        (q.T @ x) /
        q.sum(axis=0).clip(1e-8)[:, None]
        for x in experts
    ]

    gamma = np.full(
        m, 0.25 if adaptive else 1.0
    )

    # Beta(3,7) prior on expert activation

    a = 3.0
    b = 7.0

    history = []

    def expectation():

        log_joint = log_prior.copy()

        reliability = []

        for j, x in enumerate(experts):

            mu = means[j]

            # Gaussian log density ratio
            # log p_k(x) / p_0(x)
            # common covariance after whitening

            score = (
                x @ mu.T
                - 0.5 *
                (mu ** 2).sum(axis=1)[None, :]
            )

            if adaptive:

                active = (
                    np.log(gamma[j]) + score
                )

                background = np.log1p(
                    -gamma[j]
                )

                mix = np.logaddexp(
                    background, active
                )

                g = np.exp(active - mix)

            else:

                mix = score
                g = np.ones_like(score)

            log_joint += mix

            reliability.append(g)

        normalizer = logsumexp(
            log_joint,
            axis=1,
            keepdims=True
        )

        q = np.exp(
            log_joint - normalizer
        )

        objective = normalizer.sum()

        if adaptive:

            objective += (
                (a - 1) * np.log(gamma)
                + (b - 1) * np.log1p(-gamma)
            ).sum()

        return q, reliability, objective

    for iteration in range(MAX_ITER):

        q, reliability, objective = expectation()

        history.append(float(objective))

        if iteration > 0:

            difference = (
                history[-1] - history[-2]
            )

            if abs(difference) < 1e-6 * (
                1 + abs(history[-2])
            ):
                break

        # M-step

        for j, x in enumerate(experts):

            weights = q * reliability[j]

            means[j] = (
                weights.T @ x
            ) / weights.sum(
                axis=0
            ).clip(1e-8)[:, None]

            if adaptive:

                gamma[j] = (
                    weights.sum() + a - 1
                ) / (
                    n + a + b - 2
                )

    q, reliability, objective = expectation()

    activation = np.column_stack([
        (q * g).sum(axis=1)
        for g in reliability
    ])

    assert np.isfinite(q).all()
    assert np.isfinite(activation).all()

    return (
        q,
        activation,
        gamma,
        history
    )


# ======================================
# 3. Main experiments
# ======================================

router_records = []

for seed in SEEDS:

    print(
        "\n===== SEED", seed, "=====",
        flush=True
    )

    zr = project(RNA, seed)

    h55 = project(H[:, 0], seed)
    h100 = project(H[:, 1], seed)
    h200 = project(H[:, 2], seed)

    h400 = project(extra[:, 0], seed)
    h800 = project(extra[:, 1], seed)

    context = fuse(
        h200, h400, h800
    )

    local = fuse(
        h55, h100
    )

    # Exact E09 reference

    baseline = fit_gmm(
        gmm_input(
            fuse(context, 0.25 * zr),
            seed
        ),
        seed
    )

    evaluate(
        "E09_baseline",
        baseline.predict(
            gmm_input(
                fuse(context, 0.25 * zr),
                seed
            )
        ),
        seed
    )

    # Context anchor

    Z = gmm_input(context, seed)

    anchor = fit_gmm(Z, seed)

    prior = anchor.predict_proba(Z)

    evaluate(
        "Context_anchor",
        prior.argmax(axis=1),
        seed
    )

    # Tempered context posterior:
    # gives auxiliary experts room to correct it.

    prior = np.maximum(prior, 1e-12) ** 0.5

    prior /= prior.sum(
        axis=1, keepdims=True
    )

    # Raw auxiliary evidence

    R = expert_input(zr, seed)

    L = expert_input(local, seed)

    # Residual complementary evidence:
    # remove linear information already
    # predictable from context.

    def residual(x):

        model = Ridge(alpha=10.0)

        model.fit(Z, x)

        return x - model.predict(Z)

    RR = expert_input(
        residual(zr), seed
    )

    LL = expert_input(
        residual(local), seed
    )

    experiments = [

        (
            "RNA_switch",
            [R],
            ["RNA"],
            True
        ),

        (
            "Local_switch",
            [L],
            ["Local"],
            True
        ),

        (
            "Both_dense",
            [R, L],
            ["RNA", "Local"],
            False
        ),

        (
            "Both_switch",
            [R, L],
            ["RNA", "Local"],
            True
        ),

        (
            "Residual_switch",
            [RR, LL],
            ["RNA_residual", "Local_residual"],
            True
        )
    ]

    for name, xs, names, adaptive in experiments:

        q, gate, gamma, history = fit_moe(
            prior,
            xs,
            adaptive=adaptive
        )

        pred = q.argmax(axis=1)

        evaluate(name, pred, seed)

        changed = (
            pred != prior.argmax(axis=1)
        ).mean()

        print(
            name,
            "gamma:", np.round(gamma, 4),
            "changed:", round(changed, 4),
            "iterations:", len(history),
            flush=True
        )

        for j, expert in enumerate(names):

            router_records.append({
                "seed": seed,
                "method": name,
                "expert": expert,
                "prior_activation": gamma[j],
                "mean_activation": gate[:, j].mean(),
                "std_activation": gate[:, j].std(),
                "changed_fraction": changed
            })

        np.savez_compressed(
            OUT / f"{name}_{seed}_moe.npz",
            barcode=barcodes,
            posterior=q,
            activation=gate,
            gamma=gamma,
            objective=history,
            experts=np.asarray(names)
        )

# ======================================
# 4. Save results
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

router = pd.DataFrame(router_records)

router.to_csv(
    OUT / "router_metrics.csv",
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

print("\n===== E11 PROBABILISTIC MOE =====")

print(summary.round(4).to_string())

print("\n===== ROUTER AUDIT =====")

print(
    router.groupby(
        ["method", "expert"]
    )[
        [
            "mean_activation",
            "std_activation",
            "changed_fraction"
        ]
    ].mean().round(4).to_string()
)

print("\nFinished:", OUT)

