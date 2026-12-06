import ast

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

OUT = Path("results/E24_spectral") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

SOURCE = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

SEEDS = [42, 123, 2026]

# ========================================
# 1. Reuse exact E23 graph functions
# ========================================

src = Path("scripts/E23_evaluate.py").read_text()

tree = ast.parse(src)

required = {
    "unit",
    "load_embedding",
    "adjacency",
    "spatial_graph",
    "expression_graph",
    "scaled",
    "spectral"
}

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in required
]

assert {n.name for n in nodes} == required

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(module, "E23_graph_functions", "exec"),
    globals()
)

# ========================================
# 2. BRCA1 annotations and representations
# ========================================

candidates = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    ),
    reverse=True
)

assert candidates

E14 = candidates[0].parent

meta = pd.read_csv(
    candidates[0],
    dtype={"barcode": str}
)

assert meta.barcode.is_unique

ids = meta.barcode.to_numpy()

coarse = pd.Categorical(
    meta.annot_type
).codes

fine = pd.Categorical(
    meta.fine_annot_type
).codes

N = len(ids)

assert N == 3798
assert len(np.unique(coarse)) == 4
assert len(np.unique(fine)) == 20
assert (coarse >= 0).all()
assert (fine >= 0).all()

print("E14:", E14)
print("E23:", SOURCE)
print("Spots:", N)

# ========================================
# 3. Graph spectral utilities
# ========================================

def spectrum(A, k, seed=42):

    A = A.maximum(A.T).tocsr()

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    D = sp.diags(
        1 / np.sqrt(
            np.maximum(degree, 1e-12)
        )
    )

    S = D @ A @ D

    if A.shape[0] <= 64:

        val, vec = np.linalg.eigh(
            S.toarray()
        )

    else:

        val, vec = eigsh(
            S,
            k=k,
            which="LA",
            tol=1e-8,
            v0=np.random.default_rng(
                seed
            ).normal(size=A.shape[0])
        )

    order = np.argsort(val)[::-1][:k]

    return val[order], vec[:, order], degree


def subspace_alignment(U, labels, degree):

    # Compare normalized graph eigenvectors
    # with degree-weighted class indicators.
    #
    # Remove the trivial global constant mode.

    _, labels = np.unique(
        labels, return_inverse=True
    )

    K = labels.max()+1

    Y = np.eye(K)[labels]

    T = np.sqrt(degree)[:, None] * Y

    T /= np.maximum(
        np.linalg.norm(
            T, axis=0, keepdims=True
        ),
        1e-12
    )

    trivial = np.sqrt(degree)

    trivial /= np.linalg.norm(trivial)

    numerator = (
        np.linalg.norm(T.T @ U, "fro")**2
        - np.linalg.norm(trivial @ U)**2
    )

    return np.clip(
        numerator / (K-1),
        0, 1
    )


def internal_gap(A, mask):

    idx = np.flatnonzero(mask)

    B = A[idx][:, idx].tocsr()

    components, _ = connected_components(
        B, directed=False
    )

    if components > 1:

        return 0.0, components

    val, _, _ = spectrum(B, 2)

    gap = max(
        0.0,
        1.0-val[1]
    )

    return gap, components


def edge_statistics(A):

    e = A.tocoo()

    i, j = e.row, e.col

    w = e.data

    total = w.sum()

    sf = fine[i] == fine[j]

    sc = coarse[i] == coarse[j]

    within_fine = w[sf].sum()

    bridge = w[sc & ~sf].sum()

    cross = w[~sc].sum()

    return {
        "same_fine": within_fine/total,

        "same_coarse_diff_fine":
            bridge/total,

        "different_coarse":
            cross/total,

        "bridge_fraction_within_coarse":
            bridge/max(
                within_fine+bridge, 1e-12
            ),

        "bridge_precision_among_cross_fine":
            bridge/max(
                bridge+cross, 1e-12
            )
    }


def metrics(y, pred):

    return {
        "ARI": adjusted_rand_score(y, pred),

        "NMI": normalized_mutual_info_score(
            y, pred
        )
    }

# ========================================
# 4. Construct controlled graphs
# ========================================

with threadpool_limits(limits=4):

    As = scaled(
        spatial_graph(E14, ids)
    )

    z1200 = load_embedding(
        SOURCE / "Random1200_CLS.npz",
        ids
    )

    z4096 = load_embedding(
        SOURCE / "Random4096_CLS.npz",
        ids
    )

    zensemble = load_embedding(
        SOURCE / "Ensemble1200_CLS.npz",
        ids
    )

    A0 = scaled(
        expression_graph(z1200, k=10)
    )

    A1 = scaled(
        expression_graph(z4096, k=10)
    )

    Ae = scaled(
        expression_graph(zensemble, k=10)
    )

    GRAPHS = {}

    for alpha in [0, .25, .50, .75, 1]:

        A = (
            .5*As
            + .5*((1-alpha)*A0 + alpha*A1)
        ).tocsr()

        GRAPHS[f"Alpha{alpha:.2f}"] = A

    GRAPHS["Ensemble1200"] = (
        .5*As + .5*Ae
    ).tocsr()

    GRAPHS["Expression1200"] = A0
    GRAPHS["Expression4096"] = A1
    GRAPHS["SpatialOnly"] = As

# ========================================
# 5. Fixed fine-grained partitions
# ========================================

def fine_partition(method, dimension, seed):

    path = E14 / (
        f"{method}_{seed}_features.npz"
    )

    with np.load(
        path, allow_pickle=False
    ) as f:

        z = f["embedding"].astype(np.float64)

        bc = f["barcode"].astype(str)

    assert len(set(bc)) == N
    assert set(bc) == set(ids)

    order = pd.Index(bc).get_indexer(ids)

    assert (order >= 0).all()

    z = z[order]

    # Match E22 nested PCA construction.
    # Use one fixed representation per seed.

    dmax = min(
        128,
        z.shape[1],
        N-1
    )

    z = PCA(
        n_components=dmax,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)

    assert z.shape[1] >= dimension

    z = z[:, :dimension]

    z /= max(
        np.sqrt(np.mean(z*z)),
        1e-12
    )

    pred = GaussianMixture(
        n_components=20,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=5,
        max_iter=300,
        random_state=seed
    ).fit_predict(z)

    assert len(np.unique(pred)) == 20

    return pred


PARTITIONS = {}

with threadpool_limits(limits=4):

    for seed in SEEDS:

        for method, d in [
            ("OldRNA64_multiscale", 32),
            ("HybridRNA_multiscale", 16)
        ]:

            name = f"{method}_{d}D"

            PARTITIONS[(name, seed)] = (
                fine_partition(method, d, seed)
            )

# ========================================
# 6. Quotient graph clustering
# ========================================

def quotient_clustering(A, pred20, seed):

    # No pathology labels used here.

    _, c = np.unique(
        pred20, return_inverse=True
    )

    M = c.max()+1

    Q = sp.csr_matrix(
        (
            np.ones(N),
            (np.arange(N), c)
        ),
        shape=(N, M)
    )

    # Aggregate the spot graph into
    # a graph over discovered fine regions.

    W = (Q.T @ A @ Q).tocsr()

    # Retain diagonal mass so graph volume
    # and piecewise-constant energy agree.

    counts = np.bincount(c)

    _, U, _ = spectrum(W, 4, seed)

    U = unit(U)

    km = KMeans(
        n_clusters=4,
        n_init=30,
        random_state=seed
    )

    pred4 = km.fit(
        U,
        sample_weight=counts
    ).labels_

    return pred4[c]

# ========================================
# 7. Graph audit and clustering
# ========================================

audit = []
performance = []
eig_records = []
class_records = []

with threadpool_limits(limits=4):

    for name, A in GRAPHS.items():

        print(
            "\n===== GRAPH", name, "=====",
            flush=True
        )

        eigenvalues, U, degree = spectrum(
            A, 21
        )

        row = {
            "graph": name,

            "gap4":
                eigenvalues[3]-eigenvalues[4],

            "gap20":
                eigenvalues[19]-eigenvalues[20],

            "align_coarse":
                subspace_alignment(
                    U[:, :4], coarse, degree
                ),

            "align_fine":
                subspace_alignment(
                    U[:, :20], fine, degree
                ),

            **edge_statistics(A)
        }

        gaps = []

        for label in np.unique(coarse):

            gap, components = internal_gap(
                A,
                coarse == label
            )

            gaps.append(gap)

            class_records.append({
                "graph": name,
                "coarse_class": int(label),
                "internal_gap": gap,
                "components": components
            })

        row["min_internal_gap"] = min(gaps)
        row["mean_internal_gap"] = np.mean(gaps)

        audit.append(row)

        for j, val in enumerate(eigenvalues):

            eig_records.append({
                "graph": name,
                "index": j+1,
                "adjacency_eigenvalue": val,
                "laplacian_eigenvalue": 1-val
            })

        for seed in SEEDS:

            # Direct spot-level spectral clustering.
            # Reuse the exact E23 spectral head.

            for k, labels in [
                (4, coarse),
                (20, fine)
            ]:

                pred = spectral(A, k, seed)

                performance.append({
                    "graph": name,
                    "strategy": "DirectSpectral",
                    "task": f"K{k}",
                    "seed": seed,
                    **metrics(labels, pred)
                })

            # Freeze the fine partition.
            # Only change the graph used to merge.

            for (part, s), pred20 in (
                PARTITIONS.items()
            ):

                if s != seed:
                    continue

                pred4 = quotient_clustering(
                    A, pred20, seed
                )

                performance.append({
                    "graph": name,
                    "strategy": f"Quotient_{part}",
                    "task": "K4",
                    "seed": seed,
                    **metrics(coarse, pred4)
                })

        pd.DataFrame(audit).to_csv(
            OUT / "spectral_audit.csv",
            index=False
        )

        pd.DataFrame(performance).to_csv(
            OUT / "clustering_metrics.csv",
            index=False
        )

        print(
            "Coarse alignment:",
            row["align_coarse"],

            "Fine alignment:",
            row["align_fine"],

            "Internal gap:",
            row["mean_internal_gap"],

            flush=True
        )

# ========================================
# 8. Final summaries
# ========================================

pd.DataFrame(eig_records).to_csv(
    OUT / "eigenvalue_spectrum.csv",
    index=False
)

pd.DataFrame(class_records).to_csv(
    OUT / "internal_connectivity.csv",
    index=False
)

summary = pd.DataFrame(
    performance
).groupby(
    ["graph", "strategy", "task"]
).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean")
).reset_index()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

print("\n===== SPECTRAL AUDIT =====")

print(
    pd.DataFrame(audit)
    .round(6)
    .to_string(index=False)
)

print("\n===== DIRECT SPECTRAL =====")

print(
    summary[
        summary.strategy == "DirectSpectral"
    ].round(5).to_string(index=False)
)

print("\n===== QUOTIENT MERGING =====")

print(
    summary[
        summary.strategy.str.startswith("Quotient")
    ].sort_values(
        "ARI",
        ascending=False
    ).round(5).to_string(index=False)
)

print("\nFinished:", OUT)

