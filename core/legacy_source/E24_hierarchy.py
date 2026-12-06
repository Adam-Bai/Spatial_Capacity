import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.linalg import null_space
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)
from threadpoolctl import threadpool_limits

OUT = Path("results/E24_hierarchy") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)
OUT.mkdir(parents=True)

SOURCE = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy()
N = len(ids)

coarse = pd.Categorical(meta.annot_type).codes
fine = pd.Categorical(meta.fine_annot_type).codes

assert N == 3798
assert len(np.unique(coarse)) == 4
assert len(np.unique(fine)) == 20
assert (coarse >= 0).all()
assert (fine >= 0).all()

for f in np.unique(fine):
    assert len(
        np.unique(coarse[fine == f])
    ) == 1

SEEDS = [42, 123, 2026]

# ==========================================
# 1. Reuse verified graph construction
# ==========================================

def import_functions(path, names):

    tree = ast.parse(
        Path(path).read_text()
    )

    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    module = ast.Module(
        body=nodes,
        type_ignores=[]
    )

    exec(
        compile(module, path, "exec"),
        globals()
    )

import_functions(
    "scripts/E23_evaluate.py",
    [
        "unit",
        "load_embedding",
        "adjacency",
        "spatial_graph",
        "expression_graph",
        "scaled",
        "rw",
        "dual_features"
    ]
)

import_functions(
    "scripts/E24_spectral.py",
    ["fine_partition"]
)

# ==========================================
# 2. Hierarchical orthogonal bases
# ==========================================

def indicator_basis(labels, degree):

    k = labels.max() + 1

    Y = np.eye(k)[labels]

    U = np.sqrt(degree)[:, None] * Y

    U /= np.linalg.norm(
        U, axis=0, keepdims=True
    )

    return U


def hierarchy_audit(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    assert (degree > 0).all()

    D = sp.diags(
        1 / np.sqrt(degree)
    )

    L = (
        sp.eye(N)
        - D @ A @ D
    ).tocsr()

    C = indicator_basis(
        coarse, degree
    )

    F = indicator_basis(
        fine, degree
    )

    trivial = np.sqrt(degree)

    trivial /= np.linalg.norm(trivial)

    # Remove the global trivial mode
    # from the coarse label space.

    Uc = C @ null_space(
        (trivial @ C)[None, :]
    )

    # Fine contrasts orthogonal to
    # the complete coarse label space.

    Ur = F @ null_space(
        C.T @ F
    )

    assert Uc.shape == (N, 3)
    assert Ur.shape == (N, 16)

    assert np.allclose(
        Uc.T @ Ur, 0, atol=1e-8
    )

    U = np.column_stack([Uc, Ur])

    assert np.allclose(
        U.T @ U,
        np.eye(19),
        atol=1e-8
    )

    BC = Uc.T @ (L @ Uc)

    BR = Ur.T @ (L @ Ur)

    E = Uc.T @ (L @ Ur)

    lc = np.linalg.eigvalsh(BC)

    lr = np.linalg.eigvalsh(BR)

    # Leakage outside the entire
    # hierarchical indicator space.

    LU = L @ U

    leakage = LU - U @ (U.T @ LU)

    B = U.T @ LU

    _, V = np.linalg.eigh(B)

    # Coarse alignment within the
    # restricted 19-dimensional space.

    alignment = (
        np.linalg.norm(
            V[:3, :3], "fro"
        )**2 / 3
    )

    return {
        "coarse_min": lc.min(),
        "coarse_max": lc.max(),
        "coarse_mean": lc.mean(),
        "residual_min": lr.min(),
        "residual_max": lr.max(),
        "residual_mean": lr.mean(),

        "hierarchical_gap":
            lr.min() - lc.max(),

        "coupling":
            np.linalg.norm(E, 2),

        "outside_leakage":
            np.linalg.norm(leakage, 2),

        "restricted_coarse_alignment":
            alignment,

        "mode_competition_count":
            int((lr < lc.max()).sum())
    }


# ==========================================
# 3. Controlled graph interpolation
# ==========================================

records = []

with threadpool_limits(limits=4):

    As = spatial_graph(E14, ids)

    z1200 = load_embedding(
        SOURCE / "Random1200_CLS.npz",
        ids
    )

    z4096 = load_embedding(
        SOURCE / "Random4096_CLS.npz",
        ids
    )

    A0 = scaled(
        expression_graph(z1200, k=10)
    )

    A1 = scaled(
        expression_graph(z4096, k=10)
    )

    Asn = scaled(As)

    for alpha in np.linspace(0, 1, 11):

        A = (
            .5 * Asn
            + .5 * (
                (1-alpha)*A0 + alpha*A1
            )
        ).tocsr()

        row = {
            "graph": f"Alpha{alpha:.2f}",
            "alpha": alpha,
            **hierarchy_audit(A)
        }

        records.append(row)

        print(row, flush=True)

    for name, A in [
        ("Expression1200", A0),
        ("Expression4096", A1),
        ("SpatialOnly", Asn)
    ]:

        records.append({
            "graph": name,
            "alpha": np.nan,
            **hierarchy_audit(A)
        })

audit = pd.DataFrame(records)

audit.to_csv(
    OUT / "hierarchical_spectrum.csv",
    index=False
)


# ==========================================
# 4. Coarse semantic posterior
# ==========================================

def semantic_posterior(z, seed):

    x = PCA(
        n_components=32,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)

    x /= max(
        np.sqrt(np.mean(x*x)),
        1e-12
    )

    model = GaussianMixture(
        n_components=4,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=10,
        max_iter=300,
        random_state=seed
    )

    model.fit(x)

    return model.predict_proba(x)


def region_posterior(q, pred20):

    # No pathology labels used.

    p = np.zeros_like(q)

    for group in np.unique(pred20):

        mask = pred20 == group

        p[mask] = q[mask].mean(
            axis=0
        )

    return p


def evaluate(name, seed, pred):

    return {
        "method": name,
        "seed": seed,
        "clusters": len(np.unique(pred)),
        "ARI": adjusted_rand_score(
            coarse, pred
        ),
        "NMI": normalized_mutual_info_score(
            coarse, pred
        )
    }


# ==========================================
# 5. Region semantic aggregation
# ==========================================

route_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        partitions = {}

        for method, dim in [
            ("OldRNA64_multiscale", 32),
            ("HybridRNA_multiscale", 16)
        ]:

            pred20 = fine_partition(
                method, dim, seed
            )

            partitions[
                f"{method}_{dim}D"
            ] = pred20

        for config in [
            "Legacy1200",
            "Random1200",
            "Random4096",
            "Ensemble1200"
        ]:

            z = load_embedding(
                SOURCE / f"{config}_CLS.npz",
                ids
            )

            Ag = expression_graph(z, k=10)

            zd = dual_features(
                z, As, Ag
            )

            for head, x in [
                ("GMM", z),
                ("DualGMM", zd)
            ]:

                q = semantic_posterior(
                    x, seed
                )

                name = f"{config}_{head}"

                route_records.append(
                    evaluate(
                        name + "_Direct",
                        seed,
                        q.argmax(axis=1)
                    )
                )

                for part, pred20 in (
                    partitions.items()
                ):

                    qr = region_posterior(
                        q, pred20
                    )

                    # Fixed convex interpolation
                    # of local and regional evidence.

                    for beta in [
                        .25, .50, .75, 1.0
                    ]:

                        p = (
                            (1-beta)*q
                            + beta*qr
                        )

                        pred = p.argmax(axis=1)

                        route_records.append(
                            evaluate(
                                f"{name}_{part}"
                                f"_Beta{beta}",
                                seed,
                                pred
                            )
                        )

        print(
            "Completed seed:", seed,
            flush=True
        )

        pd.DataFrame(
            route_records
        ).to_csv(
            OUT / "semantic_metrics.csv",
            index=False
        )

summary = pd.DataFrame(
    route_records
).groupby("method").agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean"),
    clusters=("clusters", "min")
).sort_values(
    "ARI", ascending=False
)

summary.to_csv(
    OUT / "semantic_summary.csv"
)

print("\n===== HIERARCHICAL SPECTRUM =====")

print(
    audit.round(6)
    .to_string(index=False)
)

print("\n===== SEMANTIC ROUTE TOP 20 =====")

print(
    summary.head(20)
    .round(5).to_string()
)

print("\nFinished:", OUT)
