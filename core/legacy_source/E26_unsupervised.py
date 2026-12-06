import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

OUT = Path("results/E26_unsupervised") / (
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

assert N == 3798
assert len(set(ids)) == N

SEEDS = [42, 123, 2026]
DOSES = [0, .02, .05, .10, .20]


# ==========================================
# 1. Reuse previous experiment functions
# ==========================================

def import_functions(path, names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(
                body=nodes,
                type_ignores=[]
            ),
            path,
            "exec"
        ),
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
        "spectral",
        "rw",
        "dual_features"
    ]
)

import_functions(
    "scripts/E24_spectral.py",
    ["fine_partition"]
)

import_functions(
    "scripts/E24_hierarchy.py",
    ["semantic_posterior"]
)

import_functions(
    "scripts/E25_intervention.py",
    ["edge", "switch"]
)


# ==========================================
# 2. Fixed graphs and semantic embeddings
# ==========================================

As = scaled(spatial_graph(E14, ids))

z4096 = load_embedding(
    SOURCE / "Random4096_CLS.npz",
    ids
)

z1200 = load_embedding(
    SOURCE / "Legacy1200_CLS.npz",
    ids
)

Ag = expression_graph(z4096, k=10)

Ag1200 = expression_graph(z1200, k=10)

zd = dual_features(z1200, As, Ag1200)

upper = sp.triu(Ag, k=1).tocoo()

assert np.allclose(upper.data, 1)

ORIGINAL = set(
    zip(
        upper.row.tolist(),
        upper.col.tolist()
    )
)

M = len(ORIGINAL)

ARMS = [
    "WithinControl",
    "RandomBridge",
    "SemanticBridge"
]

PAIRINGS = [
    [(0,1),(2,3)],
    [(0,2),(1,3)],
    [(0,3),(1,2)]
]


# ==========================================
# 3. Label-free graph construction
# ==========================================

def make_graph(edges):

    E = np.asarray(
        sorted(edges), dtype=np.int64
    )

    return (
        .5 * As
        + .5 * scaled(adjacency(E, N))
    ).tocsr()


BASE = make_graph(ORIGINAL)

base_degree = np.asarray(
    BASE.sum(axis=1)
).ravel()


def admissible(new_edges, graphs):

    if len(set(new_edges)) != len(new_edges):
        return False

    for e in new_edges:

        if e[0] == e[1]:
            return False

        if e in ORIGINAL:
            return False

        if any(e in g for g in graphs.values()):
            return False

    return True


# ==========================================
# 4. Matched rewiring across four regions
# ==========================================

def matched_step(graphs, pools, S, rng):

    for attempt in range(2000):

        available = [
            r for r in sorted(pools)
            if len(pools[r]) >= 2
        ]

        if len(available) < 4:
            break

        weights = np.array([
            len(pools[r]) for r in available
        ], dtype=float)

        regions = rng.choice(
            available,
            size=4,
            replace=False,
            p=weights/weights.sum()
        )

        groups = []

        for r in regions:

            idx = rng.choice(
                len(pools[r]),
                size=2,
                replace=False
            )

            groups.append([
                pools[r][i] for i in idx
            ])

        old = [
            e for group in groups
            for e in group
        ]

        # Eight removed edges,
        # sixteen distinct endpoints.

        vertices = {
            v for e in old for v in e
        }

        if len(vertices) != 16:
            continue

        assert all(
            e in g
            for g in graphs.values()
            for e in old
        )

        # Within-region control.

        control = []

        for group in groups:

            control += switch(
                group[0], group[1], rng
            )

        if not admissible(control, graphs):
            continue

        # Three possible region pairings.

        candidates = []

        for matching in PAIRINGS:

            new = []
            score = 0.0

            for a,b in matching:

                score += S[
                    regions[a],
                    regions[b]
                ]

                for j in range(2):

                    new += switch(
                        groups[a][j],
                        groups[b][j],
                        rng
                    )

            if admissible(new, graphs):

                candidates.append((
                    float(score),
                    new
                ))

        # Require genuine choice.

        if len(candidates) < 2:
            continue

        best = max(
            candidates,
            key=lambda x: x[0]
        )

        random = candidates[
            rng.integers(len(candidates))
        ]

        additions = {
            "WithinControl": control,
            "RandomBridge": random[1],
            "SemanticBridge": best[1]
        }

        for arm,g in graphs.items():

            g.difference_update(old)
            g.update(additions[arm])

        # Old edges cannot be selected again.

        for r,group in zip(regions,groups):

            for e in group:
                pools[r].remove(e)

        return best[0], random[0]

    raise RuntimeError(
        "No valid matched switch found. "
        "Inspect remaining edge pools."
    )


# ==========================================
# 5. Evaluation only
# ==========================================

def evaluate(pred4, pred20, A, added):

    # Reference labels are accessed only here,
    # never in construction or route selection.

    coarse = pd.Categorical(
        meta.annot_type
    ).codes

    fine = pd.Categorical(
        meta.fine_annot_type
    ).codes

    assert (coarse >= 0).all()
    assert (fine >= 0).all()

    e = A.tocoo()

    same_c = (
        coarse[e.row] == coarse[e.col]
    )

    same_f = (
        fine[e.row] == fine[e.col]
    )

    total = e.data.sum()

    row = {
        "ARI_K4":
            adjusted_rand_score(coarse,pred4),

        "NMI_K4":
            normalized_mutual_info_score(
                coarse,pred4
            ),

        "ARI_K20":
            adjusted_rand_score(fine,pred20),

        "NMI_K20":
            normalized_mutual_info_score(
                fine,pred20
            ),

        "coarse_purity":
            e.data[same_c].sum()/total,

        "fine_purity":
            e.data[same_f].sum()/total,

        "bridge_mass":
            e.data[same_c & ~same_f].sum()/total
    }

    if added:

        i,j = np.asarray(
            sorted(added)
        ).T

        sc = coarse[i] == coarse[j]
        sf = fine[i] == fine[j]

        row.update({
            "added_true_bridge":
                (sc & ~sf).mean(),

            "added_wrong_coarse":
                (~sc).mean(),

            "added_same_fine":
                sf.mean()
        })

    else:

        row.update({
            "added_true_bridge": np.nan,
            "added_wrong_coarse": np.nan,
            "added_same_fine": np.nan
        })

    return row


# ==========================================
# 6. Main experiment
# ==========================================

records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        rng = np.random.default_rng(seed)

        # Unsupervised RNA fine partition.

        groups = fine_partition(
            "HybridRNA_multiscale",
            16,
            seed
        )

        assert len(np.unique(groups)) == 20

        # Unsupervised scGPT coarse posterior.

        q = semantic_posterior(zd, seed)

        Q = np.stack([
            q[groups == r].mean(axis=0)
            for r in range(20)
        ])

        S = Q @ Q.T

        np.savez_compressed(
            OUT / f"routing_{seed}.npz",
            barcode=ids,
            fine_partition=groups,
            coarse_posterior=q,
            region_posterior=Q,
            semantic_affinity=S
        )

        pools = {
            r: [
                (i,j)
                for i,j in sorted(ORIGINAL)
                if groups[i] == r
                and groups[j] == r
            ]
            for r in range(20)
        }

        graphs = {
            arm: set(ORIGINAL)
            for arm in ARMS
        }

        steps = 0
        best_scores = []
        random_scores = []

        print(
            "\nSEED", seed,
            "Original edges:", M,
            "Eligible edges:",
            sum(map(len,pools.values())),
            flush=True
        )

        for dose in DOSES:

            target = int(M*dose/8)

            while steps < target:

                best,random = matched_step(
                    graphs,pools,S,rng
                )

                best_scores.append(best)
                random_scores.append(random)

                steps += 1

            removed = (
                ORIGINAL
                - graphs["WithinControl"]
            )

            assert len(removed) == 8*steps

            for arm,g in graphs.items():

                assert len(g) == M

                assert ORIGINAL-g == removed

                A = make_graph(g)

                degree = np.asarray(
                    A.sum(axis=1)
                ).ravel()

                error = np.max(
                    np.abs(degree-base_degree)
                )

                assert error < 1e-10

                p4 = spectral(A,4,seed)
                p20 = spectral(A,20,seed)

                row = {
                    "seed": seed,
                    "dose": dose,
                    "arm": arm,

                    "removed_edges": len(removed),

                    "degree_error": error,

                    "route_score_advantage":
                        np.mean(
                            np.array(best_scores)
                            - np.array(random_scores)
                        ) if steps else 0.0,

                    **evaluate(
                        p4,p20,A,g-ORIGINAL
                    )
                }

                records.append(row)

                print(
                    "Dose:",dose,
                    arm,
                    "K4:",round(row["ARI_K4"],5),
                    "K20:",round(row["ARI_K20"],5),
                    "TrueBridge:",
                    round(
                        row["added_true_bridge"],5
                    ),
                    flush=True
                )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )


# ==========================================
# 7. Summary
# ==========================================

df = pd.DataFrame(records)

cols = [
    "ARI_K4",
    "ARI_K20",
    "NMI_K4",
    "NMI_K20",
    "coarse_purity",
    "bridge_mass",
    "added_true_bridge",
    "added_wrong_coarse",
    "route_score_advantage"
]

summary = df.groupby(
    ["dose","arm"]
)[cols].mean()

summary.to_csv(OUT/"summary.csv")

paired = df.pivot(
    index=["seed","dose"],
    columns="arm",
    values=cols
)

delta = pd.DataFrame({
    name:
        paired[(name,"SemanticBridge")]
        - paired[(name,"RandomBridge")]
    for name in cols
})

delta.to_csv(
    OUT/"paired_difference.csv"
)

print("\n===== E26 UNSUPERVISED ROUTING =====")

print(summary.round(6).to_string())

print("\n===== SEMANTIC MINUS RANDOM =====")

print(
    delta.groupby("dose")
    .mean().round(6).to_string()
)

print("\nFinished:",OUT)
