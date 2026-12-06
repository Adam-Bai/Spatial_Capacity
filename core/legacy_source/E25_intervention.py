import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.linalg import null_space
from scipy.sparse.linalg import eigsh

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)
from threadpoolctl import threadpool_limits

OUT = Path("results/E25_intervention") / (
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

# ==========================================
# 1. Reuse verified functions
# ==========================================

def import_functions(path, names):

    tree = ast.parse(
        Path(path).read_text()
    )

    nodes = [
        x for x in tree.body
        if isinstance(x, ast.FunctionDef)
        and x.name in names
    ]

    assert {x.name for x in nodes} == set(names)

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
        "spectral"
    ]
)

import_functions(
    "scripts/E24_hierarchy.py",
    [
        "indicator_basis",
        "hierarchy_audit"
    ]
)

# ==========================================
# 2. Baseline graph
# ==========================================

As = scaled(
    spatial_graph(E14, ids)
)

z = load_embedding(
    SOURCE / "Random4096_CLS.npz",
    ids
)

Ag = expression_graph(z, k=10)

upper = sp.triu(
    Ag, k=1
).tocoo()

assert np.allclose(upper.data, 1)

ORIGINAL = set(
    zip(
        upper.row.tolist(),
        upper.col.tolist()
    )
)

M = len(ORIGINAL)

print("Original expression edges:", M)

# Fine-region membership pools.
# Labels are used ONLY for the
# mechanistic intervention experiment.

pools = {}

for f in np.unique(fine):

    pools[int(f)] = [
        (i, j)
        for i, j in sorted(ORIGINAL)
        if fine[i] == f and fine[j] == f
    ]

parents = {
    int(f): int(
        np.unique(coarse[fine == f]).item()
    )
    for f in np.unique(fine)
}

PAIRS = [
    (a, b)
    for a in pools
    for b in pools
    if a < b
    and parents[a] == parents[b]
    and len(pools[a]) >= 2
    and len(pools[b]) >= 2
]

assert PAIRS

# ==========================================
# 3. Matched degree-preserving rewiring
# ==========================================

def edge(i, j):

    return (
        min(i, j),
        max(i, j)
    )


def switch(e1, e2, rng):

    a, b = e1
    c, d = e2

    if rng.integers(2):
        c, d = d, c

    return [
        edge(a, c),
        edge(b, d)
    ]


def matched_switch(control, repair, rng):

    for attempt in range(2000):

        f1, f2 = PAIRS[
            rng.integers(len(PAIRS))
        ]

        ix = rng.choice(
            len(pools[f1]),
            2,
            replace=False
        )

        iy = rng.choice(
            len(pools[f2]),
            2,
            replace=False
        )

        a, b = [
            pools[f1][i] for i in ix
        ]

        c, d = [
            pools[f2][i] for i in iy
        ]

        old = [a, b, c, d]

        # Both arms delete exactly the same
        # original edges.

        if not all(
            e in control and e in repair
            for e in old
        ):
            continue

        vertices = {
            v for e in old for v in e
        }

        if len(vertices) != 8:
            continue

        # Control: preserve fine membership.
        nc = (
            switch(a, b, rng)
            + switch(c, d, rng)
        )

        # Treatment: bridge two fine regions
        # within the same coarse class.
        nr = (
            switch(a, c, rng)
            + switch(b, d, rng)
        )

        # Do not reintroduce removed
        # original edges.

        if any(
            e in control or e in ORIGINAL
            for e in nc
        ):
            continue

        if any(
            e in repair or e in ORIGINAL
            for e in nr
        ):
            continue

        control.difference_update(old)
        repair.difference_update(old)

        control.update(nc)
        repair.update(nr)

        return

    raise RuntimeError(
        "Unable to find matched switch"
    )


def make_graph(edges):

    E = np.asarray(
        sorted(edges),
        dtype=np.int64
    )

    return (
        .5 * As
        + .5 * scaled(adjacency(E, N))
    ).tocsr()


A_BASE = make_graph(ORIGINAL)

degree = np.asarray(
    A_BASE.sum(axis=1)
).ravel()

D = sp.diags(
    1 / np.sqrt(degree)
)

L0 = (
    sp.eye(N)
    - D @ A_BASE @ D
).tocsr()

C = indicator_basis(coarse, degree)
F = indicator_basis(fine, degree)

Ur = F @ null_space(
    C.T @ F
)

BASE_AUDIT = hierarchy_audit(A_BASE)

# ==========================================
# 4. Check mathematical invariants
# ==========================================

def check_invariants(A, arm):

    new_degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    degree_error = np.max(
        np.abs(new_degree-degree)
    )

    assert degree_error < 1e-10

    L = (
        sp.eye(N)
        - D @ A @ D
    ).tocsr()

    DL = L-L0

    coarse_error = np.linalg.norm(
        DL @ C
    )

    assert coarse_error < 1e-8

    delta_BR = Ur.T @ (DL @ Ur)

    eig = np.linalg.eigvalsh(
        (delta_BR+delta_BR.T)/2
    )

    if arm == "BridgeRepair":

        assert eig.min() > -1e-8

    elif arm == "MatchedControl":

        assert np.max(
            np.abs(eig)
        ) < 1e-8

    return {
        "degree_error": degree_error,
        "coarse_invariance_error":
            coarse_error,
        "delta_BR_min": eig.min(),
        "delta_BR_max": eig.max(),
        "delta_BR_trace": eig.sum()
    }


def edge_audit(A):

    e = A.tocoo()

    same_c = (
        coarse[e.row] == coarse[e.col]
    )

    same_f = (
        fine[e.row] == fine[e.col]
    )

    total = e.data.sum()

    return {
        "coarse_purity":
            e.data[same_c].sum()/total,

        "fine_purity":
            e.data[same_f].sum()/total,

        "bridge_mass":
            e.data[same_c & ~same_f].sum()
            /total
    }


# ==========================================
# 5. Nested intervention doses
# ==========================================

SEEDS = [42, 123, 2026]
DOSES = [0, .02, .05, .10, .20]

records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        rng = np.random.default_rng(seed)

        control = set(ORIGINAL)
        repair = set(ORIGINAL)

        switches = 0

        for dose in DOSES:

            target = int(
                M*dose/4
            )

            while switches < target:

                matched_switch(
                    control, repair, rng
                )

                switches += 1

            assert len(control) == M
            assert len(repair) == M

            # Exact equality of removed edges.

            assert (
                ORIGINAL-control
                == ORIGINAL-repair
            )

            assert len(
                ORIGINAL-control
            ) == 4*switches

            for arm, edges in [
                ("MatchedControl", control),
                ("BridgeRepair", repair)
            ]:

                A = make_graph(edges)

                inv = check_invariants(
                    A, arm
                )

                h = hierarchy_audit(A)

                if arm == "BridgeRepair":

                    assert (
                        h["hierarchical_gap"]
                        >= BASE_AUDIT[
                            "hierarchical_gap"
                        ] - 1e-8
                    )

                p4 = spectral(
                    A, 4, seed
                )

                p20 = spectral(
                    A, 20, seed
                )

                row = {
                    "seed": seed,
                    "arm": arm,
                    "dose": dose,

                    "removed_edges":
                        4*switches,

                    "ARI_K4":
                        adjusted_rand_score(
                            coarse, p4
                        ),

                    "ARI_K20":
                        adjusted_rand_score(
                            fine, p20
                        ),

                    "NMI_K4":
                        normalized_mutual_info_score(
                            coarse, p4
                        ),

                    "NMI_K20":
                        normalized_mutual_info_score(
                            fine, p20
                        ),

                    **edge_audit(A),
                    **inv,
                    **h
                }

                records.append(row)

                print(
                    "Seed:", seed,
                    "Dose:", dose,
                    "Arm:", arm,

                    "K4:", round(
                        row["ARI_K4"], 5
                    ),

                    "K20:", round(
                        row["ARI_K20"], 5
                    ),

                    "Gap:", round(
                        row["hierarchical_gap"], 6
                    ),

                    flush=True
                )

            pd.DataFrame(records).to_csv(
                OUT / "metrics.csv",
                index=False
            )

# ==========================================
# 6. Final paired comparison
# ==========================================

df = pd.DataFrame(records)

cols = [
    "ARI_K4",
    "ARI_K20",
    "NMI_K4",
    "NMI_K20",
    "coarse_purity",
    "fine_purity",
    "bridge_mass",
    "hierarchical_gap",
    "coupling",
    "outside_leakage",
    "restricted_coarse_alignment",
    "delta_BR_trace"
]

summary = df.groupby(
    ["dose", "arm"]
)[cols].mean()

summary.to_csv(
    OUT / "summary.csv"
)

paired = df.pivot(
    index=["seed", "dose"],
    columns="arm",
    values=cols
)

difference = pd.DataFrame({
    name:
        paired[(name, "BridgeRepair")]
        - paired[(name, "MatchedControl")]
    for name in cols
})

difference.to_csv(
    OUT / "paired_difference.csv"
)

print("\n===== E25 INTERVENTION =====")

print(
    summary.round(6).to_string()
)

print("\n===== PAIRED DIFFERENCE =====")

print(
    difference.groupby("dose")
    .mean().round(6).to_string()
)

print("\nFinished:", OUT)
