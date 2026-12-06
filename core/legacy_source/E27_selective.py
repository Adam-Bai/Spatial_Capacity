import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.sparse.linalg import eigsh

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ========================================
# 1. Configuration
# ========================================

OUT = Path("results/E27_selective") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

SOURCE = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

ROUTE_SOURCE = Path(
    "results/E26_unsupervised/20261127_120515"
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
assert meta.barcode.is_unique

SEEDS = [42, 123, 2026]

DOSES = [0, .02, .05, .10, .20]

ATTEMPTS = 30000

THRESHOLD = .80

# Mean estimated same-class score
# is permitted to decline by at most .02.

TOLERANCE = .02

# ========================================
# 2. Reuse E23 / E25 functions
# ========================================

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
        "spectral"
    ]
)

import_functions(
    "scripts/E25_intervention.py",
    ["edge", "switch"]
)

# ========================================
# 3. Original graph
# ========================================

As = scaled(spatial_graph(E14, ids))

z = load_embedding(
    SOURCE / "Random4096_CLS.npz",
    ids
)

Ag = expression_graph(z, k=10)

upper = sp.triu(Ag, k=1).tocoo()

assert np.allclose(upper.data, 1)

ORIGINAL = set(
    zip(
        upper.row.tolist(),
        upper.col.tolist()
    )
)

M = len(ORIGINAL)

MAX_STEPS = int(M * max(DOSES) / 4)

print("Expression edges:", M)
print("Maximum switches:", MAX_STEPS)


def make_graph(edges):

    E = np.asarray(
        sorted(edges),
        dtype=np.int64
    )

    return (
        .5 * As
        + .5 * scaled(adjacency(E, N))
    ).tocsr()


BASE = make_graph(ORIGINAL)

DEGREE = np.asarray(
    BASE.sum(axis=1)
).ravel()


# ========================================
# 4. Load frozen unsupervised evidence
# ========================================

def load_route(seed):

    path = ROUTE_SOURCE / (
        f"routing_{seed}.npz"
    )

    # Trusted, locally generated E26 file.
    # Object-dtype barcode arrays may
    # require allow_pickle=True.

    with np.load(
        path,
        allow_pickle=True
    ) as f:

        bc = f["barcode"].astype(str)

        groups = f["fine_partition"]

        q = f["coarse_posterior"]

    assert len(set(bc)) == N
    assert set(bc) == set(ids)

    order = pd.Index(bc).get_indexer(ids)

    assert (order >= 0).all()

    groups = groups[order]
    q = q[order].astype(np.float64)

    assert q.shape == (N,4)
    assert np.isfinite(q).all()
    assert (q >= 0).all()
    assert np.allclose(q.sum(axis=1),1)

    _,groups = np.unique(
        groups,
        return_inverse=True
    )

    assert len(np.unique(groups)) == 20

    return groups,q


# ========================================
# 5. Candidate relation score
# ========================================

def scores(q, edges):

    i,j = np.asarray(edges).T

    return np.sum(
        q[i]*q[j],
        axis=1
    )


def admissible(edges):

    return (
        len(edges) == len(set(edges))
        and all(
            i != j
            and (i,j) not in ORIGINAL
            for i,j in edges
        )
    )


# ========================================
# 6. Generate label-free candidate bank
# ========================================

def candidate_bank(groups,q,seed):

    rng = np.random.default_rng(seed)

    Q = np.stack([
        q[groups == r].mean(axis=0)
        for r in range(20)
    ])

    S = Q @ Q.T

    pools = {
        r: [
            (i,j)
            for i,j in sorted(ORIGINAL)
            if groups[i] == r
            and groups[j] == r
        ]
        for r in range(20)
    }

    available = [
        r for r in range(20)
        if len(pools[r]) >= 2
    ]

    weights = np.array([
        len(pools[r])
        for r in available
    ],dtype=float)

    weights /= weights.sum()

    candidates = []

    seen = set()

    for _ in range(ATTEMPTS):

        r,t = rng.choice(
            available,
            size=2,
            replace=False,
            p=weights
        )

        a,b = [
            pools[r][j]
            for j in rng.choice(
                len(pools[r]),
                2,replace=False
            )
        ]

        c,d = [
            pools[t][j]
            for j in rng.choice(
                len(pools[t]),
                2,replace=False
            )
        ]

        old = tuple(sorted([a,b,c,d]))

        if len({
            v for e in old for v in e
        }) != 8:

            continue

        within = tuple(sorted(
            switch(a,b,rng)
            + switch(c,d,rng)
        ))

        bridge = tuple(sorted(
            switch(a,c,rng)
            + switch(b,d,rng)
        ))

        if not admissible(within):
            continue

        if not admissible(bridge):
            continue

        key = (old,bridge)

        if key in seen:
            continue

        seen.add(key)

        previous = scores(q,old)

        proposed = scores(q,bridge)

        candidates.append({
            "old": old,
            "within": within,
            "bridge": bridge,

            "region_score":
                float(S[r,t]),

            "min_new":
                float(proposed.min()),

            "mean_new":
                float(proposed.mean()),

            "mean_old":
                float(previous.mean()),

            "net_gain":
                float(
                    proposed.mean()
                    - previous.mean()
                )
        })

    print(
        "Seed:",seed,
        "Candidates:",len(candidates),
        flush=True
    )

    assert candidates

    return candidates


# ========================================
# 7. Select feasible graph modifications
# ========================================

def select_plan(bank,order,max_steps):

    used_old = set()

    used_bridge = set()

    used_within = set()

    selected = []

    for idx in order:

        c = bank[int(idx)]

        if used_old.intersection(c["old"]):
            continue

        if used_bridge.intersection(c["bridge"]):
            continue

        if used_within.intersection(c["within"]):
            continue

        selected.append(c)

        used_old.update(c["old"])

        used_bridge.update(c["bridge"])

        used_within.update(c["within"])

        if len(selected) >= max_steps:
            break

    return selected


def graph_from_plan(plan,kind):

    removed = set()

    added = set()

    for c in plan:

        removed.update(c["old"])

        added.update(c[kind])

    assert len(removed) == 4*len(plan)

    assert len(added) == len(removed)

    assert not added.intersection(ORIGINAL)

    edges = (
        ORIGINAL-removed
    ) | added

    assert len(edges) == M

    A = make_graph(edges)

    d = np.asarray(A.sum(axis=1)).ravel()

    degree_error = np.abs(d-DEGREE).max()

    assert degree_error < 1e-10

    return A,removed,added


# ========================================
# 8. Evaluation-only label audit
# ========================================

def edge_quality(edges,coarse,fine):

    if not len(edges):

        return {
            "wrong": np.nan,
            "bridge": np.nan,
            "same_fine": np.nan
        }

    i,j = np.asarray(
        list(edges)
    ).T

    sc = coarse[i] == coarse[j]

    sf = fine[i] == fine[j]

    return {
        "wrong": (~sc).mean(),
        "bridge": (sc & ~sf).mean(),
        "same_fine": sf.mean()
    }


def audit_candidates(bank,coarse,fine):

    rows = []

    for c in bank:

        old = edge_quality(
            c["old"],coarse,fine
        )

        new = edge_quality(
            c["bridge"],coarse,fine
        )

        rows.append({
            "region_score":c["region_score"],
            "min_new":c["min_new"],
            "mean_new":c["mean_new"],
            "mean_old":c["mean_old"],
            "net_gain":c["net_gain"],

            "true_old_wrong":
                old["wrong"],

            "true_new_wrong":
                new["wrong"],

            "true_new_bridge":
                new["bridge"],

            "true_net_gain":
                old["wrong"]-new["wrong"]
        })

    return pd.DataFrame(rows)


def evaluate(A,removed,added,coarse,fine,seed):

    p4 = spectral(A,4,seed)

    p20 = spectral(A,20,seed)

    old = edge_quality(
        removed,coarse,fine
    )

    new = edge_quality(
        added,coarse,fine
    )

    e = A.tocoo()

    sc = coarse[e.row] == coarse[e.col]

    sf = fine[e.row] == fine[e.col]

    total = e.data.sum()

    return {
        "ARI_K4":
            adjusted_rand_score(coarse,p4),

        "ARI_K20":
            adjusted_rand_score(fine,p20),

        "NMI_K4":
            normalized_mutual_info_score(
                coarse,p4
            ),

        "NMI_K20":
            normalized_mutual_info_score(
                fine,p20
            ),

        "coarse_purity":
            e.data[sc].sum()/total,

        "fine_purity":
            e.data[sf].sum()/total,

        "bridge_mass":
            e.data[sc & ~sf].sum()/total,

        "removed_wrong":
            old["wrong"],

        "added_wrong":
            new["wrong"],

        "added_bridge":
            new["bridge"],

        "true_net_gain":
            old["wrong"]-new["wrong"]
    }


# ========================================
# 9. Main experiment
# ========================================

records = []

audit_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        groups,q = load_route(seed)

        bank = candidate_bank(
            groups,q,seed
        )

        rng = np.random.default_rng(
            seed+10000
        )

        # Strict acceptance test.
        # No ground-truth labels accessed.

        eligible = [
            i for i,c in enumerate(bank)
            if c["min_new"] >= THRESHOLD
            and c["net_gain"] >= -TOLERANCE
        ]

        eligible.sort(
            key=lambda i:(
                bank[i]["min_new"],
                bank[i]["net_gain"]
            ),
            reverse=True
        )

        selective = select_plan(
            bank,
            eligible,
            MAX_STEPS
        )

        random = select_plan(
            bank,
            rng.permutation(len(bank)),
            MAX_STEPS
        )

        # Both policies receive the same
        # realized edge-replacement budget.

        count = min(
            len(selective),
            len(random)
        )

        selective = selective[:count]

        random = random[:count]

        print(
            "Seed:",seed,
            "Eligible:",len(eligible),
            "Feasible selective switches:",
            count,
            "Maximum achievable dose:",
            4*count/M,
            flush=True
        )

        # All selection decisions are frozen
        # before reference labels are accessed.

        coarse = pd.Categorical(
            meta.annot_type
        ).codes

        fine = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (coarse>=0).all()
        assert (fine>=0).all()

        audit = audit_candidates(
            bank,coarse,fine
        )

        audit.to_csv(
            OUT/f"candidate_audit_{seed}.csv",
            index=False
        )

        # Audit ranking quality under
        # three different proxy scores.

        for score in [
            "region_score",
            "min_new",
            "net_gain"
        ]:

            ranked = audit.sort_values(
                score,
                ascending=False
            )

            for fraction in [
                .01,.05,.10,.25,1.0
            ]:

                n = max(
                    1,
                    int(len(ranked)*fraction)
                )

                top = ranked.head(n)

                audit_records.append({
                    "seed":seed,
                    "ranking":score,
                    "fraction":fraction,
                    "n_candidates":n,

                    "true_old_wrong":
                        top.true_old_wrong.mean(),

                    "true_new_wrong":
                        top.true_new_wrong.mean(),

                    "true_new_bridge":
                        top.true_new_bridge.mean(),

                    "true_net_gain":
                        top.true_net_gain.mean()
                })

        if eligible:

            accepted = audit.iloc[eligible]

            audit_records.append({
                "seed":seed,
                "ranking":"Accepted",

                "fraction":
                    len(eligible)/len(bank),

                "n_candidates":
                    len(eligible),

                "true_old_wrong":
                    accepted.true_old_wrong.mean(),

                "true_new_wrong":
                    accepted.true_new_wrong.mean(),

                "true_new_bridge":
                    accepted.true_new_bridge.mean(),

                "true_net_gain":
                    accepted.true_net_gain.mean()
            })

        # Graph experiments.

        for target_dose in DOSES:

            steps = min(
                int(M*target_dose/4),
                count
            )

            actual_dose = 4*steps/M

            for policy,plan in [
                ("Random",random[:steps]),
                ("Selective",selective[:steps])
            ]:

                removed_reference = None

                for kind in [
                    "within","bridge"
                ]:

                    A,removed,added = (
                        graph_from_plan(
                            plan,kind
                        )
                    )

                    if removed_reference is None:

                        removed_reference = removed

                    else:

                        assert (
                            removed
                            == removed_reference
                        )

                    row = {
                        "seed":seed,
                        "target_dose":target_dose,
                        "actual_dose":actual_dose,
                        "policy":policy,
                        "kind":kind,

                        "removed_edges":
                            len(removed),

                        **evaluate(
                            A,removed,added,
                            coarse,fine,seed
                        )
                    }

                    records.append(row)

                    print(
                        seed,
                        target_dose,
                        "actual=",
                        round(actual_dose,5),
                        policy,kind,
                        "K4=",
                        round(row["ARI_K4"],5),
                        "wrong=",
                        round(
                            row["added_wrong"],5
                        ),
                        flush=True
                    )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )


# ========================================
# 10. Summaries
# ========================================

audit_df = pd.DataFrame(audit_records)

audit_df.to_csv(
    OUT/"candidate_ranking.csv",
    index=False
)

regular = audit_df[
    audit_df.ranking != "Accepted"
]

audit_summary = regular.groupby(
    ["ranking","fraction"]
)[[
    "true_old_wrong",
    "true_new_wrong",
    "true_new_bridge",
    "true_net_gain"
]].mean()

audit_summary.to_csv(
    OUT/"candidate_ranking_summary.csv"
)

print("\n===== E27 CANDIDATE AUDIT =====")

print(
    audit_summary.round(6)
    .to_string()
)

print("\n===== ACCEPTED CANDIDATES =====")

print(
    audit_df[
        audit_df.ranking=="Accepted"
    ].round(6).to_string(index=False)
)

df = pd.DataFrame(records)

cols = [
    "actual_dose",
    "ARI_K4",
    "ARI_K20",
    "NMI_K4",
    "NMI_K20",
    "coarse_purity",
    "bridge_mass",
    "removed_wrong",
    "added_wrong",
    "added_bridge",
    "true_net_gain"
]

summary = df.groupby(
    ["target_dose","policy","kind"]
)[cols].mean()

summary.to_csv(
    OUT/"summary.csv"
)

print("\n===== E27 SELECTIVE REPAIR =====")

print(
    summary.round(6)
    .to_string()
)

print("\nFinished:",OUT)

