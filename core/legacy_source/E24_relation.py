from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

OUT = Path("results/E24_relation") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

SOURCES = {
    "M2": Path(
        "results/E23_scgpt/M2_20261126_182731"
    ),
    "BRCA1": Path(
        "results/E23_scgpt/BRCA1_20261126_183219"
    )
}

CONFIGS = [
    "Legacy1200",
    "Random512",
    "Random1200",
    "Random2400",
    "Random4096",
    "Repeat1200",
    "Top1200",
    "Ensemble1200"
]

BASELINE = "Random1200"

KS = [5, 10, 15, 20, 30]

records = []
edge_records = []
node_records = []


def load(source, config, ids=None):

    path = source / f"{config}_CLS.npz"

    with np.load(path, allow_pickle=False) as f:

        z = f["embedding"].astype(np.float64)

        bc = f["barcode"].astype(str)

    assert len(set(bc)) == len(bc)
    assert np.isfinite(z).all()

    if ids is not None:

        assert set(ids) == set(bc)

        order = pd.Index(bc).get_indexer(ids)

        assert (order >= 0).all()

        z = z[order]
        bc = bc[order]

    z /= np.maximum(
        np.linalg.norm(
            z, axis=1, keepdims=True
        ),
        1e-12
    )

    return z, bc


def knn(z, k):

    n = len(z)

    neighbors = []
    margins = []

    for start in range(0, n, 256):

        ii = np.arange(
            start, min(start+256, n)
        )

        # Same cosine clipping as E23.
        sim = np.maximum(
            z[ii] @ z.T, 0
        )

        rr = np.arange(len(ii))

        sim[rr, ii] = -np.inf

        idx = np.argpartition(
            -sim,
            kth=k-1,
            axis=1
        )[:, :k]

        kth = np.min(
            np.take_along_axis(
                sim, idx, axis=1
            ),
            axis=1
        )

        sim[rr[:, None], idx] = -np.inf

        next_score = sim.max(axis=1)

        neighbors.append(idx)
        margins.append(kth-next_score)

    return (
        np.concatenate(neighbors),
        np.concatenate(margins)
    )


def edges(neighbors):

    n, k = neighbors.shape

    directed = np.column_stack([
        np.repeat(np.arange(n), k),
        neighbors.ravel()
    ])

    undirected = np.unique(
        np.sort(directed, axis=1),
        axis=0
    )

    return undirected


def edge_keys(e, n):

    return (
        e[:, 0].astype(np.int64)*n
        + e[:, 1]
    )


def hierarchy_types(e, coarse, fine):

    i, j = e.T

    sf = fine[i] == fine[j]

    sc = coarse[i] == coarse[j]

    assert not np.any(sf & ~sc)

    return {
        "same_fine": sf.mean(),
        "same_coarse_diff_fine": (
            sc & ~sf
        ).mean(),
        "different_coarse": (~sc).mean()
    }


def load_brca_labels(ids):

    paths = sorted(
        Path("results/E14_brca1").glob(
            "BRCA1_coarse_*/aligned_metadata.csv"
        ),
        reverse=True
    )

    assert paths

    df = pd.read_csv(
        paths[0],
        dtype={"barcode": str}
    ).set_index("barcode")

    assert df.index.is_unique

    df = df.loc[ids]

    assert df[
        ["annot_type", "fine_annot_type"]
    ].notna().all().all()

    return (
        df["annot_type"].to_numpy(),
        df["fine_annot_type"].to_numpy()
    )


with threadpool_limits(limits=4):

    for sample, source in SOURCES.items():

        z0, ids = load(source, BASELINE)

        n = len(ids)

        if sample == "BRCA1":

            coarse, fine = load_brca_labels(ids)

        for k in KS:

            nn0, margin0 = knn(z0, k)

            e0 = edges(nn0)

            key0 = edge_keys(e0, n)

            for config in CONFIGS:

                z, _ = load(source, config, ids)

                nn, margin = knn(z, k)

                e = edges(nn)

                key = edge_keys(e, n)

                delta = np.linalg.norm(
                    z-z0, axis=1
                )

                overlap = np.array([
                    len(
                        np.intersect1d(a, b)
                    ) / k
                    for a, b in zip(nn0, nn)
                ])

                retained = np.intersect1d(
                    key0, key
                )

                added = np.setdiff1d(
                    key, key0
                )

                removed = np.setdiff1d(
                    key0, key
                )

                jaccard = (
                    len(retained) /
                    len(np.union1d(key0, key))
                )

                # Sufficient certificate:
                # gamma_i > 2*delta_i + 2*max(delta)

                bound = (
                    2*delta + 2*delta.max()
                )

                certified = margin0 > bound

                violations = np.sum(
                    certified & (overlap < 1)
                )

                assert violations == 0

                row = {
                    "sample": sample,
                    "config": config,
                    "k": k,

                    "mean_cosine": (
                        z*z0
                    ).sum(axis=1).mean(),

                    "mean_displacement": delta.mean(),

                    "median_knn_margin": (
                        np.median(margin)
                    ),

                    "neighbor_retention": (
                        overlap.mean()
                    ),

                    "all_neighbors_preserved": (
                        overlap == 1
                    ).mean(),

                    "edge_jaccard": jaccard,

                    "added_edges": len(added),

                    "removed_edges": len(removed),

                    "certified_fraction": (
                        certified.mean()
                    )
                }

                records.append(row)

                if sample == "BRCA1":

                    row.update(
                        hierarchy_types(
                            e, coarse, fine
                        )
                    )

                    for tag, keys in [
                        ("retained", retained),
                        ("added", added),
                        ("removed", removed)
                    ]:

                        if not len(keys):
                            continue

                        ee = np.column_stack([
                            keys // n,
                            keys % n
                        ])

                        edge_records.append({
                            "config": config,
                            "k": k,
                            "edge_type": tag,
                            "n_edges": len(keys),
                            **hierarchy_types(
                                ee, coarse, fine
                            )
                        })

                if k == 10:

                    for i in range(n):

                        node_records.append({
                            "sample": sample,
                            "config": config,
                            "barcode": ids[i],
                            "displacement": delta[i],
                            "baseline_margin": margin0[i],
                            "neighbor_retention": overlap[i],
                            "certified": certified[i]
                        })

                print(
                    sample,
                    config,
                    "k=", k,
                    "overlap=",
                    round(overlap.mean(), 4),
                    "Jaccard=",
                    round(jaccard, 4),
                    flush=True
                )

df = pd.DataFrame(records)

df.to_csv(
    OUT / "relation_summary.csv",
    index=False
)

pd.DataFrame(edge_records).to_csv(
    OUT / "hierarchy_edge_changes.csv",
    index=False
)

pd.DataFrame(node_records).to_csv(
    OUT / "node_stability.csv",
    index=False
)

print("\n===== RELATION STABILITY: K=10 =====")

print(
    df[df.k == 10]
    .round(5)
    .to_string(index=False)
)

print("\n===== BRCA1 HIERARCHICAL EDGES =====")

ed = pd.DataFrame(edge_records)

print(
    ed[ed.k == 10]
    .round(5)
    .to_string(index=False)
)

print("\nFinished:", OUT)
