from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

E61 = Path(
    "results/E61_local_evidence/20261201_132239"
)

E51 = Path(
    "results/E51_spatial_capacity/20261129_145749"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1]

OUT = Path("results/E62_hierarchy_audit")

SEEDS = [42, 123, 2026, 314, 2718, 1618]

meta = pd.read_csv(
    E14, dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)

fine = meta.fine_annot_type.astype(str).to_numpy()
coarse = meta.annot_type.astype(str).to_numpy()

N = len(ids)

assert N == 3798
assert len(np.unique(fine)) == 20

# Verify that fine classes are nested.
nesting = meta.groupby(
    "fine_annot_type"
).annot_type.nunique()

assert (nesting == 1).all()

# ------------------------------------------
# Physical spatial neighborhood
# ------------------------------------------

sp = pd.read_csv(
    E51/"spots.csv.gz",
    dtype={"barcode": str}
)

sp = sp[
    (sp.seed == 42)
    & (sp.source == "CrossFrozen")
    & (sp.policy == "Uniform")
]

xy = sp.set_index("barcode").loc[
    ids, ["x", "y"]
].to_numpy()

dist, neighbors = cKDTree(xy).query(xy, k=7)

dist = dist[:, 1:]
neighbors = neighbors[:, 1:]

spacing = np.median(dist[:, 0])
valid = dist <= 1.35*spacing

# ------------------------------------------
# Hierarchical neighborhood audit
# ------------------------------------------

def audit(neighbors, valid, view, seed):

    same_fine = (
        fine[neighbors] == fine[:, None]
    ) & valid

    same_coarse = (
        coarse[neighbors] == coarse[:, None]
    ) & valid

    assert not (
        same_fine & ~same_coarse
    ).any()

    records = []

    for name in np.unique(fine):

        take = fine == name

        total = valid[take].sum()

        f = same_fine[take].sum()
        c = same_coarse[take].sum()

        records.append({
            "seed": seed,
            "view": view,
            "class": name,
            "coarse": coarse[take][0],
            "size": int(take.sum()),

            "FinePurity":
                f/total if total else np.nan,

            "CoarsePurity":
                c/total if total else np.nan,

            "WithinCoarseFinePurity":
                f/c if c else np.nan,

            "SameCoarseWrongFine":
                (c-f)/total if total else np.nan,

            "DifferentCoarse":
                (total-c)/total if total else np.nan
        })

    return records


records = audit(
    neighbors, valid, "Spatial", -1
)

for seed in SEEDS:

    with np.load(
        E61/f"UniformStart_Global_{seed}.npz"
    ) as f:

        assert np.array_equal(
            f["barcode"].astype(str), ids
        )

        for view in ["B", "C"]:

            nn = f[f"neighbors_{view}"]

            records.extend(
                audit(
                    nn,
                    np.ones_like(nn, dtype=bool),
                    "RNA_"+view,
                    seed
                )
            )

df = pd.DataFrame(records)

df.to_csv(
    OUT/"class_audit.csv", index=False
)

metrics = [
    "FinePurity",
    "CoarsePurity",
    "WithinCoarseFinePurity",
    "SameCoarseWrongFine",
    "DifferentCoarse"
]

summary = df.groupby(
    ["class", "coarse", "view"]
)[metrics].mean()

print("\n===== E62 HIERARCHICAL PURITY =====")
print(summary.round(5).to_string())

print("\n===== E62 SPATIAL VS MOLECULAR =====")

rna = df[
    df.view.str.startswith("RNA")
].groupby("class")[metrics].mean()

spatial = df[
    df.view == "Spatial"
].set_index("class")[metrics]

comparison = pd.DataFrame({
    "RNA_Fine": rna.FinePurity,
    "RNA_Coarse": rna.CoarsePurity,
    "RNA_ConditionalFine":
        rna.WithinCoarseFinePurity,
    "Spatial_Fine": spatial.FinePurity,
    "Spatial_Coarse": spatial.CoarsePurity,
    "SpatialAdvantage":
        spatial.FinePurity-rna.FinePurity
})

comparison.to_csv(
    OUT/"comparison.csv"
)

print(
    comparison.sort_values(
        "SpatialAdvantage",
        ascending=False
    ).round(5).to_string()
)

print("\nFinished:", OUT)
