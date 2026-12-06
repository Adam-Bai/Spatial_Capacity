from pathlib import Path
import re
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

ROOT = Path("data/geo/raw")
OUT = Path("results/E01_qc")

frames = []

files = sorted(
    ROOT.glob("*_filtered_feature_bc_matrix.h5"),
    key=lambda p: int(
        re.search(r"_M(\d+)_", p.name)[1]
    )
)

for path in files:

    sample = path.name.split("_")[1]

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

        genes = np.array([
            g.decode()
            for g in m["features/name"][:]
        ])

        barcodes = [
            b.decode()
            for b in m["barcodes"][:]
        ]

        if "feature_type" in m["features"]:
            feature_types = np.array([
                x.decode()
                for x in m["features/feature_type"][:]
            ])

            keep = feature_types == "Gene Expression"

            X = X[keep, :].tocsc()
            genes = genes[keep]

    X.eliminate_zeros()

    total = np.asarray(
        X.sum(axis=0, dtype=np.int64)
    ).ravel()

    detected = X.getnnz(axis=0)

    mt_mask = np.char.startswith(
        np.char.upper(genes), "MT-"
    )

    mt_counts = np.asarray(
        X[mt_mask, :].sum(axis=0, dtype=np.int64)
    ).ravel()

    pct_mt = np.divide(
        mt_counts,
        total,
        out=np.zeros_like(total, dtype=float),
        where=total > 0
    ) * 100

    df = pd.DataFrame({
        "sample": sample,
        "barcode": barcodes,
        "total_umi": total,
        "detected_genes": detected,
        "pct_mt": pct_mt
    })

    ann = pd.read_csv(
        ROOT / path.name.replace(
            "filtered_feature_bc_matrix.h5",
            "pathologist_annotations.csv.gz"
        ),
        keep_default_na=False
    ).rename(columns={"Barcode": "barcode"})

    df = df.merge(
        ann, on="barcode", validate="one_to_one"
    )

    df["label_normalized"] = (
        df["Annotations"]
        .str.strip()
        .str.casefold()
        .str.replace("tumour", "tumor")
        .str.replace("artefacts", "artifacts")
    )

    df["label_valid"] = ~df[
        "label_normalized"
    ].isin(["", "artifacts", "tumor cells ?"])

    df["label_review"] = df[
        "label_normalized"
    ].str.contains(r"\*|\?", regex=True)

    frames.append(df)

    print(f"\n========== {sample} ==========")

    print(df[
        ["total_umi", "detected_genes", "pct_mt"]
    ].describe(
        percentiles=[.05, .25, .5, .75, .95]
    ).round(2).to_string())

all_df = pd.concat(frames, ignore_index=True)

all_df.to_csv(
    OUT / "spot_qc.csv", index=False
)

summary = all_df.groupby("sample").agg(
    spots=("barcode", "size"),
    median_umi=("total_umi", "median"),
    median_genes=("detected_genes", "median"),
    median_pct_mt=("pct_mt", "median")
)

summary.to_csv(OUT / "sample_qc_summary.csv")

print("\n========== ALL SAMPLES ==========")
print(summary.round(2).to_string())

valid = all_df[
    all_df["label_valid"] &
    ~all_df["label_review"]
]

label_summary = valid.groupby(
    "label_normalized"
).agg(
    spots=("barcode", "size"),
    median_umi=("total_umi", "median"),
    median_genes=("detected_genes", "median"),
    median_pct_mt=("pct_mt", "median")
)

label_summary.to_csv(
    OUT / "label_qc_summary.csv"
)

print("\n========== BY BIOLOGICAL LABEL ==========")
print(label_summary.round(2).to_string())
