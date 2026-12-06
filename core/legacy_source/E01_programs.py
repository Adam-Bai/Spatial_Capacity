from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

ROOT = Path("data/geo/raw")
OUT = Path("results/E01_programs")

DEPTH = 1000
REPEATS = 5
rng = np.random.default_rng(42)

PROGRAMS = {
    "epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19"
    ],
    "basal": [
        "KRT5", "KRT14", "KRT17", "TP63"
    ],
    "proliferation": [
        "MKI67", "TOP2A", "PCNA", "CCNB1"
    ],
    "fibroblast": [
        "COL1A1", "COL1A2", "DCN", "LUM"
    ],
    "mesenchymal": [
        "VIM", "FN1", "ZEB1", "SNAI2"
    ],
    "T_cell": [
        "CD3D", "CD3E", "TRAC", "CD8A"
    ],
    "B_cell": [
        "MS4A1", "CD79A", "CD79B", "CD19"
    ],
    "myeloid": [
        "LYZ", "CD68", "CD163", "CSF1R"
    ],
    "adipocyte": [
        "ADIPOQ", "PLIN1", "FABP4", "LEP"
    ],
    "endothelial": [
        "PECAM1", "VWF", "CLDN5", "FLT1"
    ]
}

panel = sorted({
    g for gs in PROGRAMS.values() for g in gs
})

qc = pd.read_csv(
    "results/E01_qc/spot_qc.csv",
    keep_default_na=False
)

frames = []
coverage = []

for path in sorted(
    ROOT.glob("*_filtered_feature_bc_matrix.h5")
):

    sample = path.name.split("_")[1]
    print(f"\n========== {sample} ==========", flush=True)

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
            g.decode() for g in m["features/name"][:]
        ])

        barcodes = [
            b.decode() for b in m["barcodes"][:]
        ]

        if "feature_type" in m["features"]:
            types = np.array([
                g.decode()
                for g in m["features/feature_type"][:]
            ])

            keep = types == "Gene Expression"
            X = X[keep, :].tocsc()
            genes = genes[keep]

    total = np.asarray(
        X.sum(axis=0, dtype=np.int64)
    ).ravel()

    # 提取标记基因，避免稠密化整个表达矩阵
    counts = np.zeros(
        (len(barcodes), len(panel)),
        dtype=np.int64
    )

    present = set(genes)

    for j, gene in enumerate(panel):
        ix = np.flatnonzero(genes == gene)

        if len(ix):
            counts[:, j] = np.asarray(
                X[ix, :].sum(axis=0)
            ).ravel()

    df = pd.DataFrame({
        "sample": sample,
        "barcode": barcodes,
        "umi": total,
        "depth_eligible": total >= DEPTH
    })

    normalized = np.log1p(
        counts * DEPTH /
        np.maximum(total[:, None], 1)
    )

    # 等深度下采样：重复5次
    down = np.full(
        (len(barcodes), len(panel)),
        np.nan
    )

    for i in np.flatnonzero(total >= DEPTH):

        # 标记基因之外的所有RNA作为剩余类别
        pool = np.append(
            counts[i],
            total[i] - counts[i].sum()
        )

        draws = rng.multivariate_hypergeometric(
            pool,
            DEPTH,
            size=REPEATS
        )

        down[i] = np.log1p(
            draws[:, :-1]
        ).mean(axis=0)

    for name, gs in PROGRAMS.items():

        available = [g for g in gs if g in present]
        ix = [panel.index(g) for g in available]

        coverage.append({
            "sample": sample,
            "program": name,
            "available": len(available),
            "expected": len(gs)
        })

        if not ix:
            df[name] = np.nan
            df[name + "_depth1000"] = np.nan
            continue

        df[name] = normalized[:, ix].mean(axis=1)
        df[name + "_depth1000"] = down[:, ix].mean(axis=1)

    meta = qc.loc[
        qc["sample"] == sample,
        [
            "sample", "barcode",
            "label_normalized",
            "label_valid", "label_review",
            "detected_genes", "pct_mt"
        ]
    ]

    df = df.merge(
        meta,
        on=["sample", "barcode"],
        validate="one_to_one"
    )

    assert len(df) == len(barcodes)

    frames.append(df)

    print("Spots:", len(df))
    print("Depth eligible:", df.depth_eligible.sum())
    print("Retention:", f"{df.depth_eligible.mean():.2%}")

all_df = pd.concat(frames, ignore_index=True)

all_df.to_csv(
    OUT / "spot_programs.csv", index=False
)

pd.DataFrame(coverage).to_csv(
    OUT / "marker_coverage.csv", index=False
)

valid = all_df[
    all_df["label_valid"] &
    ~all_df["label_review"]
].copy()

program_names = list(PROGRAMS)
depth_names = [
    p + "_depth1000" for p in program_names
]

# 原始归一化程序得分
raw_summary = valid.groupby(
    "label_normalized"
)[program_names].median()

# 相同节点集合，便于公平比较
matched = valid[valid["depth_eligible"]]

matched_raw = matched.groupby(
    "label_normalized"
)[program_names].median()

depth_summary = matched.groupby(
    "label_normalized"
)[depth_names].median()

depth_summary.columns = program_names

raw_summary.to_csv(
    OUT / "label_programs_original.csv"
)

matched_raw.to_csv(
    OUT / "label_programs_matched.csv"
)

depth_summary.to_csv(
    OUT / "label_programs_depth1000.csv"
)

retention = valid.groupby(
    "label_normalized"
)["depth_eligible"].agg(["size", "sum", "mean"])

retention.to_csv(
    OUT / "label_depth_retention.csv"
)

# 保留样本内的类别比较
within_sample = matched.groupby(
    ["sample", "label_normalized"]
)[depth_names].median()

within_sample.to_csv(
    OUT / "within_sample_programs.csv"
)

print("\n========== ORIGINAL PROGRAMS ==========")
print(raw_summary.round(3).to_string())

print("\n========== EQUAL DEPTH PROGRAMS ==========")
print(depth_summary.round(3).to_string())

print("\n========== DEPTH RETENTION ==========")
print(retention.round(3).to_string())

print("\nE01.2 finished.")
