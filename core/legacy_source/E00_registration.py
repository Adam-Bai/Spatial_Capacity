from pathlib import Path
import gzip
import json
import io

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("data/geo/raw")
OUT = Path("results/E00_registration")

OUT.mkdir(parents=True, exist_ok=True)

XLS = pd.ExcelFile(
    "data/metadata/"
    "Tissue_Positionson_Full_resolution_Image.xlsx"
)


def read_bytes(path):
    data = path.read_bytes()

    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)

    return data


def read_csv(path, **kwargs):
    return pd.read_csv(
        io.BytesIO(read_bytes(path)),
        **kwargs
    )


records = []

for sheet in XLS.sheet_names:

    prefix = "_".join(sheet.split("_")[:2])
    sample = prefix.split("_")[1]

    excel = pd.read_excel(
        XLS, sheet_name=sheet
    )

    pos = read_csv(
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

    for col in pos.columns[1:]:
        pos[col] = pd.to_numeric(
            pos[col], errors="raise"
        )

    df = excel.merge(
        pos,
        on="barcode",
        validate="one_to_one"
    )

    assert len(df) == len(excel)

    # Excel 坐标
    X = df[["pixel_x", "pixel_y"]].to_numpy(
        dtype=float
    )

    # GEO 图像的列坐标和行坐标
    Y = df[["pixel_col", "pixel_row"]].to_numpy(
        dtype=float
    )

    Xh = np.column_stack([
        X, np.ones(len(X))
    ])

    # 留出20%的节点检查几何映射误差
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(df))
    cut = int(len(df) * 0.8)

    train = idx[:cut]
    test = idx[cut:]

    W, *_ = np.linalg.lstsq(
        Xh[train],
        Y[train],
        rcond=None
    )

    pred = Xh @ W

    err = np.linalg.norm(
        pred[test] - Y[test],
        axis=1
    )

    sf = json.loads(
        read_bytes(
            ROOT / f"{prefix}_scalefactors_json.json.gz"
        )
    )

    scale = sf["tissue_hires_scalef"]
    diameter = sf["spot_diameter_fullres"]

    median = np.median(err)
    p95 = np.percentile(err, 95)

    print(f"\n========== {sample} ==========")
    print("Matched:", len(df))
    print("Affine matrix:\n", W)
    print("Median error:", round(median, 3))
    print("P95 error:", round(p95, 3))
    print("P95 / spot diameter:", round(p95 / diameter, 4))

    records.append({
        "sample": sample,
        "spots": len(df),
        "median_error_px": median,
        "p95_error_px": p95,
        "p95_spot_ratio": p95 / diameter
    })

    np.save(
        OUT / f"{sample}_affine.npy",
        W
    )

    if sample not in ["M1", "M2", "M3"]:
        continue

    ann = read_csv(
        ROOT / f"{prefix}_pathologist_annotations.csv.gz",
        keep_default_na=False
    ).rename(columns={"Barcode": "barcode"})

    df = df.merge(
        ann,
        on="barcode",
        validate="one_to_one"
    )

    img = Image.open(io.BytesIO(
        read_bytes(
            ROOT / f"{prefix}_tissue_hires_image.png.gz"
        )
    )).convert("RGB")

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 8)
    )

    axes[0].imshow(img)
    axes[0].set_title(f"{sample}: H&E")
    axes[0].axis("off")

    axes[1].imshow(img)

    labels = sorted(
        df["Annotations"].unique()
    )

    cmap = plt.get_cmap(
        "tab20", len(labels)
    )

    for j, label in enumerate(labels):

        mask = df["Annotations"].eq(label)

        axes[1].scatter(
            df.loc[mask, "pixel_col"] * scale,
            df.loc[mask, "pixel_row"] * scale,
            s=9,
            alpha=0.65,
            color=cmap(j),
            label=label or "Unlabeled"
        )

    axes[1].set_title(
        f"{sample}: Pathologist annotation"
    )

    axes[1].set_xlim(0, img.width)
    axes[1].set_ylim(img.height, 0)
    axes[1].axis("off")

    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=8
    )

    fig.savefig(
        OUT / f"{sample}_annotation_overlay.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

pd.DataFrame(records).to_csv(
    OUT / "registration_summary.csv",
    index=False
)

print("\nE00 registration audit finished.")
