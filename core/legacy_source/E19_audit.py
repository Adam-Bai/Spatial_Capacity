import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyvips

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data/geo/raw")
IMAGES = Path("data/images")
OUT = Path("results/E19_all/registration")

OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = [
    f"M{i}" for i in range(1, 17)
    if i != 12
]

workbook = Path(
    "data/metadata/Tissue_Positionson_Full_resolution_Image.xlsx"
)

xls = pd.ExcelFile(workbook)

files = [
    p for p in IMAGES.rglob("*")
    if p.suffix.lower() in [".tif", ".tiff"]
]

records = []

for sample in SAMPLES:

    pattern = rf"(?<![A-Za-z0-9]){sample}(?![0-9])"

    images = [
        p for p in files
        if re.search(pattern, p.stem)
    ]

    h5files = list(ROOT.glob(
        f"*_{sample}_filtered_feature_bc_matrix.h5"
    ))

    sheets = [
        s for s in xls.sheet_names
        if re.search(pattern, s)
    ]

    assert len(images) == 1, (sample, images)
    assert len(h5files) == 1, (sample, h5files)
    assert len(sheets) == 1, (sample, sheets)

    image_path = images[0]
    h5path = h5files[0]

    with h5py.File(h5path, "r") as f:

        barcodes = np.array([
            b.decode()
            for b in f["matrix/barcodes"][:]
        ])

        matrix_shape = tuple(
            f["matrix/shape"][:]
        )

    coord = pd.read_excel(
        workbook,
        sheet_name=sheets[0]
    )

    coord.columns = (
        coord.columns.astype(str)
        .str.strip().str.lower()
    )

    coord["barcode"] = (
        coord.barcode.astype(str).str.strip()
    )

    assert not coord.barcode.duplicated().any()

    coord = coord.set_index(
        "barcode"
    ).reindex(barcodes)

    # Same orientation convention as M1-M3.
    # Must be checked visually on every slide.

    x = coord.pixel_y.to_numpy(dtype=float)
    y = coord.pixel_x.to_numpy(dtype=float)

    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    image = pyvips.Image.new_from_file(
        str(image_path),
        access="random"
    )

    inside = (
        (x >= 0) & (x < image.width)
        & (y >= 0) & (y < image.height)
    )

    assert inside.all(), (
        sample,
        "Coordinates outside TIFF",
        int((~inside).sum())
    )

    # Estimate physical calibration from
    # adjacent Visium spot centers.

    from scipy.spatial import cKDTree

    xy = np.column_stack([x, y])

    distance, _ = cKDTree(xy).query(
        xy, k=2
    )

    nearest = distance[:, 1]

    pitch = np.median(nearest)

    assert pitch > 0

    # Visium center-to-center spacing: 100 um

    pixels_per_um = pitch / 100.0

    pd.DataFrame({
        "barcode": barcodes,
        "x": x,
        "y": y
    }).to_csv(
        OUT / f"{sample}_coordinates.csv",
        index=False
    )

    records.append({
        "sample": sample,
        "image": str(image_path),
        "h5": str(h5path),
        "sheet": sheets[0],
        "spots": len(barcodes),
        "genes": matrix_shape[0],
        "width": image.width,
        "height": image.height,
        "bands": image.bands,
        "pixel_format": image.format,
        "pitch_px": pitch,
        "pixels_per_um": pixels_per_um,
        "inside_fraction": inside.mean()
    })

    # Registration preview

    scale = min(
        1.0,
        1400 / max(image.width, image.height)
    )

    thumbnail = image.resize(scale)

    arr = np.ndarray(
        buffer=thumbnail.write_to_memory(),
        dtype=np.uint8,
        shape=(
            thumbnail.height,
            thumbnail.width,
            thumbnail.bands
        )
    ) if thumbnail.format == "uchar" else None

    if arr is not None:

        fig, ax = plt.subplots(
            figsize=(12, 12)
        )

        ax.imshow(arr[:, :, :3])

        ax.scatter(
            x * thumbnail.width / image.width,
            y * thumbnail.height / image.height,
            s=2,
            c="cyan",
            alpha=0.6
        )

        ax.set_title(
            f"{sample}: {len(barcodes)} spots"
        )

        ax.axis("off")

        fig.savefig(
            OUT / f"{sample}_registration.jpg",
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

    print(
        sample,
        "spots:", len(barcodes),
        "TIFF:", image.width, image.height,
        "pitch:", round(pitch, 2),
        "inside:", inside.mean(),
        flush=True
    )

manifest = pd.DataFrame(records)

manifest.to_csv(
    OUT / "manifest.csv",
    index=False
)

print("\n===== E19 DATA MANIFEST =====")

print(
    manifest[[
        "sample",
        "spots",
        "genes",
        "width",
        "height",
        "pixels_per_um",
        "inside_fraction"
    ]].to_string(index=False)
)

print("Total spots:", manifest.spots.sum())
print("Total slides:", len(manifest))

print("Output:", OUT)
