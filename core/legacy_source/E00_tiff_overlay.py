from pathlib import Path
import subprocess
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("data/geo/raw")
OUT = Path("results/E00_registration")

xls = pd.ExcelFile(
    "data/metadata/"
    "Tissue_Positionson_Full_resolution_Image.xlsx"
)

for sample in ["M1", "M2", "M3"]:

    tif = next(
        Path("data/images").glob(f"* - {sample}.tif")
    )

    sheet = next(
        s for s in xls.sheet_names
        if s.split("_")[1] == sample
    )

    prefix = "_".join(sheet.split("_")[:2])

    df = pd.read_excel(xls, sheet_name=sheet)

    ann = pd.read_csv(
        ROOT / f"{prefix}_pathologist_annotations.csv.gz",
        keep_default_na=False
    ).rename(columns={"Barcode": "barcode"})

    df = df.merge(
        ann, on="barcode", validate="one_to_one"
    )

    width = int(subprocess.check_output([
        "vipsheader", "-f", "width", str(tif)
    ]))

    height = int(subprocess.check_output([
        "vipsheader", "-f", "height", str(tif)
    ]))

    scale = min(1.0, 2400 / max(width, height))

    thumb = OUT / f"{sample}_tiff_thumbnail.jpg"

    subprocess.run([
        "vips", "resize",
        str(tif), str(thumb), str(scale)
    ], check=True)

    img = Image.open(thumb).convert("RGB")

    sx = img.width / width
    sy = img.height / height

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    labels = sorted(df["Annotations"].unique())
    cmap = plt.get_cmap("tab20", len(labels))

    for ax, swapped in zip(axes, [False, True]):

        xcol = "pixel_y" if swapped else "pixel_x"
        ycol = "pixel_x" if swapped else "pixel_y"

        x = df[xcol]
        y = df[ycol]

        inside = (
            (x >= 0) & (x < width) &
            (y >= 0) & (y < height)
        )

        print(sample, xcol, ycol,
              "Inside image:", f"{inside.mean():.2%}")

        ax.imshow(img)

        for j, label in enumerate(labels):
            mask = df["Annotations"].eq(label)

            ax.scatter(
                x[mask] * sx,
                y[mask] * sy,
                s=7,
                color=cmap(j),
                alpha=0.65,
                label=label or "Unlabeled"
            )

        ax.set_xlim(0, img.width)
        ax.set_ylim(img.height, 0)
        ax.set_title(f"{sample}: {xcol}, {ycol}")
        ax.axis("off")

    axes[1].legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left", fontsize=8
    )

    fig.savefig(
        OUT / f"{sample}_TIFF_overlay.png",
        dpi=160, bbox_inches="tight"
    )

    plt.close(fig)

print("TIFF overlay audit finished.")
