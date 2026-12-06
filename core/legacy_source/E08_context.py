import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VIPS_CONCURRENCY"] = "2"

import argparse
import gzip
import io
import subprocess
import tempfile

from pathlib import Path
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel

try:
    import pyvips
except (ImportError, OSError):
    pyvips = None

# =====================================
# 0. Configuration
# =====================================

parser = argparse.ArgumentParser()

parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--limit", type=int, default=0)

args = parser.parse_args()

SAMPLE = "M2"
SCALES = [400, 800]

TIFF = Path(
    "data/images/V10A20-113 B - M2.tif"
)

EXCEL = Path(
    "data/metadata/"
    "Tissue_Positionson_Full_resolution_Image.xlsx"
)

MODEL = Path("models/phikon-v2")

ROOT = Path("data/geo/raw")

OUT = Path("results/E08_context") / (
    SAMPLE + "_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

CACHE = Path("data/cache")
CACHE.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")

assert torch.cuda.is_available()
assert TIFF.exists(), TIFF
assert EXCEL.exists(), EXCEL

print("GPU:", torch.cuda.get_device_name(0))
print("Output:", OUT)

# =====================================
# 1. Align barcodes and coordinates
# =====================================

h5path = next(
    ROOT.glob(
        f"*_{SAMPLE}_filtered_feature_bc_matrix.h5"
    )
)

prefix = h5path.name.replace(
    "_filtered_feature_bc_matrix.h5", ""
)

with h5py.File(h5path, "r") as f:

    barcodes = [
        b.decode()
        for b in f["matrix/barcodes"][:]
    ]

meta = pd.DataFrame({
    "barcode": barcodes
})

excel = pd.ExcelFile(EXCEL)

sheet = next(
    s for s in excel.sheet_names
    if "_M2_" in s
)

positions = pd.read_excel(
    EXCEL, sheet_name=sheet
)

positions.columns = [
    str(c).strip().lower()
    for c in positions.columns
]

positions["barcode"] = (
    positions["barcode"].astype(str).str.strip()
)

meta = meta.merge(
    positions[["barcode", "pixel_x", "pixel_y"]],
    on="barcode",
    validate="one_to_one"
)

# Verified coordinate convention
meta["tiff_x"] = meta.pixel_y.astype(float)
meta["tiff_y"] = meta.pixel_x.astype(float)

assert meta.barcode.tolist() == barcodes
assert len(meta) == 1848

def read_auto(path, **kwargs):

    with open(path, "rb") as f:
        magic = f.read(2)

    opener = (
        gzip.open
        if magic == b"\x1f\x8b"
        else open
    )

    with opener(path, "rt") as f:
        return pd.read_csv(f, **kwargs)

pos = read_auto(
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

for c in ["array_row", "array_col"]:

    pos[c] = pd.to_numeric(
        pos[c], errors="raise"
    ).astype(int)

meta = meta.merge(
    pos[["barcode", "array_row", "array_col"]],
    on="barcode",
    validate="one_to_one"
)

assert meta.barcode.tolist() == barcodes
assert np.isfinite(
    meta[["tiff_x", "tiff_y"]]
).all().all()

# =====================================
# 2. Physical scale calibration
# =====================================

lookup = {
    (r.array_row, r.array_col): i
    for i, r in meta.iterrows()
}

xy = meta[
    ["tiff_x", "tiff_y"]
].to_numpy()

distances = []

for i, r in meta.iterrows():

    for dr, dc in [
        (0, 2), (1, -1), (1, 1)
    ]:

        j = lookup.get((
            r.array_row + dr,
            r.array_col + dc
        ))

        if j is not None:

            distances.append(
                np.linalg.norm(xy[i] - xy[j])
            )

assert len(distances) > 100

pitch = np.median(distances)

# Standard Visium center-to-center pitch: 100 um
pixels_per_um = pitch / 100.0

print("Median spot pitch:", pitch, "pixels")
print("Pixels per micrometer:", pixels_per_um)
print("Pitch quantiles:",
      np.quantile(distances, [0.05, 0.5, 0.95]))

if np.quantile(distances, 0.95) / pitch > 1.15:
    raise RuntimeError("Unexpected spot spacing")

PATCH_SIZES = {
    s: max(1, int(round(s * pixels_per_um)))
    for s in SCALES
}

print("Patch sizes:", PATCH_SIZES)

pd.DataFrame([
    {
        "scale_um": s,
        "patch_pixels": p,
        "pixels_per_um": pixels_per_um
    }
    for s, p in PATCH_SIZES.items()
]).to_csv(
    OUT / "scale_calibration.csv",
    index=False
)

# =====================================
# 3. Prepare TIFF for random-access crops
# =====================================

def header(path, field):

    return subprocess.check_output(
        ["vipsheader", "-f", field, str(path)],
        text=True
    ).strip()

width = int(header(TIFF, "width"))
height = int(header(TIFF, "height"))

print("TIFF width:", width)
print("TIFF height:", height)

assert (
    (meta.tiff_x >= 0)
    & (meta.tiff_x < width)
    & (meta.tiff_y >= 0)
    & (meta.tiff_y < height)
).all()

fmt = header(TIFF, "format").lower()

if "uchar" not in fmt:

    raise RuntimeError(
        f"Unexpected TIFF pixel format: {fmt}"
    )

try:

    import tifffile

    with tifffile.TiffFile(TIFF) as tf:

        tiled = tf.pages[0].is_tiled

except ImportError:

    tiled = False

IMAGE_PATH = TIFF

if not tiled:

    IMAGE_PATH = CACHE / "M2_tiled.tif"

    if not IMAGE_PATH.exists():

        print("Creating random-access tiled TIFF...")

        temporary = CACHE / "M2_tiled.partial.tif"

        subprocess.run([
            "vips", "tiffsave",
            str(TIFF),
            str(temporary),
            "--tile",
            "--tile-width", "512",
            "--tile-height", "512",
            "--compression", "lzw",
            "--bigtiff"
        ], check=True)

        temporary.rename(IMAGE_PATH)

assert int(header(IMAGE_PATH, "width")) == width
assert int(header(IMAGE_PATH, "height")) == height

print("Image source:", IMAGE_PATH)

if pyvips is not None:

    vimg = pyvips.Image.new_from_file(
        str(IMAGE_PATH),
        access="random"
    )

    print("Crop backend: pyvips")

else:

    vimg = None
    print("Crop backend: vips CLI")

# =====================================
# 4. Crop pathology patches
# =====================================

tempdir = tempfile.TemporaryDirectory()

temp_png = Path(tempdir.name) / "crop.png"

def crop_patch(cx, cy, side):

    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))

    right = left + side
    bottom = top + side

    x0 = max(left, 0)
    y0 = max(top, 0)

    x1 = min(right, width)
    y1 = min(bottom, height)

    cw = x1 - x0
    ch = y1 - y0

    assert cw > 0 and ch > 0

    if vimg is not None:

        crop = vimg.crop(x0, y0, cw, ch)

        buffer = crop.write_to_buffer(".png")

        image = Image.open(io.BytesIO(buffer))

    else:

        subprocess.run([
            "vips", "crop",
            str(IMAGE_PATH),
            str(temp_png),
            str(x0), str(y0),
            str(cw), str(ch)
        ], check=True)

        image = Image.open(temp_png)

    rgba = image.convert("RGBA")
    image.close()

    # White padding outside image boundaries
    patch = Image.new(
        "RGB", (side, side), "white"
    )

    patch.paste(
        rgba,
        (x0 - left, y0 - top),
        rgba.getchannel("A")
    )

    padding_fraction = (
        1.0 - cw * ch / (side * side)
    )

    patch = patch.resize(
        (224, 224),
        Image.Resampling.BICUBIC
    )

    return patch, padding_fraction

# =====================================
# 5. Select spots
# =====================================

rng = np.random.default_rng(42)

if args.limit > 0:

    selected = np.sort(
        rng.choice(
            len(meta),
            size=min(args.limit, len(meta)),
            replace=False
        )
    )

    meta = meta.iloc[selected].reset_index(
        drop=True
    )

N = len(meta)

meta.to_csv(
    OUT / "spot_coordinates.csv", index=False
)

print("Selected spots:", N)

# =====================================
# 6. Offline model
# =====================================

processor = AutoImageProcessor.from_pretrained(
    str(MODEL),
    local_files_only=True
)

model = AutoModel.from_pretrained(
    str(MODEL),
    local_files_only=True
).to(device).eval()

model.requires_grad_(False)

def infer(patches):

    inputs = processor(
        images=patches,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.inference_mode():

        output = model(**inputs)

        z = output.last_hidden_state[:, 0, :]

    z = z.float().cpu().numpy()

    assert np.isfinite(z).all()

    return z

# =====================================
# 7. Extract multiscale features
# =====================================

features = []
audit = []

preview_idx = set(
    np.linspace(
        0, N - 1,
        min(8, N),
        dtype=int
    ).tolist()
)

preview = {}

for scale in SCALES:

    side = PATCH_SIZES[scale]

    print(
        f"\n===== {scale} um / {side} pixels =====",
        flush=True
    )

    H = np.empty(
        (N, 1024), dtype=np.float32
    )

    for start in range(0, N, args.batch_size):

        end = min(start + args.batch_size, N)

        patches = []

        for i in range(start, end):

            r = meta.iloc[i]

            patch, padding = crop_patch(
                r.tiff_x,
                r.tiff_y,
                side
            )

            patches.append(patch)

            audit.append({
                "barcode": r.barcode,
                "scale_um": scale,
                "padding_fraction": padding
            })

            if i in preview_idx:

                preview[(i, scale)] = patch.copy()

        H[start:end] = infer(patches)

        if start % (args.batch_size * 10) == 0:

            print(
                f"{scale} um: {end}/{N}",
                flush=True
            )

    features.append(H)

    np.savez_compressed(
        OUT / f"features_{scale}um.npz",
        embedding=H,
        barcode=meta.barcode.to_numpy(dtype=str)
    )

    print("Feature shape:", H.shape)
    print("Feature std:", H.std())

# =====================================
# 8. Save combined features
# =====================================

H = np.stack(features, axis=1)

assert H.shape == (N, len(SCALES), 1024)
assert np.isfinite(H).all()

np.savez_compressed(
    OUT / "multiscale_features.npz",
    embedding=H,
    barcode=meta.barcode.to_numpy(dtype=str),
    scales=np.array(SCALES)
)

pd.DataFrame(audit).to_csv(
    OUT / "patch_audit.csv", index=False
)

# =====================================
# 9. Preview montage
# =====================================

tile = 224
cell_h = 250

canvas = Image.new(
    "RGB",
    (tile * len(SCALES), cell_h * len(preview_idx) + 25),
    "white"
)

draw = ImageDraw.Draw(canvas)

for j, scale in enumerate(SCALES):

    draw.text(
        (j * tile + 5, 5),
        f"{scale} um",
        fill="black"
    )

for row, i in enumerate(sorted(preview_idx)):

    y0 = 25 + row * cell_h

    for j, scale in enumerate(SCALES):

        canvas.paste(
            preview[(i, scale)],
            (j * tile, y0)
        )

    draw.text(
        (5, y0 + tile + 3),
        str(meta.iloc[i].barcode),
        fill="black"
    )

canvas.save(OUT / "patch_preview.jpg", quality=95)

tempdir.cleanup()

print("\n===== FINISHED =====")
print("Combined shape:", H.shape)
print("Finite:", np.isfinite(H).all())
print("Output:", OUT)

