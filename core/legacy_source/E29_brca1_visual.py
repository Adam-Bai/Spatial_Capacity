import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from PIL import Image
from scipy.spatial import cKDTree
from transformers import AutoImageProcessor, AutoModel
from tqdm import tqdm

parser = argparse.ArgumentParser()

parser.add_argument(
    "--batch-size", type=int, default=16
)

args = parser.parse_args()

ROOT = Path("data/external/BRCA1")

OUT = Path("results/E29_brca1_visual")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = Path("models/phikon-v2")

SCALES = [55, 100, 200, 400, 800]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 1. Load and align spot coordinates
# ==========================================

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)

assert len(ids) == 3798
assert len(set(ids)) == len(ids)

positions = pd.read_csv(
    ROOT / "spatial/tissue_positions_list.csv",
    header=None,
    names=[
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pixel_row",
        "pixel_col"
    ],
    dtype={"barcode": str}
).set_index("barcode")

assert positions.index.is_unique

positions = positions.loc[ids]

assert (positions.in_tissue == 1).all()

xy = positions[
    ["pixel_col", "pixel_row"]
].to_numpy(dtype=float)

assert np.isfinite(xy).all()

with open(
    ROOT / "spatial/scalefactors_json.json"
) as f:
    scales = json.load(f)

# Visium spot centre spacing: 100 um.

dist, _ = cKDTree(xy).query(xy, k=2)

pitch = np.median(dist[:, 1])

pixels_per_um = pitch / 100.0

diameter_calibration = (
    scales["spot_diameter_fullres"] / 65.0
)

print("Spots:", len(ids))
print("Median spot pitch:", pitch)
print("Pixels per um:", pixels_per_um)

print(
    "Diameter-based pixels per um:",
    diameter_calibration
)

assert abs(
    pixels_per_um / diameter_calibration - 1
) < 0.15

# ==========================================
# 2. Load original TIFF
# ==========================================

image_path = ROOT / "images" / (
    "V1_Breast_Cancer_Block_A_Section_1_image.tif"
)

assert image_path.exists(), image_path

with tifffile.TiffFile(image_path) as tif:

    page = tif.pages[0]

    H, W = page.imagelength, page.imagewidth

    print("TIFF shape:", page.shape)
    print("TIFF dtype:", page.dtype)
    print("Tiled:", page.is_tiled)

print("Original image:", W, H)

assert xy[:,0].min() >= 0
assert xy[:,1].min() >= 0
assert xy[:,0].max() < W
assert xy[:,1].max() < H

# Prefer random-access libvips if available.

backend = None

try:

    import pyvips

    image = pyvips.Image.new_from_file(
        str(image_path),
        access="random"
    )

    assert image.width == W
    assert image.height == H

    backend = "pyvips"

except (ImportError, OSError):

    print("Using tifffile backend")

    try:

        image = tifffile.memmap(image_path)

    except (ValueError, OSError):

        image = tifffile.imread(
            image_path,
            key=0
        )

    assert image.ndim == 3

    if image.shape[0] in [3,4]:

        image = image.transpose(1,2,0)

    assert image.shape[:2] == (H,W)
    assert image.dtype == np.uint8

    backend = "numpy"

print("Image backend:", backend)

# ==========================================
# 3. Registration sanity check
# ==========================================

hires = Image.open(
    ROOT / "spatial/tissue_hires_image.png"
).convert("RGB")

s = scales["tissue_hires_scalef"]

expected = np.array([W,H]) * s

actual = np.array(hires.size)

print("Expected hires size:", expected)
print("Actual hires size:", actual)

assert np.max(
    np.abs(expected-actual)
) <= 3

# Save spot overlay for manual validation.

from PIL import ImageDraw

overlay = hires.copy()

draw = ImageDraw.Draw(overlay)

r = max(
    1,
    scales["spot_diameter_fullres"] * s / 2
)

for x,y in xy:

    x,y = x*s,y*s

    draw.ellipse(
        (x-r,y-r,x+r,y+r),
        outline=(0,255,0),
        width=1
    )

overlay.save(OUT / "registration_overlay.png")

# ==========================================
# 4. Multiscale crop function
# ==========================================

def crop_patch(x,y,size):

    size = max(1, int(size))

    x0 = int(round(x-size/2))
    y0 = int(round(y-size/2))

    x1 = x0+size
    y1 = y0+size

    ax = max(0,x0)
    ay = max(0,y0)

    bx = min(W,x1)
    by = min(H,y1)

    assert bx > ax and by > ay

    if backend == "pyvips":

        patch = image.crop(
            ax,ay,bx-ax,by-ay
        )

        if patch.bands > 3:

            patch = patch.extract_band(
                0,n=3
            )

        assert patch.format == "uchar"

        patch = np.frombuffer(
            patch.write_to_memory(),
            dtype=np.uint8
        ).reshape(
            by-ay,bx-ax,patch.bands
        )

    else:

        patch = image[
            ay:by,ax:bx,:3
        ]

    patch = Image.fromarray(
        patch
    ).convert("RGB")

    canvas = Image.new(
        "RGB",
        (size,size),
        (255,255,255)
    )

    canvas.paste(
        patch,
        (ax-x0,ay-y0)
    )

    return canvas.resize(
        (224,224),
        Image.Resampling.BICUBIC
    )


# ==========================================
# 5. Load frozen Phikon-v2
# ==========================================

processor = AutoImageProcessor.from_pretrained(
    MODEL,
    local_files_only=True
)

model = AutoModel.from_pretrained(
    MODEL,
    local_files_only=True
).to(DEVICE).eval()

print("Device:", DEVICE)

if DEVICE == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

# ==========================================
# 6. Extract and checkpoint each scale
# ==========================================

features = []

for um in SCALES:

    path = OUT / f"phikon_{um}um.npz"

    if path.exists():

        with np.load(path) as f:

            old_ids = f["barcode"].astype(str)

            assert np.array_equal(
                old_ids,ids
            )

            z = f["embedding"]

        assert z.shape == (len(ids),1024)
        assert np.isfinite(z).all()

        features.append(z)

        print("Reuse:",path)

        continue

    px = round(um*pixels_per_um)

    print(
        f"\nScale {um} um -> {px} px",
        flush=True
    )

    chunks = []

    for start in tqdm(
        range(0,len(ids),args.batch_size),
        desc=f"Phikon {um}um"
    ):

        coords = xy[
            start:start+args.batch_size
        ]

        patches = [
            crop_patch(x,y,px)
            for x,y in coords
        ]

        batch = processor(
            images=patches,
            return_tensors="pt"
        )

        batch = {
            k:v.to(DEVICE)
            for k,v in batch.items()
        }

        with torch.inference_mode():

            output = model(**batch)

            z = output.last_hidden_state[
                :,0,:
            ]

        z = z.float().cpu().numpy()

        assert z.shape[1] == 1024
        assert np.isfinite(z).all()

        chunks.append(z)

    z = np.concatenate(chunks,axis=0)

    assert z.shape == (len(ids),1024)

    np.savez_compressed(
        path,
        barcode=ids,
        embedding=z,
        scale_um=um,
        patch_pixels=px
    )

    features.append(z)

    print(
        "Saved:",path,z.shape,
        flush=True
    )

# ==========================================
# 7. Save complete multiscale tensor
# ==========================================

H5 = np.stack(features,axis=1)

assert H5.shape == (3798,5,1024)

np.savez_compressed(
    OUT / "multiscale_features.npz",
    barcode=ids,
    features=H5,
    scales_um=np.array(SCALES)
)

print("\n===== E29 VISUAL COMPLETE =====")

print("Shape:",H5.shape)
print("Finite:",np.isfinite(H5).all())

print(
    "Mean variance by scale:",
    H5.var(axis=0).mean(axis=1)
)

print("Output:",OUT)

