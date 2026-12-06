import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyvips

import torch
import torch.nn.functional as F

from PIL import Image
from transformers import AutoModel, AutoImageProcessor

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples", nargs="+", required=True
)

parser.add_argument(
    "--batch-size", type=int, default=16
)

args = parser.parse_args()

ROOT = Path("results/E19_all")
REG = ROOT / "registration"

OUT = ROOT / "histology"
OUT.mkdir(parents=True, exist_ok=True)

MODEL = Path("models/phikon-v2")

SCALES = [55, 100, 200, 400, 800]

DEVICE = torch.device("cuda")

assert torch.cuda.is_available()

manifest = pd.read_csv(
    REG / "manifest.csv"
).set_index("sample")

processor = AutoImageProcessor.from_pretrained(
    MODEL,
    local_files_only=True
)

model = AutoModel.from_pretrained(
    MODEL,
    local_files_only=True
).to(DEVICE).eval()

model.requires_grad_(False)

print("GPU:", torch.cuda.get_device_name(0))

def crop_patch(image, x, y, side):

    left = int(round(x-side/2))
    top = int(round(y-side/2))

    right = left + side
    bottom = top + side

    x0 = max(left, 0)
    y0 = max(top, 0)

    x1 = min(right, image.width)
    y1 = min(bottom, image.height)

    assert x1 > x0 and y1 > y0

    patch = image.crop(
        x0, y0, x1-x0, y1-y0
    )

    if patch.hasalpha():

        patch = patch.flatten(
            background=[255, 255, 255]
        )

    assert patch.format == "uchar"
    assert patch.bands == 3

    # Pad patches crossing the slide boundary.

    if patch.width != side or patch.height != side:

        patch = patch.embed(
            x0-left,
            y0-top,
            side,
            side,
            extend="white"
        )

    arr = np.ndarray(
        buffer=patch.write_to_memory(),
        dtype=np.uint8,
        shape=(side, side, 3)
    )

    return Image.fromarray(arr).resize(
        (224, 224),
        Image.Resampling.BICUBIC
    )


for sample in args.samples:

    row = manifest.loc[sample]

    dest = OUT / sample
    dest.mkdir(parents=True, exist_ok=True)

    coord = pd.read_csv(
        REG / f"{sample}_coordinates.csv"
    )

    n = len(coord)

    image = pyvips.Image.new_from_file(
        row.image,
        access="random"
    )

    image = image.tilecache(
        tile_width=256,
        tile_height=256,
        max_tiles=512,
        threaded=True
    )

    features = np.zeros(
        (n, len(SCALES), 1024),
        dtype=np.float32
    )

    print(
        "\n===== SAMPLE", sample, "=====",
        flush=True
    )

    for s, scale in enumerate(SCALES):

        side = max(
            1,
            round(scale * row.pixels_per_um)
        )

        partial = dest / f"scale_{scale}.npy"

        # Resume completed scales.

        if partial.exists():

            cached = np.load(partial)

            assert cached.shape == (n, 1024)
            assert np.isfinite(cached).all()

            features[:, s] = cached
            continue

        with torch.inference_mode():

            for start in range(
                0, n, args.batch_size
            ):

                stop = min(
                    start + args.batch_size, n
                )

                patches = [

                    crop_patch(
                        image,
                        coord.x.iloc[i],
                        coord.y.iloc[i],
                        side
                    )

                    for i in range(start, stop)
                ]

                batch = processor(
                    images=patches,
                    return_tensors="pt"
                )

                pixels = batch[
                    "pixel_values"
                ].to(DEVICE)

                output = model(
                    pixel_values=pixels
                )

                z = output.last_hidden_state[:, 0]

                assert torch.isfinite(z).all()
                assert z.shape[1] == 1024

                features[start:stop, s] = (
                    z.float().cpu().numpy()
                )

                print(
                    f"{sample} {scale}um "
                    f"{stop}/{n} "
                    f"({100*stop/n:.1f}%)",
                    flush=True
                )

        np.save(
            partial,
            features[:, s]
        )

    assert np.isfinite(features).all()

    np.savez_compressed(
        dest / "multiscale_features.npz",
        embedding=features,
        barcode=coord.barcode.astype(str).to_numpy(
            dtype=str
        ),
        scales=np.asarray(SCALES)
    )

    print(
        "Finished:", sample,
        "Shape:", features.shape,
        flush=True
    )

    del image

print("E19 histology extraction finished.")
