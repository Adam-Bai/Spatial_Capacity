
import argparse
import re
import sys
import subprocess

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


# ==========================================
# Configuration
# ==========================================

ROOT = Path.cwd()

RAW = ROOT / "data/geo/raw"
IMAGES = ROOT / "data/images"
CACHE = ROOT / "data/cache"

EXCEL = (
    ROOT
    / "data/metadata"
    / "Tissue_Positionson_Full_resolution_Image.xlsx"
)

OUT = ROOT / "results/E25_assets" / __import__("os").environ.get("E25_WORKER", "parallel")

LOGS = ROOT / "logs/E25"

OUT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples",
    nargs="+",
    default=["all"]
)

parser.add_argument(
    "--check-only",
    action="store_true"
)

args = parser.parse_args()


# ==========================================
# 1. Discover RNA and image assets
# ==========================================

rna_files = {}

for path in RAW.glob(
    "*_filtered_feature_bc_matrix.h5"
):

    match = re.search(
        r"_(M\d+)_filtered_feature",
        path.name
    )

    if match:

        sample = match.group(1)

        assert sample not in rna_files

        rna_files[sample] = path


image_files = {}

for path in IMAGES.glob("*.tif"):

    match = re.search(
        r" - (M\d+)b?\.tif$",
        path.name,
        re.IGNORECASE
    )

    if match:

        sample = match.group(1).upper()

        assert sample not in image_files, (
            f"Duplicate TIFF: {sample}"
        )

        image_files[sample] = path


samples = sorted(

    rna_files,

    key=lambda s: int(s[1:])
)

if args.samples != ["all"]:

    assert set(args.samples) <= set(samples)

    samples = args.samples


print("\n===== DATA INVENTORY =====")

for sample in samples:

    print(
        sample,
        "RNA: YES",
        "HE:",
        image_files[sample].name
        if sample in image_files
        else "MISSING"
    )


# ==========================================
# 2. Barcode checks
# ==========================================

def get_barcodes(sample):

    with h5py.File(
        rna_files[sample], "r"
    ) as f:

        ids = (
            f["matrix/barcodes"][:]
            .astype(str)
        )

    assert len(ids) == len(set(ids))

    return ids


def check_barcodes(ids, expected):

    ids = np.asarray(ids).astype(str)

    assert len(ids) == len(expected)

    assert len(set(ids)) == len(ids)

    assert set(ids) == set(expected)


# ==========================================
# 3. Check coordinate registration
# ==========================================

book = pd.ExcelFile(EXCEL)


def check_registration(sample, ids):

    sheets = [

        s for s in book.sheet_names

        if f"_{sample}_" in s
    ]

    assert len(sheets) == 1, (
        sample, sheets
    )

    table = pd.read_excel(

        book,

        sheet_name=sheets[0]
    )

    table.columns = (
        table.columns.astype(str).str.strip()
    )

    required = [

        "barcode",

        "pixel_x",

        "pixel_y"
    ]

    assert all(
        c in table.columns
        for c in required
    )

    table["barcode"] = (
        table["barcode"].astype(str).str.strip()
    )

    table = table.set_index("barcode")

    assert table.index.is_unique

    aligned = table.reindex(ids)

    assert aligned[
        ["pixel_x", "pixel_y"]
    ].notna().all().all()

    image = image_files[sample]

    width = int(

        subprocess.check_output(

            [
                "vipsheader",
                "-f", "width",
                str(image)
            ],

            text=True

        ).strip()
    )

    height = int(

        subprocess.check_output(

            [
                "vipsheader",
                "-f", "height",
                str(image)
            ],

            text=True

        ).strip()
    )

    # Preserve the M2 coordinate convention:
    # image x = Excel pixel_y
    # image y = Excel pixel_x

    x = aligned.pixel_y.to_numpy(float)
    y = aligned.pixel_x.to_numpy(float)

    inside = (

        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    inside_fraction = inside.mean()

    print(

        sample,

        "sheet:", sheets[0],

        "image size:", (width, height),

        "coordinate coverage:",
        round(inside_fraction, 5),

        flush=True
    )

    assert inside_fraction == 1.0, (
        f"{sample}: coordinate bounds mismatch"
    )

    return {

        "excel_sheet": sheets[0],

        "image_width": width,

        "image_height": height,

        "coordinate_coverage":
            inside_fraction
    }


# ==========================================
# 4. Validate existing feature artifacts
# ==========================================

def validate_phikon(path, ids, scales):

    with np.load(
        path, allow_pickle=False
    ) as f:

        check_barcodes(
            f["barcode"], ids
        )

        z = f["embedding"]

        assert z.shape == (
            len(ids),
            len(scales),
            1024
        ), z.shape

        assert np.isfinite(z).all()

        assert z.var() > 0

        scale_key = next(

            (
                key for key in [
                    "scales",
                    "scales_um",
                    "patch_scales_um"
                ]

                if key in f.files
            ),

            None
        )

        assert scale_key is not None, (
            f"Missing scale metadata: {f.files}"
        )

        assert np.array_equal(

            np.asarray(
                f[scale_key]
            ).ravel(),

            np.asarray(scales)
        )

    return True


def locate_phikon(stage, sample, ids, scales):

    historical = {

        ("E05_histology", "M2"):

            "M2_20261125_161926",

        ("E08_context", "M2"):

            "M2_20261125_183850"
    }

    key = (stage, sample)

    base = ROOT / "results" / stage

    if key in historical:

        candidates = [

            base

            / historical[key]

            / "multiscale_features.npz"
        ]

    else:

        candidates = sorted(

            base.glob(
                f"{sample}_*/multiscale_features.npz"
            ),

            reverse=True
        )

    for path in candidates:

        if not path.exists():
            continue

        try:

            validate_phikon(
                path, ids, scales
            )

            return path

        except Exception as exc:

            print(
                "Invalid asset:",
                path,
                repr(exc)
            )

    return None


def locate_scgpt(sample, ids):

    if sample == "M2":

        candidates = [

            ROOT
            / "results/E13_scgpt"
            / "M2_20261125_211249"
            / "rna_embeddings.npz"
        ]

    else:

        candidates = sorted(

            (ROOT / "results/E13_scgpt").glob(

                f"{sample}_*/rna_embeddings.npz"
            ),

            reverse=True
        )

    for path in candidates:

        try:

            with np.load(

                path,

                allow_pickle=False

            ) as f:

                check_barcodes(
                    f["barcode"], ids
                )

                z = f["embedding"]

                assert z.shape == (
                    len(ids), 512
                )

                assert np.isfinite(z).all()

                assert z.var() > 0

                info = {

                    "scgpt_path": str(
                        path.relative_to(ROOT)
                    ),

                    "scgpt_seed": (

                        str(f["seed"].tolist())

                        if "seed" in f.files

                        else "unknown"
                    ),

                    "scgpt_max_length": (

                        str(f["max_length"].tolist())

                        if "max_length" in f.files

                        else "unknown"
                    )
                }

                return info

        except Exception as exc:

            print(
                "Invalid scGPT:",
                path,
                repr(exc)
            )

    return {
        "scgpt_path": ""
    }


# ==========================================
# 5. Generate sample-specific copies
# Do not overwrite E05 or E08
# ==========================================

def generate_script(stage, sample):

    original = (
        ROOT / "scripts" / f"{stage}.py"
    )

    src = original.read_text()
    expected_n = len(get_barcodes(sample))
    src = src.replace("assert len(meta) == 1848", f"assert len(meta) == {expected_n}")
    print("Expected spots:", sample, expected_n, flush=True)

    replacements = {

        'SAMPLE = "M2"':

            f'SAMPLE = "{sample}"',

        "data/images/V10A20-113 B - M2.tif":

            str(
                image_files[sample]
                .relative_to(ROOT)
            ),

        'if "_M2_" in s':

            f'if "_{sample}_" in s',

        '"M2_tiled.tif"':

            f'"{sample}_tiled.tif"',

        '"M2_tiled.partial.tif"':

            f'"{sample}_tiled.partial.tif"'
    }

    for old, new in replacements.items():

        assert src.count(old) == 1, (
            stage, old
        )

        src = src.replace(old, new)

    # Catch unexpected hard-coded M2 paths.

    remaining = [

        (j + 1, line)

        for j, line in enumerate(
            src.splitlines()
        )

        if "M2" in line

        and not line.lstrip().startswith("#")
    ]

    if sample != "M2":

        assert not remaining, (
            stage, remaining
        )

    destination = (

        ROOT / "scripts"

        / f"_E25_{stage}_{sample}.py"
    )

    destination.write_text(src)

    compile(
        src,
        str(destination),
        "exec"
    )

    return destination


# ==========================================
# 6. Execute feature extraction
# ==========================================

def execute(stage, sample):

    script = generate_script(
        stage, sample
    )

    log = LOGS / (
        f"{stage}_{sample}.log"
    )

    print(

        "\n===== EXTRACTING",

        stage,

        sample,

        "=====",

        flush=True
    )

    with open(log, "w") as f:

        process = subprocess.Popen(

            [

                sys.executable,

                "-u",

                str(script)
            ],

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            text=True,

            cwd=ROOT,

            bufsize=1
        )

        for line in process.stdout:

            print(line, end="", flush=True)

            f.write(line)
            f.flush()

        code = process.wait()

    assert code == 0, (
        f"Extraction failed: {log}"
    )


# ==========================================
# 7. Main extraction loop
# ==========================================

manifest = []

for sample in samples:

    print(

        "\n===== SAMPLE",

        sample,

        "=====",

        flush=True
    )

    ids = get_barcodes(sample)

    row = {

        "sample": sample,

        "spots": len(ids),

        "rna_path": str(

            rna_files[sample]
            .relative_to(ROOT)
        ),

        "he_path": "",

        "local_path": "",

        "context_path": ""
    }

    row.update(
        locate_scgpt(sample, ids)
    )

    if sample not in image_files:

        row["status"] = "RNA_ONLY"

        manifest.append(row)

        continue

    row["he_path"] = str(

        image_files[sample]
        .relative_to(ROOT)
    )

    try:

        row.update(

            check_registration(
                sample, ids
            )
        )

        for stage, scales, key in [

            (
                "E05_histology",
                [55, 100, 200],
                "local_path"
            ),

            (
                "E08_context",
                [400, 800],
                "context_path"
            )
        ]:

            path = locate_phikon(

                stage,

                sample,

                ids,

                scales
            )

            if (

                path is None

                and not args.check_only
            ):

                execute(
                    stage, sample
                )

                path = locate_phikon(

                    stage,

                    sample,

                    ids,

                    scales
                )

                assert path is not None

            if path is not None:

                row[key] = str(

                    path.relative_to(ROOT)
                )

                print(

                    "Validated:",

                    path
                )

        row["status"] = (

            "COMPLETE"

            if (

                row["local_path"]

                and row["context_path"]

                and row["scgpt_path"]
            )

            else "PENDING"
        )

    except Exception as exc:

        row["status"] = "FAILED"

        row["error"] = repr(exc)

        print(

            "FAILED:",

            sample,

            repr(exc),

            flush=True
        )

    manifest.append(row)

    pd.DataFrame(manifest).to_csv(

        OUT / "manifest.csv",

        index=False
    )


# ==========================================
# 8. Final inventory
# ==========================================

df = pd.DataFrame(manifest)

df.to_csv(

    OUT / "manifest.csv",

    index=False
)

print("\n===== E25 ASSET SUMMARY =====")

print(

    df[

        [
            "sample",
            "spots",
            "status"
        ]

    ].to_string(index=False)
)

print("\nStatus counts:")

print(
    df.status.value_counts()
)

print("\nManifest:")

print(
    OUT / "manifest.csv"
)

