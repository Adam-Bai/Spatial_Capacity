from pathlib import Path

import gzip
import numpy as np
import pandas as pd

ROOT = Path("data/external")
OUT = Path("results/E28_audit")

OUT.mkdir(parents=True, exist_ok=True)

records = []



def detect_compression(path):

    with open(path, "rb") as f:
        magic = f.read(2)

    return "gzip" if magic == b"\x1f\x8b" else None


def open_auto(path, mode="rt"):

    if detect_compression(path) == "gzip":
        return gzip.open(path, mode)

    return open(path, mode)


def grid_id(df):

    xy = df[["x", "y"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy()

    assert np.isfinite(xy).all()

    ij = np.rint(xy).astype(int)

    ids = pd.Index([
        f"{i}x{j}" for i,j in ij
    ])

    residual = np.abs(xy-ij).max()

    return ids, residual


# ==========================================
# 1. HER2ST
# ==========================================

root = ROOT / "HER2ST"

print("\n===== HER2ST =====")

label_files = sorted(
    root.glob("*_labeled_coordinates.tsv")
)

print("Annotated sections:", len(label_files))

for path in label_files:

    sample = path.name.split("_")[0]

    count_file = (
        root / "count-matrices"
        / f"{sample}.tsv.gz"
    )

    coord_file = (
        root / f"{sample}_selection.tsv.gz"
    )

    with gzip.open(count_file, "rt") as f:

        genes = f.readline().rstrip(
            "\r\n"
        ).split("\t")[1:]

    barcodes = pd.Index(
        pd.read_csv(
            count_file,
            sep="\t",
            usecols=[0]
        ).iloc[:,0].astype(str)
    )

    coords = pd.read_csv(
        coord_file, sep="\t"
    )

    labels = pd.read_csv(
        path, sep="\t"
    )

    coords = coords[
        coords.selected == 1
    ].copy()

    coords.index, coord_error = grid_id(
        coords
    )

    raw_label_rows = len(labels)

    xy_numeric = labels[["x", "y"]].apply(
        pd.to_numeric, errors="coerce"
    )

    finite_mask = np.isfinite(
        xy_numeric.to_numpy()
    ).all(axis=1)

    invalid = labels.loc[~finite_mask].copy()

    print("\nSample:", sample)
    print("Original annotation rows:", raw_label_rows)
    print("Missing coordinate rows:", len(invalid))

    if len(invalid):

        print(invalid.head(10).to_string(index=False))

        invalid.to_csv(
            OUT / f"{sample}_invalid_coordinates.csv",
            index=False
        )

    labels = labels.loc[finite_mask].copy()

    labels[["x", "y"]] = xy_numeric.loc[
        finite_mask
    ]

    if labels.empty:
        print("SKIP: no valid annotation coordinates")
        continue

    labels.index, label_error = grid_id(labels)

    common = (
        barcodes
        .intersection(coords.index)
        .intersection(labels.index)
    )

    valid = labels.loc[
        labels.index.isin(common)
    ].copy()

    valid_label = (
        valid.label
        .fillna("")
        .astype(str)
        .str.strip()
    )

    valid_mask = (
        valid_label.ne("")
        & valid_label.str.lower().ne(
            "undetermined"
        )
    )

    good = valid_label[valid_mask]

    print("\nSample:", sample)

    print("RNA spots:", len(barcodes))
    print("Genes:", len(genes))

    print("Selected coordinates:",len(coords))
    print("Annotation rows:",len(labels))

    print("RNA duplicates:",barcodes.duplicated().sum())
    print("Coordinate duplicates:",coords.index.duplicated().sum())
    print("Label duplicates:",labels.index.duplicated().sum())

    print("Duplicate gene names:",
          len(genes)-len(set(genes)))

    print("Coordinate rounding error:",coord_error)
    print("Label rounding error:",label_error)

    print("Triple match:",len(common))

    print("Valid labeled rows:",len(good))

    print("Label distribution:")
    print(good.value_counts().to_string())

    if coords.index.is_unique and labels.index.is_unique:

        if len(common):

            p = coords.loc[
                common,["pixel_x","pixel_y"]
            ].to_numpy()

            q = labels.loc[
                common,["pixel_x","pixel_y"]
            ].to_numpy()

            from scipy.spatial import cKDTree

            finite = (
                np.isfinite(p).all(axis=1)
                & np.isfinite(q).all(axis=1)
            )

            p = p[finite]
            q = q[finite]

            if len(p) >= 10:

                raw_error = np.linalg.norm(
                    p-q, axis=1
                )

                print(
                    "Raw pixel error:",
                    np.quantile(raw_error, [.5,.95,1])
                )

                rng = np.random.default_rng(42)

                order = rng.permutation(len(p))

                cut = int(.8 * len(p))

                train = order[:cut]
                test = order[cut:]

                X = np.column_stack([
                    p, np.ones(len(p))
                ])

                assert np.linalg.matrix_rank(
                    X[train]
                ) == 3

                T = np.linalg.lstsq(
                    X[train],
                    q[train],
                    rcond=None
                )[0]

                pred = X @ T

                error = np.linalg.norm(
                    pred-q, axis=1
                )

                spacing = cKDTree(q).query(
                    q,k=2
                )[0][:,1]

                spacing = np.median(spacing)

                print("Affine transform:")
                print(T)

                print(
                    "Train affine error:",
                    np.quantile(
                        error[train], [.5,.95,1]
                    )
                )

                print(
                    "Held-out affine error:",
                    np.quantile(
                        error[test], [.5,.95,1]
                    )
                )

                print("Median spot spacing:",spacing)

                print(
                    "Relative held-out P95 error:",
                    np.quantile(error[test],.95)
                    / max(spacing,1e-12)
                )

                np.save(
                    OUT / f"{sample}_pixel_affine.npy",
                    T
                )

    records.append({
        "dataset":"HER2ST",
        "sample":sample,
        "spots":len(barcodes),
        "genes":len(genes),
        "matched":len(common),
        "valid_labels":len(good),
        "classes":good.nunique(),
        "coordinate_duplicates":
            int(coords.index.duplicated().sum()),
        "annotation_duplicates":
            int(labels.index.duplicated().sum())
    })


# ==========================================
# 2. Wu2021 Visium
# ==========================================

root = ROOT / "Wu2021_Visium"

print("\n===== WU2021 VISIUM =====")

for meta_file in sorted(
    (root/"metadata").glob("*_metadata.csv")
):

    sample = meta_file.name.replace(
        "_metadata.csv",""
    )

    count_dir = (
        root/"filtered_count_matrices"
        /f"{sample}_filtered_count_matrix"
    )

    spatial_dir = (
        root/"spatial"/f"{sample}_spatial"
    )

    bc = pd.Index(
        pd.read_csv(
            count_dir/"barcodes.tsv.gz",
            compression=detect_compression(count_dir/"barcodes.tsv.gz"),
            sep="\t",
            header=None,
            dtype=str
        )[0]
    )

    features = pd.read_csv(
        count_dir/"features.tsv.gz",
            compression=detect_compression(count_dir/"features.tsv.gz"),
        sep="\t",
        header=None,
        dtype=str
    )

    pos = pd.read_csv(
        spatial_dir/"tissue_positions_list.csv",
        header=None,
        dtype={0:str}
    )

    pos.columns = [
        "barcode","in_tissue",
        "array_row","array_col",
        "pixel_y","pixel_x"
    ]

    md = pd.read_csv(
        meta_file,
        dtype=str
    )

    with open_auto(
        count_dir/"matrix.mtx.gz","rt"
    ) as f:

        header = next(f).strip()

        for line in f:

            if not line.startswith("%"):

                shape = tuple(
                    map(int,line.split())
                )

                break

    print("\nSample:",sample)

    print("Matrix:",shape)
    print("Matrix header:",header)

    print("Barcodes:",len(bc))
    print("Genes:",len(features))

    assert shape[:2] == (
        len(features),len(bc)
    )

    print("Position duplicates:",
          pos.barcode.duplicated().sum())

    print("Metadata shape:",md.shape)

    print("Metadata columns:",
          md.columns.tolist())

    coord_match = len(
        bc.intersection(pos.barcode)
    )

    print("Spatial matches:",coord_match)

    print("\nMetadata barcode candidates:")

    for col in md.columns:

        values = pd.Index(
            md[col].dropna().astype(str)
        )

        matches = len(
            bc.intersection(values)
        )

        if matches:

            print(
                col,
                "matched=",matches,
                "duplicates=",
                values.duplicated().sum()
            )

    print("\nCategorical metadata:")

    for col in md.columns:

        n = md[col].nunique()

        if 1 <= n <= 30:

            print(
                col,
                md[col].value_counts(
                    dropna=False
                ).to_dict()
            )

    print("\nMetadata preview:")

    print(
        md.head(3).to_string(index=False)
    )

    records.append({
        "dataset":"Wu2021",
        "sample":sample,
        "spots":len(bc),
        "genes":len(features),
        "matched":coord_match
    })


# ==========================================
# 3. Save inventory
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUT/"dataset_inventory.csv",
    index=False
)

print("\n===== FINAL INVENTORY =====")

print(df.to_string(index=False))

