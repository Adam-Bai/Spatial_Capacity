import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scipy.spatial import cKDTree

ROOT = Path.cwd()

RAW = ROOT / "data/geo/raw"

SPEC = (
    ROOT / "results/E26_frozen_fusion"
    / "spatial_graph_spec.json"
)

E14 = (
    ROOT / "results/E14_rna_all"
    / "M2_20261126_115514"
)


def load_positions(sample, ids):

    paths = sorted(
        RAW.glob(
            f"*_{sample}_tissue_positions*.csv*"
        )
    )

    assert len(paths) == 1, paths

    path = paths[0]

    with open(path, "rb") as f:
        magic = f.read(2)

    compression = (
        "gzip"
        if magic == bytes.fromhex("1f8b")
        else None
    )

    print(
        "Coordinate file:", path.name,
        "Compression:", compression,
        "Magic:", magic,
        flush=True
    )

    table = pd.read_csv(
        path,
        header=None,
        dtype=str,
        compression=compression
    )

    assert table.shape[1] == 6, table.shape

    table.columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "fullres_y",
        "fullres_x"
    ]

    table["barcode"] = (
        table["barcode"].astype(str).str.strip()
    )

    table = table.set_index("barcode")

    assert table.index.is_unique

    table = table.reindex(ids)

    assert table.notna().all().all(), (
        sample, "Missing coordinates"
    )

    numeric = table[
        ["array_row", "array_col",
         "fullres_y", "fullres_x"]
    ].apply(pd.to_numeric, errors="raise")

    assert np.isfinite(numeric.to_numpy()).all()

    print(
        "Coordinate alignment PASS:",
        sample, len(table),
        flush=True
    )

    return table


def coordinate_candidates(sample, ids, excel_xy):

    table = load_positions(sample, ids)

    fullres = table[
        ["fullres_x", "fullres_y"]
    ].to_numpy(float)

    lattice = np.column_stack([
        table.array_col.to_numpy(float) / 2,
        table.array_row.to_numpy(float)
        * np.sqrt(3) / 2
    ])

    return {
        "fullres_xy": fullres,
        "fullres_yx": fullres[:, ::-1],
        "lattice": lattice,
        "excel_xy": excel_xy,
        "excel_yx": excel_xy[:, ::-1]
    }


def build_edges(coords, k=15):

    n = len(coords)

    _, indices = cKDTree(coords).query(
        coords,
        k=min(k + 1, n),
        workers=1
    )

    edges = set()

    for i, neighbors in enumerate(indices):

        for j in neighbors:

            j = int(j)

            if i != j:

                edges.add(
                    (min(i, j), max(i, j))
                )

    return edges


def frozen_spatial_graph(sample, ids, excel_xy):

    spec = json.loads(SPEC.read_text())

    coords = coordinate_candidates(
        sample, ids, excel_xy
    )[spec["coordinates"]]

    coords = coords.astype(
        spec["dtype"]
    )

    edges = np.asarray(
        sorted(build_edges(coords)),
        dtype=np.int64
    ).reshape(-1, 2)

    A = sp.csr_matrix(
        (
            np.ones(len(edges)),
            (edges[:, 0], edges[:, 1])
        ),
        shape=(len(ids), len(ids))
    )

    A = A.maximum(A.T)

    return A


def calibrate():

    path = next(
        RAW.glob(
            "*_M2_filtered_feature_bc_matrix.h5"
        )
    )

    with h5py.File(path, "r") as f:

        ids = f["matrix/barcodes"][:].astype(str)

    # Confirm that the old graph uses the
    # same barcode order.

    with np.load(
        E14 / "uploaded_pca512.npz",
        allow_pickle=False
    ) as f:

        assert np.array_equal(
            f["barcode"].astype(str),
            ids
        ), "Old graph barcode order differs"

    print("Barcode alignment: PASS")

    book = (
        ROOT / "data/metadata"
        / "Tissue_Positionson_Full_resolution_Image.xlsx"
    )

    table = pd.read_excel(
        book,
        sheet_name="GSM6592049_M2_CL_like1"
    )

    table["barcode"] = (
        table["barcode"].astype(str).str.strip()
    )

    table = table.set_index(
        "barcode"
    ).reindex(ids)

    excel_xy = table[
        ["pixel_y", "pixel_x"]
    ].to_numpy(float)

    old = np.load(
        E14 / "spatial_edges.npy"
    )

    if old.shape[1] != 2:

        old = old.T

    reference = {
        tuple(sorted(map(int, edge)))
        for edge in old
        if edge[0] != edge[1]
    }

    print("Original edges:", len(reference))

    rows = []

    for name, coords in coordinate_candidates(
        "M2", ids, excel_xy
    ).items():

        for dtype in ["float64", "float32"]:

            edges = build_edges(
                coords.astype(dtype)
            )

            jaccard = (
                len(edges & reference)
                / len(edges | reference)
            )

            rows.append({
                "coordinates": name,
                "dtype": dtype,
                "edges": len(edges),
                "jaccard": jaccard
            })

    df = pd.DataFrame(rows)

    df = df.sort_values(
        "jaccard",
        ascending=False,
        kind="stable"
    )

    print("\n===== SPATIAL PARITY AUDIT =====")

    print(
        df.round(8).to_string(index=False)
    )

    SPEC.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        SPEC.parent / "spatial_parity_audit.csv",
        index=False
    )

    best = df.iloc[0]

    assert best.jaccard == 1.0, (
        "No exact spatial graph match. "
        "Inspect the original E14 construction."
    )

    spec = {
        "coordinates": str(best.coordinates),
        "dtype": str(best.dtype),
        "k": 15,
        "M2_jaccard": float(best.jaccard)
    }

    SPEC.write_text(
        json.dumps(spec, indent=2)
    )

    print("\nFrozen spatial graph:", spec)

    print("SPATIAL PARITY PASS")


if __name__ == "__main__":

    calibrate()

