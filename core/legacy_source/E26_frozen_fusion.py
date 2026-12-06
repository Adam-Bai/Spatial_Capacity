import os
import re
import ast
import json
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import scipy
import scipy.sparse as sp

from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits


# ==========================================
# 0. Configuration
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--samples", nargs="+", default=["all"]
)

parser.add_argument(
    "--threads", type=int, default=4
)

parser.add_argument(
    "--summarize", action="store_true"
)

args = parser.parse_args()

ROOT = Path.cwd()

OUT = ROOT / "results/E26_frozen_fusion"

OUT.mkdir(parents=True, exist_ok=True)

MANIFEST = pd.read_csv(
    ROOT / "results/E25_assets/manifest.csv"
).set_index("sample")

RAW = ROOT / "data/geo/raw"

EXCEL = (
    ROOT / "data/metadata/"
    "Tissue_Positionson_Full_resolution_Image.xlsx"
)

E15 = (
    ROOT / "results/E15_spectral_fusion/"
    "M2_20261126_120121"
)

E14 = (
    ROOT / "results/E14_rna_all/"
    "M2_20261126_115514"
)

SEEDS = [42, 123, 2026]

HVG = 3000
K_SPATIAL = 15
K_EXPRESSION = 10

SPECTRAL_DIM = 4
D = 64
from E26_spatial_parity import frozen_spatial_graph

EPS = 1e-8


# ==========================================
# 1. Reuse original E15 mathematical helpers
# ==========================================

source_path = ROOT / "scripts/E15_spectral_fusion.py"

tree = ast.parse(
    source_path.read_text()
)

functions = {

    node.name: node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)
}

required = [

    "project",

    "fuse",

    "spectral_embedding",

    "scale_graph"
]

selected = set()


def collect_function(name):

    if name in selected:
        return

    assert name in functions, (
        f"Missing E15 helper: {name}"
    )

    selected.add(name)

    for node in ast.walk(functions[name]):

        if (
            isinstance(node, ast.Name)
            and node.id in functions
        ):

            collect_function(node.id)


for name in required:

    collect_function(name)

module = ast.Module(

    body=[

        node for node in tree.body

        if isinstance(node, ast.FunctionDef)
        and node.name in selected
    ],

    type_ignores=[]
)

exec(

    compile(
        module,
        str(source_path),
        "exec"
    ),

    globals()
)

print(
    "Reused E15 functions:",
    sorted(selected)
)


# ==========================================
# 2. Load raw RNA matrix
# ==========================================

def load_rna(path):

    with h5py.File(path, "r") as f:

        g = f["matrix"]

        X = sp.csc_matrix(

            (
                g["data"][:],

                g["indices"][:],

                g["indptr"][:]
            ),

            shape=tuple(g["shape"][:])

        ).T.tocsr()

        ids = g["barcodes"][:].astype(str)

        genes = (
            g["features/name"][:].astype(str)
        )

    assert X.shape == (
        len(ids), len(genes)
    )

    assert len(ids) == len(set(ids))

    return X, ids, genes


# ==========================================
# 3. Load pathology annotations
# ==========================================

def load_annotations(sample, ids):

    candidates = sorted(

        RAW.glob(

            f"*_{sample}_"
            "pathologist_annotations.csv*"
        )
    )

    assert len(candidates) == 1, (
        sample, candidates
    )

    df = pd.read_csv(
        candidates[0],
        dtype=str
    )

    df.columns = (
        df.columns.astype(str).str.strip()
    )

    expected = set(ids)

    matches = {

        c: len(

            set(
                df[c].dropna().str.strip()
            )
            & expected
        )

        for c in df.columns
    }

    barcode_column = max(
        matches,
        key=matches.get
    )

    assert matches[barcode_column] > 0, (
        sample,
        "No barcode column",
        df.columns.tolist()
    )

    other = [

        c for c in df.columns

        if c != barcode_column

        and not c.lower().startswith("unnamed")
    ]

    preferred = [

        c for c in other

        if any(

            token in c.lower()

            for token in [

                "annotation",

                "pathologist",

                "label",

                "region",

                "cell_type",

                "tissue_type"
            ]
        )
    ]

    if len(preferred) == 1:

        label_column = preferred[0]

    elif len(other) == 1:

        label_column = other[0]

    else:

        raise ValueError(

            f"{sample}: ambiguous annotation "
            f"columns {df.columns.tolist()}"
        )

    df[barcode_column] = (

        df[barcode_column]
        .astype(str)
        .str.strip()
    )

    df = df.set_index(
        barcode_column
    )

    assert df.index.is_unique

    labels = (

        df[label_column]

        .reindex(ids)

        .fillna("")

        .astype(str)

        .str.strip()

        .str.replace(
            r"\s+",
            " ",
            regex=True
        )

        .str.casefold()

        .to_numpy()
    )

    excluded = [

        "",

        "artifact",

        "artifacts"
    ]

    valid = ~np.isin(
        labels,
        excluded
    )

    classes = np.unique(
        labels[valid]
    )

    print(
        "Annotation columns:",
        barcode_column,
        label_column
    )

    print(
        "Valid labels:",
        valid.sum()
    )

    print(

        pd.Series(
            labels[valid]
        ).value_counts().to_string()
    )

    return labels, valid, classes


# ==========================================
# 4. Load coordinates
# ==========================================

def load_coordinates(sample, ids):

    book = pd.ExcelFile(EXCEL)

    sheets = [

        s for s in book.sheet_names

        if f"_{sample}_" in s
    ]

    assert len(sheets) == 1

    table = pd.read_excel(

        book,

        sheet_name=sheets[0]
    )

    book.close()

    table.columns = (

        table.columns.astype(str)
        .str.strip()
    )

    table["barcode"] = (

        table["barcode"].astype(str)
        .str.strip()
    )

    assert table.barcode.is_unique

    table = table.set_index(

        "barcode"

    ).reindex(ids)

    xy = table[

        ["pixel_y", "pixel_x"]

    ].to_numpy(np.float64)

    assert xy.shape == (
        len(ids), 2
    )

    assert np.isfinite(xy).all()

    return xy


# ==========================================
# 5. RNA HVG preprocessing
# ==========================================

def prepare_hvg(X):

    n = X.shape[0]

    X = X.astype(np.float64)

    umi = np.asarray(

        X.sum(axis=1)

    ).ravel()

    detection = np.asarray(

        (X > 0).sum(axis=0)

    ).ravel()

    factors = (

        10000.0
        / np.maximum(umi, 1.0)
    )

    X = sp.diags(factors) @ X

    X.data = np.log1p(
        X.data
    )

    mean = np.asarray(

        X.mean(axis=0)

    ).ravel()

    mean2 = np.asarray(

        X.multiply(X).mean(axis=0)

    ).ravel()

    variance = np.maximum(

        mean2 - mean**2,

        0.0
    )

    eligible = np.flatnonzero(

        detection / n >= 0.01
    )

    order = np.argsort(

        -variance[eligible],

        kind="mergesort"
    )

    selected = eligible[

        order[:HVG]
    ]

    assert len(selected) > 0

    hvg = X[:, selected].toarray()

    hvg = StandardScaler().fit_transform(
        hvg
    )

    assert np.isfinite(hvg).all()

    print(
        "HVG matrix:",
        hvg.shape
    )

    return hvg, selected, umi


# ==========================================
# 6. Teacher-style dual graph
# ==========================================

def knn_binary(x, k, metric):

    n = len(x)

    k = min(k, n - 1)

    model = NearestNeighbors(

        n_neighbors=k + 1,

        metric=metric,

        algorithm="brute"
    )

    model.fit(x)

    distance, neighbors = (
        model.kneighbors(x)
    )

    rows = []
    cols = []

    for i in range(n):

        js = neighbors[i]

        ds = distance[i]

        keep = js != i

        js = js[keep][:k]

        ds = ds[keep][:k]

        if metric == "cosine":

            # Equivalent to retaining
            # positive cosine similarity.

            js = js[ds < 1.0]

        rows.extend(
            [i] * len(js)
        )

        cols.extend(
            js.tolist()
        )

    A = sp.csr_matrix(

        (

            np.ones(len(rows)),

            (rows, cols)
        ),

        shape=(n, n)
    )

    A = A.maximum(A.T)

    A.setdiag(0)
    A.eliminate_zeros()

    A.data[:] = 1.0

    return A


def edge_array(A):

    A = sp.triu(
        A, k=1
    ).tocoo()

    return np.column_stack(

        [A.row, A.col]
    ).astype(np.int64)


def edge_overlap(A, old_path):

    old = np.load(old_path)

    old = np.asarray(old)

    assert old.ndim == 2

    if old.shape[1] != 2:

        assert old.shape[0] == 2

        old = old.T

    a = set(

        map(
            tuple,
            edge_array(A)
        )
    )

    b = set(

        tuple(sorted(pair))

        for pair in old.tolist()

        if pair[0] != pair[1]
    )

    return len(a & b) / max(
        len(a | b), 1
    )


# ==========================================
# 7. Load aligned pretrained representations
# ==========================================

def load_embedding(path, ids, dim):

    with np.load(

        path,

        allow_pickle=False

    ) as f:

        saved_ids = f["barcode"].astype(str)

        assert len(saved_ids) == len(ids)

        assert len(set(saved_ids)) == len(ids)

        order = pd.Index(

            saved_ids

        ).get_indexer(ids)

        assert (order >= 0).all()

        z = f["embedding"][order]

    assert z.shape[0] == len(ids)

    assert z.shape[-1] == dim

    assert np.isfinite(z).all()

    return z


# ==========================================
# 8. Common GMM pipeline
# ==========================================

def fit_gmm(features, k, seed):

    features = np.asarray(
        features
    )

    components = min(

        32,

        features.shape[1],

        features.shape[0] - 1
    )

    pca = PCA(

        n_components=components,

        svd_solver="randomized",

        random_state=seed
    )

    z = pca.fit_transform(
        features
    )

    rms = max(

        np.sqrt(
            np.mean(z ** 2)
        ),

        1e-8
    )

    z = z / rms

    model = GaussianMixture(

        n_components=k,

        covariance_type="tied",

        reg_covar=1e-3,

        n_init=10,

        max_iter=300,

        random_state=seed

    ).fit(z)

    posterior = model.predict_proba(z)

    pred = posterior.argmax(axis=1)

    return pred, posterior, z, model, pca, rms


# ==========================================
# 9. Biological clustering evaluation
# ==========================================

def evaluate_clusters(

    sample,

    method,

    seed,

    labels,

    valid,

    classes,

    pred
):

    truth = labels[valid]

    predicted = pred[valid]

    k = len(classes)

    table = np.zeros(

        (k, k),

        dtype=np.int64
    )

    for i, name in enumerate(classes):

        for j in range(k):

            table[i, j] = (

                (truth == name)

                & (predicted == j)

            ).sum()

    rows, cols = linear_sum_assignment(
        -table
    )

    recalls = []
    f1s = []
    regions = []

    for i, j in zip(rows, cols):

        tp = table[i, j]

        recall = tp / max(

            table[i].sum(), 1
        )

        precision = tp / max(

            table[:, j].sum(), 1
        )

        f1 = (

            2 * precision * recall

            / max(
                precision + recall,
                1e-12
            )
        )

        recalls.append(recall)
        f1s.append(f1)

        regions.append({

            "sample": sample,

            "method": method,

            "seed": seed,

            "region": classes[i],

            "spots": table[i].sum(),

            "recall": recall,

            "precision": precision,

            "F1": f1
        })

    record = {

        "sample": sample,

        "method": method,

        "seed": seed,

        "N": len(labels),

        "valid_spots": valid.sum(),

        "K": k,

        "ARI": adjusted_rand_score(

            truth,

            predicted
        ),

        "NMI": normalized_mutual_info_score(

            truth,

            predicted
        ),

        "AMI": adjusted_mutual_info_score(

            truth,

            predicted
        ),

        "macro_F1": np.mean(f1s),

        "macro_recall": np.mean(recalls),

        "accuracy": (

            table[rows, cols].sum()

            / valid.sum()
        )
    }

    return record, regions


# ==========================================
# 10. Reproduce E15 on M2
# ==========================================

def m2_reference(ids, labels, valid, classes):

    output = []

    for seed in SEEDS:

        path = (

            E15 /

            f"HE_HVGSpectral_{seed}_features.npz"
        )

        with np.load(

            path,

            allow_pickle=False

        ) as f:

            old_ids = f["barcode"].astype(str)

            order = pd.Index(

                old_ids

            ).get_indexer(ids)

            assert (order >= 0).all()

            features = f["embedding"][order]

            posterior = f["posterior"][order]

        old_pred = posterior.argmax(axis=1)

        ref, _ = evaluate_clusters(

            "M2",

            "Saved_E15",

            seed,

            labels,

            valid,

            classes,

            old_pred
        )

        new_pred, *_ = fit_gmm(

            features,

            len(classes),

            seed
        )

        rebuilt, _ = evaluate_clusters(

            "M2",

            "Rebuilt_E15",

            seed,

            labels,

            valid,

            classes,

            new_pred
        )

        output.append({

            "seed": seed,

            "saved_ARI": ref["ARI"],

            "rebuilt_ARI": rebuilt["ARI"],

            "saved_NMI": ref["NMI"],

            "rebuilt_NMI": rebuilt["NMI"]
        })

    return pd.DataFrame(output)


# ==========================================
# 11. Main per-slice experiment
# ==========================================

def run_sample(sample):

    global N, K

    row = MANIFEST.loc[sample]

    sample_out = OUT / sample

    sample_out.mkdir(
        parents=True,
        exist_ok=True
    )

    print(

        "\n===== SAMPLE",

        sample,

        "=====",

        flush=True
    )

    X, ids, genes = load_rna(

        ROOT / row.rna_path
    )

    N = len(ids)

    labels, valid, classes = (
        load_annotations(sample, ids)
    )

    K = len(classes)

    xy = load_coordinates(
        sample, ids
    )

    if sample == "M2":

        assert N == 1848

        assert valid.sum() == 1630

        assert K == 4

    print(

        "N:", N,

        "Valid:", valid.sum(),

        "K:", K
    )

    if K < 2:

        pd.DataFrame({

            "barcode": ids,

            "region": labels,

            "valid": valid

        }).to_csv(

            sample_out / "annotations.csv",

            index=False
        )

        (sample_out / "status.json").write_text(

            json.dumps({

                "sample": sample,

                "status": "SKIP_K_LT_2",

                "N": N,

                "K": K

            }, indent=2)
        )

        print(
            "No informative multiclass benchmark."
        )

        return

    hvg, selected, umi = prepare_hvg(X)

    As = frozen_spatial_graph(sample, ids, xy)

    Ae = knn_binary(

        hvg,

        K_EXPRESSION,

        "cosine"
    )

    print(

        "Spatial edges:",

        As.nnz // 2,

        "Expression edges:",

        Ae.nnz // 2
    )

    Adual = (

        0.5 * scale_graph(As)

        + 0.5 * scale_graph(Ae)
    ).tocsr()

    sp.save_npz(

        sample_out / "spatial_graph.npz",

        As
    )

    sp.save_npz(

        sample_out / "expression_graph.npz",

        Ae
    )

    sp.save_npz(

        sample_out / "dual_graph.npz",

        Adual
    )

    np.save(

        sample_out / "spatial_edges.npy",

        edge_array(As)
    )

    np.save(

        sample_out / "expression_edges.npy",

        edge_array(Ae)
    )

    np.savez_compressed(

        sample_out / "rna_assets.npz",

        barcode=ids,

        hvg=hvg.astype(np.float32),

        gene_names=genes[selected],

        umi=umi,

        coordinates=xy,

        labels=labels.astype(str),

        valid=valid
    )

    if sample == "M2":

        overlap_s = edge_overlap(

            As,

            E14 / "spatial_edges.npy"
        )

        overlap_e = edge_overlap(

            Ae,

            E14 / "expression_edges.npy"
        )

        print(

            "M2 spatial graph Jaccard:",

            overlap_s
        )

        print(

            "M2 expression graph Jaccard:",

            overlap_e
        )

        reference = m2_reference(

            ids,

            labels,

            valid,

            classes
        )

        print(

            "\n===== SAVED E15 REPRODUCTION ====="
        )

        print(

            reference.round(6).to_string(

                index=False
            )
        )

        reference.to_csv(

            sample_out / "reference_parity.csv",

            index=False
        )

    scgpt = load_embedding(

        ROOT / row.scgpt_path,

        ids,

        512
    )

    multimodal = row.status == "COMPLETE"

    if multimodal:

        H = load_embedding(

            ROOT / row.local_path,

            ids,

            1024
        )

        extra = load_embedding(

            ROOT / row.context_path,

            ids,

            1024
        )

        assert H.shape == (
            N, 3, 1024
        )

        assert extra.shape == (
            N, 2, 1024
        )

    records = []
    region_records = []

    for seed in SEEDS:

        print(

            "\n===== SEED",

            seed,

            "=====",

            flush=True
        )

        zr = project(

            hvg,

            seed
        )

        zsc = project(

            scgpt,

            seed
        )

        vs, _ = spectral_embedding(

            As,

            SPECTRAL_DIM,

            seed
        )

        vg, _ = spectral_embedding(

            Adual,

            SPECTRAL_DIM,

            seed
        )

        methods = {

            "RNA_HVG": zr,

            "scGPT": zsc,

            "SpatialSpectral": vs,

            "HVG_DualSpectral": vg
        }

        if multimodal:

            h55 = project(

                H[:, 0], seed
            )

            h100 = project(

                H[:, 1], seed
            )

            h200 = project(

                H[:, 2], seed
            )

            h400 = project(

                extra[:, 0], seed
            )

            h800 = project(

                extra[:, 1], seed
            )

            context = fuse(

                h200,

                h400,

                h800
            )

            all_he = fuse(

                h55,

                h100,

                h200,

                h400,

                h800
            )

            joint = fuse(

                context,

                0.5 * vg
            )

            methods.update({

                "HE_Context": context,

                "HE_All": all_he,

                "HE_HVGSpectral": joint
            })

        for name, features in methods.items():

            (

                pred,

                posterior,

                z,

                model,

                pca,

                rms

            ) = fit_gmm(

                features,

                K,

                seed
            )

            record, regions = evaluate_clusters(

                sample,

                name,

                seed,

                labels,

                valid,

                classes,

                pred
            )

            records.append(record)

            region_records.extend(regions)

            print(

                name,

                "ARI =", round(record["ARI"], 5),

                "NMI =", round(record["NMI"], 5),

                flush=True
            )

            # Save complete model state for E27.

            np.savez_compressed(

                sample_out /

                f"{name}_{seed}_model.npz",

                barcode=ids,

                embedding=features,

                latent=z,

                posterior=posterior,

                cluster=pred,

                means=model.means_,

                covariance=model.covariances_,

                weights=model.weights_,

                pca_components=pca.components_,

                pca_mean=pca.mean_,

                rms=rms,

                labels=labels.astype(str),

                valid=valid,

                K=K,

                seed=seed
            )

        pd.DataFrame(records).to_csv(

            sample_out / "metrics.csv",

            index=False
        )

        pd.DataFrame(region_records).to_csv(

            sample_out / "region_metrics.csv",

            index=False
        )

    df = pd.DataFrame(records)

    summary = df.groupby("method").agg(

        ARI=("ARI", "mean"),

        ARI_std=("ARI", "std"),

        NMI=("NMI", "mean"),

        macro_F1=("macro_F1", "mean"),

        macro_recall=("macro_recall", "mean")

    ).sort_values(

        "ARI",

        ascending=False
    )

    summary.to_csv(

        sample_out / "summary.csv"
    )

    print(

        "\n===== SAMPLE SUMMARY ====="
    )

    print(

        summary.round(5).to_string()
    )

    if sample == "M2":

        target = summary.loc[

            "HE_HVGSpectral"
        ]

        old_ari = reference.saved_ARI.mean()

        old_nmi = reference.saved_NMI.mean()

        rebuild_error = abs(

            reference.rebuilt_ARI

            - reference.saved_ARI

        ).max()

        parity = bool(

            abs(old_ari - 0.5641) <= 0.001

            and rebuild_error <= 0.005

            and abs(target.ARI - old_ari) <= 0.005

            and abs(target.NMI - old_nmi) <= 0.005

            and overlap_s >= 0.99

            and overlap_e >= 0.99
        )

        report = {

            "pass": parity,

            "reference_ARI": float(old_ari),

            "new_ARI": float(target.ARI),

            "reference_NMI": float(old_nmi),

            "new_NMI": float(target.NMI),

            "rebuild_error": float(rebuild_error),

            "spatial_jaccard": float(overlap_s),

            "expression_jaccard": float(overlap_e)
        }

        (sample_out / "parity.json").write_text(

            json.dumps(

                report,

                indent=2
            )
        )

        print(

            "\n===== M2 PARITY ====="
        )

        print(report)

        assert parity, (

            "M2 parity failed. "

            "Do not run external slices yet."
        )

    (sample_out / "status.json").write_text(

        json.dumps({

            "sample": sample,

            "status": "COMPLETE",

            "N": N,

            "K": K

        }, indent=2)
    )


# ==========================================
# 12. Dataset-level summary
# ==========================================

def summarize():

    all_metrics = []
    all_regions = []
    inventory = []

    for sample in MANIFEST.index:

        folder = OUT / sample

        status_path = folder / "status.json"

        if status_path.exists():

            status = json.loads(

                status_path.read_text()
            )

        else:

            status = {

                "sample": sample,

                "status": "PENDING"
            }

        inventory.append(status)

        if status["status"] != "COMPLETE":

            continue

        all_metrics.append(

            pd.read_csv(

                folder / "metrics.csv"
            )
        )

        all_regions.append(

            pd.read_csv(

                folder / "region_metrics.csv"
            )
        )

    print("\n===== INVENTORY =====")

    inventory = pd.DataFrame(inventory)

    print(inventory.to_string(index=False))

    inventory.to_csv(

        OUT / "inventory.csv",

        index=False
    )

    if not all_metrics:

        return

    df = pd.concat(

        all_metrics,

        ignore_index=True
    )

    bio = pd.concat(

        all_regions,

        ignore_index=True
    )

    df.to_csv(

        OUT / "all_metrics.csv",

        index=False
    )

    bio.to_csv(

        OUT / "all_region_metrics.csv",

        index=False
    )

    # Seeds are averaged within each slice.

    slice_mean = df.groupby(

        ["sample", "method"]

    )[[

        "ARI",

        "NMI",

        "AMI",

        "macro_F1",

        "macro_recall"

    ]].mean().reset_index()

    slice_mean.to_csv(

        OUT / "slice_metrics.csv",

        index=False
    )

    ari_table = slice_mean.pivot(

        index="sample",

        columns="method",

        values="ARI"
    )

    print(

        "\n===== E26 ALL-SLICE ARI ====="
    )

    print(

        ari_table.round(4).to_string()
    )

    ari_table.to_csv(

        OUT / "ARI_matrix.csv"
    )

    # Compare all methods on identical
    # multimodal validation slices.
    # Exclude the development slice M2.

    eligible = [

        s for s in ari_table.index

        if s != "M2"

        and MANIFEST.loc[s, "status"]

        == "COMPLETE"

        and ari_table.loc[s].notna().all()
    ]

    external = slice_mean[

        slice_mean["sample"].isin(eligible)
    ]

    if len(external):

        summary = external.groupby(

            "method"

        ).agg(

            slices=("sample", "nunique"),

            ARI=("ARI", "mean"),

            ARI_slice_std=("ARI", "std"),

            NMI=("NMI", "mean"),

            macro_F1=("macro_F1", "mean"),

            macro_recall=("macro_recall", "mean")

        ).sort_values(

            "ARI",

            ascending=False
        )

        summary.to_csv(

            OUT / "external_summary.csv"
        )

        print(

            "\n===== E26 EXTERNAL SLICES ====="
        )

        print(

            "Slices:", eligible
        )

        print(

            summary.round(4).to_string()
        )

    print("\nFinished:", OUT)


# ==========================================
# 13. Entry point
# ==========================================

if args.summarize:

    summarize()

else:

    samples = (

        MANIFEST.index.tolist()

        if args.samples == ["all"]

        else args.samples
    )

    assert set(samples) <= set(

        MANIFEST.index
    )

    if any(

        s != "M2"

        for s in samples
    ):

        parity_path = OUT / "M2/parity.json"

        assert parity_path.exists(), (

            "Run M2 parity first."
        )

        assert json.loads(

            parity_path.read_text()

        )["pass"], (

            "M2 parity must pass first."
        )

    with threadpool_limits(

        limits=args.threads
    ):

        for sample in samples:

            run_sample(sample)

