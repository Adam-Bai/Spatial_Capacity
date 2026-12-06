import os
from pathlib import Path

# ==========================================
# 1. Reuse verified E61 implementation
# ==========================================

src = Path("scripts/E61_local_evidence.py")
code = src.read_text()

marker = "# 8. Main experiment"
assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E61_local_evidence",
    "results/E63_encoder_transfer"
)

exec(
    compile(prefix, str(src), "exec"),
    globals()
)

from dataclasses import dataclass
from time import perf_counter

# ==========================================
# 2. Frozen experimental protocol
# ==========================================

PROTECTION = .25

ENCODERS = [
    "OriginalMulti",
    "TeacherPCA",
    "TeacherSpatial",
    "TeacherExpression",
    "TeacherDual"
]

ARMS = [
    ("Within", "WithinKernel", False),
    ("Transfer", "JointKernel", True)
]

RUN_SEEDS = [
    int(s)
    for s in os.environ.get(
        "E63_SEEDS",
        ",".join(map(str, SEEDS))
    ).split(",")
]

assert set(RUN_SEEDS).issubset(SEEDS)

assert AVG == 8
assert BUDGET == 160
assert DMAX == 32
assert INITIAL_TOL == .10
assert FINAL_TOL == .10

# Use the original global molecular kernel.
# Exactly the same scoring rule for all arms.

kernel_score = global_kernel_score

# ==========================================
# 3. Teacher's original configuration
# ==========================================

@dataclass(frozen=True)
class TeacherParameters:

    library_target: float = 10000.
    minimum_detection: float = .01
    hvg_count: int = 3000

    pca_dimension: int = 512
    pca_seed: int = 0
    pca_oversampling: int = 32
    pca_power_iterations: int = 2

    spatial_k: int = 15
    expression_k: int = 10


TP = TeacherParameters()

# ==========================================
# 4. Original teacher RNA preprocessing
# ==========================================

def teacher_preprocess(counts):

    counts = counts.tocsr().astype(
        np.float32
    )

    totals = np.asarray(
        counts.sum(axis=1)
    ).ravel()

    assert (totals > 0).all()
    assert (counts.data >= 0).all()

    log_counts = sparse.diags(
        (
            TP.library_target/totals
        ).astype(np.float32)
    ) @ counts

    log_counts.data = np.log1p(
        log_counts.data
    ).astype(np.float32)

    detected = np.asarray(
        (counts > 0).sum(axis=0)
    ).ravel()

    eligible = np.flatnonzero(
        detected >= max(
            1,
            int(np.ceil(
                TP.minimum_detection
                *len(totals)
            ))
        )
    )

    matrix = log_counts[:, eligible]

    mean = np.asarray(
        matrix.mean(axis=0)
    ).ravel()

    variance = np.maximum(
        np.asarray(
            matrix.power(2).mean(axis=0)
        ).ravel()-mean*mean,
        0.
    )

    order = np.argsort(
        -variance,
        kind="mergesort"
    )[:TP.hvg_count]

    selected = eligible[order]

    hvg = log_counts[
        :, selected
    ].toarray().astype(np.float32)

    mean = hvg.mean(
        axis=0, keepdims=True
    )

    std = hvg.std(
        axis=0, keepdims=True
    )

    std[
        ~np.isfinite(std)
        | (std < 1e-8)
    ] = 1.

    hvg = (hvg-mean)/std

    hvg[
        ~np.isfinite(hvg)
    ] = 0.

    return hvg.astype(
        np.float32
    ), selected

# ==========================================
# 5. Teacher's randomized PCA
# ==========================================

def teacher_pca(features):

    n, g = features.shape

    rank = min(
        TP.pca_dimension,
        n-1,
        g
    )

    sketch = min(
        rank+TP.pca_oversampling,
        n,
        g
    )

    rng = np.random.default_rng(
        TP.pca_seed
    )

    omega = rng.standard_normal(
        (g, sketch)
    ).astype(np.float32)

    z = features @ omega

    for _ in range(
        TP.pca_power_iterations
    ):

        q, _ = np.linalg.qr(
            z, mode="reduced"
        )

        z = features @ (
            features.T @ q
        )

    q, _ = np.linalg.qr(
        z, mode="reduced"
    )

    u, singular, _ = np.linalg.svd(
        q.T @ features,
        full_matrices=False
    )

    scores = (
        q @ u[:, :rank]
    ) * singular[:rank]

    rms = float(
        np.sqrt(
            np.mean(scores*scores)
        )
    )

    assert np.isfinite(rms)
    assert rms > 1e-8

    return (
        scores/rms
    ).astype(np.float32)

# ==========================================
# 6. Teacher spatial candidate edges
# ==========================================

def teacher_spatial_edges(coordinates):

    coordinates = np.asarray(
        coordinates, dtype=np.float32
    )

    _, neighbors = cKDTree(
        coordinates
    ).query(
        coordinates,
        k=TP.spatial_k+1,
        workers=1
    )

    edges = {

        tuple(sorted((i, int(j))))

        for i, row in enumerate(neighbors)

        for j in row

        if i != j

    }

    return np.asarray(
        sorted(edges),
        dtype=np.int64
    ).reshape(-1, 2)

# ==========================================
# 7. Teacher expression candidate edges
# ==========================================

def teacher_expression_edges(
    features, block_size=256
):

    norm = np.linalg.norm(
        features, axis=1, keepdims=True
    )

    norm[
        ~np.isfinite(norm)
        | (norm < 1e-8)
    ] = 1.

    unit = (
        features/norm
    ).astype(np.float32)

    n = len(unit)
    k = TP.expression_k

    blocks = []

    for start in range(
        0, n, block_size
    ):

        sources = np.arange(
            start,
            min(start+block_size, n)
        )

        similarity = np.maximum(
            unit[sources] @ unit.T,
            0.
        )

        similarity[
            np.arange(len(sources)),
            sources
        ] = -np.inf

        targets = np.argpartition(
            -similarity,
            kth=k-1,
            axis=1
        )[:, :k]

        for row, selected in enumerate(
            targets
        ):

            targets[row] = selected[
                np.lexsort((
                    selected,
                    -similarity[row, selected]
                ))
            ]

        directed = np.column_stack([

            np.repeat(sources, k),

            targets.ravel()

        ])

        blocks.append(
            np.sort(directed, axis=1)
        )

    return np.unique(
        np.concatenate(blocks),
        axis=0
    ).astype(np.int64)

# ==========================================
# 8. Graph propagation adapter
# ==========================================

def edge_to_transition(edges, n):

    row = np.concatenate([
        edges[:, 0],
        edges[:, 1]
    ])

    col = np.concatenate([
        edges[:, 1],
        edges[:, 0]
    ])

    adjacency = sparse.csr_matrix(

        (
            np.ones(
                len(row), dtype=np.float32
            ),

            (row, col)
        ),

        shape=(n, n)
    )

    # Teacher graphs are undirected.
    # Self-loops and normalization below
    # belong to our propagation adapter.

    adjacency = adjacency + sparse.eye(
        n, dtype=np.float32, format="csr"
    )

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    transition = sparse.diags(
        1./degree
    ) @ adjacency

    assert np.allclose(
        np.asarray(
            transition.sum(axis=1)
        ).ravel(),
        1.
    )

    return transition.tocsr()


def block_rms(z):

    z = np.asarray(
        z, dtype=np.float32
    )

    rms = np.sqrt(
        np.mean(z*z)
    )

    assert rms > 1e-8

    return z/rms


def compress_blocks(blocks, width, seed):

    blocks = [
        block_rms(z)
        for z in blocks
    ]

    joined = np.column_stack(
        blocks
    )

    assert width <= min(
        joined.shape
    )

    projected = PCA(
        n_components=width,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(joined)

    return block_rms(
        projected
    ).astype(np.float32)

# ==========================================
# 9. Construct all teacher encoders
# ==========================================

def teacher_encoders(counts, width, seed):

    hvg, selected = teacher_preprocess(
        counts
    )

    z = teacher_pca(hvg)

    assert width <= z.shape[1]

    spatial = teacher_spatial_edges(xy)

    expression = teacher_expression_edges(
        hvg
    )

    ps = edge_to_transition(
        spatial, N
    )

    pe = edge_to_transition(
        expression, N
    )

    spatial1 = ps @ z
    spatial2 = ps @ spatial1

    expression1 = pe @ z
    expression2 = pe @ expression1

    result = {

        "TeacherPCA":
            z[:, :width].copy(),

        "TeacherSpatial":
            compress_blocks(
                [
                    z,
                    spatial1,
                    spatial2
                ],
                width, seed
            ),

        "TeacherExpression":
            compress_blocks(
                [
                    z,
                    expression1,
                    expression2
                ],
                width, seed
            ),

        "TeacherDual":
            compress_blocks(
                [
                    z,
                    spatial1,
                    spatial2,
                    expression1,
                    expression2
                ],
                width, seed
            )
    }

    for name, x in result.items():

        assert x.shape == (N, width)
        assert np.isfinite(x).all()

    graph_info = {

        "seed": seed,

        "HVG": len(selected),

        "TeacherPCA_dim": z.shape[1],

        "MatchedInputWidth": width,

        "SpatialEdges": len(spatial),

        "ExpressionEdges": len(expression)

    }

    print(
        "TEACHER FEATURES:",
        graph_info,
        flush=True
    )

    return result, graph_info

# ==========================================
# 10. Ground-truth metrics
#     Used only after all model selections.
# ==========================================

def final_metrics(
    state, qh, root, labels,
    kb, kc, encoder, method,
    seed, root_ok, elapsed
):

    raw, pred = predictions(
        state, qh
    )

    raw0, pred0 = predictions(
        root, qh
    )

    hr_met = pathology_metrics(
        labels, pred
    )

    raw_met = pathology_metrics(
        labels, raw
    )

    d = dimensions(state)

    nr = np.bincount(
        raw, minlength=K
    )

    nh = np.bincount(
        pred, minlength=K
    )

    return {

        "seed": seed,

        "encoder": encoder,

        "method": method,

        "RootValid": bool(root_ok),

        "ARI": adjusted_rand_score(
            labels, pred
        ),

        "RawARI": adjusted_rand_score(
            labels, raw
        ),

        "NMI":
            normalized_mutual_info_score(
                labels, pred
            ),

        "MacroF1":
            hr_met["MacroF1"],

        "RareRecall":
            hr_met["RareRecall"],

        "RareF1":
            hr_met["RareF1"],

        "RawRareRecall":
            raw_met["RareRecall"],

        "RawRareF1":
            raw_met["RareF1"],

        "ZeroRecallClasses":
            hr_met["ZeroRecallClasses"],

        "HRK":
            len(np.unique(pred)),

        "RawK":
            len(np.unique(raw)),

        "HRMin": nh.min(),

        "RawMin": nr.min(),

        "SpotDim": spot_cost(state),

        "TotalDim": d.sum(),

        "DimStd": d.std(),

        "DimL1":
            np.abs(d-AVG).sum(),

        "Changed":
            np.logical_xor(
                state["mask"],
                root["mask"]
            ).sum(),

        "B_Kernel":
            kernel_score(pred, kb),

        "C_Kernel":
            kernel_score(pred, kc),

        "TrainGain":
            kernel_score(pred, kb)
            -kernel_score(pred0, kb),

        "AuditGain":
            kernel_score(pred, kc)
            -kernel_score(pred0, kc),

        "Converged":
            state["converged"],

        "Residual":
            state["residual"],

        "Seconds": elapsed

    }

# ==========================================
# 11. Experiment storage
# ==========================================

records = []
root_records = []
trace_records = []
candidate_records = []
feature_records = []
class_records = []

# ==========================================
# 12. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in RUN_SEEDS:

        print(
            "\n===== SEED", seed, "=====",
            flush=True
        )

        XA, XB, XC = split_counts(
            X, seed
        )

        # Same molecular evidence B
        # for every encoder.

        FA = make_features(
            XA, seed
        )

        FB = make_features(
            XB, seed+1
        )

        kb = kernel_statistics(
            FB["RNA"]
        )

        original = FA["Multi"]

        width = original.shape[1]

        print(
            "Original input shape:",
            original.shape,
            flush=True
        )

        teacher, info = teacher_encoders(
            XA, width, seed
        )

        feature_records.append(info)

        inputs = {

            "OriginalMulti": original,

            **teacher

        }

        frozen = []
        pending = []

        # ----------------------------------
        # A. Fit all encoders
        # ----------------------------------

        for encoder in ENCODERS:

            x = inputs[encoder]

            print(
                "\nENCODER", seed, encoder,
                flush=True
            )

            start = perf_counter()

            # Same initialization protocol,
            # but fitted separately per encoder.

            q0 = gmm_q(x, 8, seed)

            qh = gmm_q(x, 16, seed)

            y = whiten(x, q0)

            assert y.shape == (N, DMAX)

            mass = q0.mean(axis=0)

            uniform = stable_fit(
                y, q0,
                dims=np.full(K, AVG)
            )

            root = fit_support(
                y,
                uniform["q"],
                uniform["mask"]
            )

            ORDER = fixed_mapping(
                qh, root["q"]
            )

            set_survival(
                root, qh, PROTECTION
            )

            root_ok = feasible(
                root, qh, mass, root
            )

            raw, pred = predictions(
                root, qh
            )

            root_records.append({

                "seed": seed,

                "encoder": encoder,

                "valid": bool(root_ok),

                "RawK":
                    len(np.unique(raw)),

                "HRK":
                    len(np.unique(pred)),

                "RawMin":
                    np.bincount(
                        raw, minlength=K
                    ).min(),

                "HRMin":
                    np.bincount(
                        pred, minlength=K
                    ).min(),

                "Converged":
                    root["converged"],

                "Residual":
                    root["residual"]

            })

            if encoder == "OriginalMulti":

                verify_replay(
                    root, qh, seed,
                    "UniformStart"
                )

            frozen.append({

                "encoder": encoder,

                "method": "Uniform8",

                "state": root,

                "root": root,

                "qh": qh,

                "order": ORDER.copy(),

                "root_ok": root_ok,

                "elapsed":
                    perf_counter()-start

            })

            print(
                "ROOT",
                seed, encoder,
                "Valid", root_ok,
                "RawK", len(np.unique(raw)),
                "HRK", len(np.unique(pred)),
                flush=True
            )

            # Do not hide a failed encoder root.
            # Record its baseline but skip searches.

            if not root_ok:

                print(
                    "ROOT FAILURE:",
                    seed, encoder,
                    flush=True
                )

                continue

            assert np.all(
                dimensions(root) == AVG
            )

            # ----------------------------------
            # B. Same-budget capacity searches
            # ----------------------------------

            for name, method, cross in ARMS:

                CROSS_ONLY = cross

                start = perf_counter()

                state, trace, audit = search(

                    method,

                    y, qh, mass,

                    root,

                    kb, seed

                )

                elapsed = (
                    perf_counter()-start
                )

                assert feasible(
                    state, qh, mass, root
                )

                assert dimensions(
                    state
                ).sum() == BUDGET

                assert abs(
                    spot_cost(state)-AVG
                ) <= FINAL_TOL+1e-10

                if name == "Within":

                    assert np.all(
                        dimensions(state)==AVG
                    )

                if encoder == "OriginalMulti":

                    expected = (
                        "WithinKernel"
                        if name == "Within"
                        else "TransferKernel"
                    )

                    verify_replay(
                        state, qh, seed,
                        expected
                    )

                frozen.append({

                    "encoder": encoder,

                    "method": name,

                    "state": state,

                    "root": root,

                    "qh": qh,

                    "order": ORDER.copy(),

                    "root_ok": root_ok,

                    "elapsed": elapsed

                })

                for row in trace:

                    trace_records.append({

                        **row,

                        "encoder": encoder,

                        "method": name

                    })

                for row in audit:

                    pending.append({

                        **row,

                        "encoder": encoder,

                        "method": name

                    })

                print(
                    "SELECTED",
                    seed, encoder, name,

                    "B",
                    round(
                        score(state, qh, kb),
                        7
                    ),

                    "SpotDim",
                    round(
                        spot_cost(state), 5
                    ),

                    "DimL1",
                    np.abs(
                        dimensions(state)-AVG
                    ).sum(),

                    flush=True
                )

            CROSS_ONLY = False

        # ----------------------------------
        # C. Freeze all encoder selections.
        #    C and pathology enter only now.
        # ----------------------------------

        CROSS_ONLY = False

        FC = make_features(
            XC, seed+2
        )

        kc = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes.astype(np.int64)

        assert (labels >= 0).all()
        assert len(np.unique(labels)) == K

        for row in pending:

            pred = row.pop("prediction")

            raw = row.pop(
                "raw_prediction"
            )

            row["ARI"] = (
                adjusted_rand_score(
                    labels, pred
                )
            )

            row["RawARI"] = (
                adjusted_rand_score(
                    labels, raw
                )
            )

            row["C_Kernel"] = (
                kernel_score(pred, kc)
            )

            met = pathology_metrics(
                labels, pred
            )

            row["RareF1"] = met["RareF1"]

            candidate_records.append(row)

        # ----------------------------------
        # D. Evaluate frozen models
        # ----------------------------------

        for item in frozen:

            encoder = item["encoder"]

            name = item["method"]

            state = item["state"]

            root = item["root"]

            qh = item["qh"]

            ORDER = item["order"]

            set_survival(
                root, qh, PROTECTION
            )

            row = final_metrics(

                state, qh, root, labels,

                kb, kc,

                encoder, name,

                seed, item["root_ok"],

                item["elapsed"]

            )

            records.append(row)

            raw, pred = predictions(
                state, qh
            )

            met = pathology_metrics(
                labels, pred
            )

            raw_met = pathology_metrics(
                labels, raw
            )

            for k in range(K):

                class_records.append({

                    "seed": seed,

                    "encoder": encoder,

                    "method": name,

                    "class": k,

                    "class_name": str(
                        pd.Categorical(
                            meta.fine_annot_type
                        ).categories[k]
                    ),

                    "is_rare":
                        k in met["rare_classes"],

                    "recall":
                        met["recall_vector"][k],

                    "f1":
                        met["f1_vector"][k],

                    "raw_recall":
                        raw_met["recall_vector"][k],

                    "raw_f1":
                        raw_met["f1_vector"][k]

                })

            np.savez_compressed(

                OUT/
                f"{encoder}_{name}_{seed}.npz",

                barcode=ids,

                prediction=pred,

                raw_prediction=raw,

                posterior=fuse(
                    qh, state["q"]
                ),

                raw_posterior=state["q"],

                dimensions=dimensions(state),

                mask=state["mask"],

                W=state["W"],

                fixed_alignment=ORDER

            )

            print(

                "FINAL", seed, encoder, name,

                "ARI",
                round(row["ARI"], 6),

                "RawARI",
                round(row["RawARI"], 6),

                "RareF1",
                round(row["RareF1"], 6),

                "HRK", row["HRK"],

                "RawK", row["RawK"],

                "SpotDim",
                round(row["SpotDim"], 5),

                flush=True

            )

        # Save each completed seed.

        for filename, rows in [

            ("metrics.csv", records),

            ("root_audit.csv", root_records),

            ("search_trace.csv", trace_records),

            ("candidates.csv", candidate_records),

            ("feature_audit.csv", feature_records),

            ("class_audit.csv", class_records)

        ]:

            pd.DataFrame(rows).to_csv(
                OUT/filename,
                index=False
            )

# ==========================================
# 13. Final benchmark
# ==========================================

df = pd.DataFrame(records)

assert not df.duplicated(
    ["seed", "encoder", "method"]
).any()

summary = df.groupby(

    ["encoder", "method"]

).agg(

    runs=("seed", "size"),

    ARI=("ARI", "mean"),

    ARI_std=("ARI", "std"),

    RawARI=("RawARI", "mean"),

    NMI=("NMI", "mean"),

    MacroF1=("MacroF1", "mean"),

    RareRecall=("RareRecall", "mean"),

    RareF1=("RareF1", "mean"),

    RawRareRecall=("RawRareRecall", "mean"),

    RawRareF1=("RawRareF1", "mean"),

    ZeroRecallClasses=(
        "ZeroRecallClasses", "mean"
    ),

    HRK=("HRK", "min"),

    RawK=("RawK", "min"),

    HRMin=("HRMin", "min"),

    RawMin=("RawMin", "min"),

    SpotDim=("SpotDim", "mean"),

    DimL1=("DimL1", "mean"),

    TrainGain=("TrainGain", "mean"),

    AuditGain=("AuditGain", "mean"),

    B_Kernel=("B_Kernel", "mean"),

    C_Kernel=("C_Kernel", "mean"),

    Seconds=("Seconds", "mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv", index=False
)

print("\n===== E63 ENCODER BENCHMARK =====")

print(
    summary.sort_values(
        "ARI", ascending=False
    ).round(6).to_string(index=False)
)

# ==========================================
# 14. Dynamic capacity effect per encoder
# ==========================================

effects = []

METRICS = [

    "ARI",

    "RawARI",

    "NMI",

    "MacroF1",

    "RareRecall",

    "RareF1",

    "RawRareF1",

    "B_Kernel",

    "C_Kernel"

]

for metric in METRICS:

    p = df.pivot(

        index=["encoder", "seed"],

        columns="method",

        values=metric

    ).reindex(
        columns=[
            "Uniform8",
            "Within",
            "Transfer"
        ]
    )

    p["SupportGain"] = (
        p.Within-p.Uniform8
    )

    p["DynamicGain"] = (
        p.Transfer-p.Within
    )

    p["TotalGain"] = (
        p.Transfer-p.Uniform8
    )

    p.to_csv(
        OUT/f"paired_{metric}.csv"
    )

    for encoder, g in p.groupby(
        level="encoder"
    ):

        # Complete paired seeds only.

        g = g.dropna(
            subset=[
                "Uniform8",
                "Within",
                "Transfer"
            ]
        )

        v = g.DynamicGain

        effects.append({

            "encoder": encoder,

            "metric": metric,

            "runs": len(g),

            "SupportGain":
                g.SupportGain.mean(),

            "DynamicGain":
                v.mean(),

            "TotalGain":
                g.TotalGain.mean(),

            "positive":
                int((v > 1e-10).sum()),

            "negative":
                int((v < -1e-10).sum())

        })

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT/"capacity_effects.csv",
    index=False
)

print("\n===== E63 CAPACITY EFFECTS =====")

print(
    effects[
        effects.metric.isin([
            "ARI", "RawARI",
            "RareF1", "MacroF1"
        ])
    ].round(6).to_string(index=False)
)

# ==========================================
# 15. Compare encoder gains
#     Only paired identical seeds.
# ==========================================

comparison = []

for method in [
    "Uniform8", "Within", "Transfer"
]:

    part = df[df.method == method]

    for metric in [
        "ARI", "RawARI",
        "RareF1", "MacroF1"
    ]:

        p = part.pivot(

            index="seed",

            columns="encoder",

            values=metric

        ).reindex(columns=ENCODERS)

        for encoder in ENCODERS[1:]:

            paired = p[[
                "OriginalMulti",
                encoder
            ]].dropna()

            delta = (

                paired[encoder]

                -paired["OriginalMulti"]

            )

            comparison.append({

                "method": method,

                "metric": metric,

                "encoder": encoder,

                "runs": len(delta),

                "DeltaVsOriginal":
                    delta.mean(),

                "positive":
                    int((delta > 1e-10).sum())

            })

comparison = pd.DataFrame(comparison)

comparison.to_csv(
    OUT/"encoder_comparison.csv",
    index=False
)

print("\n===== E63 ENCODER COMPARISON =====")

print(

    comparison[
        comparison.metric.isin([
            "ARI", "RareF1"
        ])
    ].round(6).to_string(index=False)

)

# ==========================================
# 16. Teacher graph ablation
# ==========================================

graph_effects = []

for method in [
    "Uniform8", "Within", "Transfer"
]:

    part = df[df.method == method]

    p = part.pivot(
        index="seed",
        columns="encoder",
        values="ARI"
    ).reindex(columns=ENCODERS)

    tests = [

        (
            "SpatialGain",
            "TeacherSpatial",
            "TeacherPCA"
        ),

        (
            "ExpressionGain",
            "TeacherExpression",
            "TeacherPCA"
        ),

        (
            "DualVsSpatial",
            "TeacherDual",
            "TeacherSpatial"
        ),

        (
            "DualVsExpression",
            "TeacherDual",
            "TeacherExpression"
        )

    ]

    for label, a, b in tests:

        v = (
            p[a]-p[b]
        ).dropna()

        graph_effects.append({

            "method": method,

            "comparison": label,

            "runs": len(v),

            "gain": v.mean(),

            "positive":
                int((v > 1e-10).sum())

        })

graph_effects = pd.DataFrame(
    graph_effects
)

graph_effects.to_csv(
    OUT/"graph_effects.csv",
    index=False
)

print("\n===== E63 GRAPH ABLATION =====")

print(
    graph_effects.round(6)
    .to_string(index=False)
)

# ==========================================
# 17. Feasibility and search-budget audit
# ==========================================

roots = pd.DataFrame(root_records)

print("\n===== E63 ROOT FEASIBILITY =====")

print(
    roots.to_string(index=False)
)

print("\n===== E63 COMPLETION RATE =====")

print(

    roots.groupby("encoder").valid.agg(
        ["sum", "count", "mean"]
    ).to_string()

)

trace = pd.DataFrame(trace_records)

if len(trace):

    print(
        "\n===== E63 ACCEPTED MOVES ====="
    )

    print(

        trace.groupby(
            ["encoder", "method"]
        ).agg(

            screened=("screened", "sum"),

            refitted=("refitted", "sum"),

            accepted=("accepted", "sum"),

            transfers=("cross_transfer", "sum")

        ).to_string()

    )

print("\nFinished:", OUT)

