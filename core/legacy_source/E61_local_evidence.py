from pathlib import Path

# ==========================================
# 1. Reuse verified E60 implementation
# ==========================================

src = Path("scripts/E60_balanced_evidence.py")
code = src.read_text()

marker = "# 7. Experiment"
assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E60_balanced_evidence",
    "results/E61_local_evidence"
)

exec(
    compile(prefix, str(src), "exec"),
    globals()
)

NEIGHBORS = 16
PROTECTION = .25

OBJECTIVES = [
    "Global",
    "LocalRaw",
    "LocalAdjusted"
]

ARMS = [
    ("Within", "WithinKernel", False),
    ("Transfer", "JointKernel", True)
]

global_kernel_score = unweighted_score

assert AVG == 8
assert BUDGET == 160
assert INITIAL_TOL == .10
assert FINAL_TOL == .10

# ==========================================
# 2. Fixed molecular neighborhood
# ==========================================

def molecular_graph(base):

    z = np.asarray(
        base["z"], dtype=np.float64
    )

    assert len(z) == N
    assert np.isfinite(z).all()

    tree = cKDTree(z)

    dist, idx = tree.query(
        z,
        k=NEIGHBORS+1,
        workers=1
    )

    neighbors = np.asarray([

        row[row != i][:NEIGHBORS]

        for i, row in enumerate(idx)

    ], dtype=np.int64)

    assert neighbors.shape == (
        N, NEIGHBORS
    )

    assert not (
        neighbors == np.arange(N)[:, None]
    ).any()

    return {
        "neighbors": neighbors
    }


# ==========================================
# 3. Local chance-corrected evidence
# ==========================================

def local_values(pred, graph):

    pred = np.asarray(
        pred, dtype=np.int64
    )

    assert pred.shape == (N,)
    assert ((pred >= 0) & (pred < K)).all()

    neighbors = graph["neighbors"]

    # Observed molecular-neighborhood
    # agreement for each spot.

    a = (
        pred[neighbors] == pred[:, None]
    ).mean(axis=1)

    counts = np.bincount(
        pred, minlength=K
    )

    # Expected agreement under uniform
    # sampling of other spots.

    p = (
        counts[pred]-1.
    )/(N-1.)

    adjusted = np.divide(

        a-p,

        1.-p,

        out=np.zeros(N, dtype=float),

        where=(1.-p)>1e-12

    )

    assert np.isfinite(adjusted).all()
    assert adjusted.max() <= 1.+1e-10

    return a, p, adjusted


def local_statistics(graph, mode):

    assert mode in [
        "LocalRaw",
        "LocalAdjusted"
    ]

    return {
        **graph,
        "local_mode": mode
    }


def kernel_score(pred, stats):

    mode = stats.get(
        "local_mode", None
    )

    if mode is None:

        return global_kernel_score(
            pred, stats
        )

    a, p, adjusted = local_values(
        pred, stats
    )

    if mode == "LocalRaw":

        return float(a.mean())

    if mode == "LocalAdjusted":

        return float(adjusted.mean())

    raise ValueError(mode)


def evidence_scores(pred, base, graph):

    a, p, adjusted = local_values(
        pred, graph
    )

    return {

        "Global":
            global_kernel_score(pred, base),

        "LocalRaw":
            float(a.mean()),

        "LocalAdjusted":
            float(adjusted.mean()),

        "ChanceAgreement":
            float(p.mean())

    }


# ==========================================
# 4. Numerical verification of null model
# ==========================================

def verify_local_null():

    rng = np.random.default_rng(61000)

    n = 200
    k = 8

    labels = rng.integers(
        0, 5, size=n
    )

    counts = np.bincount(
        labels, minlength=5
    )

    p = (
        counts[labels]-1.
    )/(n-1.)

    results = []

    for rep in range(300):

        graph = np.asarray([

            rng.choice(
                np.delete(np.arange(n), i),
                size=k,
                replace=False
            )

            for i in range(n)

        ])

        a = (
            labels[graph] == labels[:, None]
        ).mean(axis=1)

        value = (
            (a-p)/(1.-p)
        ).mean()

        results.append(value)

    print(
        "LOCAL NULL AUDIT:",
        "Mean", np.mean(results),
        "Std", np.std(results),
        flush=True
    )

    # Simulation diagnostic only.
    # Exact expectation follows analytically.

verify_local_null()


# ==========================================
# 5. Objective dispatch
# ==========================================

def get_objective(name, base, graph):

    if name == "Global":

        return base

    return local_statistics(
        graph, name
    )


# ==========================================
# 6. Reference graph quality audit
# ==========================================

def graph_audit(graph, labels, seed, view):

    a, p, adjusted = local_values(
        labels, graph
    )

    counts = np.bincount(
        labels, minlength=K
    )

    rare = np.argsort(
        counts, kind="stable"
    )[:5]

    names = pd.Categorical(
        meta.fine_annot_type
    ).categories

    rows = []

    for k in range(K):

        take = labels == k

        rows.append({

            "seed": seed,
            "view": view,
            "class": k,
            "class_name": str(names[k]),
            "is_rare": k in rare,
            "size": int(take.sum()),

            "NeighborPurity":
                a[take].mean(),

            "ChanceAgreement":
                p[take].mean(),

            "AdjustedPurity":
                adjusted[take].mean()

        })

    return rows


def graph_overlap(a, b):

    return np.mean([

        len(set(x) & set(y))
        /len(set(x) | set(y))

        for x, y in zip(
            a["neighbors"],
            b["neighbors"]
        )

    ])


# ==========================================
# 7. Evaluation
# ==========================================

def evaluate_local(
    state, root, qh, labels,
    baseB, baseC,
    graphB, graphC,
    seed, objective, method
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

    surv = survival_metrics(
        state, root, qh
    )

    assert surv["RawFloorViolation"] == 0
    assert surv["HRFloorViolation"] == 0

    eb = evidence_scores(
        pred, baseB, graphB
    )

    ec = evidence_scores(
        pred, baseC, graphC
    )

    eb0 = evidence_scores(
        pred0, baseB, graphB
    )

    ec0 = evidence_scores(
        pred0, baseC, graphC
    )

    d = dimensions(state)

    return {

        "seed": seed,
        "objective": objective,
        "method": method,

        "ARI":
            adjusted_rand_score(
                labels, pred
            ),

        "RawARI":
            adjusted_rand_score(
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

        "HRMin":
            surv["HRMinSize"],

        "RawMin":
            surv["RawMinSize"],

        "HRK":
            len(np.unique(pred)),

        "RawK":
            len(np.unique(raw)),

        "SpotDim":
            spot_cost(state),

        "TotalDim":
            d.sum(),

        "DimL1":
            np.abs(d-AVG).sum(),

        "LL":
            state["ll"],

        "TrainGain":
            eb[objective]-eb0[objective],

        "AuditGain":
            ec[objective]-ec0[objective],

        **{
            "B_"+key: val
            for key, val in eb.items()
        },

        **{
            "C_"+key: val
            for key, val in ec.items()
        }

    }


# ==========================================
# 8. Main experiment
# ==========================================

records = []
candidate_records = []
trace_records = []
graph_records = []
overlap_records = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA, XB, XC = split_counts(
            X, seed
        )

        FA = make_features(XA, seed)
        FB = make_features(XB, seed+1)

        x = FA["Multi"]

        q0 = gmm_q(x, 8, seed)
        qh = gmm_q(x, 16, seed)

        y = whiten(x, q0)

        mass = q0.mean(axis=0)

        baseB = kernel_statistics(
            FB["RNA"]
        )

        graphB = molecular_graph(
            baseB
        )

        # Same uniform starting model.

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

        assert feasible(
            root, qh, mass, root
        )

        verify_replay(
            root, qh, seed,
            "UniformStart"
        )

        frozen = []
        pending = []

        # ----------------------------------
        # A. Select models on split B only
        # ----------------------------------

        for objective in OBJECTIVES:

            kb = get_objective(
                objective, baseB, graphB
            )

            frozen.append(
                (objective, "UniformStart", root)
            )

            for name, method, cross in ARMS:

                CROSS_ONLY = cross

                state, trace, audit = search(
                    method,
                    y, qh, mass,
                    root, kb, seed
                )

                assert feasible(
                    state, qh, mass, root
                )

                if name == "Within":

                    assert np.all(
                        dimensions(state) == AVG
                    )

                # Global objective must
                # exactly reproduce E59 B25.

                if objective == "Global":

                    previous = (
                        "WithinKernel"
                        if name == "Within"
                        else "TransferKernel"
                    )

                    verify_replay(
                        state, qh,
                        seed, previous
                    )

                frozen.append(
                    (objective, name, state)
                )

                for row in trace:

                    trace_records.append({

                        **row,

                        "method": name,
                        "objective": objective

                    })

                for row in audit:

                    pending.append({

                        **row,

                        "method": name,
                        "objective": objective

                    })

                print(
                    "SELECTED",
                    seed, objective, name,
                    "Score",
                    round(
                        score(state, qh, kb), 7
                    ),
                    "Cost",
                    round(spot_cost(state), 5),
                    flush=True
                )

        CROSS_ONLY = False

        # ----------------------------------
        # B. All model selections frozen
        # ----------------------------------

        FC = make_features(
            XC, seed+2
        )

        baseC = kernel_statistics(
            FC["RNA"]
        )

        graphC = molecular_graph(
            baseC
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes.astype(np.int64)

        assert (labels >= 0).all()
        assert len(np.unique(labels)) == K

        # Graph quality diagnostics.
        # Pathology enters only after search.

        graph_records.extend(
            graph_audit(
                graphB, labels, seed, "B"
            )
        )

        graph_records.extend(
            graph_audit(
                graphC, labels, seed, "C"
            )
        )

        overlap_records.append({

            "seed": seed,

            "NeighborJaccard":
                graph_overlap(graphB, graphC)

        })

        # ----------------------------------
        # C. Retrospective candidate audit
        # ----------------------------------

        for row in pending:

            pred = row.pop("prediction")
            raw = row.pop("raw_prediction")

            eb = evidence_scores(
                pred, baseB, graphB
            )

            ec = evidence_scores(
                pred, baseC, graphC
            )

            pathology = pathology_metrics(
                labels, pred
            )

            candidate_records.append({

                **row,

                "ARI":
                    adjusted_rand_score(
                        labels, pred
                    ),

                "RawARI":
                    adjusted_rand_score(
                        labels, raw
                    ),

                "RareRecall":
                    pathology["RareRecall"],

                "RareF1":
                    pathology["RareF1"],

                **{
                    "B_"+key: val
                    for key, val in eb.items()
                },

                **{
                    "C_"+key: val
                    for key, val in ec.items()
                }

            })

        # ----------------------------------
        # D. Final selected models
        # ----------------------------------

        for objective, name, state in frozen:

            row = evaluate_local(

                state, root, qh, labels,

                baseB, baseC,

                graphB, graphC,

                seed, objective, name

            )

            records.append(row)

            raw, pred = predictions(
                state, qh
            )

            np.savez_compressed(

                OUT/f"{name}_{objective}_{seed}.npz",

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

                fixed_alignment=ORDER,

                neighbors_B=graphB["neighbors"],

                neighbors_C=graphC["neighbors"]

            )

            print(

                "FINAL", seed, objective, name,

                "ARI", round(row["ARI"], 6),

                "RawARI", round(row["RawARI"], 6),

                "RareRecall",
                round(row["RareRecall"], 6),

                "RareF1",
                round(row["RareF1"], 6),

                "TrainGain",
                round(row["TrainGain"], 7),

                "AuditGain",
                round(row["AuditGain"], 7),

                flush=True

            )

        # Save each completed seed.

        for filename, rows in [

            ("metrics.csv", records),

            ("candidates.csv", candidate_records),

            ("search_trace.csv", trace_records),

            ("graph_audit.csv", graph_records),

            ("graph_overlap.csv", overlap_records)

        ]:

            pd.DataFrame(rows).to_csv(
                OUT/filename, index=False
            )


# ==========================================
# 9. Main summary
# ==========================================

df = pd.DataFrame(records)

assert len(df) == len(SEEDS)*len(OBJECTIVES)*3

assert (df.TotalDim == BUDGET).all()

assert (
    np.abs(df.SpotDim-AVG)
    <= FINAL_TOL+1e-10
).all()

assert (df.HRK == K).all()
assert (df.RawK == K).all()

summary = df.groupby(
    ["objective", "method"]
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

    HRMin=("HRMin", "min"),

    RawMin=("RawMin", "min"),

    SpotDim=("SpotDim", "mean"),

    DimL1=("DimL1", "mean"),

    TrainGain=("TrainGain", "mean"),

    AuditGain=("AuditGain", "mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv", index=False
)

print("\n===== E61 LOCAL EVIDENCE =====")

print(
    summary.round(6).to_string(index=False)
)


# ==========================================
# 10. Dynamic capacity effects
# ==========================================

effects = []

METRICS = [
    "ARI",
    "RawARI",
    "MacroF1",
    "RareRecall",
    "RareF1",
    "RawRareRecall",
    "RawRareF1"
]

for metric in METRICS:

    p = df.pivot(

        index=["objective", "seed"],

        columns="method",

        values=metric

    )

    p["DynamicGain"] = (
        p.Transfer-p.Within
    )

    p.to_csv(
        OUT/f"paired_{metric}.csv"
    )

    for obj, g in p.groupby(
        level="objective"
    ):

        v = g.DynamicGain

        effects.append({

            "objective": obj,

            "metric": metric,

            "gain": v.mean(),

            "positive":
                int((v > 1e-10).sum()),

            "negative":
                int((v < -1e-10).sum()),

            "runs": len(v)

        })

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT/"dynamic_effects.csv", index=False
)

print("\n===== E61 DYNAMIC EFFECTS =====")

print(
    effects.round(6).to_string(index=False)
)


# ==========================================
# 11. Reference graph audit
# ==========================================

graphs = pd.DataFrame(graph_records)

print("\n===== E61 MOLECULAR GRAPH QUALITY =====")

print(

    graphs.groupby(
        ["view", "is_rare"]
    )[
        [
            "NeighborPurity",
            "ChanceAgreement",
            "AdjustedPurity"
        ]
    ].mean().round(6).to_string()

)

print("\n===== E61 CLASS GRAPH QUALITY =====")

print(

    graphs.groupby(
        ["class_name", "is_rare"]
    )[
        [
            "size",
            "NeighborPurity",
            "AdjustedPurity"
        ]
    ].mean().round(6).to_string()

)

print("\n===== E61 GRAPH REPRODUCIBILITY =====")

print(
    pd.DataFrame(overlap_records)
    .round(6).to_string(index=False)
)


# ==========================================
# 12. Candidate utility correlation
# ==========================================

cand = pd.DataFrame(candidate_records)

correlations = []

def safe_rho(a, b):

    if len(a) < 3:

        return np.nan

    if np.std(a) < 1e-14:

        return np.nan

    if np.std(b) < 1e-14:

        return np.nan

    return spearmanr(
        a, b
    ).statistic


for keys, g in cand[cand.valid].groupby(

    ["seed", "objective", "method"]

):

    seed, objective, method = keys

    for target in OBJECTIVES:

        correlations.append({

            "seed": seed,

            "search_objective": objective,

            "method": method,

            "score": target,

            "candidates": len(g),

            "rho_ARI":
                safe_rho(
                    g["B_"+target],
                    g.ARI
                ),

            "rho_RareRecall":
                safe_rho(
                    g["B_"+target],
                    g.RareRecall
                ),

            "rho_RareF1":
                safe_rho(
                    g["B_"+target],
                    g.RareF1
                ),

            "rho_audit":
                safe_rho(
                    g["B_"+target],
                    g["C_"+target]
                )

        })

corr = pd.DataFrame(correlations)

corr.to_csv(
    OUT/"correlations.csv", index=False
)

print("\n===== E61 UTILITY CORRELATIONS =====")

print(

    corr.groupby(
        ["search_objective", "method", "score"]
    ).mean(
        numeric_only=True
    ).drop(
        columns="seed"
    ).round(6).to_string()

)


# ==========================================
# 13. Search-budget audit
# ==========================================

trace = pd.DataFrame(trace_records)

print("\n===== E61 ACCEPTED MOVES =====")

print(

    trace.groupby(
        ["objective", "method"]
    ).agg(

        screened=("screened", "sum"),

        refitted=("refitted", "sum"),

        accepted=("accepted", "sum"),

        transfers=("cross_transfer", "sum")

    ).to_string()

)

print("\nFinished:", OUT)

