from pathlib import Path

# ==========================================
# 1. Reuse verified E59 implementation
# ==========================================

src = Path("scripts/E59_survival_capacity.py")

code = src.read_text()

marker = "# 8. Main experiment"

assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E59_survival_capacity",
    "results/E60_balanced_evidence"
)

exec(
    compile(prefix, str(src), "exec"),
    globals()
)

E59 = Path(
    "results/E59_survival_capacity/"
    "20261201_121127"
)

ALPHAS = [0., .5, 1.]
PROTECTION = .25

ARMS = [
    ("Within", "WithinKernel", False),
    ("Transfer", "JointKernel", True)
]

assert AVG == 8
assert BUDGET == 160

assert INITIAL_TOL == .10
assert FINAL_TOL == .10

# Preserve original unweighted score.

unweighted_score = kernel_score

# ==========================================
# 2. Frozen node weights
# ==========================================

def node_weights(root_pred, alpha):

    root_pred = np.asarray(
        root_pred, dtype=np.int64
    )

    counts = np.bincount(
        root_pred, minlength=K
    )

    assert (counts > 0).all()

    w = counts[root_pred].astype(float)**(-alpha)

    # Common scaling does not change
    # weighted Pearson correlation.

    w /= w.mean()

    assert np.isfinite(w).all()
    assert (w > 0).all()

    return w

# ==========================================
# 3. Weighted kernel sufficient statistics
# ==========================================

def weighted_statistics(base, w, alpha):

    # Exact replay for alpha = 0.

    if alpha == 0.:

        return base

    z = base["z"]

    norm2 = np.sum(z*z, axis=1)

    wz = w[:, None]*z

    w2 = w*w

    pair_mass = .5*(
        w.sum()**2-w2.sum()
    )

    diagonal = np.dot(
        w2, norm2
    )

    kernel_sum = .5*(
        np.sum(wz.sum(axis=0)**2)
        -diagonal
    )

    covariance = z.T@wz

    kernel_square_sum = .5*(
        np.sum(covariance**2)
        -np.dot(w2, norm2**2)
    )

    assert pair_mass > 0

    return {
        "weighted": True,
        "w": w,
        "wz": wz,
        "w2_sum": w2.sum(),
        "pair_mass": pair_mass,
        "diagonal": diagonal,
        "kernel_sum": kernel_sum,
        "kernel_square_sum": kernel_square_sum
    }

# ==========================================
# 4. Exact weighted relation correlation
# ==========================================

def kernel_score(pred, stats):

    if not stats.get("weighted", False):

        return unweighted_score(pred, stats)

    pred = np.asarray(
        pred, dtype=np.int64
    )

    assert ((pred >= 0) & (pred < K)).all()

    w = stats["w"]
    wz = stats["wz"]

    masses = np.bincount(
        pred,
        weights=w,
        minlength=K
    )

    a = .5*(
        np.sum(masses**2)
        -stats["w2_sum"]
    )

    sums = np.zeros(
        (K, wz.shape[1])
    )

    np.add.at(sums, pred, wz)

    c = .5*(
        np.sum(sums**2)
        -stats["diagonal"]
    )

    m = stats["pair_mass"]
    b = stats["kernel_sum"]
    ss = stats["kernel_square_sum"]

    numerator = c-a*b/m

    variance_r = max(
        a-a*a/m, 0.
    )

    variance_k = max(
        ss-b*b/m, 0.
    )

    denominator = np.sqrt(
        variance_r*variance_k
    )

    if denominator <= 1e-12:

        return 0.

    result = numerator/denominator

    assert abs(result) <= 1.+1e-8

    return float(result)

# ==========================================
# 5. Verify weighted score on small example
# ==========================================

def verify_weighted_formula():

    rng = np.random.default_rng(60000)

    z = rng.normal(size=(100, 5))

    pred = rng.integers(
        0, K, size=100
    )

    w = rng.uniform(.1, 3., size=100)

    base = {"z": z}

    stats = weighted_statistics(
        base, w, 1.
    )

    fast = kernel_score(pred, stats)

    i, j = np.triu_indices(
        len(pred), k=1
    )

    r = (
        pred[i] == pred[j]
    ).astype(float)

    k = np.sum(
        z[i]*z[j], axis=1
    )

    pair_w = w[i]*w[j]
    pair_w /= pair_w.sum()

    rc = r-np.dot(pair_w, r)
    kc = k-np.dot(pair_w, k)

    exact = np.dot(
        pair_w, rc*kc
    ) / np.sqrt(
        np.dot(pair_w, rc**2)
        *np.dot(pair_w, kc**2)
    )

    assert abs(fast-exact) < 1e-10

    print(
        "Weighted formula verified:",
        fast, exact,
        flush=True
    )

verify_weighted_formula()

# ==========================================
# 6. E59 replay audit
# ==========================================

def verify_replay(state, qh, seed, method):

    path = E59/f"{method}_B25_{seed}.npz"

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str), ids
        )

        assert np.array_equal(
            f["mask"], state["mask"]
        )

        assert np.array_equal(
            f["fixed_alignment"], ORDER
        )

        assert np.array_equal(
            f["prediction"],
            predictions(state, qh)[1]
        )

        assert np.allclose(
            f["raw_posterior"],
            state["q"],
            atol=1e-8,
            rtol=0.
        )

    print(
        "E59 B25 REPLAY PASSED:",
        seed, method,
        flush=True
    )

# ==========================================
# 7. Experiment
# ==========================================

results = []
search_records = []
class_results = []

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

        # Same uniform root as E59.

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

        _, root_pred = predictions(
            root, qh
        )

        selected = []

        # ------------------------------
        # A. Select supports using B only
        # ------------------------------

        for alpha in ALPHAS:

            w = node_weights(
                root_pred, alpha
            )

            kb = weighted_statistics(
                baseB, w, alpha
            )

            selected.append(
                (alpha, "UniformStart", root)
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

                if alpha == 0.:

                    expected = (
                        "WithinKernel"
                        if name == "Within"
                        else "TransferKernel"
                    )

                    verify_replay(
                        state, qh, seed,
                        expected
                    )

                selected.append(
                    (alpha, name, state)
                )

                for row in trace:

                    search_records.append({
                        **row,
                        "method": name,
                        "alpha": alpha
                    })

                print(
                    "SELECTED",
                    seed, name, alpha,
                    "B", score(state, qh, kb),
                    "SpotDim", spot_cost(state),
                    flush=True
                )

        CROSS_ONLY = False

        # ------------------------------
        # B. All selections frozen
        # ------------------------------

        FC = make_features(XC, seed+2)

        baseC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes.astype(np.int64)

        assert (labels >= 0).all()
        assert len(np.unique(labels)) == K

        # ------------------------------
        # C. Final evaluation
        # ------------------------------

        for alpha, name, state in selected:

            raw, pred = predictions(
                state, qh
            )

            w = node_weights(
                root_pred, alpha
            )

            kb = weighted_statistics(
                baseB, w, alpha
            )

            kc = weighted_statistics(
                baseC, w, alpha
            )

            pathology = pathology_metrics(
                labels, pred
            )

            raw_pathology = pathology_metrics(
                labels, raw
            )

            surv = survival_metrics(
                state, root, qh
            )

            assert surv["RawFloorViolation"] == 0
            assert surv["HRFloorViolation"] == 0

            row = {
                "seed": seed,
                "alpha": alpha,
                "beta": PROTECTION,
                "method": name,

                "ARI": adjusted_rand_score(
                    labels, pred
                ),

                "RawARI": adjusted_rand_score(
                    labels, raw
                ),

                "NMI": normalized_mutual_info_score(
                    labels, pred
                ),

                "MacroF1": pathology["MacroF1"],

                "RareRecall": pathology["RareRecall"],

                "RareF1": pathology["RareF1"],

                "RawRareRecall":
                    raw_pathology["RareRecall"],

                "RawRareF1":
                    raw_pathology["RareF1"],

                "WorstRecall":
                    pathology["WorstRecall"],

                "ZeroRecallClasses":
                    pathology["ZeroRecallClasses"],

                "HRMin": surv["HRMinSize"],

                "RawMin": surv["RawMinSize"],

                "SpotDim": spot_cost(state),

                "DimL1": np.abs(
                    dimensions(state)-AVG
                ).sum(),

                "WeightedB": kernel_score(
                    pred, kb
                ),

                "WeightedC": kernel_score(
                    pred, kc
                ),

                "WeightedB_Gain":
                    kernel_score(pred, kb)
                    -kernel_score(root_pred, kb),

                "WeightedC_Gain":
                    kernel_score(pred, kc)
                    -kernel_score(root_pred, kc),

                "OriginalB": unweighted_score(
                    pred, baseB
                ),

                "OriginalC": unweighted_score(
                    pred, baseC
                ),

                "LL": state["ll"]
            }

            results.append(row)

            for k in range(K):

                class_results.append({
                    "seed": seed,
                    "alpha": alpha,
                    "method": name,
                    "class": k,

                    "is_rare":
                        k in pathology["rare_classes"],

                    "recall":
                        pathology["recall_vector"][k],

                    "f1":
                        pathology["f1_vector"][k],

                    "raw_recall":
                        raw_pathology["recall_vector"][k],

                    "raw_f1":
                        raw_pathology["f1_vector"][k]
                })

            tag = f"A{round(alpha*10):02d}"

            np.savez_compressed(
                OUT/f"{name}_{tag}_{seed}.npz",

                barcode=ids,
                prediction=pred,
                raw_prediction=raw,

                posterior=fuse(qh, state["q"]),
                raw_posterior=state["q"],

                dimensions=dimensions(state),

                mask=state["mask"],
                W=state["W"],

                weights=w,
                fixed_alignment=ORDER,

                alpha=alpha,
                beta=PROTECTION
            )

            print(
                "FINAL", seed, name, alpha,
                "ARI", round(row["ARI"], 6),
                "RawARI", round(row["RawARI"], 6),
                "RareRecall", round(row["RareRecall"], 6),
                "RareF1", round(row["RareF1"], 6),
                "HRMin", row["HRMin"],
                flush=True
            )

        for filename, rows in [
            ("metrics.csv", results),
            ("search_trace.csv", search_records),
            ("class_audit.csv", class_results)
        ]:

            pd.DataFrame(rows).to_csv(
                OUT/filename, index=False
            )

# ==========================================
# 8. Main summary
# ==========================================

df = pd.DataFrame(results)

summary = df.groupby(
    ["alpha", "method"]
).agg(
    runs=("seed", "size"),

    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),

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

    WeightedB_Gain=(
        "WeightedB_Gain", "mean"
    ),

    WeightedC_Gain=(
        "WeightedC_Gain", "mean"
    ),

    OriginalB=("OriginalB", "mean"),
    OriginalC=("OriginalC", "mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv", index=False
)

print("\n===== E60 BALANCED EVIDENCE =====")

print(
    summary.round(6).to_string(index=False)
)

# ==========================================
# 9. Dynamic capacity effects
# ==========================================

metrics = [
    "ARI",
    "RawARI",
    "MacroF1",
    "RareRecall",
    "RareF1",
    "RawRareRecall",
    "RawRareF1"
]

paired = []

for metric in metrics:

    p = df.pivot(
        index=["alpha", "seed"],
        columns="method",
        values=metric
    )

    p["DynamicGain"] = (
        p.Transfer-p.Within
    )

    p["WithinGain"] = (
        p.Within-p.UniformStart
    )

    p["TransferGain"] = (
        p.Transfer-p.UniformStart
    )

    p.to_csv(
        OUT/f"paired_{metric}.csv"
    )

    for alpha, g in p.groupby(level="alpha"):

        v = g.DynamicGain

        paired.append({
            "alpha": alpha,
            "metric": metric,
            "gain": v.mean(),
            "positive": int((v > 1e-10).sum()),
            "negative": int((v < -1e-10).sum()),
            "runs": len(v)
        })

print("\n===== E60 DYNAMIC EFFECTS =====")

paired = pd.DataFrame(paired)

print(
    paired.round(6).to_string(index=False)
)

paired.to_csv(
    OUT/"dynamic_effects.csv", index=False
)

# ==========================================
# 10. Pure weighting effect
# ==========================================

weighting = []

for (seed, method), g in df.groupby(
    ["seed", "method"]
):

    base = g.loc[
        g.alpha == 0.
    ].iloc[0]

    for _, row in g.iterrows():

        weighting.append({
            "seed": seed,
            "method": method,
            "alpha": row.alpha,

            **{
                "Delta"+m: row[m]-base[m]
                for m in metrics
            }
        })

weighting = pd.DataFrame(weighting)

weighting.to_csv(
    OUT/"weighting_effects.csv", index=False
)

print("\n===== E60 WEIGHTING EFFECTS =====")

print(
    weighting.groupby(
        ["method", "alpha"]
    ).mean(
        numeric_only=True
    ).drop(
        columns="seed"
    ).round(6).to_string()
)

print("\n===== E60 ACCEPTED MOVES =====")

print(
    pd.DataFrame(search_records).groupby(
        ["method", "alpha"]
    ).agg(
        screened=("screened", "sum"),
        refitted=("refitted", "sum"),
        accepted=("accepted", "sum"),
        transfers=("cross_transfer", "sum")
    ).to_string()
)

assert len(df) == len(SEEDS)*len(ALPHAS)*3

assert (
    np.abs(df.SpotDim-AVG) <= FINAL_TOL+1e-10
).all()

print("\nFinished:", OUT)

