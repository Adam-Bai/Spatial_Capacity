from pathlib import Path

# ==========================================
# 1. Reuse verified E63 implementation
# ==========================================

src = Path("scripts/E63_encoder_transfer.py")
code = src.read_text()

marker = "# 12. Main experiment"
assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E63_encoder_transfer",
    "results/E65_cross_refit"
)

exec(
    compile(prefix, str(src), "exec"),
    globals()
)

E63 = Path(
    "results/E63_encoder_transfer/"
    "20261201_150446"
)

E64 = Path(
    "results/E64_cross_head/"
    "20261201_153206"
)

previous = pd.read_csv(E64/"metrics.csv")

PROTECTION = .25
kernel_score = global_kernel_score

assert AVG == 8
assert BUDGET == 160
assert DMAX == 32

records = []
traces = []
roots = []

# ==========================================
# 2. Final evaluation
# ==========================================

def evaluate(
    pred, labels, kb, kc,
    seed, method, state=None
):

    pred = np.asarray(
        pred, dtype=np.int64
    )

    met = pathology_metrics(
        labels, pred
    )

    return {
        "seed": seed,
        "method": method,

        "ARI": adjusted_rand_score(
            labels, pred
        ),

        "NMI":
            normalized_mutual_info_score(
                labels, pred
            ),

        "MacroF1": met["MacroF1"],

        "RareRecall": met["RareRecall"],
        "RareF1": met["RareF1"],

        "ZeroRecallClasses":
            met["ZeroRecallClasses"],

        "K": len(np.unique(pred)),

        "MinSize":
            np.bincount(
                pred, minlength=K
            ).min(),

        "B_Kernel": kernel_score(
            pred, kb
        ),

        "C_Kernel": kernel_score(
            pred, kc
        ),

        "SpotDim":
            spot_cost(state)
            if state is not None
            else np.nan,

        "DimL1":
            np.abs(
                dimensions(state)-AVG
            ).sum()
            if state is not None
            else np.nan
    }

# ==========================================
# 3. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED", seed, "=====",
            flush=True
        )

        XA, XB, XC = split_counts(
            X, seed
        )

        FA = make_features(XA, seed)
        FB = make_features(XB, seed+1)

        x = FA["Multi"]

        kb = kernel_statistics(
            FB["RNA"]
        )

        # ----------------------------------
        # A. Reproduce original RNA body
        # ----------------------------------

        q0 = gmm_q(x, 8, seed)

        original_head = gmm_q(
            x, 16, seed
        )

        y = whiten(x, q0)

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

        # Load original E63 models.

        saved = {}

        for method in [
            "Uniform8", "Within", "Transfer"
        ]:

            path = E63 / (
                f"OriginalMulti_{method}_{seed}.npz"
            )

            with np.load(path) as f:

                assert np.array_equal(
                    f["barcode"].astype(str),
                    ids
                )

                saved[method] = {
                    key: f[key].copy()
                    for key in f.files
                }

        assert np.allclose(
            root["q"],
            saved["Uniform8"]["raw_posterior"],
            atol=1e-8,
            rtol=0.
        )

        assert np.array_equal(
            root["mask"],
            saved["Uniform8"]["mask"]
        )

        # ----------------------------------
        # B. Build teacher spatial head
        # ----------------------------------

        teacher, _ = teacher_encoders(
            XA, x.shape[1], seed
        )

        xs = teacher["TeacherSpatial"]

        # Same initialization sequence
        # as E63/E64.

        _ = gmm_q(xs, 8, seed)

        qh = gmm_q(
            xs, 16, seed
        )

        # Align using uniform root only.
        ORDER = fixed_mapping(
            qh, root["q"]
        )

        set_survival(
            root, qh, PROTECTION
        )

        root_ok = feasible(
            root, qh, mass, root
        )

        roots.append({
            "seed": seed,
            "valid": bool(root_ok)
        })

        # ----------------------------------
        # C. Frozen cross-head baselines
        # ----------------------------------

        predictions_bank = {

            "RawOnly":
                saved["Transfer"][
                    "raw_prediction"
                ],

            "SpatialHeadOnly":
                qh.argmax(axis=1),

            "CrossUniform":
                fuse(
                    qh, root["q"]
                ).argmax(axis=1),

            "CrossFrozenWithin":
                fuse(
                    qh,
                    saved["Within"][
                        "raw_posterior"
                    ]
                ).argmax(axis=1),

            "CrossFrozenTransfer":
                fuse(
                    qh,
                    saved["Transfer"][
                        "raw_posterior"
                    ]
                ).argmax(axis=1)
        }

        states = {
            "CrossUniform": root
        }

        # ----------------------------------
        # D. Re-optimize with new head
        #    Only molecular view B is used.
        # ----------------------------------

        if root_ok:

            for name, method, cross in [

                (
                    "CrossRefitWithin",
                    "WithinKernel",
                    False
                ),

                (
                    "CrossRefitTransfer",
                    "JointKernel",
                    True
                )

            ]:

                CROSS_ONLY = cross

                state, trace, audit = search(
                    method,
                    y, qh, mass,
                    root, kb, seed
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

                if not cross:

                    assert np.all(
                        dimensions(state)==AVG
                    )

                raw, pred = predictions(
                    state, qh
                )

                predictions_bank[name] = pred

                predictions_bank[
                    name+"_Raw"
                ] = raw

                states[name] = state

                states[
                    name+"_Raw"
                ] = state

                for row in trace:

                    traces.append({
                        **row,
                        "method": name
                    })

                print(
                    "SELECTED",
                    seed, name,
                    "B", score(state, qh, kb),
                    "DimL1",
                    np.abs(
                        dimensions(state)-AVG
                    ).sum(),
                    flush=True
                )

        else:

            print(
                "CROSS ROOT INFEASIBLE",
                seed,
                flush=True
            )

        CROSS_ONLY = False

        # ----------------------------------
        # E. All selections now frozen.
        #    Introduce audit data and labels.
        # ----------------------------------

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

        # Exact metric replay against E64.

        for name, method in [

            ("CrossUniform", "Uniform8"),

            ("CrossFrozenWithin", "Within"),

            ("CrossFrozenTransfer", "Transfer")

        ]:

            old = previous[
                (previous.seed == seed)
                & (
                    previous.body
                    == "OriginalMulti"
                )
                & (
                    previous["head"]
                    == "TeacherSpatial"
                )
                & (
                    previous.method == method
                )
            ]

            assert len(old) == 1

            now = adjusted_rand_score(
                labels, predictions_bank[name]
            )

            assert np.isclose(
                now,
                old.ARI.iloc[0],
                atol=1e-8,
                rtol=0.
            ), (
                "E64 replay mismatch",
                seed, name
            )

        for name, pred in predictions_bank.items():

            row = evaluate(
                pred, labels, kb, kc,
                seed, name,
                states.get(name)
            )

            records.append(row)

            print(
                "FINAL",
                seed, name,
                "ARI", round(row["ARI"], 6),
                "NMI", round(row["NMI"], 6),
                "RareF1",
                round(row["RareF1"], 6),
                "K", row["K"],
                flush=True
            )

            payload = {
                "barcode": ids,
                "prediction": pred
            }

            if name in states:

                state = states[name]

                payload.update({
                    "raw_posterior": state["q"],
                    "mask": state["mask"],
                    "W": state["W"],
                    "dimensions":
                        dimensions(state),
                    "fixed_alignment": ORDER
                })

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                **payload
            )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv", index=False
        )

        pd.DataFrame(roots).to_csv(
            OUT/"root_audit.csv", index=False
        )

        pd.DataFrame(traces).to_csv(
            OUT/"search_trace.csv", index=False
        )

# ==========================================
# 4. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby("method").agg(

    runs=("seed", "size"),

    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),

    NMI=("NMI", "mean"),

    MacroF1=("MacroF1", "mean"),
    RareRecall=("RareRecall", "mean"),
    RareF1=("RareF1", "mean"),

    K=("K", "min"),

    MinSize=("MinSize", "min"),

    B_Kernel=("B_Kernel", "mean"),
    C_Kernel=("C_Kernel", "mean"),

    SpotDim=("SpotDim", "mean"),
    DimL1=("DimL1", "mean")

)

summary.to_csv(OUT/"summary.csv")

print("\n===== E65 CROSS REFIT =====")

print(
    summary.sort_values(
        "ARI", ascending=False
    ).round(6).to_string()
)

# ==========================================
# 5. Paired effects
# ==========================================

tests = [

    (
        "RefitWithinGain",
        "CrossRefitWithin",
        "CrossFrozenWithin"
    ),

    (
        "RefitTransferGain",
        "CrossRefitTransfer",
        "CrossFrozenTransfer"
    ),

    (
        "RefitDynamicGain",
        "CrossRefitTransfer",
        "CrossRefitWithin"
    ),

    (
        "FusionVsRaw",
        "CrossRefitTransfer",
        "CrossRefitTransfer_Raw"
    ),

    (
        "FusionVsHead",
        "CrossRefitTransfer",
        "SpatialHeadOnly"
    )

]

effects = []

for metric in [

    "ARI", "NMI",
    "MacroF1",
    "RareRecall",
    "RareF1",
    "B_Kernel",
    "C_Kernel"

]:

    p = df.pivot(
        index="seed",
        columns="method",
        values=metric
    )

    for name, a, b in tests:

        if a not in p or b not in p:
            continue

        delta = (p[a]-p[b]).dropna()

        effects.append({

            "comparison": name,
            "metric": metric,

            "gain": delta.mean(),

            "positive":
                int((delta > 1e-10).sum()),

            "negative":
                int((delta < -1e-10).sum()),

            "runs": len(delta)

        })

        p[name] = delta

    p.to_csv(
        OUT/f"paired_{metric}.csv"
    )

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT/"paired_effects.csv",
    index=False
)

print("\n===== E65 PAIRED EFFECTS =====")

print(
    effects.round(6).to_string(index=False)
)

print("\n===== E65 ROOT AUDIT =====")

print(
    pd.DataFrame(roots).to_string(index=False)
)

print("\nFinished:", OUT)

