from pathlib import Path

src = Path("scripts/E63_encoder_transfer.py")
code = src.read_text()

marker = "# 12. Main experiment"
assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]
prefix = prefix.replace(
    "results/E63_encoder_transfer",
    "results/E64_cross_head"
)

exec(compile(prefix, str(src), "exec"), globals())

E63 = Path(
    "results/E63_encoder_transfer/20261201_150446"
)

ENC = ["OriginalMulti", "TeacherSpatial"]

METHODS = [
    "Uniform8", "Within", "Transfer"
]

rows = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA, XB, XC = split_counts(X, seed)

        FA = make_features(XA, seed)
        FB = make_features(XB, seed+1)
        FC = make_features(XC, seed+2)

        kb = kernel_statistics(FB["RNA"])
        kc = kernel_statistics(FC["RNA"])

        original = FA["Multi"]

        teacher, _ = teacher_encoders(
            XA, original.shape[1], seed
        )

        inputs = {
            "OriginalMulti": original,
            "TeacherSpatial": teacher["TeacherSpatial"]
        }

        heads = {}
        saved = {}

        for encoder in ENC:

            x = inputs[encoder]

            # Reproduce the E63 initialization sequence.
            q0 = gmm_q(x, 8, seed)
            qh = gmm_q(x, 16, seed)

            heads[encoder] = qh

            for method in METHODS:

                path = E63 / (
                    f"{encoder}_{method}_{seed}.npz"
                )

                with np.load(path) as f:

                    assert np.array_equal(
                        f["barcode"].astype(str), ids
                    )

                    saved[encoder, method] = {
                        key: f[key].copy()
                        for key in f.files
                    }

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes.astype(np.int64)

        assert (labels >= 0).all()
        assert len(np.unique(labels)) == K

        for body in ENC:

            root = saved[body, "Uniform8"]

            for head in ENC:

                qh = heads[head]

                # Alignment is computed only once,
                # using the uniform root.
                ORDER = fixed_mapping(
                    qh, root["raw_posterior"]
                )

                if body == head:

                    assert np.array_equal(
                        ORDER,
                        root["fixed_alignment"]
                    ), "Alignment replay mismatch"

                for method in METHODS:

                    state = saved[body, method]

                    q = state["raw_posterior"]

                    posterior = fuse(qh, q)

                    pred = posterior.argmax(axis=1)
                    raw = state["raw_prediction"]

                    if body == head:

                        assert np.array_equal(
                            pred, state["prediction"]
                        ), "Native HR replay mismatch"

                        assert np.allclose(
                            posterior,
                            state["posterior"],
                            atol=1e-8,
                            rtol=0.
                        ), "Posterior replay mismatch"

                    metrics = pathology_metrics(
                        labels, pred
                    )

                    ari = adjusted_rand_score(
                        labels, pred
                    )

                    raw_ari = adjusted_rand_score(
                        labels, raw
                    )

                    rows.append({

                        "seed": seed,
                        "body": body,
                        "head": head,
                        "method": method,

                        "ARI": ari,
                        "RawARI": raw_ari,

                        "HeadGain": ari-raw_ari,

                        "NMI":
                            normalized_mutual_info_score(
                                labels, pred
                            ),

                        "MacroF1":
                            metrics["MacroF1"],

                        "RareRecall":
                            metrics["RareRecall"],

                        "RareF1":
                            metrics["RareF1"],

                        "ZeroRecallClasses":
                            metrics["ZeroRecallClasses"],

                        "K":
                            len(np.unique(pred)),

                        "MinSize":
                            np.bincount(
                                pred, minlength=K
                            ).min(),

                        "B_Kernel":
                            kernel_score(pred, kb),

                        "C_Kernel":
                            kernel_score(pred, kc),

                        "TotalDim":
                            state["dimensions"].sum()

                    })

                    print(
                        "FINAL", seed,
                        body, head, method,
                        "ARI", round(ari, 6),
                        "RawARI", round(raw_ari, 6),
                        "K", len(np.unique(pred)),
                        flush=True
                    )

        pd.DataFrame(rows).to_csv(
            OUT/"metrics.csv", index=False
        )

df = pd.DataFrame(rows)

assert len(df) == len(SEEDS)*4*3

summary = df.groupby(
    ["body", "head", "method"]
).agg(

    runs=("seed", "size"),

    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),

    HeadGain=("HeadGain", "mean"),

    NMI=("NMI", "mean"),
    MacroF1=("MacroF1", "mean"),
    RareRecall=("RareRecall", "mean"),
    RareF1=("RareF1", "mean"),

    K=("K", "min"),
    MinSize=("MinSize", "min"),

    B_Kernel=("B_Kernel", "mean"),
    C_Kernel=("C_Kernel", "mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv", index=False
)

print("\n===== E64 CROSS HEAD =====")

print(
    summary.sort_values(
        "ARI", ascending=False
    ).round(6).to_string(index=False)
)

print("\n===== E64 BODY HEAD MATRIX =====")

for method in METHODS:

    print("\n", method)

    print(
        df[df.method == method]
        .pivot_table(
            index="body",
            columns="head",
            values="ARI"
        ).round(6).to_string()
    )

print("\n===== E64 DYNAMIC EFFECT =====")

p = df.pivot(
    index=["seed", "body", "head"],
    columns="method",
    values="ARI"
)

p["SupportGain"] = p.Within-p.Uniform8
p["DynamicGain"] = p.Transfer-p.Within

print(
    p.groupby(["body", "head"])[
        ["SupportGain", "DynamicGain"]
    ].mean().round(6).to_string()
)

p.to_csv(OUT/"paired_effects.csv")

print("\nFinished:", OUT)

