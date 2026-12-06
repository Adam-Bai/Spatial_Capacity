from pathlib import Path

src = Path("scripts/E68_capacity_expansion.py")

prefix = src.read_text().split(
    "\nrun_original_pipeline()\n"
)[0].replace(
    "results/E68_capacity_expansion",
    "results/E72_residual_strength"
)

exec(compile(prefix, str(src), "exec"), globals())

from scipy.special import softmax

E71 = Path(
    "results/E71_residual_expansion/"
    "20261203_210604"
)

GAMMAS = [0, 0.25, 0.5, 1, 2, 4, 8]

METHODS = [
    "ExistingGrow",
    "Residual16",
    "Residual32",
    "Residual96",
    "MixedGrow32",
    "ShuffleResidual32"
]

BUDGETS = [310, 320, 330, 340]

records = []

for seed in SEEDS:

    peak = read_peak(seed, "RefUniform")

    raw = normalize_q(
        peak["raw_posterior"]
    )

    hr = normalize_q(
        peak["posterior"]
    )

    order = align_columns(hr, raw)

    qh = normalize_q(
        2 * hr - raw[:, order]
    )

    assert np.max(
        np.abs(fuse(raw, qh, order) - hr)
    ) < 1e-5

    root_path = E71 / (
        f"PeakBaseline_{seed}_B300.npz"
    )

    with np.load(root_path) as f:

        ids = f["barcode"].astype(str)
        q0 = normalize_q(f["raw_posterior"])
        h0 = normalize_q(f["posterior"])

    assert np.array_equal(
        ids, peak["barcode"].astype(str)
    )

    assert np.max(
        np.abs(fuse(q0, qh, order) - h0)
    ) < 1e-5

    truth = read_labels(ids)

    i, j, ref_train, ref_audit = (
        make_reference(seed, len(ids))
    )

    p0 = h0.argmax(axis=1)
    r0 = q0.argmax(axis=1)

    root_ari = adjusted_rand_score(truth, p0)
    root_raw = adjusted_rand_score(truth, r0)

    raw_floor = np.maximum(
        1, np.ceil(
            .25 * np.bincount(r0, minlength=K)
        )
    )

    hr_floor = np.maximum(
        1, np.ceil(
            .25 * np.bincount(p0, minlength=K)
        )
    )

    for method in METHODS:
        for budget in BUDGETS:

            path = E71 / (
                f"{method}_{seed}_B{budget}.npz"
            )

            assert path.exists(), path

            with np.load(path) as f:

                assert np.array_equal(
                    ids, f["barcode"].astype(str)
                )

                q1 = normalize_q(
                    f["raw_posterior"]
                )

                h1 = normalize_q(
                    f["posterior"]
                )

            log0 = np.log(np.maximum(q0, EPS))
            log1 = np.log(np.maximum(q1, EPS))

            delta = log1 - log0

            # Remove irrelevant row-wise offsets.
            delta -= delta.mean(axis=1, keepdims=True)

            strength = np.sqrt(
                np.mean(delta ** 2)
            )

            for gamma in GAMMAS:

                q = softmax(
                    log0 + gamma * delta,
                    axis=1
                )

                h = fuse(q, qh, order)

                if gamma == 0:
                    assert np.max(
                        np.abs(h - h0)
                    ) < 1e-5

                if gamma == 1:
                    assert np.max(
                        np.abs(h - h1)
                    ) < 1e-5

                pred = h.argmax(axis=1)
                raw_pred = q.argmax(axis=1)

                raw_size = np.bincount(
                    raw_pred, minlength=K
                )

                hr_size = np.bincount(
                    pred, minlength=K
                )

                feasible = (
                    np.all(raw_size >= raw_floor)
                    and np.all(hr_size >= hr_floor)
                )

                ari = adjusted_rand_score(
                    truth, pred
                )

                raw_ari = adjusted_rand_score(
                    truth, raw_pred
                )

                records.append({
                    "seed": seed,
                    "method": method,
                    "budget": budget,
                    "gamma": gamma,
                    "ARI": ari,
                    "RawARI": raw_ari,
                    "DeltaARI": ari-root_ari,
                    "DeltaRaw": raw_ari-root_raw,
                    "NMI": normalized_mutual_info_score(
                        truth, pred
                    ),
                    "Train": relation_score(
                        pred, i, j, ref_train
                    ),
                    "Audit": relation_score(
                        pred, i, j, ref_audit
                    ),
                    "Strength": strength,
                    "HRFlips": np.sum(pred != p0),
                    "RawFlips": np.sum(raw_pred != r0),
                    "PosteriorL1": np.abs(h-h0).sum(
                        axis=1
                    ).mean(),
                    "MinSize": hr_size.min(),
                    "Feasible": feasible
                })

df = pd.DataFrame(records)

df.to_csv(
    OUT / "strength_trajectory.csv",
    index=False
)

summary = df.groupby(
    ["method", "budget", "gamma"]
).agg(
    Runs=("seed", "nunique"),
    FeasibleRuns=("Feasible", "sum"),
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),
    DeltaARI=("DeltaARI", "mean"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    Strength=("Strength", "mean"),
    HRFlips=("HRFlips", "mean"),
    RawFlips=("RawFlips", "mean"),
    MinSize=("MinSize", "min")
).reset_index()

summary.to_csv(
    OUT / "strength_summary.csv",
    index=False
)

print("\n===== E72 COMPLETE STRENGTH FRONTIER =====")

print(
    summary[summary.budget == 340]
    .round(6).to_string(index=False)
)

# Keep only complete, feasible configurations
# when reporting exploratory performance peaks.

valid = summary[
    (summary.Runs == len(SEEDS))
    & (summary.FeasibleRuns == len(SEEDS))
]

print("\n===== E72 EXPLORATORY TOP RESULTS =====")

print(
    valid.sort_values(
        "ARI", ascending=False
    ).head(15).round(6).to_string(index=False)
)

# Direct matched-width residual-versus-shuffle
# comparison, rather than versus ExistingGrow.

a = df[df.method == "Residual32"]
b = df[df.method == "ShuffleResidual32"]

pair = a.merge(
    b,
    on=["seed", "budget", "gamma"],
    suffixes=("_Real", "_Shuffle"),
    validate="one_to_one"
)

pair["GainARI"] = (
    pair.ARI_Real - pair.ARI_Shuffle
)

pair["GainRaw"] = (
    pair.RawARI_Real - pair.RawARI_Shuffle
)

pair["Win"] = pair.GainARI > 1e-12

pair["BothFeasible"] = (
    pair.Feasible_Real & pair.Feasible_Shuffle
)

print("\n===== E72 REAL VS SHUFFLE =====")

print(
    pair.groupby(
        ["budget", "gamma"]
    ).agg(
        Runs=("seed", "nunique"),
        FeasiblePairs=("BothFeasible", "sum"),
        GainARI=("GainARI", "mean"),
        GainRaw=("GainRaw", "mean"),
        Wins=("Win", "sum")
    ).round(6).to_string()
)

pair.to_csv(
    OUT / "real_vs_shuffle.csv",
    index=False
)

# Select strength using reference evidence only.
# This remains an internal reference, not an
# independent molecular holdout.

eligible = df[df.Feasible]

selected = eligible.loc[
    eligible.groupby(
        ["seed", "method"]
    ).Train.idxmax()
]

print("\n===== E72 REFERENCE SELECTED =====")

print(
    selected.groupby("method").agg(
        Runs=("seed", "nunique"),
        Budget=("budget", "mean"),
        Gamma=("gamma", "mean"),
        ARI=("ARI", "mean"),
        RawARI=("RawARI", "mean"),
        Train=("Train", "mean"),
        Audit=("Audit", "mean")
    ).round(6).to_string()
)

selected.to_csv(
    OUT / "reference_selected.csv",
    index=False
)

print("\nFinished:", OUT)
