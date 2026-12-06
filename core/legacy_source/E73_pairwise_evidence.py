from pathlib import Path

# Reuse E71's verified upstream recovery.
src = Path("scripts/E71_residual_expansion.py")

source = src.read_text()

marker = "\nPCA.fit_transform = traced_pca\n"

assert source.count(marker) == 1

prefix = source.split(marker)[0]

prefix = prefix.replace(
    "results/E71_residual_expansion",
    "results/E73_pairwise_evidence"
)

exec(compile(prefix, str(src), "exec"), globals())

from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from itertools import combinations

ROWS = []
PAIR_ROWS = []

GAMMAS = [0, 0.25, 0.5, 1, 2, 4]
MARGINS = [0.2, 0.4]

N_FOLDS = 3
N_SHUFFLES = 3
MIN_CORE = 8

COMPLETED.clear()


# -----------------------------------------
# Pairwise classifier.
# Train only on pseudo-labels.
# -----------------------------------------

def fit_direction(F, ia, ib, test):

    idx = np.r_[ia, ib]

    target = np.r_[
        np.ones(len(ia)),
        np.zeros(len(ib))
    ]

    clf = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=500
    )

    clf.fit(F[idx], target)

    train_score = clf.decision_function(
        F[idx]
    )

    scale = max(
        np.sqrt(np.mean(train_score ** 2)),
        1e-8
    )

    score = clf.decision_function(
        F[test]
    ) / scale

    return np.clip(score, -3, 3)


def confident_half(indices, margins):

    order = np.argsort(
        -margins[indices],
        kind="stable"
    )

    count = max(
        MIN_CORE,
        int(np.ceil(len(indices) * 0.5))
    )

    return indices[order[:count]]


# -----------------------------------------
# Cross-fitted pairwise evidence.
# -----------------------------------------

def pair_experiment(seed, x, y):

    seed = int(seed)

    print("\n===== E73 SEED", seed, "=====")

    X = recover_upstream(x)

    PCA_CALLS.clear()

    z, ratio = residual_features(X, y, seed)

    assert z.shape[1] >= 96, z.shape

    ids, raw, qh, order, mask = (
        load_root(seed, y)
    )

    h0 = fuse(raw, qh, order)

    n, k = h0.shape

    old = standardize(y)

    z32 = z[:, :32]
    z96 = z[:, :96]

    truth = read_labels(ids)

    i, j, ref_train, ref_audit = (
        make_reference(seed, n)
    )

    ranking = np.argsort(
        -h0, axis=1, kind="stable"
    )

    first = ranking[:, 0]
    second = ranking[:, 1]

    ar = np.arange(n)

    p1 = h0[ar, first]
    p2 = h0[ar, second]

    margins = (
        (p1 - p2)
        / np.maximum(p1 + p2, EPS)
    )

    # Canonical pair order.
    A = np.minimum(first, second)
    B = np.maximum(first, second)

    mass = h0[ar, A] + h0[ar, B]

    logodds = (
        np.log(np.maximum(h0[ar, A], EPS))
        - np.log(np.maximum(h0[ar, B], EPS))
    )

    rng = np.random.default_rng(seed + 73000)

    folds = np.empty(n, dtype=int)

    folds[rng.permutation(n)] = (
        np.arange(n) % N_FOLDS
    )

    features = {
        "OldLocal32": old,
        "ResidualGlobal32": z32,
        "ResidualLocal32": z32,
        "ResidualLocal96": z96,
        "MixedLocal64": np.column_stack([
            old, z32
        ])
    }

    # Same-width random controls.
    for rep in range(N_SHUFFLES):

        perm = rng.permutation(n)

        features[f"Shuffle32_{rep}"] = (
            z32[perm]
        )

        features[f"Shuffle96_{rep}"] = (
            z96[perm]
        )

        features[f"MixedShuffle64_{rep}"] = (
            np.column_stack([
                old, z32[perm]
            ])
        )

    scores = {
        name: np.zeros(n)
        for name in features
    }

    covered = np.zeros(n, dtype=bool)

    # -------------------------------------
    # Each test spot is excluded from
    # fitting its pairwise classifier.
    # -------------------------------------

    for fold in range(N_FOLDS):

        train = folds != fold
        test = folds == fold

        for a, b in combinations(range(k), 2):

            pair = (A == a) & (B == b)

            te = np.flatnonzero(
                test & pair & (margins <= 0.4)
            )

            if not len(te):
                continue

            la = np.flatnonzero(
                train & pair & (first == a)
            )

            lb = np.flatnonzero(
                train & pair & (first == b)
            )

            # Identical coverage for all arms.
            if min(len(la), len(lb)) < MIN_CORE:
                continue

            la = confident_half(la, margins)
            lb = confident_half(lb, margins)

            ga = confident_half(
                np.flatnonzero(train & (first == a)),
                margins
            )

            gb = confident_half(
                np.flatnonzero(train & (first == b)),
                margins
            )

            for method, F in features.items():

                if method == "ResidualGlobal32":
                    ia, ib = ga, gb
                else:
                    ia, ib = la, lb

                scores[method][te] = fit_direction(
                    F, ia, ib, te
                )

            covered[te] = True

            PAIR_ROWS.append({
                "seed": seed,
                "fold": fold,
                "a": a,
                "b": b,
                "TrainA": len(la),
                "TrainB": len(lb),
                "Test": len(te)
            })

    print("Covered spots:", covered.sum())
    print("Coverage:", covered.mean())

    root_ari = adjusted_rand_score(
        truth, first
    )

    floor = np.maximum(
        1,
        np.ceil(
            0.25 * np.bincount(first, minlength=k)
        )
    )

    # -------------------------------------
    # Intervene only on competing pairs.
    # -------------------------------------

    for method, score in scores.items():

        for threshold in MARGINS:

            active = covered & (
                margins <= threshold
            )

            active_idx = np.flatnonzero(active)

            for gamma in GAMMAS:

                h = h0.copy()

                if gamma > 0:

                    t = active_idx

                    new_margin = (
                        logodds[t]
                        + gamma * score[t]
                    )

                    pa = mass[t] * expit(new_margin)

                    h[t, A[t]] = pa

                    h[t, B[t]] = mass[t] - pa

                assert np.max(
                    np.abs(h.sum(axis=1) - 1)
                ) < 1e-8

                assert np.array_equal(
                    h[~active],
                    h0[~active]
                )

                assert np.all(h >= -1e-10)

                if gamma == 0:
                    assert np.array_equal(h, h0)

                pred = h.argmax(axis=1)

                size = np.bincount(
                    pred, minlength=k
                )

                ari = adjusted_rand_score(
                    truth, pred
                )

                ROWS.append({
                    "seed": seed,
                    "method": method,
                    "threshold": threshold,
                    "gamma": gamma,
                    "ARI": ari,
                    "DeltaARI": ari - root_ari,
                    "NMI": normalized_mutual_info_score(
                        truth, pred
                    ),
                    "Train": relation_score(
                        pred, i, j, ref_train
                    ),
                    "Audit": relation_score(
                        pred, i, j, ref_audit
                    ),
                    "Covered": int(covered.sum()),
                    "Active": int(active.sum()),
                    "Flips": int(
                        np.sum(pred != first)
                    ),
                    "PosteriorL1": np.abs(
                        h-h0
                    ).sum(axis=1).mean(),
                    "MinSize": int(size.min()),
                    "Feasible": bool(
                        np.all(size >= floor)
                    )
                })

    COMPLETED.add(seed)


def capture(state):

    pair_experiment(
        state["seed"],
        state["x"],
        state["y"]
    )

    if COMPLETED == set(SEEDS):
        raise CaptureComplete


# Recover upstream features from E45.

PCA.fit_transform = traced_pca

try:
    run_original_pipeline()
finally:
    PCA.fit_transform = ORIGINAL_PCA

assert COMPLETED == set(SEEDS)


# -----------------------------------------
# Summary: average random replicates
# within seed before averaging seeds.
# -----------------------------------------

df = pd.DataFrame(ROWS)

df.to_csv(
    OUT / "pairwise_trajectory.csv",
    index=False
)

pd.DataFrame(PAIR_ROWS).to_csv(
    OUT / "pair_coverage.csv",
    index=False
)

df["arm"] = df.method.str.replace(
    r"_\d+$", "", regex=True
)

keys = [
    "seed", "arm", "threshold", "gamma"
]

seed_summary = df.groupby(keys).agg(
    ARI=("ARI", "mean"),
    DeltaARI=("DeltaARI", "mean"),
    NMI=("NMI", "mean"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    Active=("Active", "mean"),
    Flips=("Flips", "mean"),
    MinSize=("MinSize", "min"),
    Feasible=("Feasible", "all")
).reset_index()

summary = seed_summary.groupby(
    ["arm", "threshold", "gamma"]
).agg(
    Runs=("seed", "nunique"),
    FeasibleRuns=("Feasible", "sum"),
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    DeltaARI=("DeltaARI", "mean"),
    NMI=("NMI", "mean"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    Active=("Active", "mean"),
    Flips=("Flips", "mean"),
    MinSize=("MinSize", "min")
).reset_index()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

print("\n===== E73 PAIRWISE FRONTIER =====")

print(
    summary.round(6).to_string(index=False)
)

# Fixed primary configuration.
# No pathology-dependent hyperparameter selection.

print("\n===== E73 PRIMARY CONFIGURATION =====")

print(
    summary[
        (summary.threshold == 0.2)
        & (summary.gamma == 0.5)
    ].round(6).to_string(index=False)
)

comparisons = [
    ("ResidualLocal32", "Shuffle32"),
    ("ResidualLocal96", "Shuffle96"),
    ("MixedLocal64", "MixedShuffle64"),
    ("ResidualLocal32", "ResidualGlobal32"),
    ("ResidualLocal32", "OldLocal32")
]

effects = []

for real, control in comparisons:

    a = seed_summary[
        seed_summary.arm == real
    ]

    b = seed_summary[
        seed_summary.arm == control
    ]

    pair = a.merge(
        b,
        on=["seed", "threshold", "gamma"],
        suffixes=("_real", "_control"),
        validate="one_to_one"
    )

    pair["GainARI"] = (
        pair.ARI_real - pair.ARI_control
    )

    pair["Win"] = pair.GainARI > 1e-12

    pair["BothFeasible"] = (
        pair.Feasible_real
        & pair.Feasible_control
    )

    pair["Real"] = real
    pair["Control"] = control

    effects.append(pair)

effects = pd.concat(effects, ignore_index=True)

effects.to_csv(
    OUT / "paired_effects.csv",
    index=False
)

print("\n===== E73 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real", "Control", "threshold", "gamma"
    ]).agg(
        Runs=("seed", "nunique"),
        FeasiblePairs=("BothFeasible", "sum"),
        GainARI=("GainARI", "mean"),
        Wins=("Win", "sum"),
        RealFlips=("Flips_real", "mean"),
        ControlFlips=("Flips_control", "mean")
    ).round(6).to_string()
)

print("\n===== E73 EXPLORATORY TOP =====")

valid = summary[
    (summary.Runs == len(SEEDS))
    & (summary.FeasibleRuns == len(SEEDS))
]

print(
    valid.sort_values(
        "ARI", ascending=False
    ).head(15).round(6).to_string(index=False)
)

print("\nFinished:", OUT)
