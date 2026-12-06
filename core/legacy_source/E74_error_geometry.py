from pathlib import Path

src = Path("scripts/E68_capacity_expansion.py")

prefix = src.read_text().split(
    "\nrun_original_pipeline()\n"
)[0].replace(
    "results/E68_capacity_expansion",
    "results/E74_error_geometry"
)

exec(compile(prefix, str(src), "exec"), globals())

from scipy.special import softmax
from scipy.optimize import linear_sum_assignment

E71 = Path(
    "results/E71_residual_expansion/"
    "20261203_210604"
)

ROWS = []
RANK_ROWS = []
PAIR_ROWS = []

THRESHOLDS = [0.1, 0.2, 0.4, 0.6, 1.0]
TOPKS = [2, 3, 5, 10, 20]


def comb2(x):

    x = np.asarray(x, dtype=np.int64)

    return int(
        np.sum(x * (x - 1) // 2)
    )


def pair_count(*arrays):

    x = np.column_stack(arrays)

    _, counts = np.unique(
        x,
        axis=0,
        return_counts=True
    )

    return comb2(counts)


def pair_audit(truth, p0, p1):

    # Correct same-class relationships.
    tp0 = pair_count(truth, p0)
    tp1 = pair_count(truth, p1)

    # Predicted same-cluster relationships.
    pp0 = pair_count(p0)
    pp1 = pair_count(p1)

    # Relationships retained by both models.
    shared = pair_count(p0, p1)

    shared_tp = pair_count(
        truth, p0, p1
    )

    good_merge = tp1 - shared_tp
    bad_split = tp0 - shared_tp

    good_split = (
        pp0 - shared - bad_split
    )

    bad_merge = (
        pp1 - shared - good_merge
    )

    assert min(
        good_merge,
        good_split,
        bad_merge,
        bad_split
    ) >= 0

    changed = (
        good_merge + good_split
        + bad_merge + bad_split
    )

    correct = good_merge + good_split

    return {
        "GoodMerge": good_merge,
        "GoodSplit": good_split,
        "BadMerge": bad_merge,
        "BadSplit": bad_split,
        "ChangedPairs": changed,
        "CorrectionPrecision": (
            correct / changed
            if changed else np.nan
        ),
        "NetCorrectPairs": (
            good_merge + good_split
            - bad_merge - bad_split
        )
    }


for seed in SEEDS:

    print("\n===== E74 SEED", seed, "=====")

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

    with np.load(
        E71 / f"PeakBaseline_{seed}_B300.npz"
    ) as f:

        ids = f["barcode"].astype(str)
        q0 = normalize_q(f["raw_posterior"])
        h0 = normalize_q(f["posterior"])

    assert np.array_equal(
        ids, peak["barcode"].astype(str)
    )

    assert np.max(
        np.abs(fuse(q0, qh, order) - h0)
    ) < 1e-5

    truth_raw = read_labels(ids)

    classes, truth = np.unique(
        truth_raw,
        return_inverse=True
    )

    n, k = h0.shape

    assert len(classes) == k, (
        "Expected one-to-one diagnostic mapping",
        len(classes), k
    )

    p0 = h0.argmax(axis=1)

    root_ari = adjusted_rand_score(
        truth, p0
    )

    # =====================================
    # 1. Diagnostic pathology alignment
    # =====================================

    counts = np.zeros((k, k), dtype=int)

    np.add.at(
        counts,
        (truth, p0),
        1
    )

    true_idx, pred_idx = (
        linear_sum_assignment(-counts)
    )

    true_to_pred = np.empty(k, dtype=int)

    true_to_pred[true_idx] = pred_idx

    mapped_truth = true_to_pred[truth]

    ranking = np.argsort(
        -h0,
        axis=1,
        kind="stable"
    )

    rank = (
        np.argmax(
            ranking == mapped_truth[:, None],
            axis=1
        ) + 1
    )

    wrong = p0 != mapped_truth

    ar = np.arange(n)

    p1 = h0[ar, ranking[:, 0]]
    p2 = h0[ar, ranking[:, 1]]

    margins = (
        (p1 - p2)
        / np.maximum(p1 + p2, EPS)
    )

    i, j, ref_train, ref_audit = (
        make_reference(seed, n)
    )

    # =====================================
    # 2. True-label rank distribution
    # =====================================

    for r in range(1, k+1):

        RANK_ROWS.append({
            "seed": seed,
            "rank": r,
            "Count": int(np.sum(rank == r)),
            "TopKRecall": np.mean(rank <= r)
        })

    print(
        "Mapped classification accuracy:",
        np.mean(~wrong)
    )

    print("Wrong spots:", wrong.sum())

    for topk in TOPKS:

        print(
            "TopK:", topk,
            "Recall:", np.mean(rank <= topk),
            "Repairable wrong:",
            np.sum(wrong & (rank <= topk))
        )

    # =====================================
    # 3. Pathology oracle diagnostics
    # =====================================

    for threshold in THRESHOLDS:

        region = margins <= threshold

        for topk in TOPKS:

            repair = (
                wrong
                & region
                & (rank <= topk)
            )

            p = p0.copy()

            p[repair] = mapped_truth[repair]

            ari = adjusted_rand_score(
                truth, p
            )

            ROWS.append({
                "seed": seed,
                "threshold": threshold,
                "topk": topk,
                "ARI": ari,
                "DeltaARI": ari-root_ari,
                "Region": region.sum(),
                "WrongInRegion": (
                    wrong & region
                ).sum(),
                "Repairable": repair.sum(),
                "Train": relation_score(
                    p, i, j, ref_train
                ),
                "Audit": relation_score(
                    p, i, j, ref_audit
                )
            })

    # =====================================
    # 4. Replay actual E72 candidates
    # =====================================

    configs = [
        ("ExistingGrow", 340, 4.0),
        ("MixedGrow32", 340, 1.0),
        ("MixedGrow32", 340, 4.0),
        ("Residual32", 340, 1.0),
        ("Residual96", 340, 2.0),
        ("ShuffleResidual32", 330, 4.0)
    ]

    for method, budget, gamma in configs:

        path = E71 / (
            f"{method}_{seed}_B{budget}.npz"
        )

        with np.load(path) as f:

            assert np.array_equal(
                ids, f["barcode"].astype(str)
            )

            q1 = normalize_q(
                f["raw_posterior"]
            )

        log0 = np.log(
            np.maximum(q0, EPS)
        )

        delta = (
            np.log(np.maximum(q1, EPS))
            - log0
        )

        delta -= delta.mean(
            axis=1,
            keepdims=True
        )

        q = softmax(
            log0 + gamma * delta,
            axis=1
        )

        h = fuse(q, qh, order)
        p = h.argmax(axis=1)

        moved = p != p0

        fixed = wrong & (
            p == mapped_truth
        )

        damaged = (~wrong) & (
            p != mapped_truth
        )

        still_wrong = moved & wrong & (
            p != mapped_truth
        )

        assert moved.sum() == (
            fixed.sum()
            + damaged.sum()
            + still_wrong.sum()
        )

        PAIR_ROWS.append({
            "seed": seed,
            "method": method,
            "budget": budget,
            "gamma": gamma,
            "ARI": adjusted_rand_score(
                truth, p
            ),
            "Flips": moved.sum(),
            "FixedSpots": fixed.sum(),
            "DamagedSpots": damaged.sum(),
            "StillWrong": still_wrong.sum(),
            "Train": relation_score(
                p, i, j, ref_train
            ),
            "Audit": relation_score(
                p, i, j, ref_audit
            ),
            **pair_audit(truth, p0, p)
        })


# =========================================
# 5. Complete paired summaries
# =========================================

oracle = pd.DataFrame(ROWS)
rank_df = pd.DataFrame(RANK_ROWS)
pairs = pd.DataFrame(PAIR_ROWS)

oracle.to_csv(
    OUT / "oracle_diagnostic.csv",
    index=False
)

rank_df.to_csv(
    OUT / "true_label_rank.csv",
    index=False
)

pairs.to_csv(
    OUT / "pair_audit.csv",
    index=False
)

print("\n===== E74 TRUE LABEL RANK =====")

print(
    rank_df.groupby("rank")[
        ["Count", "TopKRecall"]
    ].mean().round(6).to_string()
)

print("\n===== E74 ORACLE HEADROOM =====")

print(
    oracle.groupby(
        ["threshold", "topk"]
    ).agg(
        Runs=("seed", "nunique"),
        ARI=("ARI", "mean"),
        DeltaARI=("DeltaARI", "mean"),
        Region=("Region", "mean"),
        WrongInRegion=("WrongInRegion", "mean"),
        Repairable=("Repairable", "mean"),
        Train=("Train", "mean"),
        Audit=("Audit", "mean")
    ).round(6).to_string()
)

print("\n===== E74 ACTUAL CORRECTION AUDIT =====")

print(
    pairs.groupby(
        ["method", "budget", "gamma"]
    ).agg(
        Runs=("seed", "nunique"),
        ARI=("ARI", "mean"),
        Flips=("Flips", "mean"),
        FixedSpots=("FixedSpots", "mean"),
        DamagedSpots=("DamagedSpots", "mean"),
        StillWrong=("StillWrong", "mean"),
        GoodMerge=("GoodMerge", "mean"),
        GoodSplit=("GoodSplit", "mean"),
        BadMerge=("BadMerge", "mean"),
        BadSplit=("BadSplit", "mean"),
        Precision=("CorrectionPrecision", "mean"),
        NetCorrectPairs=("NetCorrectPairs", "mean")
    ).round(6).to_string()
)

print("\nFinished:", OUT)
