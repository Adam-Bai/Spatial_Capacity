from pathlib import Path

# Reuse verified E71 feature recovery.
src = Path("scripts/E71_residual_expansion.py")
source = src.read_text()

marker = "\nPCA.fit_transform = traced_pca\n"
assert source.count(marker) == 1

prefix = source.split(marker)[0].replace(
    "results/E71_residual_expansion",
    "results/E75_graph_competition"
)

exec(compile(prefix, str(src), "exec"), globals())

from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

ROWS = []
CANDIDATES = []

FLIP_BUDGETS = [0, 25, 50, 100, 200]
N_SHUFFLES = 3

COMPLETED.clear()


# ========================================
# 1. Recover verified spatial coordinates
# ========================================

def spatial_coordinates(meta, ids):

    meta = meta.copy()

    id_cols = [
        c for c in ["barcode", "barcodes", "spot_id"]
        if c in meta.columns
    ]

    aligned = None

    for c in id_cols:

        if meta[c].astype(str).is_unique:

            candidate = meta.set_index(
                meta[c].astype(str)
            )

            if set(ids).issubset(candidate.index):

                aligned = candidate.loc[ids].copy()
                break

    if aligned is None:

        candidate = meta.copy()
        candidate.index = candidate.index.astype(str)

        if (
            candidate.index.is_unique
            and set(ids).issubset(candidate.index)
        ):
            aligned = candidate.loc[ids].copy()

    assert aligned is not None, (
        "Cannot verify spatial barcode alignment",
        list(meta.columns)
    )

    assert np.array_equal(
        aligned.index.astype(str).to_numpy(),
        ids
    )

    options = [
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("pixel_col", "pixel_row"),
        ("pxl_col", "pxl_row"),
        ("imagecol", "imagerow"),
        ("x", "y"),
        ("array_col", "array_row")
    ]

    for a, b in options:

        if a in aligned and b in aligned:

            xy = aligned[[a, b]].to_numpy(
                dtype=float
            )

            # Visium hexagonal lattice coordinates.
            if a == "array_col":
                xy[:, 1] *= np.sqrt(3.0)

            assert np.isfinite(xy).all()

            assert len(
                np.unique(xy, axis=0)
            ) == len(xy), "Duplicate coordinates"

            print("Spatial columns:", a, b)
            print("Coordinate shape:", xy.shape)

            return xy

    raise RuntimeError(
        f"No verified coordinates: {list(aligned.columns)}"
    )


# ========================================
# 2. Construct neighborhood graphs
# ========================================

def knn_graph(x, k):

    x = np.asarray(x, dtype=float)

    distances, indices = cKDTree(x).query(
        x, k=k+1
    )

    rows = []

    for i in range(len(x)):

        valid = indices[i] != i

        rows.append(
            indices[i][valid][:k]
        )

    neighbors = np.asarray(rows, dtype=int)

    assert neighbors.shape == (len(x), k)

    assert not np.any(
        neighbors == np.arange(len(x))[:, None]
    )

    distance = np.linalg.norm(
        x[neighbors] - x[:, None, :],
        axis=2
    )

    return neighbors, distance


def neighbor_vote(q, neighbors, weights):

    weights = np.asarray(weights, dtype=float)

    total = weights.sum(
        axis=1, keepdims=True
    )

    vote = (
        q[neighbors] * weights[:, :, None]
    ).sum(axis=1)

    vote /= np.maximum(total, EPS)

    isolated = total[:, 0] <= EPS

    vote[isolated] = q[isolated]

    return normalize_q(vote)


def molecular_weights(features, neighbors):

    distance2 = np.sum(
        (
            features[neighbors]
            - features[:, None, :]
        ) ** 2,
        axis=2
    )

    scale = max(
        float(np.median(distance2)),
        EPS
    )

    return np.exp(-distance2 / scale)


def spatial_shuffle(q, neighbors, weights, rng):

    n = len(q)

    perm = rng.permutation(n)

    # Relabel the graph, preserving its topology.
    shuffled = np.empty_like(q)

    shuffled[perm] = neighbor_vote(
        q[perm], neighbors, weights
    )

    return shuffled


# ========================================
# 3. Candidate construction
# ========================================

def hybrid_candidates(original, evidence):

    n = len(original)

    result = np.empty((n, 5), dtype=int)

    for i in range(n):

        candidates = []

        # Preserve original top 3.
        # Add up to 2 evidence-proposed classes.
        sequence = np.r_[
            original[i, :3],
            evidence[i, :2],
            original[i]
        ]

        for k in sequence:

            k = int(k)

            if k not in candidates:
                candidates.append(k)

            if len(candidates) == 5:
                break

        result[i] = candidates

    return result


# ========================================
# 4. Exact relation-change audit
# ========================================

def count_pairs(*arrays):

    a = np.column_stack(arrays)

    _, counts = np.unique(
        a, axis=0, return_counts=True
    )

    counts = counts.astype(np.int64)

    return int(
        (counts * (counts-1) // 2).sum()
    )


def relation_audit(truth, p0, p1):

    tp0 = count_pairs(truth, p0)
    tp1 = count_pairs(truth, p1)

    pp0 = count_pairs(p0)
    pp1 = count_pairs(p1)

    shared = count_pairs(p0, p1)

    shared_tp = count_pairs(
        truth, p0, p1
    )

    gm = tp1 - shared_tp
    bs = tp0 - shared_tp

    gs = pp0 - shared - bs
    bm = pp1 - shared - gm

    assert min(gm, gs, bm, bs) >= 0

    changed = gm + gs + bm + bs

    return {
        "GoodMerge": gm,
        "GoodSplit": gs,
        "BadMerge": bm,
        "BadSplit": bs,
        "NetCorrectPairs": gm+gs-bm-bs,
        "PairPrecision": (
            (gm+gs)/changed
            if changed else np.nan
        )
    }


# ========================================
# 5. Graph evidence competition
# ========================================

def experiment_e75(seed, x, y, meta):

    seed = int(seed)

    print("\n===== E75 SEED", seed, "=====")

    X = recover_upstream(x)

    PCA_CALLS.clear()

    z, _ = residual_features(X, y, seed)

    ids, raw, qh, order, mask = (
        load_root(seed, y)
    )

    h0 = fuse(raw, qh, order)

    n, k = h0.shape

    old = standardize(y)

    xy = spatial_coordinates(meta, ids)

    # Physical 6-neighbor graph.
    ns, ds = knn_graph(xy, 6)

    spacing = np.median(ds[:, 0])

    # Prevent connections across tissue holes.
    ws = (ds <= 1.30 * spacing).astype(float)

    print("Median spacing:", spacing)
    print("Mean physical degree:", ws.sum(1).mean())

    # Molecular similarity graphs.
    no, _ = knn_graph(old, 16)
    nr, _ = knn_graph(z, 16)

    wo = molecular_weights(old, no)
    wr = molecular_weights(z, nr)

    # Restrict molecular weighting to physical
    # neighbors to avoid arbitrary spatial smoothing.
    wso = ws * molecular_weights(old, ns)
    wsr = ws * molecular_weights(z, ns)

    votes = {
        "Spatial": neighbor_vote(h0, ns, ws),
        "OldRNA": neighbor_vote(h0, no, wo),
        "ResidualRNA": neighbor_vote(h0, nr, wr),
        "SpatialOldRNA": neighbor_vote(
            h0, ns, wso
        ),
        "SpatialResidual": neighbor_vote(
            h0, ns, wsr
        )
    }

    votes["SpatialJoint"] = normalize_q(
        0.5 * votes["SpatialOldRNA"]
        + 0.5 * votes["SpatialResidual"]
    )

    rng = np.random.default_rng(seed + 75000)

    for rep in range(N_SHUFFLES):

        votes[f"SpatialShuffle_{rep}"] = (
            spatial_shuffle(h0, ns, ws, rng)
        )

        votes[f"JointShuffle_{rep}"] = (
            spatial_shuffle(
                h0, ns, 0.5*(wso+wsr), rng
            )
        )

    # Original model ranking.
    ranking = np.argsort(
        -h0, axis=1, kind="stable"
    )

    p0 = ranking[:, 0]

    ar = np.arange(n)

    p1 = h0[ar, ranking[:, 0]]
    p2 = h0[ar, ranking[:, 1]]

    margin = (
        (p1-p2) / np.maximum(p1+p2, EPS)
    )

    root_size = np.bincount(
        p0, minlength=k
    )

    floor = np.maximum(
        1, np.ceil(0.25*root_size)
    ).astype(int)

    # Pathology used ONLY for retrospective audit.
    truth_raw = read_labels(ids)

    classes, truth = np.unique(
        truth_raw, return_inverse=True
    )

    assert len(classes) == k

    contingency = np.zeros(
        (k, k), dtype=np.int64
    )

    np.add.at(
        contingency, (truth, p0), 1
    )

    ri, ci = linear_sum_assignment(
        -contingency
    )

    mapping = np.empty(k, dtype=int)
    mapping[ri] = ci

    mapped_truth = mapping[truth]

    wrong = p0 != mapped_truth

    root_ari = adjusted_rand_score(truth, p0)

    print("Root ARI:", root_ari)

    # Reference scores are recorded for comparison,
    # but never control correction selection.
    i, j, ref_train, ref_audit = (
        make_reference(seed, n)
    )

    for method, v in votes.items():

        vrank = np.argsort(
            -v, axis=1, kind="stable"
        )

        candidate_sets = {
            "Top2": ranking[:, :2],
            "Top3": ranking[:, :3],
            "Top5": ranking[:, :5],
            "Hybrid5": hybrid_candidates(
                ranking, vrank
            ),
            "All20": ranking
        }

        for cname, cand in candidate_sets.items():

            # Retrospective candidate recall audit.
            in_set = np.any(
                cand == mapped_truth[:, None],
                axis=1
            )

            CANDIDATES.append({
                "seed": seed,
                "method": method,
                "candidate": cname,
                "Width": cand.shape[1],
                "Recall": in_set.mean(),
                "WrongCovered": int(
                    np.sum(wrong & in_set)
                )
            })

            cv = v[ar[:, None], cand]

            best = cand[
                ar, cv.argmax(axis=1)
            ]

            gain = (
                v[ar, best] - v[ar, p0]
            )

            # Compare traditional uncertainty gating
            # versus evidence-disagreement gating.
            for gate, region in [
                ("Margin04", margin <= 0.4),
                ("ConflictAll", np.ones(n, dtype=bool))
            ]:

                eligible = np.flatnonzero(
                    region
                    & (best != p0)
                    & (gain > 1e-12)
                )

                sequence = eligible[
                    np.argsort(
                        -gain[eligible],
                        kind="stable"
                    )
                ]

                p = p0.copy()
                sizes = root_size.copy()

                accepted = []

                # Construct one nested correction path.
                # Never violate component survival.
                for idx in sequence:

                    a = int(p0[idx])
                    b = int(best[idx])

                    if sizes[a] <= floor[a]:
                        continue

                    accepted.append(int(idx))

                    sizes[a] -= 1
                    sizes[b] += 1

                    if len(accepted) >= max(FLIP_BUDGETS):
                        break

                for budget in FLIP_BUDGETS:

                    p = p0.copy()

                    chosen = np.asarray(
                        accepted[:budget],
                        dtype=int
                    )

                    p[chosen] = best[chosen]

                    moved = p != p0

                    final_size = np.bincount(
                        p, minlength=k
                    )

                    assert np.all(
                        final_size >= floor
                    )

                    fixed = wrong & (
                        p == mapped_truth
                    )

                    damaged = (~wrong) & (
                        p != mapped_truth
                    )

                    ari = adjusted_rand_score(
                        truth, p
                    )

                    ROWS.append({
                        "seed": seed,
                        "method": method,
                        "candidate": cname,
                        "gate": gate,
                        "Budget": budget,
                        "Flips": int(moved.sum()),
                        "FullBudget": (
                            moved.sum() == budget
                        ),
                        "Eligible": len(eligible),
                        "ARI": ari,
                        "DeltaARI": ari-root_ari,
                        "NMI": normalized_mutual_info_score(
                            truth, p
                        ),
                        "Fixed": int(fixed.sum()),
                        "Damaged": int(damaged.sum()),
                        "StillWrong": int(
                            moved.sum()
                            - fixed.sum()
                            - damaged.sum()
                        ),
                        "HighMarginFlips": int(
                            np.sum(
                                moved & (margin > 0.6)
                            )
                        ),
                        "MinSize": final_size.min(),
                        "Train": relation_score(
                            p, i, j, ref_train
                        ),
                        "Audit": relation_score(
                            p, i, j, ref_audit
                        ),
                        **relation_audit(truth, p0, p)
                    })

        print(
            "Finished graph:", method,
            flush=True
        )

    COMPLETED.add(seed)


# ========================================
# 6. Recover historical feature state
# ========================================

def capture(state):

    experiment_e75(
        state["seed"],
        state["x"],
        state["y"],
        state["meta"]
    )

    if COMPLETED == set(SEEDS):
        raise CaptureComplete


PCA.fit_transform = traced_pca

try:
    run_original_pipeline()
finally:
    PCA.fit_transform = ORIGINAL_PCA

assert COMPLETED == set(SEEDS)


# ========================================
# 7. Complete seed summaries
# ========================================

df = pd.DataFrame(ROWS)
cd = pd.DataFrame(CANDIDATES)

df.to_csv(
    OUT / "correction_trajectory.csv",
    index=False
)

cd.to_csv(
    OUT / "candidate_audit.csv",
    index=False
)

# Average shuffle replicates within each seed.
df["arm"] = df.method.str.replace(
    r"_\d+$", "", regex=True
)

cd["arm"] = cd.method.str.replace(
    r"_\d+$", "", regex=True
)

keys = [
    "arm", "candidate", "gate", "Budget"
]

metrics = [
    "ARI", "DeltaARI", "NMI",
    "Flips", "Eligible",
    "Fixed", "Damaged", "StillWrong",
    "HighMarginFlips", "PairPrecision",
    "NetCorrectPairs", "Train", "Audit"
]

agg = {m: (m, "mean") for m in metrics}
agg["FullBudget"] = ("FullBudget", "all")
agg["MinSize"] = ("MinSize", "min")

per_seed = df.groupby(
    ["seed"] + keys
).agg(**agg).reset_index()

per_seed.to_csv(
    OUT / "per_seed.csv",
    index=False
)

summary = per_seed.groupby(keys).agg(
    Runs=("seed", "nunique"),
    FullRuns=("FullBudget", "sum"),
    ARI_std=("ARI", "std"),
    **{m: (m, "mean") for m in metrics}
).reset_index()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

complete = summary[
    (summary.Runs == len(SEEDS))
    & (summary.FullRuns == len(SEEDS))
]

print("\n===== E75 CANDIDATE COVERAGE =====")

candidate_seed = cd.groupby(
    ["seed", "arm", "candidate"]
)[["Recall", "WrongCovered"]].mean()

print(
    candidate_seed.groupby(
        ["arm", "candidate"]
    ).mean().round(6).to_string()
)

print("\n===== E75 PRIMARY MATCHED CORRECTION =====")

print(
    complete[
        (complete.Budget == 50)
        & (complete.candidate == "Hybrid5")
        & (complete.gate == "ConflictAll")
    ].round(6).to_string(index=False)
)

print("\n===== E75 TOP COMPLETE CONFIGS =====")

print(
    complete.sort_values(
        "ARI", ascending=False
    ).head(25).round(6).to_string(index=False)
)

print("\n===== E75 GATE COMPARISON =====")

print(
    complete[
        (complete.Budget == 50)
        & (complete.candidate == "Hybrid5")
    ][
        [
            "arm", "gate", "ARI", "DeltaARI",
            "Fixed", "Damaged",
            "HighMarginFlips",
            "PairPrecision"
        ]
    ].round(6).to_string(index=False)
)

print("\nFinished:", OUT)
