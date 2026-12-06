from pathlib import Path

# =========================================
# 1. Reuse verified E68 pipeline
# =========================================

SRC = Path("scripts/E68_capacity_expansion.py")

prefix = SRC.read_text().split(
    "\nrun_original_pipeline()\n"
)[0]

prefix = prefix.replace(
    "results/E68_capacity_expansion",
    "results/E71_residual_expansion"
)

exec(compile(prefix, str(SRC), "exec"), globals())

from sklearn.decomposition import PCA
from sklearn.utils.extmath import randomized_svd
from scipy import sparse

E68 = ROOT / (
    "results/E68_capacity_expansion/"
    "20261201_165717"
)

TRAJ = pd.read_csv(E68 / "trajectory.csv")

ORIGIN = "UniformGrow"
ROOT_BUDGET = 300

ADD_STEPS = 40
SCREEN_COUNT = 24

N_EXPECTED = 3798

PCA_CALLS = []

RECORDS.clear()
COMPLETED.clear()

ORIGINAL_PCA = PCA.fit_transform


# =========================================
# 2. Capture exact upstream PCA input
# =========================================

def traced_pca(self, X, *args, **kwargs):

    shape = getattr(X, "shape", ())

    track = (
        len(shape) == 2
        and shape[0] == N_EXPECTED
        and shape[1] >= D
    )

    if track:

        # PCA with copy=False may mutate its input.
        upstream = (
            X.copy()
            if not getattr(self, "copy", True)
            else X
        )

    result = ORIGINAL_PCA(
        self, X, *args, **kwargs
    )

    if track:

        PCA_CALLS.append({
            "input": upstream,
            "output": np.asarray(result).copy(),
            "shape": shape
        })

        print(
            "[PCA TRACE]",
            shape, "->", result.shape,
            flush=True
        )

    return result


def recover_upstream(x):

    matches = []

    for item in PCA_CALLS:

        z = item["output"]

        if z.shape[1] < x.shape[1]:
            continue

        prefix = z[:, :x.shape[1]]

        err = (
            np.linalg.norm(prefix - x)
            / max(np.linalg.norm(x), EPS)
        )

        print(
            "Upstream candidate:",
            item["shape"],
            "relative replay:", err
        )

        if err < 1e-6:
            matches.append(item)

    assert matches, (
        "Cannot replay original x from PCA output. "
        "Inspect nested_pca source."
    )

    first = matches[0]["input"]

    if sparse.issparse(first):
        first = first.toarray()

    first = np.asarray(first, dtype=np.float64)

    # Refuse ambiguous upstream sources.
    for other in matches[1:]:

        a = other["input"]

        if sparse.issparse(a):
            a = a.toarray()

        a = np.asarray(a)

        assert (
            a.shape == first.shape
            and np.allclose(a, first)
        ), "Ambiguous PCA input"

    assert first.shape[0] == N_EXPECTED
    assert np.isfinite(first).all()

    print("VERIFIED UPSTREAM:", first.shape)

    return first


# =========================================
# 3. Construct orthogonal residual features
# =========================================

def standardize(z):

    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(axis=0)

    std = z.std(axis=0)

    valid = std > 1e-10

    scale = np.where(valid, std, 1.0)

    z /= scale

    z[:, ~valid] = 0.0

    return z


def residual_features(X, y, seed):

    Xc = X - X.mean(axis=0)
    Yc = y - y.mean(axis=0)

    U, s, _ = np.linalg.svd(
        Yc, full_matrices=False
    )

    keep = s > s[0] * 1e-10

    Q = U[:, keep]

    # Remove the old 32-dimensional subspace.
    R = Xc - Q @ (Q.T @ Xc)

    original_energy = np.sum(Xc ** 2)
    residual_energy = np.sum(R ** 2)

    ratio = residual_energy / max(
        original_energy, EPS
    )

    print("Original feature shape:", X.shape)
    print("Old subspace rank:", Q.shape[1])
    print("Residual energy ratio:", ratio)

    max_rank = min(
        96,
        R.shape[1],
        R.shape[0] - Q.shape[1] - 1
    )

    assert max_rank > 0

    if R.shape[1] <= 512:

        u, sv, _ = np.linalg.svd(
            R, full_matrices=False
        )

        u = u[:, :max_rank]
        sv = sv[:max_rank]

    else:

        u, sv, _ = randomized_svd(
            R,
            n_components=max_rank,
            n_iter=7,
            random_state=seed
        )

    # Ignore numerical residual directions.
    tol = max(
        1e-10,
        np.sqrt(original_energy) * 1e-7
    )

    valid = sv > tol

    z = u[:, valid] * sv[valid]

    assert z.shape[1] > 0, (
        "No effective residual directions "
        "in the available upstream features."
    )

    z = z - Q @ (Q.T @ z)
    z = standardize(z)

    orth_error = np.max(
        np.abs(Q.T @ z)
    ) / np.sqrt(len(z))

    print("Available residual rank:", z.shape[1])
    print("Orthogonality error:", orth_error)
    print("Residual singular values:", sv[valid][:10])

    assert orth_error < 1e-7

    return z, ratio


# =========================================
# 4. Recover E68 peak exactly
# =========================================

def load_root(seed, y):

    peak = read_peak(seed, "RefUniform")

    root_raw = normalize_q(
        peak["raw_posterior"]
    )

    root_hr = normalize_q(
        peak["posterior"]
    )

    order = align_columns(
        root_hr, root_raw
    )

    qh = (
        2 * root_hr - root_raw[:, order]
    )

    assert qh.min() >= -1e-5

    qh = normalize_q(qh)

    assert np.max(
        np.abs(
            fuse(root_raw, qh, order)
            - root_hr
        )
    ) < 1e-5

    path = E68 / (
        f"{ORIGIN}_{seed}_B{ROOT_BUDGET}.npz"
    )

    with np.load(path) as saved:

        ids = saved["barcode"].astype(str)
        q = normalize_q(saved["raw_posterior"])
        h = normalize_q(saved["posterior"])
        mask = saved["mask"].astype(bool)

    assert np.array_equal(
        ids, peak["barcode"].astype(str)
    )

    assert mask.shape == (K, D)
    assert mask.sum() == ROOT_BUDGET

    # Replay E68's original coordinate additions.
    trajectory = TRAJ[
        (TRAJ.seed == seed)
        & (TRAJ.method == ORIGIN)
        & (TRAJ.budget <= ROOT_BUDGET)
    ].sort_values("step")

    assert len(trajectory) == (
        ROOT_BUDGET - 160
    )

    replay = root_raw.copy()

    for row in trajectory.itertuples():

        replay = add_direction(
            replay,
            y,
            int(row.added_component),
            int(row.added_direction),
            float(row.coefficient)
        )

    err = np.max(np.abs(replay - q))

    print("E68 raw replay error:", err)

    assert err < 1e-5

    fused = fuse(q, qh, order)

    err = np.max(np.abs(fused - h))

    print("E68 HR replay error:", err)

    assert err < 1e-5

    return ids, q, qh, order, mask


# =========================================
# 5. Residual expansion experiment
# =========================================

def experiment(seed, x, y):

    seed = int(seed)

    print("\n===== E71 SEED", seed, "=====")

    X = recover_upstream(x)

    PCA_CALLS.clear()

    z, residual_ratio = residual_features(
        X, y, seed
    )

    ids, root_q, qh, order, old_mask = (
        load_root(seed, y)
    )

    truth = read_labels(ids)

    n = len(ids)

    i, j, ref_train, ref_audit = (
        make_reference(seed, n)
    )

    h0 = fuse(root_q, qh, order)

    root_ari = adjusted_rand_score(
        truth, h0.argmax(axis=1)
    )

    print("ROOT ARI:", root_ari)

    raw_floor = np.maximum(
        1,
        np.ceil(
            0.25 * np.bincount(
                root_q.argmax(axis=1),
                minlength=K
            )
        )
    )

    hr_floor = np.maximum(
        1,
        np.ceil(
            0.25 * np.bincount(
                h0.argmax(axis=1),
                minlength=K
            )
        )
    )

    def feasible(q, h):

        raw_size = np.bincount(
            q.argmax(axis=1), minlength=K
        )

        hr_size = np.bincount(
            h.argmax(axis=1), minlength=K
        )

        return (
            np.all(raw_size >= raw_floor)
            and np.all(hr_size >= hr_floor)
        )

    def evidence(q):

        h = fuse(q, qh, order)

        return relation_score(
            h.argmax(axis=1),
            i, j, ref_train
        )

    def record(
        method, step, q,
        mask, n_old, move=None
    ):

        h = fuse(q, qh, order)

        pred = h.argmax(axis=1)
        raw_pred = q.argmax(axis=1)

        if n_old:

            added_old = (
                mask[:, :n_old].sum()
                - old_mask.sum()
            )

            added_new = mask[:, n_old:].sum()

        else:

            added_old = 0
            added_new = mask.sum()

        total = int(
            ROOT_BUDGET
            + added_old
            + added_new
        )

        assert total == ROOT_BUDGET + step

        row = {
            "seed": seed,
            "method": method,
            "step": step,
            "budget": total,
            "AddedOld": int(added_old),
            "AddedNew": int(added_new),
            "ARI": adjusted_rand_score(
                truth, pred
            ),
            "RawARI": adjusted_rand_score(
                truth, raw_pred
            ),
            "NMI": normalized_mutual_info_score(
                truth, pred
            ),
            "Train": relation_score(
                pred, i, j, ref_train
            ),
            "Audit": relation_score(
                pred, i, j, ref_audit
            ),
            "MinSize": int(
                np.bincount(
                    pred, minlength=K
                ).min()
            ),
            "ResidualRatio": residual_ratio
        }

        row["DeltaARI"] = (
            row["ARI"] - root_ari
        )

        if move is not None:

            row["component"] = move[0]
            row["direction"] = move[1]
            row["coefficient"] = move[2]

        RECORDS.append(row)

        if step % 10 == 0:

            print(
                method,
                "Step", step,
                "ARI", round(row["ARI"], 6),
                "Raw", round(row["RawARI"], 6),
                "Train", round(row["Train"], 6),
                "New", added_new,
                flush=True
            )

            np.savez_compressed(
                OUT / (
                    f"{method}_{seed}"
                    f"_B{total}.npz"
                ),
                barcode=ids,
                posterior=h,
                raw_posterior=q,
                mask=mask,
                n_old=n_old
            )

    record(
        "PeakBaseline", 0,
        root_q, old_mask, D
    )

    # Match feature scales across all arms.
    old_features = standardize(y)

    configs = [
        (
            "ExistingGrow",
            old_features,
            old_mask.copy(),
            D
        )
    ]

    rank = z.shape[1]

    widths = sorted(
        set(
            [d for d in [16, 32, 96] if d <= rank]
            + [rank]
        )
    )

    for d in widths:

        configs.append((
            f"Residual{d}",
            z[:, :d],
            np.zeros((K, d), dtype=bool),
            0
        ))

    control_d = min(32, rank)

    configs.append((
        f"MixedGrow{control_d}",
        np.column_stack([
            old_features, z[:, :control_d]
        ]),
        np.column_stack([
            old_mask,
            np.zeros(
                (K, control_d),
                dtype=bool
            )
        ]),
        D
    ))

    # Preserve covariance within residual features,
    # but destroy their alignment with tissue spots.
    rng = np.random.default_rng(seed + 71000)

    perm = rng.permutation(n)

    configs.append((
        f"ShuffleResidual{control_d}",
        z[perm, :control_d],
        np.zeros(
            (K, control_d),
            dtype=bool
        ),
        0
    ))

    # =====================================
    # 6. Equal-search-budget growth
    # =====================================

    for method, features, initial_mask, n_old in configs:

        q = root_q.copy()
        mask = initial_mask.copy()

        d = features.shape[1]

        additions = np.zeros(K, dtype=int)

        record(
            method, 0, q, mask, n_old
        )

        for step in range(1, ADD_STEPS + 1):

            nk = q.sum(axis=0)

            mu = (
                q.T @ features
            ) / np.maximum(nk[:, None], EPS)

            gain = (
                0.5 * nk[:, None] * mu ** 2
            )

            gain[mask] = -np.inf

            # Balanced growth, matching the
            # strongest E68 strategy.
            eligible = (~mask).any(axis=1)

            if not eligible.any():
                break

            allowed = eligible & (
                additions
                <= additions[eligible].min()
            )

            gain[~allowed] = -np.inf

            candidates = np.argsort(
                -gain.ravel(),
                kind="stable"
            )[:SCREEN_COUNT]

            best = None

            for idx in candidates:

                k, direction = np.unravel_index(
                    idx, (K, d)
                )

                if not np.isfinite(
                    gain[k, direction]
                ):
                    continue

                coefficient = mu[k, direction]

                trial_q = add_direction(
                    q,
                    features,
                    k,
                    direction,
                    coefficient
                )

                trial_h = fuse(
                    trial_q, qh, order
                )

                if not feasible(
                    trial_q, trial_h
                ):
                    continue

                score = evidence(trial_q)

                if (
                    best is None
                    or score > best[0]
                ):

                    best = (
                        score,
                        k,
                        direction,
                        coefficient,
                        trial_q
                    )

            if best is None:

                print(
                    method,
                    "No feasible addition:",
                    step
                )

                break

            score, k, direction, coef, q = best

            assert not mask[k, direction]

            mask[k, direction] = True

            additions[k] += 1

            record(
                method,
                step,
                q,
                mask,
                n_old,
                move=(k, direction, coef)
            )

        print(
            method,
            "Added per component:",
            additions
        )

    COMPLETED.add(seed)


# =========================================
# 7. Capture historical feature construction
# =========================================

def capture(state):

    experiment(
        state["seed"],
        state["x"],
        state["y"]
    )

    if COMPLETED == set(SEEDS):
        raise CaptureComplete


PCA.fit_transform = traced_pca

try:

    run_original_pipeline()

finally:

    PCA.fit_transform = ORIGINAL_PCA

assert COMPLETED == set(SEEDS)


# =========================================
# 8. Summarize complete paired results
# =========================================

df = pd.DataFrame(RECORDS)

df.to_csv(
    OUT / "trajectory.csv",
    index=False
)

summary = df.groupby(
    ["method", "step", "budget"]
).agg(
    Runs=("seed", "nunique"),
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),
    NMI=("NMI", "mean"),
    DeltaARI=("DeltaARI", "mean"),
    AddedOld=("AddedOld", "mean"),
    AddedNew=("AddedNew", "mean"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    MinSize=("MinSize", "min")
).reset_index()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

complete = summary[
    summary.Runs == len(SEEDS)
].copy()

print("\n===== E71 COMPLETE FRONTIER =====")

print(
    complete[
        complete.step.isin(
            [0, 10, 20, 30, 40]
        )
    ].round(6).to_string(index=False)
)

# Reference-selected stopping time.
# No pathology labels enter selection.

bank = df[df.method != "PeakBaseline"]

selected = bank.loc[
    bank.groupby(
        ["seed", "method"]
    ).Train.idxmax()
].copy()

selected.to_csv(
    OUT / "reference_selected.csv",
    index=False
)

print("\n===== E71 REFERENCE-SELECTED =====")

print(
    selected.groupby("method").agg(
        Runs=("seed", "nunique"),
        Budget=("budget", "mean"),
        ARI=("ARI", "mean"),
        RawARI=("RawARI", "mean"),
        DeltaARI=("DeltaARI", "mean"),
        AddedOld=("AddedOld", "mean"),
        AddedNew=("AddedNew", "mean"),
        Train=("Train", "mean"),
        Audit=("Audit", "mean")
    ).round(6).to_string()
)


# Paired effects versus existing-direction growth.

baseline = df[
    df.method == "ExistingGrow"
][
    ["seed", "step", "ARI", "RawARI"]
].rename(columns={
    "ARI": "ControlARI",
    "RawARI": "ControlRawARI"
})

paired = df[
    df.method != "PeakBaseline"
].merge(
    baseline,
    on=["seed", "step"],
    validate="many_to_one"
)

paired["GainARI"] = (
    paired.ARI - paired.ControlARI
)

paired["GainRawARI"] = (
    paired.RawARI - paired.ControlRawARI
)

paired["Win"] = paired.GainARI > 1e-12

paired.to_csv(
    OUT / "paired_results.csv",
    index=False
)

print("\n===== E71 PAIRED EFFECTS =====")

print(
    paired[
        paired.step.isin(
            [10, 20, 30, 40]
        )
    ].groupby(
        ["method", "step"]
    ).agg(
        Runs=("seed", "nunique"),
        GainARI=("GainARI", "mean"),
        GainRawARI=("GainRawARI", "mean"),
        Wins=("Win", "sum")
    ).round(6).to_string()
)

print("\nFinished:", OUT)
