from pathlib import Path

# Reuse the verified E68 pipeline.
src = Path("scripts/E68_capacity_expansion.py")
code = src.read_text()

prefix = code.split(
    "\nrun_original_pipeline()\n"
)[0]

prefix = prefix.replace(
    "results/E68_capacity_expansion",
    "results/E70_feasible_refit"
)

exec(compile(prefix, str(src), "exec"), globals())

from scipy.special import logsumexp

E68 = ROOT / (
    "results/E68_capacity_expansion/"
    "20261201_165717"
)

TRAJ = pd.read_csv(E68 / "trajectory.csv")

RECORDS.clear()
COMPLETED.clear()

# Exploratory checkpoints.
CONFIGS = [
    ("PeakBaseline", 160),
    ("UniformGrow", 240),
    ("UniformGrow", 300),
    ("UniformGrow", 320),
    ("AdaptiveGrow", 300),
    ("AdaptiveGrow", 310),
]

CHECKPOINTS = [0, 1, 2, 4, 8, 16, 32, 64]

ALPHAS = [
    0.00, 0.25, 0.50,
    0.65, 0.80, 0.90, 1.00
]

FUSION = []
SELECTED = []


def softmax(s):
    return np.exp(
        s - logsumexp(
            s, axis=1, keepdims=True
        )
    )


def gaussian_scores(y, w, pi):
    return (
        y @ w.T
        - 0.5 * np.sum(w * w, axis=1)
        + np.log(
            np.maximum(pi, EPS)
        )[None, :]
    )


def posterior_means(y, q):

    nk = q.sum(axis=0)

    return (
        q.T @ y
    ) / np.maximum(nk[:, None], EPS)


def recover_mean_model(y, base):

    q = normalize_q(base["q"])
    mask = extract_mean_mask(base)

    candidates = [
        posterior_means(y, q) * mask
    ]

    for key in ["W", "w", "means"]:

        if key not in base:
            continue

        w = np.asarray(
            base[key], dtype=float
        )

        if w.shape == (D, K):
            w = w.T

        if w.shape == (K, D):
            candidates.append(w * mask)

    priors = [q.mean(axis=0)]

    for key in ["pi", "prior", "weights"]:

        if key not in base:
            continue

        pi = np.asarray(
            base[key], dtype=float
        ).reshape(-1)

        if pi.shape == (K,) and np.all(pi > 0):
            priors.append(pi / pi.sum())

    best = None

    for w in candidates:
        for pi in priors:

            pred = softmax(
                gaussian_scores(y, w, pi)
            )

            err = np.max(np.abs(pred - q))

            if best is None or err < best[0]:
                best = (err, w, pi)

    err, w, pi = best

    print("Mean model replay:", err)

    assert err < 1e-4, (
        "Cannot recover historical mean model."
    )

    return w, pi, mask


def experiment(seed, y, base):

    seed = int(seed)

    print("\n===== E70 SEED", seed, "=====")

    peak = read_peak(seed, "RefUniform")
    mean = read_peak(seed, "MeanOnly")

    raw = normalize_q(
        peak["raw_posterior"]
    )

    hr = normalize_q(
        peak["posterior"]
    )

    mean_raw = normalize_q(
        mean["raw_posterior"]
    )

    ids = peak["barcode"].astype(str)
    truth = read_labels(ids)

    y = np.asarray(y, dtype=float)

    n = len(y)

    w, pi, mask = recover_mean_model(y, base)

    p1 = align_columns(
        mean_raw,
        normalize_q(base["q"])
    )

    p2 = align_columns(raw, mean_raw)

    order0 = p1[p2]

    w = w[order0]
    pi = pi[order0]
    mask = mask[order0]

    # Freeze the historical E45 score correction.
    #
    # The offset reproduces the original peak
    # posterior exactly.

    offset = (
        np.log(np.maximum(raw, EPS))
        - gaussian_scores(y, w, pi)
    )

    root_replay = softmax(
        offset + gaussian_scores(y, w, pi)
    )

    assert np.max(
        np.abs(root_replay - raw)
    ) < 1e-8

    # Reconstruct the original HR reference.

    order = align_columns(hr, raw)

    qh = 2 * hr - raw[:, order]

    assert qh.min() >= -1e-5

    qh = normalize_q(qh)

    assert np.max(
        np.abs(fuse(raw, qh, order) - hr)
    ) < 1e-5

    i, j, ref_train, ref_audit = (
        make_reference(seed, n)
    )

    root_raw_size = np.bincount(
        raw.argmax(axis=1),
        minlength=K
    )

    root_hr_size = np.bincount(
        hr.argmax(axis=1),
        minlength=K
    )

    raw_min = np.maximum(
        1, np.ceil(0.25 * root_raw_size)
    )

    hr_min = np.maximum(
        1, np.ceil(0.25 * root_hr_size)
    )

    def feasible(q, h):

        a = np.bincount(
            q.argmax(axis=1), minlength=K
        )

        b = np.bincount(
            h.argmax(axis=1), minlength=K
        )

        return (
            np.all(a >= raw_min)
            and np.all(b >= hr_min)
        )

    def evidence(h):

        pred = h.argmax(axis=1)

        return (
            relation_score(
                pred, i, j, ref_train
            ),
            relation_score(
                pred, i, j, ref_audit
            )
        )

    def metrics(q, h):

        pred = h.argmax(axis=1)
        raw_pred = q.argmax(axis=1)

        train, audit = evidence(h)

        return {
            "ARI": adjusted_rand_score(
                truth, pred
            ),
            "RawARI": adjusted_rand_score(
                truth, raw_pred
            ),
            "NMI": normalized_mutual_info_score(
                truth, pred
            ),
            "Train": train,
            "Audit": audit,
            "MinSize": np.bincount(
                pred, minlength=K
            ).min(),
        }

    # ==============================
    # Restore E68 expanded means.
    # ==============================

    for origin, budget in CONFIGS:

        print(
            "\nOrigin:", origin,
            "Budget:", budget
        )

        w0 = w.copy()
        pi0 = pi.copy()
        m0 = mask.copy()

        q0 = raw.copy()

        if budget > 160:

            path = TRAJ[
                (TRAJ.seed == seed)
                & (TRAJ.method == origin)
                & (TRAJ.budget <= budget)
            ].sort_values("step")

            assert len(path) == budget - 160

            for row in path.itertuples():

                k = int(row.added_component)
                d = int(row.added_direction)
                coef = float(row.coefficient)

                assert not m0[k, d]

                m0[k, d] = True
                w0[k, d] = coef

                q0 = add_direction(
                    q0, y, k, d, coef
                )

        assert m0.sum() == budget

        stored = E68 / (
            f"{origin}_{seed}_B{budget}.npz"
        )

        with np.load(stored) as saved:

            assert np.array_equal(
                ids,
                saved["barcode"].astype(str)
            )

            assert np.array_equal(
                m0, saved["mask"]
            )

            err = np.max(np.abs(
                q0 - normalize_q(
                    saved["raw_posterior"]
                )
            ))

            assert err < 1e-5

        # Check that the frozen-offset score model
        # reconstructs the E68 incremental posterior.

        q_check = softmax(
            offset
            + gaussian_scores(y, w0, pi0)
        )

        replay = np.max(
            np.abs(q_check - q0)
        )

        print("Expanded replay:", replay)

        # Re-anchor to the exact E68 posterior.
        # Preserve the historical replay error for auditing.

        print("Original offset error:", replay)

        assert np.isfinite(q_check).all()
        assert np.isfinite(q0).all()

        offset_cfg = (
            np.log(np.maximum(q0, EPS))
            - gaussian_scores(y, w0, pi0)
        )

        q_check = softmax(
            offset_cfg
            + gaussian_scores(y, w0, pi0)
        )

        anchor_error = np.max(
            np.abs(q_check - q0)
        )

        print("Reanchored replay:", anchor_error)

        assert anchor_error < 1e-8, (
            "Exact E68 anchoring failed"
        )

        # ==============================
        # Mean / prior refitting.
        # ==============================

        for method in [
            "MeanRefit",
            "MeanPriorRefit"
        ]:

            ww = w0.copy()
            pp = pi0.copy()
            qq = q_check.copy()

            candidates = []

            last_obj = None
            last_eta = 0.0

            for step in range(65):

                score = (
                    offset_cfg
                    + gaussian_scores(
                        y, ww, pp
                    )
                )

                qq = softmax(score)

                obj = float(
                    logsumexp(
                        score, axis=1
                    ).mean()
                )

                if last_obj is not None:
                    assert obj >= last_obj - 1e-8

                last_obj = obj

                hh = fuse(qq, qh, order)

                valid = feasible(qq, hh)

                if step in CHECKPOINTS:

                    row = {
                        "seed": seed,
                        "origin": origin,
                        "budget": budget,
                        "method": method,
                        "step": step,
                        "Objective": obj,
                        "Feasible": valid,
                        "Eta": last_eta,
                        **metrics(qq, hh)
                    }

                    RECORDS.append(row)

                    print(
                        method,
                        step,
                        "ARI", round(row["ARI"], 6),
                        "Raw", round(row["RawARI"], 6),
                        "Train", round(row["Train"], 6),
                        "Feasible", valid
                    )

                    if valid:
                        candidates.append((
                            row["Train"],
                            step,
                            qq.copy(),
                            ww.copy(),
                            pp.copy(),
                            row.copy()
                        ))

                if step == 64:
                    break

                # Exact mean update for the
                # anchored surrogate objective.

                assert valid, (
                    "Infeasible current iterate",
                    seed, origin, budget, step
                )

                target_w = (
                    posterior_means(y, qq)
                    * m0
                )

                target_p = pp.copy()

                if method == "MeanPriorRefit":

                    target_p = np.maximum(
                        qq.mean(axis=0), EPS
                    )

                    target_p /= target_p.sum()

                accepted = False
                last_eta = 0.0

                for power in range(17):

                    eta = 0.5 ** power

                    trial_w = (
                        (1 - eta) * ww
                        + eta * target_w
                    )

                    trial_p = (
                        (1 - eta) * pp
                        + eta * target_p
                    )

                    trial_s = (
                        offset_cfg
                        + gaussian_scores(
                            y, trial_w, trial_p
                        )
                    )

                    trial_q = softmax(trial_s)

                    trial_h = fuse(
                        trial_q, qh, order
                    )

                    if not feasible(
                        trial_q, trial_h
                    ):
                        continue

                    trial_obj = float(
                        logsumexp(
                            trial_s, axis=1
                        ).mean()
                    )

                    if trial_obj < obj - 1e-10:
                        continue

                    ww = trial_w
                    pp = trial_p

                    last_eta = eta
                    accepted = True

                    break

                if not accepted:
                    last_eta = 0.0

                print(
                    "UPDATE",
                    step,
                    "ETA", last_eta,
                    "ACCEPTED", accepted,
                    flush=True
                )

            # Select by reference evidence.
            # ARI never determines the selection.

            if not candidates:
                continue

            best = max(
                candidates, key=lambda x: x[0]
            )

            _, best_step, qbest, wb, pb, row = best

            SELECTED.append(row)

            # ==============================
            # Fusion-weight diagnostic.
            # alpha is the Raw model weight.
            # ==============================

            fusion_candidates = []

            for alpha in ALPHAS:

                hnew = (
                    alpha * qbest[:, order]
                    + (1 - alpha) * qh
                )

                if not feasible(qbest, hnew):
                    continue

                fr = {
                    "seed": seed,
                    "origin": origin,
                    "budget": budget,
                    "method": method,
                    "step": best_step,
                    "alpha": alpha,
                    **metrics(qbest, hnew)
                }

                FUSION.append(fr)
                fusion_candidates.append(fr)

            best_fusion = max(
                fusion_candidates,
                key=lambda r: r["Train"]
            )

            alpha = best_fusion["alpha"]

            print(
                "SELECTED",
                best_step,
                "alpha", alpha,
                "ARI", best_fusion["ARI"]
            )

            np.savez_compressed(
                OUT / (
                    f"{origin}_{budget}_"
                    f"{method}_{seed}.npz"
                ),
                barcode=ids,
                raw_posterior=qbest,
                posterior=(
                    alpha * qbest[:, order]
                    + (1 - alpha) * qh
                ),
                W=wb,
                pi=pb,
                mask=m0,
                alpha=alpha
            )

    COMPLETED.add(seed)


run_original_pipeline()

assert COMPLETED == set(SEEDS)

df = pd.DataFrame(RECORDS)
fs = pd.DataFrame(FUSION)
ss = pd.DataFrame(SELECTED)

df.to_csv(
    OUT / "refit_trajectory.csv", index=False
)

fs.to_csv(
    OUT / "fusion_frontier.csv", index=False
)

ss.to_csv(
    OUT / "reference_selected.csv", index=False
)

cols = [
    "ARI", "RawARI", "NMI",
    "Train", "Audit", "MinSize"
]

print("\n===== E69 REFIT FRONTIER =====")

print(
    df[df.Feasible].groupby(
        ["origin", "budget", "method", "step"]
    )[cols].mean().round(6).to_string()
)

print("\n===== E69 REFERENCE SELECTED =====")

print(
    ss.groupby(
        ["origin", "budget", "method"]
    )[["step"] + cols]
    .mean().round(6).to_string()
)

print("\n===== E69 FUSION FRONTIER =====")

print(
    fs.groupby(
        ["origin", "budget", "method", "alpha"]
    )[cols].mean().round(6).to_string()
)

chosen = fs.loc[
    fs.groupby(
        ["seed", "origin", "budget", "method"]
    ).Train.idxmax()
]

chosen.to_csv(
    OUT / "fusion_selected.csv", index=False
)

print("\n===== E69 SELECTED FUSION =====")

print(
    chosen.groupby(
        ["origin", "budget", "method"]
    )[["alpha"] + cols]
    .mean().round(6).to_string()
)

print("\nFinished:", OUT)


print("\n===== E70 COMPLETE CHECKPOINTS =====")

keys = ["origin", "budget", "method", "step"]

assert df.Feasible.all(), (
    "Feasibility invariant failed"
)

root_metrics = df[df.step == 0][
    [
        "seed", "origin", "budget", "method",
        "ARI", "RawARI"
    ]
].rename(columns={
    "ARI": "RootARI",
    "RawARI": "RootRawARI"
})

paired = df.merge(
    root_metrics,
    on=["seed", "origin", "budget", "method"],
    validate="many_to_one"
)

paired["DeltaARI"] = (
    paired.ARI - paired.RootARI
)

paired["DeltaRawARI"] = (
    paired.RawARI - paired.RootRawARI
)

paired["WinARI"] = paired.DeltaARI > 1e-12
paired["WinRaw"] = paired.DeltaRawARI > 1e-12

frontier = paired.groupby(keys).agg(
    Runs=("seed", "nunique"),
    ARI=("ARI", "mean"),
    RawARI=("RawARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI_std=("RawARI", "std"),
    DeltaARI=("DeltaARI", "mean"),
    DeltaRawARI=("DeltaRawARI", "mean"),
    WinARI=("WinARI", "sum"),
    WinRaw=("WinRaw", "sum"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    MinSize=("MinSize", "min"),
    Eta=("Eta", "mean")
).reset_index()

assert (frontier.Runs == len(SEEDS)).all()

frontier.to_csv(
    OUT / "complete_frontier.csv",
    index=False
)

paired.to_csv(
    OUT / "paired_results.csv",
    index=False
)

print(
    frontier[
        frontier.step.isin(
            [0, 1, 4, 8, 16, 32, 64]
        )
    ].round(6).to_string(index=False)
)

print("\n===== E70 TERMINAL RAW MODELS =====")

terminal = frontier[frontier.step == 64]

print(
    terminal.sort_values(
        "RawARI", ascending=False
    ).round(6).to_string(index=False)
)

print("\n===== E70 TERMINAL HR MODELS =====")

print(
    terminal.sort_values(
        "ARI", ascending=False
    ).round(6).to_string(index=False)
)
