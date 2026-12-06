from pathlib import Path

# ==========================================
# 1. Reuse E58 configuration and functions
# ==========================================

src = Path("scripts/E58_uniform_origin.py")

code = src.read_text()

marker = "# 6. Main experiment"

assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E58_uniform_origin",
    "results/E59_survival_capacity"
)

exec(
    compile(prefix, str(src), "exec"),
    globals()
)

E58 = Path(
    "results/E58_uniform_origin/"
    "20261130_152033"
)

BETAS = [0., .10, .25, .50]

assert AVG == 8
assert BUDGET == 160

assert INITIAL_TOL == .10
assert FINAL_TOL == .10

ARMS = [

    ("WithinKernel", "WithinKernel", False),

    ("TransferKernel", "JointKernel", True),

    ("JointKernel", "JointKernel", False),

    ("JointRandom", "JointRandom", False)

]

# ==========================================
# 2. Survival constraints
# ==========================================

original_feasible = feasible

BETA = 0.

ROOT_RAW_COUNTS = None
ROOT_HR_COUNTS = None

RAW_FLOOR = None
HR_FLOOR = None


def set_survival(root, qh, beta):

    global BETA
    global ROOT_RAW_COUNTS, ROOT_HR_COUNTS
    global RAW_FLOOR, HR_FLOOR

    BETA = float(beta)

    raw, hr = predictions(root, qh)

    ROOT_RAW_COUNTS = np.bincount(
        raw, minlength=K
    )

    ROOT_HR_COUNTS = np.bincount(
        hr, minlength=K
    )

    RAW_FLOOR = np.maximum(
        1,
        np.ceil(
            BETA * ROOT_RAW_COUNTS
        ).astype(int)
    )

    HR_FLOOR = np.maximum(
        1,
        np.ceil(
            BETA * ROOT_HR_COUNTS
        ).astype(int)
    )

    assert RAW_FLOOR.sum() <= N
    assert HR_FLOOR.sum() <= N


def feasible(state, qh, mass, root):

    # Preserve all original E58 constraints.

    if not original_feasible(
        state, qh, mass, root
    ):

        return False

    raw, hr = predictions(state, qh)

    nr = np.bincount(
        raw, minlength=K
    )

    nh = np.bincount(
        hr, minlength=K
    )

    return bool(

        (nr >= RAW_FLOOR).all()

        and

        (nh >= HR_FLOOR).all()

    )


# ==========================================
# 3. Pathology labels: evaluation only
# ==========================================

def pathology_metrics(labels, pred):

    # Prevent integer overflow in contingency indices.
    labels = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)

    assert labels.ndim == 1
    assert pred.ndim == 1
    assert labels.shape == pred.shape

    assert ((labels >= 0) & (labels < K)).all()
    assert ((pred >= 0) & (pred < K)).all()

    indices = labels * K + pred

    assert indices.min() >= 0
    assert indices.max() < K*K


    # One-to-one Hungarian mapping.
    # Mapping maximizes total matched counts.

    table = np.bincount(
        labels*K + pred,
        minlength=K*K
    ).reshape(K, K)

    rows, cols = linear_sum_assignment(
        -table
    )

    true_counts = table.sum(axis=1)

    pred_counts = table.sum(axis=0)

    recall = np.zeros(K)
    precision = np.zeros(K)
    f1 = np.zeros(K)

    mapping = np.full(
        K, -1, dtype=int
    )

    for r, c in zip(rows, cols):

        mapping[r] = c

        tp = table[r, c]

        recall[r] = (
            tp / max(true_counts[r], 1)
        )

        precision[r] = (
            tp / max(pred_counts[c], 1)
        )

        den = (
            true_counts[r]
            + pred_counts[c]
        )

        f1[r] = (
            2.*tp/max(den, 1)
        )

    # Five smallest ground-truth classes.
    # Never used during optimization.

    rare = np.argsort(
        true_counts,
        kind="stable"
    )[:5]

    majority = np.setdiff1d(
        np.arange(K), rare
    )

    return {

        "MacroRecall": recall.mean(),

        "MacroPrecision": precision.mean(),

        "MacroF1": f1.mean(),

        "RareRecall": recall[rare].mean(),

        "RareF1": f1[rare].mean(),

        "CommonRecall":
            recall[majority].mean(),

        "WorstRecall": recall.min(),

        "ZeroRecallClasses":
            int((recall == 0).sum()),

        "RecallBelow10Pct":
            int((recall < .10).sum()),

        "recall_vector": recall,

        "f1_vector": f1,

        "mapping": mapping,

        "rare_classes": rare

    }


# ==========================================
# 4. Class survival diagnostics
# ==========================================

def survival_metrics(state, root, qh):

    raw, hr = predictions(state, qh)

    raw0, hr0 = predictions(root, qh)

    nr = np.bincount(
        raw, minlength=K
    )

    nh = np.bincount(
        hr, minlength=K
    )

    nr0 = np.bincount(
        raw0, minlength=K
    )

    nh0 = np.bincount(
        hr0, minlength=K
    )

    rr = nr / np.maximum(nr0, 1)
    rh = nh / np.maximum(nh0, 1)

    # Actual original-member retention.
    # Unlike class-size ratio, this
    # measures membership preservation.

    keep_raw = np.bincount(
        raw0[raw == raw0],
        minlength=K
    ) / np.maximum(nr0, 1)

    keep_hr = np.bincount(
        hr0[hr == hr0],
        minlength=K
    ) / np.maximum(nh0, 1)

    soft = state["q"].sum(axis=0)

    soft0 = root["q"].sum(axis=0)

    return {

        "RawMinSize": nr.min(),

        "HRMinSize": nh.min(),

        "RawSmall5": int((nr < 5).sum()),

        "HRSmall5": int((nh < 5).sum()),

        "RawSmall10": int((nr < 10).sum()),

        "HRSmall10": int((nh < 10).sum()),

        "RawMinSizeRatio": rr.min(),

        "HRMinSizeRatio": rh.min(),

        "RawMeanMemberRetention":
            keep_raw.mean(),

        "HRMeanMemberRetention":
            keep_hr.mean(),

        "RawMinMemberRetention":
            keep_raw.min(),

        "HRMinMemberRetention":
            keep_hr.min(),

        "SoftMinMassRatio":
            np.min(
                soft/np.maximum(soft0, 1e-15)
            ),

        "RawFloorViolation":
            int((nr < RAW_FLOOR).sum()),

        "HRFloorViolation":
            int((nh < HR_FLOOR).sum()),

        "raw_counts": nr,

        "hr_counts": nh,

        "raw_ratios": rr,

        "hr_ratios": rh,

        "raw_retention": keep_raw,

        "hr_retention": keep_hr,

        "soft_mass": soft

    }


# ==========================================
# 5. E58 exact replay audit
# ==========================================

def replay_audit(
    state, qh, seed, method
):

    path = E58/f"{method}_{seed}.npz"

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str),
            ids
        )

        expected = f["prediction"]

        expected_raw = f["raw_posterior"]

        expected_mask = f["mask"]

        expected_order = f["fixed_alignment"]

    _, pred = predictions(state, qh)

    mismatch = int(
        (pred != expected).sum()
    )

    raw_error = np.max(
        np.abs(
            state["q"]-expected_raw
        )
    )

    same_mask = np.array_equal(
        state["mask"], expected_mask
    )

    same_order = np.array_equal(
        ORDER, expected_order
    )

    passed = bool(

        mismatch == 0

        and same_mask

        and same_order

        and raw_error < 1e-7

    )

    return {

        "seed": seed,

        "method": method,

        "mismatched_spots": mismatch,

        "raw_posterior_error": raw_error,

        "same_mask": same_mask,

        "same_alignment": same_order,

        "passed": passed

    }


# ==========================================
# 6. Storage
# ==========================================

records = []
trace_records = []
candidate_records = []
class_records = []
replay_records = []
root_records = []
failure_records = []


# ==========================================
# 7. Final evaluation
# ==========================================

def evaluate_survival(
    state, root, qh,
    labels, kernelB, kernelC,
    seed, method, beta
):

    raw, hr = predictions(state, qh)

    adaptive = original_fuse(
        qh, state["q"]
    ).argmax(axis=1)

    d = dimensions(state)

    met_hr = pathology_metrics(
        labels, hr
    )

    met_raw = pathology_metrics(
        labels, raw
    )

    surv = survival_metrics(
        state, root, qh
    )

    row = {

        "seed": seed,

        "split":
            "Development"
            if seed in OLD_SEEDS
            else "E57New",

        "beta": beta,

        "method": method,

        "ARI":
            adjusted_rand_score(
                labels, hr
            ),

        "RawARI":
            adjusted_rand_score(
                labels, raw
            ),

        "AdaptiveARI":
            adjusted_rand_score(
                labels, adaptive
            ),

        "NMI":
            normalized_mutual_info_score(
                labels, hr
            ),

        "HRK":
            len(np.unique(hr)),

        "RawK":
            len(np.unique(raw)),

        "MacroRecall":
            met_hr["MacroRecall"],

        "MacroF1":
            met_hr["MacroF1"],

        "RareRecall":
            met_hr["RareRecall"],

        "RareF1":
            met_hr["RareF1"],

        "CommonRecall":
            met_hr["CommonRecall"],

        "WorstRecall":
            met_hr["WorstRecall"],

        "ZeroRecallClasses":
            met_hr["ZeroRecallClasses"],

        "RawMacroRecall":
            met_raw["MacroRecall"],

        "RawMacroF1":
            met_raw["MacroF1"],

        "RawRareRecall":
            met_raw["RareRecall"],

        "SpotDim":
            spot_cost(state),

        "TotalDim":
            d.sum(),

        "DimStd":
            d.std(),

        "DimL1":
            np.abs(d-AVG).sum(),

        "Changed":
            np.logical_xor(
                state["mask"],
                root["mask"]
            ).sum(),

        "B_Kernel":
            kernel_score(
                hr, kernelB
            ),

        "C_Kernel":
            kernel_score(
                hr, kernelC
            ),

        "LL":
            state["ll"],

        "Residual":
            state["residual"],

        "Converged":
            state["converged"],

        **{
            key: value
            for key, value in surv.items()
            if np.isscalar(value)
        }

    }

    # Keep unsupervised component IDs
    # separate from pathology class IDs.

    for k in range(K):

        class_records.append({

            "seed": seed,

            "beta": beta,

            "method": method,

            "component": k,

            "dimension": d[k],

            "raw_initial_size":
                ROOT_RAW_COUNTS[k],

            "hr_initial_size":
                ROOT_HR_COUNTS[k],

            "raw_floor":
                RAW_FLOOR[k],

            "hr_floor":
                HR_FLOOR[k],

            "raw_final_size":
                surv["raw_counts"][k],

            "hr_final_size":
                surv["hr_counts"][k],

            "raw_size_ratio":
                surv["raw_ratios"][k],

            "hr_size_ratio":
                surv["hr_ratios"][k],

            "raw_member_retention":
                surv["raw_retention"][k],

            "hr_member_retention":
                surv["hr_retention"][k],

            "soft_mass":
                surv["soft_mass"][k],

            "record_type":
                "UnsupervisedComponent"

        })

    for k in range(K):

        class_records.append({

            "seed": seed,

            "beta": beta,

            "method": method,

            "pathology_class": k,

            "is_rare":
                k in met_hr["rare_classes"],

            "pathology_recall":
                met_hr["recall_vector"][k],

            "pathology_f1":
                met_hr["f1_vector"][k],

            "raw_pathology_recall":
                met_raw["recall_vector"][k],

            "mapped_HR_component":
                met_hr["mapping"][k],

            "record_type":
                "PathologyClass"

        })

    return row


# ==========================================
# 8. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA, XB, XC = split_counts(
            X, seed
        )

        FA = make_features(
            XA, seed
        )

        FB = make_features(
            XB, seed+1
        )

        x = FA["Multi"]

        q0 = gmm_q(x, 8, seed)

        qh = gmm_q(x, 16, seed)

        y = whiten(x, q0)

        mass = q0.mean(axis=0)

        kernelB = kernel_statistics(
            FB["RNA"]
        )

        # ----------------------------------
        # A. Identical uniform root
        # ----------------------------------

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

        set_survival(root, qh, 0.)

        root_ok = feasible(
            root, qh, mass, root
        )

        raw, hr = predictions(
            root, qh
        )

        root_records.append({

            "seed": seed,

            "valid": root_ok,

            "RawK": len(np.unique(raw)),

            "HRK": len(np.unique(hr)),

            "residual": root["residual"]

        })

        replay = replay_audit(
            root, qh, seed,
            "UniformStart"
        )

        replay_records.append(replay)

        assert replay["passed"], replay

        if not root_ok:

            failure_records.append({

                "seed": seed,

                "reason":
                    "Invalid uniform root"

            })

            print(
                "FAILED ROOT", seed,
                flush=True
            )

            continue

        print(
            "\nROOT", seed,
            "RawMin", ROOT_RAW_COUNTS.min(),
            "HRMin", ROOT_HR_COUNTS.min(),
            "Cost", spot_cost(root),
            flush=True
        )

        # ----------------------------------
        # B. Select all models using B only
        # ----------------------------------

        frozen = []

        pending_audits = []

        for beta in BETAS:

            set_survival(
                root, qh, beta
            )

            assert feasible(
                root, qh, mass, root
            )

            selected = {
                "UniformStart": root
            }

            print(
                "\nSURVIVAL",
                seed,
                "Beta", beta,
                "RawFloor",
                RAW_FLOOR.tolist(),
                "HRFloor",
                HR_FLOOR.tolist(),
                flush=True
            )

            for name, method, cross in ARMS:

                CROSS_ONLY = cross

                state, trace, audit = search(

                    method,

                    y, qh, mass,

                    root,

                    kernelB,

                    seed

                )

                assert feasible(
                    state, qh, mass, root
                )

                selected[name] = state

                for row in trace:

                    row["method"] = name
                    row["beta"] = beta

                    trace_records.append(row)

                for row in audit:

                    row["method"] = name
                    row["beta"] = beta

                    pending_audits.append(row)

                if beta == 0.:

                    replay = replay_audit(

                        state, qh,

                        seed, name

                    )

                    replay_records.append(
                        replay
                    )

                    print(
                        "E58 REPLAY",
                        seed, name,
                        replay["passed"],
                        flush=True
                    )

                    assert replay[
                        "passed"
                    ], replay

                print(

                    "SELECTED",
                    seed,
                    beta,
                    name,

                    "B",
                    round(
                        score(
                            state, qh,
                            kernelB
                        ), 7
                    ),

                    "Cost",
                    round(
                        spot_cost(state), 5
                    ),

                    "DimL1",
                    np.abs(
                        dimensions(state)-AVG
                    ).sum(),

                    flush=True

                )

            CROSS_ONLY = False

            assert np.all(
                dimensions(
                    selected["WithinKernel"]
                ) == AVG
            )

            for name, state in selected.items():

                frozen.append(

                    (beta, name, state)

                )

        # ----------------------------------
        # C. All selections now frozen.
        #    C and pathology enter only here.
        # ----------------------------------

        FC = make_features(
            XC, seed+2
        )

        kernelC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels >= 0).all()
        assert len(np.unique(labels)) == K

        # ----------------------------------
        # D. Audit fitted candidates
        # ----------------------------------

        for row in pending_audits:

            pred = row.pop("prediction")

            raw = row.pop("raw_prediction")

            row["ARI"] = (
                adjusted_rand_score(
                    labels, pred
                )
            )

            row["RawARI"] = (
                adjusted_rand_score(
                    labels, raw
                )
            )

            row["C_Kernel"] = (
                kernel_score(
                    pred, kernelC
                )
            )

            row["RawMinSize"] = (
                np.bincount(
                    raw, minlength=K
                ).min()
            )

            row["HRMinSize"] = (
                np.bincount(
                    pred, minlength=K
                ).min()
            )

            set_survival(
                root, qh, row["beta"]
            )

            row["SurvivalOK"] = bool(

                (
                    np.bincount(
                        raw, minlength=K
                    ) >= RAW_FLOOR
                ).all()

                and

                (
                    np.bincount(
                        pred, minlength=K
                    ) >= HR_FLOOR
                ).all()

            )

            candidate_records.append(row)

        # ----------------------------------
        # E. Evaluate selected models
        # ----------------------------------

        for beta, name, state in frozen:

            set_survival(
                root, qh, beta
            )

            assert feasible(
                state, qh, mass, root
            )

            row = evaluate_survival(

                state, root, qh,

                labels, kernelB, kernelC,

                seed, name, beta

            )

            records.append(row)

            raw, hr = predictions(
                state, qh
            )

            tag = (
                f"B{round(beta*100):02d}"
            )

            np.savez_compressed(

                OUT/
                f"{name}_{tag}_{seed}.npz",

                barcode=ids,

                prediction=hr,

                raw_prediction=raw,

                posterior=fuse(
                    qh, state["q"]
                ),

                raw_posterior=state["q"],

                dimensions=dimensions(state),

                mask=state["mask"],

                W=state["W"],

                fixed_alignment=ORDER,

                beta=beta,

                raw_floor=RAW_FLOOR,

                hr_floor=HR_FLOOR

            )

            print(

                "FINAL",

                seed,

                tag,

                name,

                "ARI",
                round(row["ARI"], 6),

                "RawARI",
                round(row["RawARI"], 6),

                "MacroF1",
                round(row["MacroF1"], 6),

                "RareRecall",
                round(row["RareRecall"], 6),

                "HRMin",
                row["HRMinSize"],

                "RawMin",
                row["RawMinSize"],

                "DimL1",
                row["DimL1"],

                flush=True

            )

        # Save each completed seed.

        for filename, rows in [

            ("metrics.csv", records),

            ("search_trace.csv", trace_records),

            ("candidates.csv", candidate_records),

            ("class_audit.csv", class_records),

            ("replay.csv", replay_records),

            ("root_audit.csv", root_records),

            ("failures.csv", failure_records)

        ]:

            pd.DataFrame(rows).to_csv(

                OUT/filename,

                index=False

            )


# ==========================================
# 9. Final summaries
# ==========================================

df = pd.DataFrame(records)

assert len(df) > 0

assert not df.duplicated(
    ["seed", "beta", "method"]
).any()

summary = df.groupby(
    ["beta", "method"]
).agg(

    runs=("seed", "size"),

    ARI=("ARI", "mean"),

    ARI_std=("ARI", "std"),

    RawARI=("RawARI", "mean"),

    NMI=("NMI", "mean"),

    MacroRecall=("MacroRecall", "mean"),

    MacroF1=("MacroF1", "mean"),

    RareRecall=("RareRecall", "mean"),

    RareF1=("RareF1", "mean"),

    WorstRecall=("WorstRecall", "mean"),

    HRMin=("HRMinSize", "min"),

    RawMin=("RawMinSize", "min"),

    HRSmall10=("HRSmall10", "mean"),

    HRSizeRatio=("HRMinSizeRatio", "min"),

    RawSizeRatio=("RawMinSizeRatio", "min"),

    MemberRetention=(
        "HRMeanMemberRetention", "mean"
    ),

    SpotDim=("SpotDim", "mean"),

    DimL1=("DimL1", "mean"),

    B_Kernel=("B_Kernel", "mean"),

    C_Kernel=("C_Kernel", "mean"),

    LL=("LL", "mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv", index=False
)

print("\n===== E59 SURVIVAL CAPACITY =====")

print(
    summary.round(6).to_string(
        index=False
    )
)


# ==========================================
# 10. Paired dynamic-dimension gains
# ==========================================

all_paired = []

for metric in [

    "ARI",

    "RawARI",

    "MacroF1",

    "RareRecall",

    "RareF1",

    "B_Kernel",

    "C_Kernel"

]:

    p = df.pivot(

        index=["beta", "seed"],

        columns="method",

        values=metric

    )

    p["SupportGain"] = (

        p.WithinKernel

        - p.UniformStart

    )

    p["TransferGain"] = (

        p.TransferKernel

        - p.UniformStart

    )

    p["TransferVsWithin"] = (

        p.TransferKernel

        - p.WithinKernel

    )

    p["JointVsWithin"] = (

        p.JointKernel

        - p.WithinKernel

    )

    p["JointVsRandom"] = (

        p.JointKernel

        - p.JointRandom

    )

    p.to_csv(

        OUT/f"paired_{metric}.csv"

    )

    print(
        "\n===== E59 PAIRED",
        metric,
        "====="
    )

    print(
        p.round(6).to_string()
    )

    print("\nMEAN PAIRED")

    print(
        p.groupby(level="beta")
        .mean()
        .round(6)
        .to_string()
    )

    for beta, g in p.groupby(
        level="beta"
    ):

        v = g[
            "TransferVsWithin"
        ].dropna()

        all_paired.append({

            "beta": beta,

            "metric": metric,

            "mean_gain": v.mean(),

            "positive_seeds":
                int((v > 1e-10).sum()),

            "negative_seeds":
                int((v < -1e-10).sum()),

            "runs": len(v)

        })

pd.DataFrame(all_paired).to_csv(

    OUT/"dynamic_effects.csv",

    index=False

)


# ==========================================
# 11. Protection cost relative to B00
# ==========================================

protection_records = []

for (seed, method), g in df.groupby(
    ["seed", "method"]
):

    base = g[g.beta == 0.]

    assert len(base) == 1

    base = base.iloc[0]

    for _, row in g.iterrows():

        protection_records.append({

            "seed": seed,

            "method": method,

            "beta": row.beta,

            "DeltaARI":
                row.ARI-base.ARI,

            "DeltaRawARI":
                row.RawARI-base.RawARI,

            "DeltaMacroF1":
                row.MacroF1-base.MacroF1,

            "DeltaRareRecall":
                row.RareRecall-base.RareRecall,

            "DeltaRareF1":
                row.RareF1-base.RareF1,

            "DeltaMinSize":
                row.HRMinSize-base.HRMinSize,

            "DeltaB":
                row.B_Kernel-base.B_Kernel,

            "DeltaC":
                row.C_Kernel-base.C_Kernel

        })

protection = pd.DataFrame(
    protection_records
)

protection.to_csv(

    OUT/"protection_tradeoff.csv",

    index=False

)

print("\n===== E59 PROTECTION TRADEOFF =====")

print(

    protection.groupby(

        ["beta", "method"]

    ).mean(

        numeric_only=True

    ).drop(

        columns="seed"

    ).round(6).to_string()

)


# ==========================================
# 12. Candidate rejection audit
# ==========================================

cand = pd.DataFrame(
    candidate_records
)

if len(cand):

    print(
        "\n===== E59 CANDIDATE FEASIBILITY ====="
    )

    print(

        cand.groupby(

            ["beta", "method"]

        ).agg(

            evaluated=("valid", "size"),

            valid_rate=("valid", "mean"),

            survival_rate=(
                "SurvivalOK", "mean"
            ),

            converged_rate=(
                "converged", "mean"
            )

        ).round(6).to_string()

    )


# ==========================================
# 13. Accepted moves
# ==========================================

trace = pd.DataFrame(
    trace_records
)

if len(trace):

    print("\n===== E59 ACCEPTED MOVES =====")

    print(

        trace.groupby(

            ["beta", "method"]

        ).agg(

            screened=("screened", "sum"),

            refitted=("refitted", "sum"),

            accepted=("accepted", "sum"),

            cross_transfers=(
                "cross_transfer", "sum"
            ),

            mean_kernel_gain=(
                "kernel_gain", "mean"
            )

        ).round(6).to_string()

    )


# ==========================================
# 14. Constraint and replay audit
# ==========================================

assert (
    df.RawFloorViolation == 0
).all()

assert (
    df.HRFloorViolation == 0
).all()

assert (
    df.TotalDim == BUDGET
).all()

assert (
    np.abs(
        df.SpotDim-AVG
    ) <= FINAL_TOL+1e-10
).all()

print("\n===== E59 DYNAMIC EFFECTS =====")

print(

    pd.DataFrame(all_paired)
    .round(6).to_string(index=False)

)

print("\n===== E59 REPLAY AUDIT =====")

print(

    pd.DataFrame(replay_records)
    .to_string(index=False)

)

print("\n===== E59 ROOT FEASIBILITY =====")

print(

    pd.DataFrame(root_records)
    .to_string(index=False)

)

print("\nFinished:", OUT)

