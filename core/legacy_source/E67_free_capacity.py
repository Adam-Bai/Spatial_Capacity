from pathlib import Path
from datetime import datetime
import os

# ==========================================
# 1. Reuse verified E63 implementation
# ==========================================

src = Path("scripts/E63_encoder_transfer.py")
code = src.read_text()

marker = "# 12. Main experiment"
assert code.count(marker) == 1

exec(
    compile(
        code.split(marker, 1)[0],
        str(src),
        "exec"
    ),
    globals()
)

from scipy.special import softmax
from time import perf_counter

OUT = Path(
    "results/E67_free_capacity"
) / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUT.mkdir(parents=True, exist_ok=False)

E65 = Path(
    "results/E65_cross_refit/"
    "20261201_155759"
)

kernel_score = global_kernel_score

# ==========================================
# 2. Experimental configuration
# ==========================================

MIN_DIM = 4

MAX_DIM = 32

PROTECTION = .25

FREE_ROUNDS = 12

FREE_POOL = 64

FREE_REFITS = 8

EPS = 1e-10

RUN_SEEDS = [
    int(s)
    for s in os.environ.get(
        "E67_SEEDS",
        ",".join(map(str, SEEDS))
    ).split(",")
]

assert DMAX == 32
assert K == 20
assert AVG == 8
assert BUDGET == 160

SEARCH_ARMS = [

    ("Within8", 8, ["Swap"]),

    ("Within16", 16, ["Swap"]),

    ("Within24", 24, ["Swap"]),

    (
        "BudgetJoint", 8,
        ["Swap", "Transfer"]
    ),

    (
        "FreeAdd", 8,
        ["Add"]
    ),

    (
        "FreeAddSwap", 8,
        ["Add", "Swap"]
    ),

    (
        "FreeAdaptive", 8,
        ["Add", "Delete",
         "Swap", "Transfer"]
    )

]

# ==========================================
# 3. Utility functions
# ==========================================

def dims(state):

    return state["mask"].sum(
        axis=1
    ).astype(int)


def model_score(state, qh, kb):

    raw, pred = predictions(
        state, qh
    )

    return float(
        kernel_score(pred, kb)
    )


def class_sizes(pred):

    return np.bincount(
        np.asarray(pred, dtype=int),
        minlength=K
    )


def model_copy(state):

    return {
        k: v.copy()
        if isinstance(v, np.ndarray)
        else v

        for k, v in state.items()
    }


def weighted_means(y, q):

    nk = q.sum(axis=0)

    mu = (
        q.T @ y
    ) / np.maximum(
        nk[:, None], 1e-12
    )

    return nk, mu


# ==========================================
# 4. Fixed capacity initialization
# ==========================================

def fixed_root(y, q0, d):

    _, mu = weighted_means(y, q0)

    mask = np.zeros(
        (K, DMAX), dtype=bool
    )

    for k in range(K):

        order = np.argsort(
            -(mu[k] ** 2),
            kind="stable"
        )

        mask[k, order[:d]] = True

    state = fit_support(
        y,
        q0.copy(),
        mask.copy()
    )

    assert np.all(
        dims(state) == d
    )

    return state


# ==========================================
# 5. Class survival constraints
# ==========================================

def survival_floors(root, qh):

    raw, pred = predictions(
        root, qh
    )

    return (

        np.maximum(
            1,
            np.ceil(
                PROTECTION
                * class_sizes(raw)
            ).astype(int)
        ),

        np.maximum(
            1,
            np.ceil(
                PROTECTION
                * class_sizes(pred)
            ).astype(int)
        )

    )


def valid_state(
    state, qh,
    raw_floor, hr_floor,
    mass, method
):

    if not state["converged"]:

        return False

    if not np.isfinite(
        state["q"]
    ).all():

        return False

    d = dims(state)

    if np.any(d < MIN_DIM):

        return False

    if np.any(d > MAX_DIM):

        return False

    if method.startswith("Within"):

        expected = int(
            method.replace("Within", "")
        )

        if not np.all(d == expected):

            return False

    if method == "BudgetJoint":

        if d.sum() != BUDGET:

            return False

        if abs(
            mass @ d - AVG
        ) > INITIAL_TOL + EPS:

            return False

        if abs(
            spot_cost(state) - AVG
        ) > FINAL_TOL + EPS:

            return False

    raw, pred = predictions(
        state, qh
    )

    if np.any(
        class_sizes(raw) < raw_floor
    ):

        return False

    if np.any(
        class_sizes(pred) < hr_floor
    ):

        return False

    return True


# ==========================================
# 6. Proposal utility
# ==========================================

def coordinate_utility(y, state):

    nk, mu = weighted_means(
        y, state["q"]
    )

    return nk[:, None] * mu**2


def choose_indices(
    available,
    utility,
    count,
    rng,
    high=True,
    heuristic=True
):

    available = np.asarray(
        available, dtype=int
    )

    if len(available) < count:

        return None

    if heuristic:

        value = utility[available]

        if high:

            value = -value

        order = np.argsort(
            value, kind="stable"
        )

        # Randomly sample within the best
        # few coordinates to preserve diversity.

        top = available[
            order[:min(
                len(order),
                max(count, 2*count)
            )]
        ]

        return rng.choice(
            top, count, replace=False
        )

    return rng.choice(
        available,
        count,
        replace=False
    )


# ==========================================
# 7. Free capacity proposals
# ==========================================

def propose(
    mask, utility,
    op, rng, heuristic
):

    d = mask.sum(axis=1)

    block = int(
        rng.choice(
            [1, 2, 4],
            p=[.50, .30, .20]
        )
    )

    candidate = mask.copy()

    # --------------------------
    # Add
    # --------------------------

    if op == "Add":

        eligible = np.flatnonzero(
            d <= MAX_DIM-block
        )

        if not len(eligible):
            return None

        k = int(rng.choice(eligible))

        idx = choose_indices(
            np.flatnonzero(~mask[k]),
            utility[k],
            block,
            rng,
            high=True,
            heuristic=heuristic
        )

        candidate[k, idx] = True

    # --------------------------
    # Delete
    # --------------------------

    elif op == "Delete":

        eligible = np.flatnonzero(
            d >= MIN_DIM+block
        )

        if not len(eligible):
            return None

        k = int(rng.choice(eligible))

        idx = choose_indices(
            np.flatnonzero(mask[k]),
            utility[k],
            block,
            rng,
            high=False,
            heuristic=heuristic
        )

        candidate[k, idx] = False

    # --------------------------
    # Swap within component
    # --------------------------

    elif op == "Swap":

        eligible = np.flatnonzero(

            (d >= block)

            &

            (DMAX-d >= block)

        )

        if not len(eligible):
            return None

        k = int(rng.choice(eligible))

        remove = choose_indices(
            np.flatnonzero(mask[k]),
            utility[k],
            block,
            rng,
            high=False,
            heuristic=heuristic
        )

        add = choose_indices(
            np.flatnonzero(~mask[k]),
            utility[k],
            block,
            rng,
            high=True,
            heuristic=heuristic
        )

        candidate[k, remove] = False
        candidate[k, add] = True

    # --------------------------
    # Transfer between components
    # --------------------------

    elif op == "Transfer":

        donors = np.flatnonzero(
            d >= MIN_DIM+block
        )

        receivers = np.flatnonzero(
            d <= MAX_DIM-block
        )

        if not len(donors):
            return None

        if not len(receivers):
            return None

        a = int(rng.choice(donors))

        receivers = receivers[
            receivers != a
        ]

        if not len(receivers):
            return None

        b = int(rng.choice(receivers))

        remove = choose_indices(
            np.flatnonzero(mask[a]),
            utility[a],
            block,
            rng,
            high=False,
            heuristic=heuristic
        )

        add = choose_indices(
            np.flatnonzero(~mask[b]),
            utility[b],
            block,
            rng,
            high=True,
            heuristic=heuristic
        )

        candidate[a, remove] = False
        candidate[b, add] = True

    else:

        raise ValueError(op)

    if np.array_equal(candidate, mask):

        return None

    return candidate


# ==========================================
# 8. Fast candidate screening
# ==========================================

def screen_mask(
    y, state, mask, qh, kb
):

    q = state["q"]

    nk, mu = weighted_means(
        y, q
    )

    w = mu * mask

    pi = nk / nk.sum()

    logits = (

        y @ w.T

        - .5 * np.sum(
            w*w, axis=1
        )[None, :]

        + np.log(
            np.maximum(pi, 1e-12)
        )[None, :]

    )

    q_new = softmax(
        logits, axis=1
    )

    posterior = fuse(
        qh, q_new
    )

    pred = posterior.argmax(axis=1)

    return float(
        kernel_score(pred, kb)
    )


# ==========================================
# 9. Adaptive support search
# ==========================================

def free_search(
    method, operations,
    y, qh, root,
    mass, kb,
    raw_floor, hr_floor,
    seed
):

    current = model_copy(root)

    current_score = model_score(
        current, qh, kb
    )

    trace = []

    visited = []

    for step in range(FREE_ROUNDS):

        rng = np.random.default_rng(
            seed*10007 + step
        )

        utility = coordinate_utility(
            y, current
        )

        pool = []

        seen = set()

        # Balanced proposal types.
        # Half guided by the EM mean utility,
        # half random.

        attempts = 0

        while (
            len(pool) < FREE_POOL
            and attempts < FREE_POOL*40
        ):

            op = operations[
                attempts % len(operations)
            ]

            heuristic = (
                (attempts // len(operations))
                % 2 == 0
            )

            attempts += 1

            candidate = propose(
                current["mask"],
                utility,
                op,
                rng,
                heuristic
            )

            if candidate is None:
                continue

            d = candidate.sum(axis=1)

            if method == "BudgetJoint":

                if d.sum() != BUDGET:
                    continue

                if abs(
                    mass @ d - AVG
                ) > INITIAL_TOL + EPS:
                    continue

            key = candidate.tobytes()

            if key in seen:
                continue

            seen.add(key)

            value = screen_mask(
                y, current,
                candidate, qh, kb
            )

            if not np.isfinite(value):
                continue

            pool.append(
                (value, op, candidate)
            )

        pool.sort(
            key=lambda t: t[0],
            reverse=True
        )

        best = None

        best_score = current_score

        refitted = 0

        valid_count = 0

        accepted_op = "None"

        old_total = int(
            dims(current).sum()
        )

        old_score = current_score

        # Exact EM refit of screened candidates.

        for screen, op, mask in pool[
            :FREE_REFITS
        ]:

            state = fit_support(
                y,
                current["q"].copy(),
                mask.copy()
            )

            refitted += 1

            valid = valid_state(

                state, qh,

                raw_floor, hr_floor,

                mass, method

            )

            if not valid:
                continue

            valid_count += 1

            value = model_score(
                state, qh, kb
            )

            raw, pred = predictions(
                state, qh
            )

            visited.append({

                "seed": seed,
                "method": method,
                "round": step,

                "operation": op,

                "Screen": screen,

                "B_Kernel": value,

                "TotalDim":
                    int(dims(state).sum()),

                "prediction": pred.copy(),

                "raw_prediction": raw.copy()

            })

            if value > best_score + EPS:

                best = state

                best_score = value

                accepted_op = op

        if best is not None:

            current = best

            current_score = best_score

        new_total = int(
            dims(current).sum()
        )

        trace.append({

            "seed": seed,

            "method": method,

            "round": step,

            "screened": len(pool),

            "refitted": refitted,

            "valid": valid_count,

            "accepted":
                int(best is not None),

            "operation": accepted_op,

            "OldTotal": old_total,

            "TotalDim": new_total,

            "DeltaDim":
                new_total-old_total,

            "B_Kernel": current_score,

            "Gain":
                current_score-old_score,

            "SpotDim":
                float(spot_cost(current))

        })

        print(

            "SEARCH", seed, method,

            "round", step,

            "move", accepted_op,

            "total", new_total,

            "B", round(current_score, 7),

            flush=True

        )

    return current, trace, visited


# ==========================================
# 10. Final evaluation
# ==========================================

def evaluate(
    state, qh, labels,
    kb, kc,
    method, seed, elapsed,
    eligible
):

    raw, pred = predictions(
        state, qh
    )

    met = pathology_metrics(
        labels, pred
    )

    raw_met = pathology_metrics(
        labels, raw
    )

    d = dims(state)

    return {

        "seed": seed,

        "method": method,

        "Eligible": bool(eligible),

        "ARI": adjusted_rand_score(
            labels, pred
        ),

        "RawARI": adjusted_rand_score(
            labels, raw
        ),

        "NMI":
            normalized_mutual_info_score(
                labels, pred
            ),

        "MacroF1": met["MacroF1"],

        "RareRecall": met["RareRecall"],

        "RareF1": met["RareF1"],

        "RawRareF1": raw_met["RareF1"],

        "HRK": len(np.unique(pred)),

        "RawK": len(np.unique(raw)),

        "HRMin": class_sizes(pred).min(),

        "RawMin": class_sizes(raw).min(),

        "TotalDim": int(d.sum()),

        "MeanDim": float(d.mean()),

        "DimStd": float(d.std()),

        "MinDim": int(d.min()),

        "MaxDim": int(d.max()),

        "GrowClasses":
            int((d > AVG).sum()),

        "ShrinkClasses":
            int((d < AVG).sum()),

        "SpotDim": spot_cost(state),

        "B_Kernel":
            kernel_score(pred, kb),

        "C_Kernel":
            kernel_score(pred, kc),

        "Converged": state["converged"],

        "Seconds": elapsed

    }


# ==========================================
# 11. Main experiment
# ==========================================

records = []

traces = []

candidate_records = []

capacity_records = []

with threadpool_limits(limits=4):

    for seed in RUN_SEEDS:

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

        # Original molecular body.

        q0 = gmm_q(x, 8, seed)

        _ = gmm_q(x, 16, seed)

        y = whiten(x, q0)

        assert y.shape == (N, DMAX)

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

        # Teacher spatial head.

        teacher, _ = teacher_encoders(

            XA,

            x.shape[1],

            seed

        )

        xs = teacher["TeacherSpatial"]

        _ = gmm_q(xs, 8, seed)

        qh = gmm_q(xs, 16, seed)

        ORDER = fixed_mapping(
            qh, root["q"]
        )

        # Verify E65 replay.

        with np.load(
            E65/f"CrossUniform_{seed}.npz"
        ) as f:

            assert np.array_equal(
                f["barcode"].astype(str),
                ids
            )

            assert np.array_equal(

                predictions(root, qh)[1],

                f["prediction"]

            ), "E65 replay mismatch"

            assert np.allclose(

                root["q"],

                f["raw_posterior"],

                atol=1e-8,

                rtol=0.

            )

        raw_floor, hr_floor = (
            survival_floors(root, qh)
        )

        assert valid_state(

            root, qh,

            raw_floor, hr_floor,

            mass, "Within8"

        )

        # ------------------------------
        # Fixed capacity baselines
        # ------------------------------

        roots = {8: root}

        frozen = [

            (
                "Uniform8",
                root, 0., True
            )

        ]

        for d in [16, 24, 32]:

            start = perf_counter()

            state = fixed_root(
                y, q0, d
            )

            roots[d] = state

            name = (
                "Full32" if d == 32
                else f"Uniform{d}"
            )

            eligible = valid_state(

                state, qh,

                raw_floor, hr_floor,

                mass, name

            )

            frozen.append((

                name,

                state,

                perf_counter()-start,

                eligible

            ))

        # ------------------------------
        # Equal search-budget arms
        # ------------------------------

        visited = []

        for method, initial, ops in (
            SEARCH_ARMS
        ):

            start = perf_counter()

            base = roots[initial]

            if not valid_state(

                base, qh,

                raw_floor, hr_floor,

                mass, method

            ):

                print(

                    "INFEASIBLE ROOT",

                    seed, method,

                    flush=True

                )

                continue

            state, trace, candidates = (
                free_search(

                    method, ops,

                    y, qh, base,

                    mass, kb,

                    raw_floor, hr_floor,

                    seed

                )
            )

            traces.extend(trace)

            visited.extend(candidates)

            frozen.append((

                method,

                state,

                perf_counter()-start,

                True

            ))

        # ------------------------------
        # Freeze every selection first.
        # Introduce C and pathology now.
        # ------------------------------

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

        # Retrospective candidate audit.

        for row in visited:

            pred = row.pop("prediction")

            raw = row.pop(
                "raw_prediction"
            )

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
                kernel_score(pred, kc)
            )

            candidate_records.append(row)

        # ------------------------------
        # Evaluate frozen final states
        # ------------------------------

        for name, state, elapsed, ok in (
            frozen
        ):

            row = evaluate(

                state, qh, labels,

                kb, kc,

                name, seed,

                elapsed, ok

            )

            records.append(row)

            raw, pred = predictions(
                state, qh
            )

            for k, d in enumerate(
                dims(state)
            ):

                capacity_records.append({

                    "seed": seed,

                    "method": name,

                    "component": k,

                    "dimension": int(d),

                    "raw_size":
                        int((raw == k).sum()),

                    "soft_mass":
                        float(
                            state["q"][:,k].mean()
                        )

                })

            np.savez_compressed(

                OUT/f"{name}_{seed}.npz",

                barcode=ids,

                prediction=pred,

                raw_prediction=raw,

                raw_posterior=state["q"],

                posterior=fuse(
                    qh, state["q"]
                ),

                dimensions=dims(state),

                mask=state["mask"],

                W=state["W"],

                fixed_alignment=ORDER

            )

            print(

                "FINAL", seed, name,

                "ARI",
                round(row["ARI"], 6),

                "RawARI",
                round(row["RawARI"], 6),

                "Total",
                row["TotalDim"],

                "RareF1",
                round(row["RareF1"], 6),

                "Eligible", ok,

                flush=True

            )

        # Incremental storage.

        for name, rows in [

            ("metrics.csv", records),

            ("search_trace.csv", traces),

            ("candidates.csv",
             candidate_records),

            ("capacities.csv",
             capacity_records)

        ]:

            pd.DataFrame(rows).to_csv(

                OUT/name,

                index=False

            )


# ==========================================
# 12. Final benchmark
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby("method").agg(

    runs=("seed", "size"),

    EligibleRuns=("Eligible", "sum"),

    ARI=("ARI", "mean"),

    ARI_std=("ARI", "std"),

    RawARI=("RawARI", "mean"),

    NMI=("NMI", "mean"),

    MacroF1=("MacroF1", "mean"),

    RareF1=("RareF1", "mean"),

    RawRareF1=("RawRareF1", "mean"),

    HRK=("HRK", "min"),

    RawK=("RawK", "min"),

    HRMin=("HRMin", "min"),

    RawMin=("RawMin", "min"),

    TotalDim=("TotalDim", "mean"),

    MeanDim=("MeanDim", "mean"),

    SpotDim=("SpotDim", "mean"),

    DimStd=("DimStd", "mean"),

    MinDim=("MinDim", "min"),

    MaxDim=("MaxDim", "max"),

    Grow=("GrowClasses", "mean"),

    Shrink=("ShrinkClasses", "mean"),

    B_Kernel=("B_Kernel", "mean"),

    C_Kernel=("C_Kernel", "mean")

)

summary.to_csv(OUT/"summary.csv")

print("\n===== E67 FREE CAPACITY =====")

print(

    summary.sort_values(

        "ARI", ascending=False

    ).round(6).to_string()

)


# ==========================================
# 13. Paired capacity effects
# ==========================================

tests = [

    ("FreeAdaptive", "Within8"),

    ("FreeAdaptive", "Within16"),

    ("FreeAdaptive", "Within24"),

    ("FreeAdaptive", "Full32"),

    ("FreeAdaptive", "BudgetJoint"),

    ("FreeAdaptive", "FreeAdd"),

    ("FreeAdaptive", "FreeAddSwap"),

    ("FreeAdd", "Uniform8")

]

effects = []

eligible_df = df[df.Eligible]

for metric in [

    "ARI", "RawARI", "NMI",

    "MacroF1", "RareF1",

    "RawRareF1",

    "B_Kernel", "C_Kernel",

    "TotalDim"

]:

    p = eligible_df.pivot(

        index="seed",

        columns="method",

        values=metric

    )

    for a,b in tests:

        if a not in p or b not in p:

            continue

        delta = (p[a]-p[b]).dropna()

        effects.append({

            "method": a,

            "reference": b,

            "metric": metric,

            "gain": delta.mean(),

            "positive":
                int((delta > EPS).sum()),

            "negative":
                int((delta < -EPS).sum()),

            "runs": len(delta)

        })

effects = pd.DataFrame(effects)

effects.to_csv(
    OUT/"paired_effects.csv",
    index=False
)

print("\n===== E67 PAIRED EFFECTS =====")

print(

    effects.round(6).to_string(
        index=False
    )

)


# ==========================================
# 14. Accepted operations
# ==========================================

tr = pd.DataFrame(traces)

print("\n===== E67 SEARCH AUDIT =====")

print(

    tr.groupby("method")[

        ["screened", "refitted",
         "valid", "accepted"]

    ].sum().to_string()

)

print("\n===== E67 ACCEPTED OPERATIONS =====")

print(

    tr[tr.accepted == 1]
    .groupby(["method", "operation"])
    .agg(

        Count=("accepted", "sum"),

        DeltaDim=("DeltaDim", "sum"),

        EvidenceGain=("Gain", "sum")

    ).round(6).to_string()

)


# ==========================================
# 15. Capacity trajectory
# ==========================================

print("\n===== E67 CAPACITY TRAJECTORY =====")

print(

    tr.groupby(
        ["method", "round"]
    )[

        ["TotalDim",
         "SpotDim",
         "B_Kernel"]

    ].mean().round(6).to_string()

)

print("\n===== E67 FINAL DIMENSIONS =====")

cp = pd.DataFrame(capacity_records)

print(

    cp[

        cp.method == "FreeAdaptive"

    ].pivot(

        index="seed",

        columns="component",

        values="dimension"

    ).to_string()

)

print("\nFinished:", OUT)

