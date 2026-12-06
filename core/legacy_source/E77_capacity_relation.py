from pathlib import Path
import re

# Reuse E76's graph construction and exact
# sequential correction functions.

src = Path("scripts/E76_relation_energy.py")

source = src.read_text()

marker = "\nPCA.fit_transform = traced_pca\n"

assert source.count(marker) == 1

prefix = source.split(marker)[0].replace(
    "results/E76_relation_energy",
    "results/E77_capacity_relation"
)

exec(compile(prefix, str(src), "exec"), globals())

E67 = Path(
    "results/E67_free_capacity/"
    "20261203_142845"
)

TARGET_SEEDS = [42, 123, 314, 1618, 2026, 2718]

METHODS = [
    "Within8",
    "Within16",
    "FreeAddSwap"
]

EXPECTED = {
    "Within8": (0.652683, 0.658733),
    "Within16": (0.649063, 0.673146),
    "FreeAddSwap": (0.654709, 0.660830)
}

LAMBDA = 0.5
N_SHUFFLES = 3

FILES = sorted(E67.rglob("*.npz"))

assert FILES, (
    "E67 saved model files not found", E67
)

print("\n===== E77 MODEL INVENTORY =====")

for path in FILES:
    print(path.name)


def has_token(text, token):

    pattern = (
        r"(?<![A-Za-z0-9])"
        + re.escape(str(token))
        + r"(?![A-Za-z0-9])"
    )

    return re.search(pattern, text) is not None


def load_e67(method, seed):

    candidates = [
        p for p in FILES
        if has_token(p.stem, method)
        and has_token(p.stem, seed)
    ]

    valid = []

    for path in candidates:

        with np.load(path, allow_pickle=False) as f:

            required = {
                "barcode",
                "posterior",
                "raw_posterior"
            }

            if not required.issubset(f.files):
                continue

            ids = f["barcode"].astype(str)
            h = normalize_q(f["posterior"])
            q = normalize_q(f["raw_posterior"])

            if h.shape != (len(ids), 20):
                continue

            if q.shape != h.shape:
                continue

            valid.append((path, ids, h, q))

    assert len(valid) == 1, (
        "Cannot identify unique saved E67 model",
        method, seed,
        [str(p) for p in candidates]
    )

    path, ids, h, q = valid[0]

    print("Verified model file:", path)

    return ids, h, q


# ========================================
# 1. Verify every historical model
# ========================================

BANK = {}
ROOT_ROWS = []

for method in METHODS:

    for seed in TARGET_SEEDS:

        ids, h, q = load_e67(method, seed)

        truth = read_labels(ids)

        ari = adjusted_rand_score(
            truth, h.argmax(axis=1)
        )

        raw_ari = adjusted_rand_score(
            truth, q.argmax(axis=1)
        )

        BANK[(method, seed)] = (
            ids, h, q, truth
        )

        ROOT_ROWS.append({
            "method": method,
            "seed": seed,
            "ARI": ari,
            "RawARI": raw_ari
        })

root_df = pd.DataFrame(ROOT_ROWS)

root_summary = root_df.groupby(
    "method"
)[["ARI", "RawARI"]].mean()

print("\n===== E77 HISTORICAL REPLAY =====")
print(root_summary.round(6))

for method in METHODS:

    expected = np.asarray(EXPECTED[method])

    actual = root_summary.loc[
        method, ["ARI", "RawARI"]
    ].to_numpy()

    error = np.max(
        np.abs(actual - expected)
    )

    assert error < 1e-5, (
        "Historical ARI mismatch",
        method, actual, expected
    )


# ========================================
# 2. Recover spatial metadata once
# ========================================

META = None


def capture(state):

    global META

    META = state["meta"].copy()

    PCA_CALLS.clear()

    raise CaptureComplete


run_original_pipeline()

assert META is not None


# ========================================
# 3. Fixed-rule relation optimization
# ========================================

ROWS = []

for method in METHODS:

    for seed in TARGET_SEEDS:

        ids, h, q, truth = BANK[
            (method, seed)
        ]

        xy = spatial_coordinates(META, ids)

        W, _, _ = build_graph(xy)

        rng = np.random.default_rng(
            seed + 77000
        )

        graphs = {"Real": W}

        for rep in range(N_SHUFFLES):

            perm = rng.permutation(len(ids))

            graphs[f"Shuffle_{rep}"] = (
                W[perm, :][:, perm].tocsr()
            )

        for branch, posterior in [
            ("HR", h),
            ("Raw", q)
        ]:

            n, k = posterior.shape

            ar = np.arange(n)

            ranking = np.argsort(
                -posterior,
                axis=1,
                kind="stable"
            )

            p0 = ranking[:, 0]

            root_ari = adjusted_rand_score(
                truth, p0
            )

            floor = np.maximum(
                1,
                np.ceil(
                    .25 * np.bincount(
                        p0, minlength=k
                    )
                )
            ).astype(int)

            allowed = np.zeros(
                (n, k), dtype=bool
            )

            allowed[
                ar[:, None],
                ranking[:, :5]
            ] = True

            region = np.ones(
                n, dtype=bool
            )

            for graph_name, graph in graphs.items():

                snapshots = correction_path(
                    graph,
                    posterior,
                    p0,
                    allowed,
                    region,
                    floor,
                    anchor=1.,
                    lam=LAMBDA,
                    sequential=True
                )

                for budget, pred in [
                    (50, snapshots[50]),
                    (200, snapshots[200])
                ]:

                    ari = adjusted_rand_score(
                        truth, pred
                    )

                    flips = int(
                        np.sum(pred != p0)
                    )

                    ROWS.append({
                        "method": method,
                        "seed": seed,
                        "branch": branch,
                        "graph": graph_name,
                        "checkpoint": (
                            "Matched50"
                            if budget == 50
                            else "NaturalStop"
                        ),
                        "RootARI": root_ari,
                        "ARI": ari,
                        "DeltaARI": ari-root_ari,
                        "NMI":
                            normalized_mutual_info_score(
                                truth, pred
                            ),
                        "Flips": flips,
                        "Full50": (
                            budget == 50
                            and flips == 50
                        ),
                        "HitCap": (
                            budget == 200
                            and flips == 200
                        ),
                        "K": len(np.unique(pred)),
                        **relation_audit(
                            truth, p0, pred
                        )
                    })

            print(
                method,
                seed,
                branch,
                "complete",
                flush=True
            )


# ========================================
# 4. Complete paired summaries
# ========================================

df = pd.DataFrame(ROWS)

df.to_csv(
    OUT / "trajectory.csv",
    index=False
)

df["GraphArm"] = df.graph.str.replace(
    r"_\d+$", "", regex=True
)

keys = [
    "method",
    "branch",
    "GraphArm",
    "checkpoint"
]

per_seed = df.groupby(
    ["seed"] + keys
).agg(
    RootARI=("RootARI", "mean"),
    ARI=("ARI", "mean"),
    DeltaARI=("DeltaARI", "mean"),
    NMI=("NMI", "mean"),
    Flips=("Flips", "mean"),
    Full50=("Full50", "all"),
    HitCap=("HitCap", "any"),
    PairPrecision=("PairPrecision", "mean"),
    NetCorrectPairs=("NetCorrectPairs", "mean"),
    K=("K", "min")
).reset_index()

per_seed["Win"] = (
    per_seed.DeltaARI > 1e-12
)

summary = per_seed.groupby(keys).agg(
    Runs=("seed", "nunique"),
    RootARI=("RootARI", "mean"),
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    DeltaARI=("DeltaARI", "mean"),
    Wins=("Win", "sum"),
    NMI=("NMI", "mean"),
    Flips=("Flips", "mean"),
    Full50Runs=("Full50", "sum"),
    CappedRuns=("HitCap", "sum"),
    PairPrecision=("PairPrecision", "mean"),
    NetCorrectPairs=("NetCorrectPairs", "mean"),
    K=("K", "min")
).reset_index()

assert (summary.Runs == 6).all()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

print("\n===== E77 NATURAL STOP =====")

print(
    summary[
        summary.checkpoint == "NaturalStop"
    ].round(6).to_string(index=False)
)

print("\n===== E77 MATCHED 50 =====")

print(
    summary[
        summary.checkpoint == "Matched50"
    ].round(6).to_string(index=False)
)

print("\nFinished:", OUT)
