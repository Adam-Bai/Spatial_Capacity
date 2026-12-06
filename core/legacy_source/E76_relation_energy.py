from pathlib import Path

# Reuse E75's verified feature and graph functions.
src = Path("scripts/E75_graph_competition.py")
source = src.read_text()

marker = "\nPCA.fit_transform = traced_pca\n"

assert source.count(marker) == 1

prefix = source.split(marker)[0].replace(
    "results/E75_graph_competition",
    "results/E76_relation_energy"
)

exec(compile(prefix, str(src), "exec"), globals())

from scipy.sparse import csr_matrix

RESULTS = []
COMPLETED.clear()

BUDGETS = [0, 10, 25, 50, 100, 200]
LAMBDAS = [0.5, 1.0, 2.0]
SHUFFLES = 3


# =========================================
# 1. Symmetric physical graph
# =========================================

def build_graph(xy):

    neighbors, distances = knn_graph(xy, 6)

    spacing = np.median(distances[:, 0])

    weights = (
        distances <= 1.30 * spacing
    ).astype(float)

    n = len(xy)

    W = csr_matrix(
        (
            weights.ravel(),
            (
                np.repeat(np.arange(n), 6),
                neighbors.ravel()
            )
        ),
        shape=(n, n)
    )

    W = W.maximum(W.T).tocsr()

    W.setdiag(0)
    W.eliminate_zeros()

    degree = np.asarray(
        W.sum(axis=1)
    ).ravel()

    # Keep the graph symmetric, while normalizing
    # the maximum total incident edge weight.
    W = W / max(float(degree.max()), 1.0)

    assert (W-W.T).nnz == 0

    print(
        "Physical degree:",
        degree.mean()
    )

    return W.tocsr(), neighbors, weights


# =========================================
# 2. Exact graph energy
# =========================================

def graph_energy(W, p):

    edges = W.tocoo()

    return 0.5 * np.sum(
        edges.data
        * (p[edges.row] == p[edges.col])
    )


def energy(W, h, p, anchor, lam):

    unary = h[
        np.arange(len(p)), p
    ].sum()

    return (
        anchor * unary
        + lam * graph_energy(W, p)
    )


# =========================================
# 3. Nested correction path
# =========================================

def correction_path(
    W, h, p0, candidate_mask,
    region, floor,
    anchor, lam, sequential,
    soft_vote=None
):

    n, k = h.shape
    ar = np.arange(n)

    p = p0.copy()

    size = np.bincount(
        p, minlength=k
    )

    changed = np.zeros(n, dtype=bool)

    # Current hard neighborhood support.
    V = W @ np.eye(k)[p]

    frozen = V.copy()

    unary_gain = (
        h - h[ar, p0][:, None]
    )

    allowed = candidate_mask.copy()
    allowed[ar, p0] = False

    snapshots = {0: p.copy()}

    gains = []

    for step in range(1, max(BUDGETS)+1):

        if soft_vote is not None:

            support = soft_vote

            G = (
                support
                - support[ar, p0][:, None]
            )

        else:

            support = (
                V if sequential else frozen
            )

            G = (
                anchor * unary_gain
                + lam * (
                    support
                    - support[ar, p0][:, None]
                )
            )

        eligible = (
            region
            & (~changed)
            & (size[p0] > floor[p0])
        )

        G = G.copy()

        G[~allowed] = -np.inf
        G[~eligible] = -np.inf

        flat = np.argmax(G)

        idx, b = np.unravel_index(
            flat, G.shape
        )

        score = float(G[idx, b])

        if (
            not np.isfinite(score)
            or score <= 1e-12
        ):
            break

        a = int(p[idx])

        assert a == p0[idx]
        assert a != b

        # True change under the CURRENT graph
        # configuration, even for frozen ranking.
        exact_gain = (
            anchor * (h[idx,b]-h[idx,a])
            + lam * (V[idx,b]-V[idx,a])
        )

        if sequential and soft_vote is None:

            assert abs(
                exact_gain-score
            ) < 1e-9

            assert exact_gain > 0

        p[idx] = b

        changed[idx] = True

        size[a] -= 1
        size[b] += 1

        # Changing this spot changes the
        # neighborhood evidence of its neighbors.
        left = W.indptr[idx]
        right = W.indptr[idx+1]

        nei = W.indices[left:right]
        weight = W.data[left:right]

        V[nei, a] -= weight
        V[nei, b] += weight

        gains.append(float(exact_gain))

        assert np.all(size >= floor)

        if step in BUDGETS:
            snapshots[step] = p.copy()

    terminal = p.copy()

    for budget in BUDGETS:

        if budget not in snapshots:
            snapshots[budget] = terminal.copy()

    # Validate the incremental energy calculation.
    measured = (
        energy(W,h,p,anchor,lam)
        - energy(W,h,p0,anchor,lam)
    )

    assert abs(
        measured-sum(gains)
    ) < 1e-7

    return snapshots


# =========================================
# 4. Main experiment
# =========================================

def experiment_e76(seed, x, y, meta):

    seed = int(seed)

    print("\n===== E76 SEED", seed, "=====")

    # No residual feature fitting is needed.
    PCA_CALLS.clear()

    ids, raw, qh, order, mask = (
        load_root(seed,y)
    )

    h = fuse(raw,qh,order)

    n,k = h.shape

    xy = spatial_coordinates(meta,ids)

    W, ns, ws = build_graph(xy)

    ranking = np.argsort(
        -h, axis=1, kind="stable"
    )

    p0 = ranking[:,0]

    ar = np.arange(n)

    p1 = h[ar,ranking[:,0]]
    p2 = h[ar,ranking[:,1]]

    margin = (
        (p1-p2)
        / np.maximum(p1+p2,EPS)
    )

    floor = np.maximum(
        1,
        np.ceil(
            .25*np.bincount(
                p0,minlength=k
            )
        )
    ).astype(int)

    allowed = np.zeros(
        (n,k),dtype=bool
    )

    allowed[
        ar[:,None], ranking[:,:5]
    ] = True

    spatial_vote = neighbor_vote(
        h,ns,ws
    )

    # Pathology labels are for audit only.
    classes,truth = np.unique(
        read_labels(ids),
        return_inverse=True
    )

    assert len(classes) == k

    table = np.zeros(
        (k,k),dtype=np.int64
    )

    np.add.at(
        table,(truth,p0),1
    )

    ri,ci = linear_sum_assignment(-table)

    mapping = np.empty(k,dtype=int)
    mapping[ri] = ci

    mapped = mapping[truth]

    wrong = p0 != mapped

    root_ari = adjusted_rand_score(
        truth,p0
    )

    rng = np.random.default_rng(
        seed+76000
    )

    graphs = {"Real":W}

    for rep in range(SHUFFLES):

        perm = rng.permutation(n)

        graphs[f"Shuffle_{rep}"] = (
            W[perm,:][:,perm].tocsr()
        )

    for gate,region in [
        ("Margin04",margin<=.4),
        ("ConflictAll",np.ones(n,dtype=bool))
    ]:

        configs = [
            (
                "SoftVote","Real",
                0.,1.,False,spatial_vote
            ),
            (
                "HardFrozen","Real",
                0.,1.,False,None
            ),
            (
                "HardSequential","Real",
                0.,1.,True,None
            )
        ]

        for lam in LAMBDAS:

            configs.extend([
                (
                    "AnchorFrozen","Real",
                    1.,lam,False,None
                ),
                (
                    "AnchorSequential","Real",
                    1.,lam,True,None
                )
            ])

        for rep in range(SHUFFLES):

            configs.append((
                "AnchorSequential",
                f"Shuffle_{rep}",
                1.,1.,True,None
            ))

        for (
            method,graph_name,
            anchor,lam,sequential,vote
        ) in configs:

            graph = graphs[graph_name]

            snapshots = correction_path(
                graph,h,p0,
                allowed,region,floor,
                anchor,lam,sequential,
                soft_vote=vote
            )

            J0 = energy(
                graph,h,p0,anchor,lam
            )

            for budget,p in snapshots.items():

                moved = p!=p0

                fixed = wrong & (p==mapped)

                damaged = (~wrong) & (
                    p!=mapped
                )

                ari = adjusted_rand_score(
                    truth,p
                )

                RESULTS.append({
                    "seed":seed,
                    "method":method,
                    "graph":graph_name,
                    "gate":gate,
                    "lambda":lam,
                    "Budget":budget,
                    "Flips":int(moved.sum()),
                    "FullBudget":bool(
                        moved.sum()==budget
                    ),
                    "ARI":ari,
                    "DeltaARI":ari-root_ari,
                    "NMI":normalized_mutual_info_score(
                        truth,p
                    ),
                    "Fixed":int(fixed.sum()),
                    "Damaged":int(damaged.sum()),
                    "HighMarginFlips":int(
                        np.sum(
                            moved & (margin>.6)
                        )
                    ),
                    "DeltaEnergy":(
                        energy(
                            graph,h,p,
                            anchor,lam
                        )-J0
                    ),
                    "MinSize":int(
                        np.bincount(
                            p,minlength=k
                        ).min()
                    ),
                    **relation_audit(truth,p0,p)
                })

            print(
                method,graph_name,gate,
                "lambda",lam,
                "terminal flips",
                np.sum(
                    snapshots[max(BUDGETS)]!=p0
                ),
                flush=True
            )

    COMPLETED.add(seed)


def capture(state):

    experiment_e76(
        state["seed"],
        state["x"],
        state["y"],
        state["meta"]
    )

    if COMPLETED == set(SEEDS):
        raise CaptureComplete


# =========================================
# 5. Run historical pipeline
# =========================================

PCA.fit_transform = traced_pca

try:
    run_original_pipeline()
finally:
    PCA.fit_transform = ORIGINAL_PCA

assert COMPLETED == set(SEEDS)


# =========================================
# 6. Complete-seed summaries
# =========================================

df = pd.DataFrame(RESULTS)

df.to_csv(
    OUT/"trajectory.csv",index=False
)

df["GraphArm"] = df.graph.str.replace(
    r"_\d+$","",regex=True
)

keys = [
    "method","GraphArm","gate",
    "lambda","Budget"
]

metrics = [
    "ARI","DeltaARI","NMI",
    "Flips","Fixed","Damaged",
    "HighMarginFlips","DeltaEnergy",
    "PairPrecision","NetCorrectPairs"
]

ps = df.groupby(
    ["seed"]+keys
).agg(
    FullBudget=("FullBudget","all"),
    **{m:(m,"mean") for m in metrics}
).reset_index()

summary = ps.groupby(keys).agg(
    Runs=("seed","nunique"),
    FullRuns=("FullBudget","sum"),
    ARI_std=("ARI","std"),
    **{m:(m,"mean") for m in metrics}
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

complete = summary[
    (summary.Runs==len(SEEDS))
    & (summary.FullRuns==len(SEEDS))
]

print("\n===== E76 PRIMARY CONFIGURATION =====")

print(
    summary[
        (summary["lambda"]==1)
        & (summary.Budget==50)
    ].round(6).to_string(index=False)
)

print("\n===== E76 MATCHED-BUDGET TOP =====")

print(
    complete.sort_values(
        "ARI",ascending=False
    ).head(25).round(6).to_string(index=False)
)

print("\n===== E76 NATURAL STOP =====")

terminal = df.sort_values(
    "Budget"
).drop_duplicates(
    subset=[
        "seed","method","graph",
        "gate","lambda","Flips"
    ],
    keep="first"
)

terminal = terminal.loc[
    terminal.groupby([
        "seed","method","graph",
        "gate","lambda"
    ]).Flips.idxmax()
]

print(
    terminal.groupby([
        "method","graph","gate","lambda"
    ])[[
        "ARI","Flips","Fixed","Damaged",
        "DeltaEnergy","PairPrecision"
    ]].mean().round(6).to_string()
)

print("\nFinished:",OUT)
