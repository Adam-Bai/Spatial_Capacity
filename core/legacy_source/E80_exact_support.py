from pathlib import Path

# ==========================================
# 1. Reuse verified E79 interfaces
# ==========================================

src80 = Path("scripts/E79_open_support.py")

source80 = src80.read_text()

marker80 = "\nwith threadpool_limits(limits=4):\n"

assert source80.count(marker80) == 1

prefix80 = source80.split(marker80)[0]

prefix80 = prefix80.replace(
    "results/E79_open_support",
    "results/E80_exact_support"
).replace(
    "results/E79_molecular_support",
    "results/E80_molecular_support"
).replace(
    "results/E79_spatial_support",
    "results/E80_spatial_support"
)

exec(
    compile(prefix80,str(src80),"exec"),
    globals()
)

MAX_ROUNDS = 4

N_SHUFFLES = 3

MIN_DIM = 4

ALL_OPS = ("Add","Delete","Swap")

ROWS80 = []
SEARCH80 = []


# ==========================================
# 2. Enumerate all valid support operations
# ==========================================

def all_operations(y,q,W,mask,ops):

    nk = q.sum(axis=0)

    mu = (
        q.T @ y
    ) / np.maximum(nk[:,None],EPS)

    moves = []

    for k in range(mask.shape[0]):

        active = np.flatnonzero(mask[k])

        inactive = np.flatnonzero(~mask[k])

        if "Add" in ops:

            for j in inactive:

                moves.append((
                    "Add",k,-1,int(j),
                    float(mu[k,j])
                ))

        if (
            "Delete" in ops
            and len(active)>MIN_DIM
        ):

            for r in active:

                moves.append((
                    "Delete",k,int(r),-1,0.
                ))

        if "Swap" in ops:

            for r in active:

                for j in inactive:

                    moves.append((
                        "Swap",k,int(r),int(j),
                        float(mu[k,j])
                    ))

    return moves


# ==========================================
# 3. Exact local partition score
# ==========================================

class PartitionEvaluator:

    def __init__(self,z,p,k):

        self.z = np.asarray(z,dtype=float)

        self.p = p.copy()

        self.n = len(p)

        self.k = k

        self.ref = ExactKernel(
            self.z,p,k
        )

        self.sizes = np.bincount(
            p,minlength=k
        ).astype(np.int64)

        self.sums = (
            np.eye(k)[p].T @ self.z
        )

        self.diag_sum = (
            self.ref.diag.sum()
        )

        self.J = float(
            self.ref.score()
        )

    def evaluate(self,p1,floor):

        changed = np.flatnonzero(
            p1!=self.p
        )

        if not len(changed):

            return self.J,0,True

        old = self.p[changed]
        new = p1[changed]

        sizes = (
            self.sizes
            - np.bincount(
                old,minlength=self.k
            )
            + np.bincount(
                new,minlength=self.k
            )
        )

        if np.any(sizes<floor):

            return -np.inf,len(changed),False

        sums = self.sums.copy()

        Z = self.z[changed]

        # Only changed spots affect the
        # cluster molecular sufficient statistics.

        for c in np.unique(old):

            sums[c] -= Z[old==c].sum(axis=0)

        for c in np.unique(new):

            sums[c] += Z[new==c].sum(axis=0)

        A = np.sum(
            sizes*(sizes-1)
        ) / 2

        C = (
            np.sum(sums**2)
            - self.diag_sum
        ) / 2

        value = float(
            self.ref.score(A,C)
        )

        return value,len(changed),True


# ==========================================
# 4. Fast prediction of a support operation
# ==========================================

def prepare_competitors(L):

    n,k = L.shape

    ar = np.arange(n)

    other_label = np.empty(
        (n,k),dtype=np.int64
    )

    other_score = np.empty(
        (n,k),dtype=float
    )

    for c in range(k):

        tmp = L.copy()

        tmp[:,c] = -np.inf

        pred = tmp.argmax(axis=1)

        other_label[:,c] = pred

        other_score[:,c] = tmp[ar,pred]

    return other_label,other_score


def trial_prediction(
    y,L,W,move,
    other_label,other_score
):

    op,k,r,j,coef = move

    score = L[:,k].copy()

    if r>=0:

        score -= (
            y[:,r]*W[k,r]
            - .5*W[k,r]**2
        )

    if j>=0:

        score += (
            y[:,j]*coef
            - .5*coef**2
        )

    competitor = other_score[:,k]

    label = other_label[:,k]

    # Match NumPy argmax tie handling.

    wins = (
        (score>competitor)
        | (
            (score==competitor)
            & (k<label)
        )
    )

    return np.where(wins,k,label)


# ==========================================
# 5. Search one complete trajectory
# ==========================================

def search(
    seed,name,y,q0,W0,mask0,z,
    ops,full
):

    n,k = q0.shape

    p0 = q0.argmax(axis=1)

    floor = np.maximum(
        1,
        np.ceil(
            .25*np.bincount(
                p0,minlength=k
            )
        )
    ).astype(int)

    L = np.log(
        np.maximum(q0,1e-300)
    )

    q = q0.copy()

    W = W0.copy()

    mask = mask0.copy()

    moves = []

    evaluations = 0

    snapshots = {}

    reason = "OperationCap"

    def save(step):

        snapshots[step] = {
            "q":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "moves":list(moves),
            "Evaluated":evaluations
        }

    save(0)

    for step in range(1,MAX_ROUNDS+1):

        p = q.argmax(axis=1)

        evaluator = PartitionEvaluator(
            z,p,k
        )

        current = evaluator.J

        other_label,other_score = (
            prepare_competitors(L)
        )

        screen = propose(
            y,q,W,mask,ops
        )

        if full:

            candidates = all_operations(
                y,q,W,mask,ops
            )

        else:

            candidates = screen

        screened_keys = {
            m[:4] for m in screen
        }

        best = None

        best_screen = -np.inf

        feasible_count = 0

        positive_count = 0

        zero_flip_count = 0

        for move in candidates:

            pred = trial_prediction(
                y,L,W,move,
                other_label,other_score
            )

            value,flips,feasible = (
                evaluator.evaluate(
                    pred,floor
                )
            )

            evaluations += 1

            if not feasible:
                continue

            feasible_count += 1

            if not flips:
                zero_flip_count += 1

            gain = value-current

            if move[:4] in screened_keys:

                best_screen = max(
                    best_screen,gain
                )

            if gain<=1e-10:
                continue

            positive_count += 1

            if (
                best is None
                or gain>best[0]
            ):

                best = (
                    gain,move,pred
                )

        full_best = (
            best[0]
            if best is not None
            else 0.
        )

        screen_gain = max(
            best_screen,0.
        )

        SEARCH80.append({
            "seed":seed,
            "method":name,
            "step":step,
            "Candidates":len(candidates),
            "Feasible":feasible_count,
            "Positive":positive_count,
            "ZeroFlip":zero_flip_count,
            "BestGain":full_best,
            "ScreenGain":screen_gain,
            "MissedGain":(
                full_best-screen_gain
            ),
            "BestInScreen":(
                best is not None
                and best[1][:4]
                in screened_keys
            ),
            "SelectedOperation":(
                best[1][0]
                if best is not None
                else "None"
            )
        })

        print(
            name,
            "round",step,
            "candidates",len(candidates),
            "positive",positive_count,
            "best",round(full_best,9),
            "screen",round(screen_gain,9),
            flush=True
        )

        if best is None:

            reason = "NoPositiveOperation"
            break

        gain,move,pred = best

        W1,m1,L1,q1 = apply_operation(
            y,W,mask,L,move
        )

        # Verify fast candidate evaluator
        # against the original E79 implementation.

        assert np.array_equal(
            pred,q1.argmax(axis=1)
        )

        actual = ExactKernel(
            z,pred,k
        ).score()

        assert abs(
            actual-current-gain
        )<1e-8

        W,mask,L,q = W1,m1,L1,q1

        moves.append(move)

        save(step)

    for step in range(MAX_ROUNDS+1):

        if step not in snapshots:
            save(step)

    # Verify final posterior reconstruction.

    direct = softmax(
        np.log(
            np.maximum(q0,1e-300)
        )
        + y@(W-W0).T
        - .5*(
            np.sum(W**2,axis=1)
            - np.sum(W0**2,axis=1)
        )[None,:],
        axis=1
    )

    assert np.max(
        np.abs(direct-q)
    )<1e-8

    return snapshots,reason


# ==========================================
# 6. Six-seed experiment
# ==========================================

REPLAY80 = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E80 SEED",
            seed,"=====",
            flush=True
        )

        state = recover_training_state(seed)

        y = np.asarray(
            state["y"],dtype=float
        )

        ids,q0,W0,mask0 = (
            load_capacity_model(seed,y)
        )

        verify_barcode_order(ids)

        assert len(y)==len(ids)

        p0 = q0.argmax(axis=1)

        if "kb" in state:

            kb = state["kb"]

        else:

            FB = make_features(
                state["XB"],seed+1
            )

            kb = kernel_statistics(
                FB["RNA"]
            )

        verify_kernel(kb,p0,seed)

        z = np.asarray(
            kb["z"],dtype=float
        )

        configs = [
            (
                "ScreenB",
                z,ALL_OPS,False
            ),
            (
                "FullB",
                z,ALL_OPS,True
            ),
            (
                "FullSwapB",
                z,("Swap",),True
            )
        ]

        rng = np.random.default_rng(
            seed+80000
        )

        for rep in range(N_SHUFFLES):

            perm = rng.permutation(len(z))

            zr = z[perm]

            configs.extend([
                (
                    f"ScreenShuffleB_{rep}",
                    zr,ALL_OPS,False
                ),
                (
                    f"FullShuffleB_{rep}",
                    zr,ALL_OPS,True
                )
            ])

        results = {}

        # No C or pathology information
        # is used during support search.

        for name,zz,ops,full in configs:

            snapshots,reason = search(
                seed,name,y,q0,W0,
                mask0,zz,ops,full
            )

            results[name] = (
                snapshots,reason
            )

            last = snapshots[MAX_ROUNDS]

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                raw_posterior=last["q"],
                prediction=last["q"].argmax(1),
                W=last["W"],
                mask=last["mask"],
                dimensions=last["mask"].sum(1)
            )

        # Introduce C and pathology only
        # after all search paths are fixed.

        FC = make_features(
            state["XC"],seed+2
        )

        kc = kernel_statistics(
            FC["RNA"]
        )

        truth = read_labels(ids)

        root_ari = adjusted_rand_score(
            truth,p0
        )

        REPLAY80.append(root_ari)

        B0 = kernel_score(p0,kb)

        C0 = kernel_score(p0,kc)

        for name,(snapshots,reason) in (
            results.items()
        ):

            for step,s in snapshots.items():

                q = s["q"]

                p = q.argmax(axis=1)

                dims = s["mask"].sum(axis=1)

                moves = s["moves"]

                ari = adjusted_rand_score(
                    truth,p
                )

                b = kernel_score(p,kb)

                c = kernel_score(p,kc)

                ROWS80.append({
                    "seed":seed,
                    "method":name,
                    "step":step,
                    "ARI":ari,
                    "DeltaARI":ari-root_ari,
                    "NMI":
                        normalized_mutual_info_score(
                            truth,p
                        ),
                    "DeltaB":b-B0,
                    "DeltaC":c-C0,
                    "TotalDim":dims.sum(),
                    "SpotDim":np.mean(q@dims),
                    "DimStd":dims.std(),
                    "Adds":sum(
                        m[0]=="Add"
                        for m in moves
                    ),
                    "Deletes":sum(
                        m[0]=="Delete"
                        for m in moves
                    ),
                    "Swaps":sum(
                        m[0]=="Swap"
                        for m in moves
                    ),
                    "Operations":len(moves),
                    "FullStep":len(moves)==step,
                    "Flips":np.sum(p!=p0),
                    "Evaluated":s["Evaluated"],
                    "K":len(np.unique(p)),
                    "Stop":reason,
                    **relation_audit(
                        truth,p0,p
                    )
                })

        pd.DataFrame(ROWS80).to_csv(
            OUT/"trajectory.csv",
            index=False
        )

        pd.DataFrame(SEARCH80).to_csv(
            OUT/"search_audit.csv",
            index=False
        )


# ==========================================
# 7. Historical replay
# ==========================================

assert abs(
    np.mean(REPLAY80)-0.673146
)<2e-6

print(
    "\nHistorical baseline:",
    np.mean(REPLAY80)
)

# ==========================================
# 8. Search audit
# ==========================================

search_df = pd.DataFrame(SEARCH80)

search_df["arm"] = (
    search_df.method.str.replace(
        r"_\d+$","",regex=True
    )
)

first = search_df[
    search_df.step==1
].copy()

first_seed = first.groupby(
    ["seed","arm"]
).agg(
    Candidates=("Candidates","mean"),
    Positive=("Positive","mean"),
    ZeroFlip=("ZeroFlip","mean"),
    BestGain=("BestGain","mean"),
    ScreenGain=("ScreenGain","mean"),
    MissedGain=("MissedGain","mean"),
    BestInScreen=("BestInScreen","mean")
)

print("\n===== E80 FIRST-ROUND SEARCH AUDIT =====")

print(
    first_seed.groupby("arm")
    .mean().round(9).to_string()
)

# ==========================================
# 9. Complete seed summaries
# ==========================================

df = pd.DataFrame(ROWS80)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "DeltaB","DeltaC",
    "TotalDim","SpotDim","DimStd",
    "Adds","Deletes","Swaps",
    "Operations","Flips","Evaluated",
    "PairPrecision","NetCorrectPairs"
]

ps = df.groupby(
    ["seed","arm","step"]
).agg(
    **{m:(m,"mean") for m in metrics},
    FullStep=("FullStep","all"),
    K=("K","min")
).reset_index()

ps["Win"] = ps.DeltaARI>1e-12

ps["CWin"] = ps.DeltaC>1e-12

summary = ps.groupby(
    ["arm","step"]
).agg(
    Runs=("seed","nunique"),
    FullRuns=("FullStep","sum"),
    Wins=("Win","sum"),
    CWins=("CWin","sum"),
    ARI_std=("ARI","std"),
    **{m:(m,"mean") for m in metrics},
    K=("K","min")
).reset_index()

assert (summary.Runs==6).all()

assert (summary.K==20).all()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E80 TERMINAL =====")

print(
    summary[summary.step==MAX_ROUNDS]
    .sort_values(
        "ARI",ascending=False
    ).round(6).to_string(index=False)
)

print("\n===== E80 COMPLETE FRONTIER =====")

print(
    summary[[
        "arm","step","FullRuns","ARI",
        "DeltaARI","DeltaB","DeltaC",
        "TotalDim","Adds","Deletes",
        "Swaps","Operations","Evaluated"
    ]].round(6).to_string(index=False)
)

# ==========================================
# 10. Exact paired comparisons
# ==========================================

effects = []

for real,control in [
    ("FullB","ScreenB"),
    ("FullB","FullSwapB"),
    ("FullB","FullShuffleB"),
    ("ScreenB","ScreenShuffleB"),
    ("FullShuffleB","ScreenShuffleB")
]:

    a = ps[ps.arm==real]

    b = ps[ps.arm==control]

    pair = a.merge(
        b,on=["seed","step"],
        suffixes=("_real","_control"),
        validate="one_to_one"
    )

    pair["Real"] = real

    pair["Control"] = control

    pair["GainARI"] = (
        pair.ARI_real-pair.ARI_control
    )

    pair["GainB"] = (
        pair.DeltaB_real
        - pair.DeltaB_control
    )

    pair["GainC"] = (
        pair.DeltaC_real
        - pair.DeltaC_control
    )

    pair["GainDim"] = (
        pair.TotalDim_real
        - pair.TotalDim_control
    )

    pair["Win"] = pair.GainARI>1e-12

    pair["BothFull"] = (
        pair.FullStep_real
        & pair.FullStep_control
    )

    effects.append(pair)

effects = pd.concat(
    effects,ignore_index=True
)

effects.to_csv(
    OUT/"paired_effects.csv",
    index=False
)

print("\n===== E80 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control","step"
    ]).agg(
        Runs=("seed","nunique"),
        FullPairs=("BothFull","sum"),
        GainARI=("GainARI","mean"),
        GainB=("GainB","mean"),
        GainC=("GainC","mean"),
        GainDim=("GainDim","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

print("\n===== E80 STOP REASONS =====")

print(
    df[df.step==MAX_ROUNDS]
    .groupby(["method","Stop"])
    .size().to_string()
)

print("\nFinished:",OUT)
