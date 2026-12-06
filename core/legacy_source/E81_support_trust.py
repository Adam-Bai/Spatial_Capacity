from pathlib import Path

# ==========================================
# 1. Reuse verified E80 interfaces
# ==========================================

src81 = Path("scripts/E80_exact_support.py")

source81 = src81.read_text()

marker81 = "\nwith threadpool_limits(limits=4):\n"

assert source81.count(marker81) == 1

prefix81 = source81.split(marker81)[0]

prefix81 = prefix81.replace(
    "results/E80_exact_support",
    "results/E81_support_trust"
).replace(
    "results/E80_molecular_support",
    "results/E81_molecular_support"
).replace(
    "results/E80_spatial_support",
    "results/E81_spatial_support"
)

exec(
    compile(prefix81, str(src81), "exec"),
    globals()
)

E80 = Path(
    "results/E80_exact_support/"
    "20261204_193306"
)

MAX_ROUNDS = 4
N_SHUFFLES = 3

ROWS81 = []
AUDIT81 = []
EQUIV81 = []


# ==========================================
# 2. Check E80 support equivalence
# ==========================================

def audit_e80_equivalence(seed):

    with np.load(
        E80/f"FullB_{seed}.npz"
    ) as f:

        ids_a = f["barcode"].astype(str)
        qa = f["raw_posterior"]
        ma = f["mask"].astype(bool)
        wa = f["W"]

    with np.load(
        E80/f"FullSwapB_{seed}.npz"
    ) as f:

        ids_b = f["barcode"].astype(str)
        qb = f["raw_posterior"]
        mb = f["mask"].astype(bool)
        wb = f["W"]

    assert np.array_equal(ids_a,ids_b)

    pa = qa.argmax(axis=1)
    pb = qb.argmax(axis=1)

    row = {
        "seed":seed,
        "SamePrediction":np.array_equal(pa,pb),
        "DifferentSpots":np.sum(pa!=pb),
        "PartitionARI":adjusted_rand_score(pa,pb),
        "DifferentSupport":np.sum(ma!=mb),
        "DimFree":ma.sum(),
        "DimSwap":mb.sum(),
        "PosteriorL1":np.abs(qa-qb).sum(1).mean(),
        "ParameterL2":np.linalg.norm(wa-wb)
    }

    EQUIV81.append(row)

    print("\nE80 equivalence:",row)

    return ids_a


# ==========================================
# 3. Exact trust-region support search
# ==========================================

def trust_search(
    seed,name,
    y,q0,W0,mask0,z,
    ops,cap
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

    snapshots = {}
    moves = []

    evaluations = 0
    cumulative_flips = 0

    reason = "OperationCap"

    def save(step):

        snapshots[step] = {
            "q":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "moves":list(moves),
            "Evaluated":evaluations,
            "PathFlips":cumulative_flips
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

        candidates = all_operations(
            y,q,W,mask,ops
        )

        best = None

        eligible_count = 0
        positive_count = 0
        rejected_radius = 0
        zero_flip = 0

        for move in candidates:

            pred = trial_prediction(
                y,L,W,move,
                other_label,other_score
            )

            evaluations += 1

            flips = int(np.sum(pred!=p))

            if flips == 0:

                zero_flip += 1
                continue

            if flips > cap:

                rejected_radius += 1
                continue

            value,nflip,feasible = (
                evaluator.evaluate(
                    pred,floor
                )
            )

            assert flips == nflip

            if not feasible:
                continue

            eligible_count += 1

            gain = value-current

            if gain <= 1e-10:
                continue

            positive_count += 1

            # Same exact B objective as E80.
            # Ties resolved by enumeration order.

            if (
                best is None
                or gain > best[0]
            ):

                best = (
                    gain,move,pred,flips
                )

        row = {
            "seed":seed,
            "method":name,
            "step":step,
            "Radius":cap,
            "Candidates":len(candidates),
            "ZeroFlip":zero_flip,
            "RejectedRadius":rejected_radius,
            "Eligible":eligible_count,
            "Positive":positive_count,
            "BestGain":(
                best[0]
                if best is not None
                else 0.
            ),
            "SelectedFlips":(
                best[3]
                if best is not None
                else 0
            )
        }

        AUDIT81.append(row)

        print(
            name,
            "round",step,
            "eligible",eligible_count,
            "positive",positive_count,
            "gain",round(row["BestGain"],9),
            "flips",row["SelectedFlips"],
            flush=True
        )

        if best is None:

            reason = "NoPositiveTrustMove"
            break

        gain,move,pred,flips = best

        W1,m1,L1,q1 = apply_operation(
            y,W,mask,L,move
        )

        assert np.array_equal(
            pred,q1.argmax(axis=1)
        )

        actual = ExactKernel(
            z,pred,k
        ).score()

        assert abs(
            actual-current-gain
        ) < 1e-8

        assert flips <= cap

        W,mask,L,q = W1,m1,L1,q1

        cumulative_flips += flips

        moves.append(move)

        save(step)

    for step in range(MAX_ROUNDS+1):

        if step not in snapshots:
            save(step)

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
    ) < 1e-8

    assert cumulative_flips <= (
        cap*len(moves)
    )

    assert np.sum(
        q.argmax(axis=1)!=p0
    ) <= cumulative_flips

    return snapshots,reason


# ==========================================
# 4. Complete six-seed experiment
# ==========================================

REPLAY81 = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E81 SEED",
            seed,"=====",
            flush=True
        )

        historical_ids = (
            audit_e80_equivalence(seed)
        )

        state = recover_training_state(seed)

        y = np.asarray(
            state["y"],dtype=float
        )

        ids,q0,W0,mask0 = (
            load_capacity_model(seed,y)
        )

        verify_barcode_order(ids)

        assert np.array_equal(
            ids,historical_ids
        )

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
            ("Free10",z,ALL_OPS,10),
            ("Free25",z,ALL_OPS,25),
            ("Free50",z,ALL_OPS,50),
            ("Swap25",z,("Swap",),25)
        ]

        rng = np.random.default_rng(
            seed+81000
        )

        for rep in range(N_SHUFFLES):

            perm = rng.permutation(
                len(z)
            )

            configs.append((
                f"Shuffle25_{rep}",
                z[perm],
                ALL_OPS,
                25
            ))

        results = {}

        # Search only with A and B.

        for name,zz,ops,cap in configs:

            snapshots,reason = (
                trust_search(
                    seed,name,
                    y,q0,W0,mask0,
                    zz,ops,cap
                )
            )

            results[name] = (
                snapshots,reason,cap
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

        # C and pathology only after search.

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

        REPLAY81.append(root_ari)

        B0 = kernel_score(p0,kb)
        C0 = kernel_score(p0,kc)

        for name,(
            snapshots,reason,cap
        ) in results.items():

            for step,s in snapshots.items():

                q = s["q"]
                p = q.argmax(axis=1)

                dims = s["mask"].sum(1)
                moves = s["moves"]

                ari = adjusted_rand_score(
                    truth,p
                )

                ROWS81.append({
                    "seed":seed,
                    "method":name,
                    "step":step,
                    "Radius":cap,
                    "ARI":ari,
                    "DeltaARI":ari-root_ari,
                    "NMI":
                        normalized_mutual_info_score(
                            truth,p
                        ),
                    "DeltaB":
                        kernel_score(p,kb)-B0,
                    "DeltaC":
                        kernel_score(p,kc)-C0,
                    "TotalDim":dims.sum(),
                    "SpotDim":np.mean(q@dims),
                    "DimStd":dims.std(),
                    "Operations":len(moves),
                    "FullStep":len(moves)==step,
                    "Adds":sum(
                        m[0]=="Add" for m in moves
                    ),
                    "Deletes":sum(
                        m[0]=="Delete" for m in moves
                    ),
                    "Swaps":sum(
                        m[0]=="Swap" for m in moves
                    ),
                    "Flips":np.sum(p!=p0),
                    "PathFlips":s["PathFlips"],
                    "Evaluated":s["Evaluated"],
                    "Stop":reason,
                    "K":len(np.unique(p)),
                    **relation_audit(truth,p0,p)
                })

        pd.DataFrame(ROWS81).to_csv(
            OUT/"trajectory.csv",
            index=False
        )

        pd.DataFrame(AUDIT81).to_csv(
            OUT/"search_audit.csv",
            index=False
        )

        pd.DataFrame(EQUIV81).to_csv(
            OUT/"E80_equivalence.csv",
            index=False
        )


# ==========================================
# 5. Historical replay and equivalence
# ==========================================

assert abs(
    np.mean(REPLAY81)-0.673146
) < 2e-6

eq = pd.DataFrame(EQUIV81)

print("\n===== E81 E80 EQUIVALENCE =====")

print(
    eq.round(8).to_string(index=False)
)

print(
    "Identical predictions:",
    int(eq.SamePrediction.sum()),
    "/",len(eq)
)


# ==========================================
# 6. Complete seed summaries
# ==========================================

df = pd.DataFrame(ROWS81)

# Append historical E80 controls.
# Do not rerun or reselect their parameters.

historical = pd.read_csv(
    E80/"trajectory.csv"
)

historical = historical[
    historical.method.isin([
        "FullB","FullSwapB","ScreenB"
    ])
].copy()

historical["PathFlips"] = np.nan

historical["method"] = (
    "E80_"+historical.method
)

df = pd.concat(
    [df,historical],
    ignore_index=True
)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "DeltaB","DeltaC",
    "TotalDim","SpotDim","DimStd",
    "Operations","Adds","Deletes","Swaps",
    "Flips","PathFlips","Evaluated",
    "PairPrecision","NetCorrectPairs"
]

ps = df.groupby(
    ["seed","arm","step"]
).agg(
    **{m:(m,"mean") for m in metrics},
    FullStep=("FullStep","all"),
    K=("K","min")
).reset_index()

ps["Win"] = (
    ps.DeltaARI>1e-12
)

ps["CWin"] = (
    ps.DeltaC>1e-12
)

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
    OUT/"summary.csv",
    index=False
)

print("\n===== E81 TERMINAL =====")

print(
    summary[summary.step==MAX_ROUNDS]
    .sort_values("ARI",ascending=False)
    .round(6).to_string(index=False)
)

print("\n===== E81 COMPLETE FRONTIER =====")

print(
    summary[[
        "arm","step","ARI","Wins","CWins",
        "DeltaB","DeltaC","TotalDim",
        "Operations","Flips",
        "PairPrecision","NetCorrectPairs"
    ]].round(6).to_string(index=False)
)


# ==========================================
# 7. Paired comparisons
# ==========================================

effects = []

for real,control in [
    ("Free25","Swap25"),
    ("Free25","Shuffle25"),
    ("Free25","E80_FullB"),
    ("Free25","E80_ScreenB"),
    ("Free10","Free25"),
    ("Free50","Free25")
]:

    a = ps[ps.arm==real]
    b = ps[ps.arm==control]

    pair = a.merge(
        b,
        on=["seed","step"],
        suffixes=("_real","_control"),
        validate="one_to_one"
    )

    pair["Real"] = real
    pair["Control"] = control

    for metric in [
        "ARI","DeltaC","TotalDim",
        "PairPrecision","Flips"
    ]:

        pair["Gain"+metric] = (
            pair[metric+"_real"]
            - pair[metric+"_control"]
        )

    pair["Win"] = (
        pair.GainARI>1e-12
    )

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

print("\n===== E81 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control","step"
    ]).agg(
        Runs=("seed","nunique"),
        FullPairs=("BothFull","sum"),
        GainARI=("GainARI","mean"),
        GainC=("GainDeltaC","mean"),
        GainDim=("GainTotalDim","mean"),
        GainPrecision=("GainPairPrecision","mean"),
        GainFlips=("GainFlips","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

print("\n===== E81 STOP REASONS =====")

print(
    df[df.step==MAX_ROUNDS]
    .groupby(["method","Stop"])
    .size().to_string()
)

print("\nFinished:",OUT)
