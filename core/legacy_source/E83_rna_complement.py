from pathlib import Path

# Reuse E80's verified exact support search.
src83 = Path("scripts/E80_exact_support.py")
source83 = src83.read_text()

marker83 = "\nwith threadpool_limits(limits=4):\n"
assert source83.count(marker83) == 1

prefix83 = source83.split(marker83)[0]

prefix83 = prefix83.replace(
    "results/E80_exact_support",
    "results/E83_rna_complement"
).replace(
    "results/E80_molecular_support",
    "results/E83_molecular_support"
).replace(
    "results/E80_spatial_support",
    "results/E83_spatial_support"
)

exec(
    compile(prefix83,str(src83),"exec"),
    globals()
)

from sklearn.metrics import f1_score

E82 = Path(
    "results/E82_rna_encoder/"
    "20261205_142948"
)

NEW_DIM = 16
ROUNDS = 4
RADIUS = 10
SHUFFLES = 3

ROWS83 = []
MOVES83 = []
FEATURE83 = []


# ==========================================
# 1. Recover complementary RNA directions
# ==========================================

def complement(y,F,q0):

    y = np.asarray(y,dtype=float)
    F = np.asarray(F,dtype=float)

    Y = y-y.mean(0)
    F = F-F.mean(0)

    U,s,_ = np.linalg.svd(
        Y,full_matrices=False
    )

    keep = s>s[0]*1e-10

    U = U[:,keep]

    R = F-U@(U.T@F)

    ratio = (
        np.sum(R**2)
        / max(np.sum(F**2),1e-12)
    )

    # Ordered orthogonalization preserves
    # the priority of upstream directions.

    vectors = []
    selected = []

    for j in range(R.shape[1]):

        v = R[:,j].copy()

        original_norm = np.linalg.norm(
            F[:,j]
        )

        if vectors:

            Q = np.column_stack(vectors)

            # Reorthogonalize twice.
            v -= Q@(Q.T@v)
            v -= Q@(Q.T@v)

        norm = np.linalg.norm(v)

        if norm <= max(
            1e-8,1e-4*original_norm
        ):
            continue

        vectors.append(v/norm)
        selected.append(j)

        if len(vectors)==NEW_DIM:
            break

    assert len(vectors)==NEW_DIM

    Z = np.column_stack(vectors)

    # Match the pooled within-component
    # scale of the historical GMM.

    nk = np.maximum(q0.sum(0),1e-12)

    mu = q0.T@Z/nk[:,None]

    within = (
        np.sum(Z**2,axis=0)
        -np.sum(
            nk[:,None]*mu**2,
            axis=0
        )
    )/len(Z)

    within = np.maximum(within,0)

    total = np.mean(Z**2,axis=0)

    scale = np.sqrt(
        within+.05*total+1e-12
    )

    Z = Z/scale

    err = np.linalg.norm(Y.T@Z) / max(
        np.linalg.norm(Y)*np.linalg.norm(Z),
        1e-12
    )

    assert err<1e-8
    assert np.isfinite(Z).all()

    return Z,ratio,err,selected


def load_wide(name,seed,ids):

    path = E82/f"{name}_{seed}.npz"

    with np.load(
        path,allow_pickle=False
    ) as f:

        old_ids = f["barcode"].astype(str)
        F = f["wide_embedding"]

    assert np.array_equal(
        old_ids,ids
    )

    assert F.shape==(len(ids),128)

    assert np.isfinite(F).all()

    return F


# ==========================================
# 2. Exact fixed-capacity direction search
# ==========================================

def search83(
    seed,name,
    y,q0,W0,mask0,z,
    candidate_source
):

    n,k = q0.shape

    p0 = q0.argmax(1)

    floor = np.maximum(
        1,np.ceil(
            .25*np.bincount(
                p0,minlength=k
            )
        )
    ).astype(int)

    L0 = np.log(
        np.maximum(q0,1e-300)
    )

    L = L0.copy()
    q = q0.copy()
    W = W0.copy()
    mask = mask0.copy()

    moves = []
    path_flips = 0
    evaluated = 0

    snapshots = {}

    def save(step):

        snapshots[step] = {
            "q":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "moves":list(moves),
            "PathFlips":path_flips,
            "Evaluated":evaluated
        }

    save(0)

    for step in range(1,ROUNDS+1):

        p = q.argmax(1)

        scorer = PartitionEvaluator(
            z,p,k
        )

        other_label,other_score = (
            prepare_competitors(L)
        )

        current = scorer.J

        candidates = all_operations(
            y,q,W,mask,("Swap",)
        )

        if candidate_source=="Old":

            candidates = [
                m for m in candidates
                if m[3]<32
            ]

        else:

            candidates = [
                m for m in candidates
                if m[3]>=32
            ]

        best = None
        positive = 0
        eligible = 0

        for move in candidates:

            pred = trial_prediction(
                y,L,W,move,
                other_label,other_score
            )

            evaluated += 1

            flips = int(
                np.sum(pred!=p)
            )

            if flips==0 or flips>RADIUS:
                continue

            value,_,feasible = (
                scorer.evaluate(
                    pred,floor
                )
            )

            if not feasible:
                continue

            eligible += 1

            gain = value-current

            if gain<=1e-10:
                continue

            positive += 1

            if (
                best is None
                or gain>best[0]
            ):

                best = (
                    gain,move,pred,flips
                )

        if best is None:

            print(
                name,step,
                "NoPositiveMove",
                flush=True
            )

            break

        gain,move,pred,flips = best

        W,mask,L,q = apply_operation(
            y,W,mask,L,move
        )

        assert np.array_equal(
            pred,q.argmax(1)
        )

        assert np.all(
            mask.sum(1)==16
        )

        actual = ExactKernel(
            z,pred,k
        ).score()

        assert abs(
            actual-current-gain
        )<1e-8

        moves.append(move)
        path_flips += flips

        MOVES83.append({
            "seed":seed,
            "method":name,
            "step":step,
            "cluster":move[1],
            "removed":move[2],
            "added":move[3],
            "coefficient":move[4],
            "GainB":gain,
            "Flips":flips,
            "Candidates":len(candidates),
            "Eligible":eligible,
            "Positive":positive
        })

        print(
            name,step,
            "gain",round(gain,9),
            "flips",flips,
            "new dimensions",
            int(mask[:,32:].sum()),
            flush=True
        )

        save(step)

    for step in range(ROUNDS+1):

        if step not in snapshots:
            save(step)

    direct = softmax(
        L0
        +y@(W-W0).T
        -.5*(
            np.sum(W**2,axis=1)
            -np.sum(W0**2,axis=1)
        )[None,:],
        axis=1
    )

    assert np.max(
        np.abs(q-direct)
    )<1e-8

    return snapshots


# ==========================================
# 3. Pathology audit
# ==========================================

def pathology83(truth,p):

    classes,t = np.unique(
        truth,return_inverse=True
    )

    assert len(classes)==20

    table = np.zeros(
        (20,20),dtype=np.int64
    )

    np.add.at(table,(t,p),1)

    ri,ci = linear_sum_assignment(
        -table
    )

    mapping = np.empty(20,dtype=int)
    mapping[ci] = ri

    mapped = mapping[p]

    f1 = f1_score(
        t,mapped,
        labels=np.arange(20),
        average=None,
        zero_division=0
    )

    rare = np.argsort(
        np.bincount(t,minlength=20),
        kind="stable"
    )[:5]

    return {
        "ARI":adjusted_rand_score(t,p),
        "NMI":normalized_mutual_info_score(t,p),
        "MacroF1":f1.mean(),
        "RareF1":f1[rare].mean()
    }


# ==========================================
# 4. Main experiment
# ==========================================

replay = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E83 SEED",seed,"=====",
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

        assert y.shape[1]==32

        p0 = q0.argmax(1)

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
            ("OldSwap",y,"Old")
        ]

        residuals = {}

        # Use A-only E82 embeddings.

        for name,encoder in [
            ("WhiteSwap","TripleWhitePCA"),
            ("JointSwap","TripleJoint"),
            ("ReliableSwap","TripleReliable")
        ]:

            F = load_wide(
                encoder,seed,ids
            )

            R,ratio,err,selected = (
                complement(y,F,q0)
            )

            residuals[name] = R

            configs.append((
                name,
                np.column_stack([y,R]),
                "New"
            ))

            FEATURE83.append({
                "seed":seed,
                "method":name,
                "ResidualRatio":ratio,
                "OrthogonalityError":err,
                "NewDim":R.shape[1],
                "SelectedColumns":
                    ",".join(map(str,selected))
            })

        rng = np.random.default_rng(
            seed+83000
        )

        # Shuffle new features, then restore
        # orthogonality to the old RNA space.

        for rep in range(SHUFFLES):

            perm = rng.permutation(len(y))

            R,_,_,_ = complement(
                y,
                residuals["JointSwap"][perm],
                q0
            )

            configs.append((
                f"JointShuffle_{rep}",
                np.column_stack([y,R]),
                "New"
            ))

        results = {}

        # B selects support. No C or labels.

        for name,Y,source in configs:

            extra = Y.shape[1]-32

            W = np.pad(
                W0,((0,0),(0,extra))
            )

            mask = np.pad(
                mask0,((0,0),(0,extra))
            )

            assert np.all(
                mask.sum(1)==16
            )

            snapshots = search83(
                seed,name,
                Y,q0,W,mask,z,source
            )

            results[name] = snapshots

            last = snapshots[ROUNDS]

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                embedding=Y,
                raw_posterior=last["q"],
                prediction=last["q"].argmax(1),
                W=last["W"],
                mask=last["mask"]
            )

        # C and pathology only after search.

        FC = make_features(
            state["XC"],seed+2
        )

        kc = kernel_statistics(
            FC["RNA"]
        )

        truth = read_labels(ids)

        base = pathology83(truth,p0)

        replay.append(base["ARI"])

        B0 = kernel_score(p0,kb)
        C0 = kernel_score(p0,kc)

        for name,snapshots in results.items():

            for step,s in snapshots.items():

                p = s["q"].argmax(1)

                mask = s["mask"]

                metrics = pathology83(
                    truth,p
                )

                ROWS83.append({
                    "seed":seed,
                    "method":name,
                    "step":step,
                    **metrics,
                    "DeltaARI":
                        metrics["ARI"]-base["ARI"],
                    "DeltaRareF1":
                        metrics["RareF1"]
                        -base["RareF1"],
                    "DeltaB":
                        kernel_score(p,kb)-B0,
                    "DeltaC":
                        kernel_score(p,kc)-C0,
                    "TotalDim":mask.sum(),
                    "NewActive":
                        mask[:,32:].sum(),
                    "Operations":len(s["moves"]),
                    "FullStep":
                        len(s["moves"])==step,
                    "Flips":np.sum(p!=p0),
                    "PathFlips":s["PathFlips"],
                    "Evaluated":s["Evaluated"],
                    "K":len(np.unique(p)),
                    **relation_audit(
                        truth,p0,p
                    )
                })

        pd.DataFrame(ROWS83).to_csv(
            OUT/"trajectory.csv",index=False
        )

        pd.DataFrame(MOVES83).to_csv(
            OUT/"moves.csv",index=False
        )

        pd.DataFrame(FEATURE83).to_csv(
            OUT/"feature_audit.csv",index=False
        )


# ==========================================
# 5. Complete paired results
# ==========================================

assert abs(
    np.mean(replay)-0.673146
)<2e-6

df = pd.DataFrame(ROWS83)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "MacroF1","RareF1","DeltaRareF1",
    "DeltaB","DeltaC","NewActive",
    "TotalDim","Operations","Flips",
    "PathFlips","Evaluated",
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
    Wins=("Win","sum"),
    CWins=("CWin","sum"),
    FullRuns=("FullStep","sum"),
    ARI_std=("ARI","std"),
    **{m:(m,"mean") for m in metrics},
    K=("K","min")
).reset_index()

assert (summary.Runs==6).all()
assert (summary.TotalDim==320).all()
assert (summary.K==20).all()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E83 TERMINAL =====")

print(
    summary[summary.step==ROUNDS]
    .sort_values("ARI",ascending=False)
    .round(6).to_string(index=False)
)

print("\n===== E83 FRONTIER =====")

print(
    summary[[
        "arm","step","ARI","Wins",
        "RareF1","DeltaB","DeltaC",
        "NewActive","Operations","Flips"
    ]].round(6).to_string(index=False)
)

effects = []

for real,control in [
    ("WhiteSwap","OldSwap"),
    ("JointSwap","OldSwap"),
    ("ReliableSwap","OldSwap"),
    ("JointSwap","JointShuffle"),
    ("JointSwap","WhiteSwap"),
    ("ReliableSwap","JointSwap")
]:

    pair = ps[ps.arm==real].merge(
        ps[ps.arm==control],
        on=["seed","step"],
        suffixes=("_real","_control"),
        validate="one_to_one"
    )

    pair["Real"] = real
    pair["Control"] = control

    for m in [
        "ARI","RareF1","DeltaB",
        "DeltaC","Flips"
    ]:

        pair["Gain"+m] = (
            pair[m+"_real"]
            -pair[m+"_control"]
        )

    pair["Win"] = pair.GainARI>1e-12

    pair["BothFull"] = (
        pair.FullStep_real
        &pair.FullStep_control
    )

    effects.append(pair)

effects = pd.concat(
    effects,ignore_index=True
)

effects.to_csv(
    OUT/"paired_effects.csv",index=False
)

print("\n===== E83 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control","step"
    ]).agg(
        Runs=("seed","nunique"),
        FullPairs=("BothFull","sum"),
        GainARI=("GainARI","mean"),
        GainRareF1=("GainRareF1","mean"),
        GainB=("GainDeltaB","mean"),
        GainC=("GainDeltaC","mean"),
        GainFlips=("GainFlips","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

print("\n===== E83 FEATURE AUDIT =====")

print(
    pd.DataFrame(FEATURE83)
    .groupby("method")[
        ["ResidualRatio","OrthogonalityError"]
    ].mean().to_string()
)

print("\nFinished:",OUT)
