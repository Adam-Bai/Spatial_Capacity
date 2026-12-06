from pathlib import Path

src85 = Path("scripts/E83_rna_complement.py")
source85 = src85.read_text()

marker85 = "\nwith threadpool_limits(limits=4):\n"
assert source85.count(marker85) == 1

prefix85 = source85.split(marker85)[0]

for old, new in [
    ("E83_rna_complement", "E85_local_direction"),
    ("E83_molecular_support", "E85_molecular_support"),
    ("E83_spatial_support", "E85_spatial_support")
]:
    prefix85 = prefix85.replace(
        "results/"+old,
        "results/"+new
    )

exec(compile(prefix85,str(src85),"exec"),globals())

N_LOCAL = 16
ROUNDS = 4
RADIUS = 10
RIDGE = .1
SHUFFLES = 3

ROWS85 = []
AUDIT85 = []
MOVE85 = []


# ==========================================
# 1. Full complementary RNA space
# ==========================================

def wide_residual(y,F):

    Y = y-y.mean(0)
    F = F-F.mean(0)

    U,s,_ = np.linalg.svd(
        Y,full_matrices=False
    )

    U = U[:,s>s[0]*1e-10]

    R = F-U@(U.T@F)

    V,sr,_ = np.linalg.svd(
        R,full_matrices=False
    )

    keep = sr>sr[0]*1e-7

    Z = V[:,keep]*np.sqrt(len(Y))

    assert Z.shape[1]>=N_LOCAL

    err = np.linalg.norm(Y.T@Z)/max(
        np.linalg.norm(Y)*np.linalg.norm(Z),
        1e-12
    )

    assert err<1e-8

    return Z


# ==========================================
# 2. Component-specific Fisher directions
# ==========================================

def local_dictionary(R,q0):

    n,d = R.shape
    k = q0.shape[1]

    R = R-R.mean(0)

    nk = np.maximum(
        q0.sum(0),1e-12
    )

    mu = q0.T@R/nk[:,None]

    # Posterior competition.
    norm = np.sqrt(np.sum(q0*q0,axis=0))

    overlap = (
        q0.T@q0
        /np.maximum(
            norm[:,None]*norm[None,:],
            1e-12
        )
    )

    np.fill_diagonal(overlap,-np.inf)

    rivals = np.argsort(
        -overlap,axis=1,kind="stable"
    )[:,:N_LOCAL]

    # Precompute soft within-class scatter.
    scatters = []

    for c in range(k):

        D = R-mu[c]

        scatters.append(
            D.T@(q0[:,c,None]*D)
        )

    blocks = []

    for a in range(k):

        directions = []

        for b in rivals[a]:

            delta = mu[a]-mu[b]

            C = (
                scatters[a]+scatters[b]
            )/(nk[a]+nk[b])

            C = (C+C.T)/2

            ridge = RIDGE*max(
                np.trace(C)/d,1e-8
            )

            v = np.linalg.solve(
                C+ridge*np.eye(d),
                delta
            )

            score = R@v
            score -= score.mean()

            # Match E83's pooled within-class scale.
            means = q0.T@score/nk

            within = (
                np.sum(score**2)
                -np.sum(nk*means**2)
            )/n

            total = np.mean(score**2)

            scale = np.sqrt(
                max(within,0)
                +.05*total+1e-12
            )

            directions.append(score/scale)

        block = np.column_stack(directions)

        assert block.shape==(n,N_LOCAL)
        assert np.isfinite(block).all()

        blocks.append(block)

    return blocks,rivals


def append_local(y,blocks):

    Y = np.column_stack([y]+blocks)

    pools = [
        np.arange(
            32+k*N_LOCAL,
            32+(k+1)*N_LOCAL
        )
        for k in range(len(blocks))
    ]

    return Y,pools


# ==========================================
# 3. Matched candidate enumeration
# ==========================================

def candidates85(Y,q,W,mask,pools,delete_only):

    nk = q.sum(0)

    mu = (
        q.T@Y
        /np.maximum(nk[:,None],EPS)
    )

    for k in range(mask.shape[0]):

        active = np.flatnonzero(mask[k])

        for r in active:

            if delete_only:

                if len(active)>4:
                    yield (
                        "Delete",k,int(r),-1,0.
                    )

                continue

            for j in pools[k]:

                if not mask[k,j]:

                    yield (
                        "Swap",k,int(r),int(j),
                        float(mu[k,j])
                    )


# ==========================================
# 4. Exact conditional direction search
# ==========================================

def search85(
    seed,name,Y,q0,W0,mask0,z,
    pools,gate=False,delete_only=False
):

    n,k = q0.shape

    p0 = q0.argmax(1)

    floor = np.maximum(
        1,np.ceil(
            .25*np.bincount(p0,minlength=k)
        )
    ).astype(int)

    extra = Y.shape[1]-32

    W = np.pad(
        W0,((0,0),(0,extra))
    )

    initial_W = W.copy()

    mask = np.pad(
        mask0,((0,0),(0,extra))
    )

    L0 = np.log(np.maximum(q0,1e-300))
    L = L0.copy()
    q = q0.copy()

    snapshots = {}
    accepted = []
    evaluated = 0
    path_flips = 0

    def save(step):

        snapshots[step] = {
            "q":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "Operations":len(accepted),
            "Evaluated":evaluated,
            "PathFlips":path_flips
        }

    save(0)

    for step in range(1,ROUNDS+1):

        p = q.argmax(1)

        scorer = PartitionEvaluator(z,p,k)
        current = scorer.J

        other_label,other_score = (
            prepare_competitors(L)
        )

        # Cache delete-only counterfactuals.
        delete_cache = {}

        best = None

        count = 0
        eligible = 0
        gate_reject = 0
        positive = 0

        for move in candidates85(
            Y,q,W,mask,pools,delete_only
        ):

            count += 1
            evaluated += 1

            op,c,r,j,coef = move

            pred = trial_prediction(
                Y,L,W,move,
                other_label,other_score
            )

            flips = int(np.sum(pred!=p))

            if flips==0 or flips>RADIUS:
                continue

            value,_,feasible = (
                scorer.evaluate(pred,floor)
            )

            if not feasible:
                continue

            eligible += 1

            gain = value-current

            if gain<=1e-10:
                continue

            # Counterfactual with the same
            # old coordinate removed.
            key = (c,r)

            if key not in delete_cache:

                dmove = (
                    "Delete",c,r,-1,0.
                )

                pd_ = trial_prediction(
                    Y,L,W,dmove,
                    other_label,other_score
                )

                vd,_,fd = scorer.evaluate(
                    pd_,floor
                )

                delete_cache[key] = (
                    pd_,vd,fd
                )

            pd_,vd,fd = delete_cache[key]

            conditional = (
                value-vd if fd else np.nan
            )

            if gate and (
                not fd
                or conditional<=1e-10
            ):

                gate_reject += 1
                continue

            positive += 1

            if best is None or gain>best[0]:

                best = (
                    gain,move,pred,pd_,
                    flips,conditional
                )

        AUDIT85.append({
            "seed":seed,
            "method":name,
            "step":step,
            "Candidates":count,
            "Eligible":eligible,
            "GateReject":gate_reject,
            "Positive":positive
        })

        if best is None:

            print(
                name,step,"NoPositiveMove",
                flush=True
            )
            break

        gain,move,pred,pd_,flips,cond = best

        W,mask,L,q = apply_operation(
            Y,W,mask,L,move
        )

        assert np.array_equal(
            q.argmax(1),pred
        )

        actual = ExactKernel(z,pred,k).score()

        assert abs(
            actual-current-gain
        )<1e-8

        if gate:
            assert cond>0

        if not delete_only:
            assert np.all(mask.sum(1)==16)

        accepted.append({
            "step":step,
            "move":move,
            "pre":p.copy(),
            "delete":pd_.copy(),
            "swap":pred.copy(),
            "GainB":gain,
            "ConditionalB":cond
        })

        path_flips += flips

        print(
            name,step,
            "gain",round(gain,9),
            "conditional",round(cond,9),
            "flips",flips,
            flush=True
        )

        save(step)

    for step in range(ROUNDS+1):

        if step not in snapshots:
            save(step)

    direct = softmax(
        L0
        +Y@(W-initial_W).T
        -.5*(
            np.sum(W**2,axis=1)
            -np.sum(initial_W**2,axis=1)
        )[None,:],
        axis=1
    )

    assert np.max(
        np.abs(direct-q)
    )<1e-8

    return snapshots,accepted


# ==========================================
# 5. Six-seed experiment
# ==========================================

replay85 = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E85 SEED",seed,"=====",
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

        kb = state.get("kb")

        if kb is None:

            kb = kernel_statistics(
                make_features(
                    state["XB"],seed+1
                )["RNA"]
            )

        verify_kernel(kb,p0,seed)

        z = np.asarray(
            kb["z"],dtype=float
        )

        F = load_wide(
            "TripleReliable",seed,ids
        )

        # Same residual16 as E83.
        R16,_,_,_ = complement(y,F,q0)

        Rwide = wide_residual(y,F)

        old_pools = [
            np.arange(32)
            for _ in range(20)
        ]

        configs = [
            (
                "OldSwap",
                y,old_pools,
                False,False
            ),
            (
                "DeleteOnly",
                y,old_pools,
                False,True
            ),
            (
                "Global16",
                np.column_stack([y,R16]),
                [
                    np.arange(32,48)
                    for _ in range(20)
                ],
                True,False
            )
        ]

        for name,R in [
            ("Local16",R16),
            ("LocalWide",Rwide)
        ]:

            blocks,rivals = local_dictionary(
                R,q0
            )

            Y,pools = append_local(
                y,blocks
            )

            configs.append(
                (name,Y,pools,True,False)
            )

        rng = np.random.default_rng(
            seed+85000
        )

        for rep in range(SHUFFLES):

            perm = rng.permutation(len(y))

            R,_,_,_ = complement(
                y,R16[perm],q0
            )

            blocks,_ = local_dictionary(
                R,q0
            )

            Y,pools = append_local(
                y,blocks
            )

            configs.append((
                f"LocalShuffle_{rep}",
                Y,pools,True,False
            ))

        saved = {}

        # Search with B only.
        for name,Y,pools,gate,delete_only in configs:

            snapshots,moves = search85(
                seed,name,
                Y,q0,W0,mask0,z,
                pools,gate,delete_only
            )

            saved[name] = (
                snapshots,moves,Y
            )

            final = snapshots[ROUNDS]

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                embedding=Y,
                raw_posterior=final["q"],
                prediction=final["q"].argmax(1),
                W=final["W"],
                mask=final["mask"]
            )

        # C and pathology introduced only
        # after all search trajectories are fixed.

        kc = kernel_statistics(
            make_features(
                state["XC"],seed+2
            )["RNA"]
        )

        truth = read_labels(ids)

        base = pathology83(truth,p0)

        replay85.append(base["ARI"])

        B0 = kernel_score(p0,kb)
        C0 = kernel_score(p0,kc)

        for name,(snapshots,moves,Y) in saved.items():

            for step,s in snapshots.items():

                p = s["q"].argmax(1)

                W = s["W"]
                mask = s["mask"]

                metrics = pathology83(
                    truth,p
                )

                # Terminal attribution:
                # disable all newly added directions.

                if Y.shape[1]>32:

                    contribution = (
                        Y[:,32:]@W[:,32:].T
                        -.5*np.sum(
                            W[:,32:]**2,axis=1
                        )[None,:]
                    )

                    p_no_new = (
                        np.log(
                            np.maximum(s["q"],1e-300)
                        )
                        -contribution
                    ).argmax(1)

                    new_ari = (
                        metrics["ARI"]
                        -adjusted_rand_score(
                            truth,p_no_new
                        )
                    )

                    new_c = (
                        kernel_score(p,kc)
                        -kernel_score(p_no_new,kc)
                    )

                else:

                    new_ari = np.nan
                    new_c = np.nan

                ROWS85.append({
                    "seed":seed,
                    "method":name,
                    "step":step,
                    **metrics,
                    "DeltaARI":
                        metrics["ARI"]-base["ARI"],
                    "DeltaRareF1":
                        metrics["RareF1"]-base["RareF1"],
                    "DeltaB":
                        kernel_score(p,kb)-B0,
                    "DeltaC":
                        kernel_score(p,kc)-C0,
                    "TotalDim":mask.sum(),
                    "NewActive":mask[:,32:].sum(),
                    "NewGainARI":new_ari,
                    "NewGainC":new_c,
                    "Flips":np.sum(p!=p0),
                    "PathFlips":s["PathFlips"],
                    "Operations":s["Operations"],
                    "FullStep":s["Operations"]==step,
                    "Evaluated":s["Evaluated"],
                    "K":len(np.unique(p)),
                    **relation_audit(truth,p0,p)
                })

            for m in moves:

                ps_ = m["swap"]
                pd_ = m["delete"]

                MOVE85.append({
                    "seed":seed,
                    "method":name,
                    "step":m["step"],
                    "cluster":m["move"][1],
                    "removed":m["move"][2],
                    "added":m["move"][3],
                    "GainB":m["GainB"],
                    "ConditionalB":m["ConditionalB"],
                    "ConditionalC":
                        kernel_score(ps_,kc)
                        -kernel_score(pd_,kc),
                    "ConditionalARI":
                        adjusted_rand_score(truth,ps_)
                        -adjusted_rand_score(truth,pd_),
                    "ConditionalFlips":
                        np.sum(ps_!=pd_)
                })

        pd.DataFrame(ROWS85).to_csv(
            OUT/"trajectory.csv",index=False
        )

        pd.DataFrame(AUDIT85).to_csv(
            OUT/"search_audit.csv",index=False
        )

        pd.DataFrame(MOVE85).to_csv(
            OUT/"move_attribution.csv",index=False
        )


# ==========================================
# 6. Complete seed summaries
# ==========================================

assert abs(
    np.mean(replay85)-0.673146
)<2e-6

df = pd.DataFrame(ROWS85)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "MacroF1","RareF1","DeltaRareF1",
    "DeltaB","DeltaC",
    "NewGainARI","NewGainC",
    "TotalDim","NewActive",
    "Operations","Flips","PathFlips",
    "Evaluated","PairPrecision",
    "NetCorrectPairs"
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
ps["NewWin"] = ps.NewGainARI>1e-12

summary = ps.groupby(
    ["arm","step"]
).agg(
    Runs=("seed","nunique"),
    Wins=("Win","sum"),
    CWins=("CWin","sum"),
    NewWins=("NewWin","sum"),
    FullRuns=("FullStep","sum"),
    ARI_std=("ARI","std"),
    **{m:(m,"mean") for m in metrics},
    K=("K","min")
).reset_index()

assert (summary.Runs==6).all()
assert (summary.K==20).all()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E85 TERMINAL =====")

print(
    summary[summary.step==ROUNDS]
    .sort_values("ARI",ascending=False)
    .round(6).to_string(index=False)
)

print("\n===== E85 FRONTIER =====")

print(
    summary[[
        "arm","step","ARI","Wins",
        "RareF1","NewGainARI","NewGainC",
        "TotalDim","Operations","Flips"
    ]].round(6).to_string(index=False)
)


# ==========================================
# 7. Paired controls
# ==========================================

effects = []

for real,control in [
    ("OldSwap","DeleteOnly"),
    ("Local16","Global16"),
    ("Local16","LocalShuffle"),
    ("Local16","OldSwap"),
    ("LocalWide","Local16"),
    ("LocalWide","OldSwap")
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
        "ARI","RareF1","DeltaB","DeltaC",
        "NewGainARI","NewGainC","Flips"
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

print("\n===== E85 PAIRED EFFECTS =====")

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
        GainNewARI=("GainNewGainARI","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

moves = pd.DataFrame(MOVE85)

if len(moves):

    moves["arm"] = moves.method.str.replace(
        r"_\d+$","",regex=True
    )

    print("\n===== E85 CONDITIONAL INFORMATION =====")

    cols = [
        "GainB","ConditionalB",
        "ConditionalC","ConditionalARI",
        "ConditionalFlips"
    ]

    print(
        moves.groupby(["seed","arm"])[cols]
        .mean()
        .groupby("arm").mean()
        .round(8).to_string()
    )

print("\nFinished:",OUT)
