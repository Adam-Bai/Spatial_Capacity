from pathlib import Path

# ==========================================
# 1. Reuse verified E78 molecular interfaces
# ==========================================

src79 = Path("scripts/E78_molecular_relation.py")

marker79 = "\nwith threadpool_limits(limits=4):\n"

source79 = src79.read_text()

assert source79.count(marker79) == 1

prefix79 = source79.split(marker79)[0]

prefix79 = prefix79.replace(
    "results/E78_molecular_relation",
    "results/E79_open_support"
).replace(
    "results/E78_molecular_support",
    "results/E79_molecular_support"
).replace(
    "results/E78_spatial_support",
    "results/E79_spatial_support"
)

exec(
    compile(prefix79, str(src79), "exec"),
    globals()
)

from scipy.special import softmax, logsumexp
from scipy.optimize import minimize

MAX_STEPS = 12

CHECKPOINTS = [0, 4, 8, 12]

SCREEN = 24

MIN_DIM = 4

SHUFFLES = 3

ROWS79 = []


# ==========================================
# 2. Recover historical A feature space
# ==========================================

def recover_training_state(seed):

    loops = [
        node
        for node in main_blocks[0].body
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "seed"
    ]

    assert len(loops) == 1, (
        "Cannot locate historical seed loop"
    )

    loop = loops[0]

    cut = None

    for idx, node in enumerate(loop.body):

        if isinstance(node, ast.Assign):

            targets = node.targets

        elif isinstance(node, ast.AnnAssign):

            targets = [node.target]

        else:

            continue

        if any(
            isinstance(t, ast.Name)
            and t.id == "y"
            for t in targets
        ):

            cut = idx + 1
            break

    assert cut is not None, (
        "Cannot locate original whitening step"
    )

    state = dict(mol)

    state["seed"] = seed

    block = ast.Module(
        body=loop.body[:cut],
        type_ignores=[]
    )

    ast.fix_missing_locations(block)

    exec(
        compile(block, str(src), "exec"),
        state
    )

    for key in ["y", "XB", "XC"]:

        assert key in state, (
            "Missing historical variable",
            key
        )

    return state


# ==========================================
# 3. Load and verify exact historical model
# ==========================================

def load_capacity_model(seed, y):

    ids, q0, h0 = load_model(seed)

    path = E67 / f"Within16_{seed}.npz"

    with np.load(
        path, allow_pickle=False
    ) as f:

        W0 = np.asarray(
            f["W"], dtype=float
        )

        mask0 = np.asarray(
            f["mask"], dtype=bool
        )

    n, k = q0.shape
    d = y.shape[1]

    if W0.shape == (d,k):

        W0 = W0.T

    if mask0.shape == (d,k):

        mask0 = mask0.T

    assert W0.shape == (k,d)
    assert mask0.shape == (k,d)

    assert mask0.sum() == 320

    assert np.all(
        mask0.sum(axis=1) == 16
    )

    assert np.max(
        np.abs(W0[~mask0])
    ) < 1e-7

    W0 = np.where(mask0, W0, 0.0)

    linear = y @ W0.T

    prior = q0.mean(axis=0)

    bias0 = (
        np.log(np.maximum(prior, EPS))
        - 0.5*np.sum(W0**2, axis=1)
    )

    def loss_grad(bias):

        L = linear + bias[None,:]

        loss = np.mean(
            logsumexp(L,axis=1)
            - np.sum(q0*L,axis=1)
        )

        grad = (
            softmax(L,axis=1)-q0
        ).mean(axis=0)

        return loss, grad

    replay = softmax(
        linear+bias0[None,:],
        axis=1
    )

    err = np.max(
        np.abs(replay-q0)
    )

    if err > 2e-5:

        opt = minimize(
            loss_grad,
            bias0,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter":3000,
                "ftol":1e-15,
                "gtol":1e-12
            }
        )

        replay = softmax(
            linear+opt.x[None,:],
            axis=1
        )

        err = np.max(
            np.abs(replay-q0)
        )

    print(
        "Historical mean replay error:",
        err
    )

    assert err < 2e-5, (
        "Saved W does not reproduce "
        "historical raw posterior",
        err
    )

    return ids, q0, W0, mask0


# ==========================================
# 4. Fast exact hard-partition kernel score
# ==========================================

class FastPartitionScore:

    def __init__(self, z, p0, k):

        self.z = np.asarray(
            z,dtype=float
        )

        self.k = k

        self.ref = ExactKernel(
            self.z,p0,k
        )

        self.diag_sum = (
            self.ref.diag.sum()
        )

    def score(self, p):

        sizes = np.bincount(
            p,minlength=self.k
        ).astype(float)

        cluster_sum = (
            np.eye(self.k)[p].T @ self.z
        )

        A = np.sum(
            sizes*(sizes-1)
        )/2

        C = (
            np.sum(cluster_sum**2)
            - self.diag_sum
        )/2

        return float(
            self.ref.score(A,C)
        )


# ==========================================
# 5. Screen support operations
# ==========================================

def top_indices(values, count):

    flat = values.ravel()

    idx = np.argsort(
        -flat,kind="stable"
    )

    return [
        np.unravel_index(i,values.shape)
        for i in idx[:count]
        if np.isfinite(flat[i])
    ]


def propose(y,q,W,mask,ops):

    nk = q.sum(axis=0)

    mu = (
        q.T @ y
    )/np.maximum(nk[:,None],EPS)

    # Expected complete-data mean gain.
    add = (
        0.5*nk[:,None]*mu**2
    )

    # Expected loss from removing a
    # currently active coefficient.
    loss = nk[:,None]*(
        mu*W-0.5*W**2
    )

    dims = mask.sum(axis=1)

    limit = SCREEN//len(ops)

    candidates = []

    if "Add" in ops:

        values = add.copy()

        values[mask] = -np.inf

        for k,j in top_indices(values,limit):

            candidates.append((
                "Add",k,-1,j,mu[k,j]
            ))

    if "Delete" in ops:

        values = -loss.copy()

        values[~mask] = -np.inf

        values[dims<=MIN_DIM] = -np.inf

        for k,r in top_indices(values,limit):

            candidates.append((
                "Delete",k,r,-1,0.0
            ))

    if "Swap" in ops:

        # Each entry represents:
        # remove r and add j within cluster k.

        values = (
            add[:,None,:]
            - loss[:,:,None]
        )

        valid = (
            mask[:,:,None]
            & (~mask[:,None,:])
        )

        values[~valid] = -np.inf

        for k,r,j in top_indices(values,limit):

            candidates.append((
                "Swap",k,r,j,mu[k,j]
            ))

    return candidates


# ==========================================
# 6. Exact posterior support intervention
# ==========================================

def apply_operation(y,W,mask,L,move):

    op,k,r,j,coef = move

    W1 = W.copy()

    mask1 = mask.copy()

    if r >= 0:

        assert mask1[k,r]

        W1[k,r] = 0.0
        mask1[k,r] = False

    if j >= 0:

        assert not mask1[k,j]

        W1[k,j] = coef
        mask1[k,j] = True

    delta = (
        y @ (W1[k]-W[k])
        - 0.5*(
            np.sum(W1[k]**2)
            - np.sum(W[k]**2)
        )
    )

    L1 = L.copy()

    L1[:,k] += delta

    q1 = softmax(L1,axis=1)

    return W1,mask1,L1,q1


# ==========================================
# 7. Open support optimization
# ==========================================

def optimize_support(
    y,q0,W0,mask0,
    z,G,ops,alpha,beta
):

    n,k = q0.shape

    ar = np.arange(n)

    p0 = q0.argmax(axis=1)

    floor = np.maximum(
        1,np.ceil(
            .25*np.bincount(
                p0,minlength=k
            )
        )
    ).astype(int)

    scorer = FastPartitionScore(
        z,p0,k
    )

    L0 = np.log(
        np.maximum(q0,1e-300)
    )

    L = L0.copy()
    q = q0.copy()

    W = W0.copy()
    mask = mask0.copy()

    def objective(p):

        return (
            n*scorer.score(p)
            + alpha*q0[ar,p].sum()
            + beta*graph_energy(G,p)
        )

    J = objective(p0)

    J0 = J

    moves = []

    evaluated = 0

    snapshots = {}

    def save(step):

        snapshots[step] = {
            "q":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "moves":list(moves),
            "objective":J-J0,
            "evaluated":evaluated
        }

    save(0)

    reason = "OperationCap"

    for step in range(1,MAX_STEPS+1):

        candidates = propose(
            y,q,W,mask,ops
        )

        best = None

        for move in candidates:

            W1,m1,L1,q1 = apply_operation(
                y,W,mask,L,move
            )

            evaluated += 1

            p1 = q1.argmax(axis=1)

            size = np.bincount(
                p1,minlength=k
            )

            if np.any(size<floor):

                continue

            value = objective(p1)

            if best is None or value>best[0]:

                best = (
                    value,move,W1,m1,L1,q1
                )

        if best is None or best[0]<=J+1e-10:

            reason = "NoPositiveOperation"
            break

        J,move,W,mask,L,q = best

        moves.append(move)

        if step in CHECKPOINTS:

            save(step)

    # Direct reconstruction from original model.
    direct = softmax(
        L0
        + y @ (W-W0).T
        - 0.5*(
            np.sum(W**2,axis=1)
            - np.sum(W0**2,axis=1)
        )[None,:],
        axis=1
    )

    assert np.max(
        np.abs(direct-q)
    ) < 1e-8

    assert np.all(
        mask.sum(axis=1)>=MIN_DIM
    )

    for step in CHECKPOINTS:

        if step not in snapshots:
            save(step)

    return snapshots,reason


# ==========================================
# 8. Six-seed experiment
# ==========================================

REPLAY79 = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E79 SEED",seed,"=====",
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

        assert y.shape[0] == len(ids)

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

        xy = spatial_coordinates(
            META,ids
        )

        G,_,_ = build_graph(xy)

        ALL = ("Add","Delete","Swap")

        configs = [
            (
                "AddJoint",
                z,("Add",),1.,.5
            ),
            (
                "DeleteJoint",
                z,("Delete",),1.,.5
            ),
            (
                "SwapJoint",
                z,("Swap",),1.,.5
            ),
            (
                "FreeBOnly",
                z,ALL,0.,0.
            ),
            (
                "FreeAnchor",
                z,ALL,1.,0.
            ),
            (
                "FreeJoint",
                z,ALL,1.,.5
            )
        ]

        rng = np.random.default_rng(
            seed+79000
        )

        for rep in range(SHUFFLES):

            perm = rng.permutation(len(z))

            configs.append((
                f"FreeShuffle_{rep}",
                z[perm],ALL,1.,.5
            ))

        results = {}

        # ----------------------------------
        # Search using A and B only.
        # ----------------------------------

        for name,zz,ops,alpha,beta in configs:

            snapshots,reason = optimize_support(
                y,q0,W0,mask0,
                zz,G,ops,alpha,beta
            )

            results[name] = (
                snapshots,reason
            )

            last = snapshots[MAX_STEPS]

            print(
                name,
                "Operations:",len(last["moves"]),
                "Capacity:",last["mask"].sum(),
                "Stop:",reason,
                flush=True
            )

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                raw_posterior=last["q"],
                prediction=last["q"].argmax(1),
                W=last["W"],
                mask=last["mask"],
                dimensions=last["mask"].sum(1)
            )

        # ----------------------------------
        # Introduce C and pathology only
        # after fixing every search trajectory.
        # ----------------------------------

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

        REPLAY79.append(root_ari)

        B0 = kernel_score(p0,kb)
        C0 = kernel_score(p0,kc)

        for name,(snapshots,reason) in results.items():

            for step,s in snapshots.items():

                q = s["q"]
                mask = s["mask"]

                p = q.argmax(axis=1)

                ari = adjusted_rand_score(
                    truth,p
                )

                B = kernel_score(p,kb)
                C = kernel_score(p,kc)

                dims = mask.sum(axis=1)

                moves = s["moves"]

                ROWS79.append({
                    "seed":seed,
                    "method":name,
                    "step":step,
                    "Operations":len(moves),
                    "FullStep":len(moves)==step,
                    "ARI":ari,
                    "DeltaARI":ari-root_ari,
                    "NMI":
                        normalized_mutual_info_score(
                            truth,p
                        ),
                    "B":B,
                    "C":C,
                    "DeltaB":B-B0,
                    "DeltaC":C-C0,
                    "TotalDim":mask.sum(),
                    "SpotDim":np.mean(q@dims),
                    "MinDim":dims.min(),
                    "MaxDim":dims.max(),
                    "DimStd":dims.std(),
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
                    "ObjectiveGain":s["objective"],
                    "Evaluated":s["evaluated"],
                    "Stop":reason,
                    "K":len(np.unique(p)),
                    **relation_audit(truth,p0,p)
                })

        pd.DataFrame(ROWS79).to_csv(
            OUT/"trajectory.csv",
            index=False
        )


# ==========================================
# 9. Historical replay
# ==========================================

assert abs(
    np.mean(REPLAY79)-0.673146
) < 2e-6

print(
    "\nHistorical baseline:",
    np.mean(REPLAY79)
)


# ==========================================
# 10. Complete paired analysis
# ==========================================

df = pd.DataFrame(ROWS79)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "B","C","DeltaB","DeltaC",
    "TotalDim","SpotDim","DimStd",
    "MinDim","MaxDim",
    "Adds","Deletes","Swaps",
    "Operations","Flips",
    "Evaluated",
    "PairPrecision","NetCorrectPairs"
]

per_seed = df.groupby(
    ["seed","arm","step"]
).agg(
    **{m:(m,"mean") for m in metrics},
    FullStep=("FullStep","all"),
    K=("K","min")
).reset_index()

per_seed["Win"] = (
    per_seed.DeltaARI>1e-12
)

per_seed["CWin"] = (
    per_seed.DeltaC>1e-12
)

summary = per_seed.groupby(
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

print("\n===== E79 TERMINAL CAPACITY =====")

print(
    summary[summary.step==MAX_STEPS]
    .sort_values("ARI",ascending=False)
    .round(6).to_string(index=False)
)

print("\n===== E79 CAPACITY FRONTIER =====")

print(
    summary[
        [
            "arm","step","Runs","FullRuns",
            "ARI","DeltaARI","TotalDim",
            "SpotDim","DimStd",
            "Adds","Deletes","Swaps",
            "DeltaB","DeltaC"
        ]
    ].round(6).to_string(index=False)
)

effects = []

for real,control in [
    ("FreeJoint","AddJoint"),
    ("FreeJoint","SwapJoint"),
    ("FreeJoint","DeleteJoint"),
    ("FreeJoint","FreeShuffle"),
    ("FreeJoint","FreeAnchor"),
    ("FreeAnchor","FreeBOnly")
]:

    a = per_seed[per_seed.arm==real]
    b = per_seed[per_seed.arm==control]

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

    pair["GainC"] = (
        pair.C_real-pair.C_control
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
    OUT/"paired_effects.csv",index=False
)

print("\n===== E79 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control","step"
    ]).agg(
        Runs=("seed","nunique"),
        FullPairs=("BothFull","sum"),
        GainARI=("GainARI","mean"),
        GainC=("GainC","mean"),
        GainDim=("GainDim","mean"),
        Wins=("Win","sum")
    ).round(6).to_string()
)

print("\n===== E79 STOP REASONS =====")

print(
    df[df.step==MAX_STEPS]
    .groupby(["method","Stop"])
    .size().to_string()
)

print("\nFinished:",OUT)
