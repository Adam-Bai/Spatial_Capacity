from pathlib import Path

# ==========================================
# 1. Reuse E57 without running its main loop
# ==========================================

src = Path(
    "scripts/E57_joint_support.py"
)

code = src.read_text()

marker = "\nrecords = []\n"

assert code.count(marker)==1

prefix = code.split(marker,1)[0]

prefix = prefix.replace(
    "results/E57_joint_support",
    "results/E58_uniform_origin"
)

exec(
    compile(prefix,str(src),"exec"),
    globals()
)

# ==========================================
# 2. Stricter effective-capacity matching
# ==========================================

INITIAL_TOL = .10
FINAL_TOL = .10

assert AVG == 8
assert BUDGET == 160

# Same experimental budget for every arm.

ROUNDS = 4
POOL = 64
REFITS = 8

# ==========================================
# 3. Freeze Hybrid alignment
# ==========================================

original_fuse = fuse

ORDER = None

def fuse(anchor,q):

    assert ORDER is not None

    return fixed_fuse(
        anchor,q,ORDER
    )

# All imported scoring and search functions
# now use this fixed alignment.

# ==========================================
# 4. Cross-component transfer-only control
# ==========================================

original_make_pool = make_pool

CROSS_ONLY = False

def make_pool(
    state,root,mass,gain,
    within_only,rng,seen
):

    if not CROSS_ONLY:

        return original_make_pool(
            state,root,mass,gain,
            within_only,rng,seen
        )

    candidates = swap_candidates(
        state,mass,root,gain,False
    )

    candidates = candidates[
        ~candidates.within
    ]

    return sample_group(
        candidates,POOL,rng,
        state,seen
    )

# ==========================================
# 5. Experiment configuration
# ==========================================

ARMS = [

    ("WithinKernel","WithinKernel",False),

    ("TransferKernel","JointKernel",True),

    ("JointKernel","JointKernel",False),

    ("JointRandom","JointRandom",False)

]

records = []
traces = []
candidate_records = []
root_audit = []

# ==========================================
# 6. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(
            X,seed
        )

        FA = make_features(XA,seed)
        FB = make_features(XB,seed+1)

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)
        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        mass = q0.mean(axis=0)

        kernelB = kernel_statistics(
            FB["RNA"]
        )

        # ------------------------------
        # A. Identical uniform starting point
        # ------------------------------

        uniform = stable_fit(
            y,q0,
            dims=np.full(K,AVG)
        )

        root = fit_support(
            y,
            uniform["q"],
            uniform["mask"]
        )

        ORDER = fixed_mapping(
            qh,root["q"]
        )

        assert np.all(
            dimensions(root)==AVG
        )

        assert abs(
            spot_cost(root)-AVG
        )<1e-8

        raw,hr = predictions(root,qh)

        root_ok = feasible(
            root,qh,mass,root
        )

        root_audit.append({

            "seed":seed,

            "valid":root_ok,

            "RawK":len(np.unique(raw)),

            "HRK":len(np.unique(hr)),

            "residual":root["residual"]

        })

        selected = {
            "UniformStart":root
        }

        audits = []

        print(
            "\nROOT",seed,
            "Valid",root_ok,
            "RawK",len(np.unique(raw)),
            "HRK",len(np.unique(hr)),
            "Cost",spot_cost(root),
            flush=True
        )

        # Do not silently drop failed roots.

        if root_ok:

            for name,method,cross in ARMS:

                CROSS_ONLY = cross

                state,trace,audit = search(

                    method,

                    y,qh,mass,

                    root,

                    kernelB,

                    seed
                )

                selected[name] = state

                for row in trace:

                    row["method"] = name

                    traces.append(row)

                for row in audit:

                    row["method"] = name

                    audits.append(row)

                print(
                    "FINISHED SEARCH",
                    seed,name,

                    "SpotDim",
                    spot_cost(state),

                    "DimL1",
                    np.abs(
                        dimensions(state)-AVG
                    ).sum(),

                    flush=True
                )

            CROSS_ONLY = False

            # Same-support budget assertions.

            assert np.all(
                dimensions(
                    selected["WithinKernel"]
                )==AVG
            )

            for name,state in selected.items():

                assert dimensions(
                    state
                ).sum()==BUDGET

                assert abs(
                    spot_cost(state)-AVG
                )<=FINAL_TOL+1e-10

                assert complete(state,qh)

        # ------------------------------
        # B. Freeze all selections
        # ------------------------------

        FC = make_features(
            XC,seed+2
        )

        kernelC = kernel_statistics(
            FC["RNA"]
        )

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()
        assert len(np.unique(labels))==K

        split = (
            "Development"
            if seed in OLD_SEEDS
            else "E57New"
        )

        # ------------------------------
        # C. Retrospective candidate audit
        # ------------------------------

        for row in audits:

            pred = row.pop("prediction")
            raw = row.pop("raw_prediction")

            row["ARI"] = adjusted_rand_score(
                labels,pred
            )

            row["RawARI"] = adjusted_rand_score(
                labels,raw
            )

            row["C_Kernel"] = kernel_score(
                pred,kernelC
            )

            row["split"] = split

            candidate_records.append(row)

        # ------------------------------
        # D. Evaluate both fusion methods
        # ------------------------------

        for name,state in selected.items():

            raw,hr = predictions(
                state,qh
            )

            # Diagnostic only:
            # allow Hungarian remapping again.

            adaptive = original_fuse(
                qh,state["q"]
            ).argmax(axis=1)

            d = dimensions(state)

            row = {

                "seed":seed,

                "split":split,

                "method":name,

                # Primary: fixed fusion alignment.

                "ARI":adjusted_rand_score(
                    labels,hr
                ),

                "RawARI":adjusted_rand_score(
                    labels,raw
                ),

                "AdaptiveAlignARI":
                    adjusted_rand_score(
                        labels,adaptive
                    ),

                "NMI":
                    normalized_mutual_info_score(
                        labels,hr
                    ),

                "HRK":len(np.unique(hr)),

                "RawK":len(np.unique(raw)),

                "AdaptiveK":
                    len(np.unique(adaptive)),

                "min_size":
                    np.bincount(
                        hr,minlength=K
                    ).min(),

                "raw_min_size":
                    np.bincount(
                        raw,minlength=K
                    ).min(),

                "spot_dim":spot_cost(state),

                "total_dim":d.sum(),

                "dim_std":d.std(),

                "dimension_L1":
                    np.abs(d-AVG).sum(),

                "changed_coordinates":
                    np.logical_xor(
                        state["mask"],
                        root["mask"]
                    ).sum(),

                "B_Kernel":
                    kernel_score(hr,kernelB),

                "C_Kernel":
                    kernel_score(hr,kernelC),

                "LL":state["ll"],

                "converged":
                    state["converged"],

                "residual":
                    state["residual"]
            }

            records.append(row)

            np.savez_compressed(

                OUT/f"{name}_{seed}.npz",

                barcode=ids,

                posterior=fuse(
                    qh,state["q"]
                ),

                raw_posterior=state["q"],

                prediction=hr,

                adaptive_prediction=adaptive,

                dimensions=d,

                mask=state["mask"],

                W=state["W"],

                fixed_alignment=ORDER
            )

            print(

                "FINAL",seed,name,

                "ARI",round(row["ARI"],6),

                "RawARI",
                round(row["RawARI"],6),

                "AdaptiveARI",
                round(row["AdaptiveAlignARI"],6),

                "K",row["HRK"],

                "RawK",row["RawK"],

                "SpotDim",
                round(row["spot_dim"],5),

                "DimL1",
                row["dimension_L1"],

                flush=True
            )

        for filename,rows in [

            ("metrics.csv",records),

            ("search_trace.csv",traces),

            ("candidates.csv",candidate_records),

            ("root_audit.csv",root_audit)

        ]:

            pd.DataFrame(rows).to_csv(
                OUT/filename,index=False
            )

# ==========================================
# 7. Final results
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["split","method"]
).agg(

    runs=("seed","size"),

    ARI=("ARI","mean"),

    ARI_std=("ARI","std"),

    RawARI=("RawARI","mean"),

    AdaptiveARI=(
        "AdaptiveAlignARI","mean"
    ),

    NMI=("NMI","mean"),

    HRK=("HRK","min"),

    RawK=("RawK","min"),

    min_size=("min_size","min"),

    SpotDim=("spot_dim","mean"),

    DimStd=("dim_std","mean"),

    DimL1=("dimension_L1","mean"),

    Changed=("changed_coordinates","mean"),

    B_Kernel=("B_Kernel","mean"),

    C_Kernel=("C_Kernel","mean"),

    LL=("LL","mean")

).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E58 UNIFORM ORIGIN =====")

print(
    summary.round(6)
    .to_string(index=False)
)

# ==========================================
# 8. Paired effects
# ==========================================

methods = [
    "UniformStart",
    "WithinKernel",
    "TransferKernel",
    "JointKernel",
    "JointRandom"
]

for metric in [
    "ARI",
    "RawARI",
    "B_Kernel",
    "C_Kernel"
]:

    p = df.pivot(
        index=["split","seed"],
        columns="method",
        values=metric
    ).reindex(columns=methods)

    p["SupportGain"] = (
        p.WithinKernel-p.UniformStart
    )

    p["TransferGain"] = (
        p.TransferKernel-p.UniformStart
    )

    p["JointGain"] = (
        p.JointKernel-p.UniformStart
    )

    p["MarginalDimensionGain"] = (
        p.JointKernel-p.WithinKernel
    )

    p["KernelVsRandom"] = (
        p.JointKernel-p.JointRandom
    )

    p.to_csv(
        OUT/f"paired_{metric}.csv"
    )

    print(
        "\n===== E58 PAIRED",
        metric,"====="
    )

    print(
        p.round(6).to_string()
    )

    print("\nMEAN PAIRED")

    print(
        p.dropna(subset=methods)
        .groupby(level="split")
        .mean().round(6).to_string()
    )

# ==========================================
# 9. Accepted transfer audit
# ==========================================

trace = pd.DataFrame(traces)

if len(trace):

    print("\n===== E58 ACCEPTED MOVES =====")

    print(
        trace.groupby("method").agg(

            screened=("screened","sum"),

            refitted=("refitted","sum"),

            accepted=("accepted","sum"),

            cross_transfers=(
                "cross_transfer","sum"
            ),

            kernel_gain=("kernel_gain","mean")

        ).round(6).to_string()
    )

print("\n===== E58 ROOT FEASIBILITY =====")

print(
    pd.DataFrame(root_audit)
    .to_string(index=False)
)

print("\nFinished:",OUT)

