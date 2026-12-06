from pathlib import Path
import ast
import argparse
import os
import sys
import json
import time
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

E86_SEEDS = [42,123,314,1618,2026,2718]

E86_SOURCE = Path("scripts/E67_free_capacity.py")

E86_SEARCH = Path(
    "scripts/E80_exact_support.py"
)

E86_MODES = [
    "full","split","aonly","rnaonly"
]

E86_ARMS = [
    "Uniform8",
    "Full32",
    "Within8",
    "Within16",
    "Within24",
    "BudgetJoint",
    "FreeAdaptive",
    "FreeAdd",
    "FreeAddSwap"
]

E86_K = 20
E86_ROUNDS = 4
E86_RADIUS = 10
E86_SHUFFLES = 3

E86_EPS = 1e-10


# ==================================================
# 1. Fresh training from the original E67 source
# ==================================================

def e86_find_assignment(body,name):

    found = [
        (i,node)
        for i,node in enumerate(body)
        if isinstance(node,ast.Assign)
        and any(
            isinstance(t,ast.Name)
            and t.id==name
            for t in node.targets
        )
    ]

    assert found, f"Missing assignment: {name}"

    return found[0]


def e86_split_assignment(node):

    if not isinstance(node,ast.Assign):
        return False

    for target in node.targets:

        if isinstance(target,(ast.Tuple,ast.List)):

            names = [
                v.id for v in target.elts
                if isinstance(v,ast.Name)
            ]

            if names==["XA","XB","XC"]:
                return True

    return False


def e86_capture_initial(
    fit_dir,seed,y,FA,kb,kernel_statistics
):

    A_kernel = kernel_statistics(
        FA["RNA"]
    )

    np.savez_compressed(
        fit_dir/f"features_{seed}.npz",
        y=np.asarray(y),
        rna=np.asarray(FA["RNA"]),
        multi=np.asarray(FA["Multi"]),
        A_z=np.asarray(A_kernel["z"]),
        Select_z=np.asarray(kb["z"])
    )


def e86_capture_audit(
    fit_dir,mode,seed,
    XB,XC,make_features,kernel_statistics,
    start_time
):

    B_z = kernel_statistics(
        make_features(XB,seed+1)["RNA"]
    )["z"]

    if mode=="full":

        C_z = np.empty((0,0))

    else:

        C_z = kernel_statistics(
            make_features(XC,seed+2)["RNA"]
        )["z"]

    np.savez_compressed(
        fit_dir/f"audit_{seed}.npz",
        B_z=B_z,
        C_z=C_z,
        SharedFitSeconds=(
            time.perf_counter()-start_time
        )
    )



# E86: remove historical replay checks only.
def e86_remove_historical_replay(tree):

    def loads(node):
        return {
            x.id for x in ast.walk(node)
            if isinstance(x, ast.Name)
            and isinstance(x.ctx, ast.Load)
        }

    def stores(node):
        return {
            x.id for x in ast.walk(node)
            if isinstance(x, ast.Name)
            and isinstance(x.ctx, ast.Store)
        }

    def print_stmt(node):
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "print"
        )

    matches = []

    for parent in ast.walk(tree):

        for field, body in ast.iter_fields(parent):

            if not isinstance(body, list):
                continue

            for idx, node in enumerate(body):

                if not isinstance(node, ast.With):
                    continue

                context = " ".join(
                    ast.unparse(item.context_expr)
                    for item in node.items
                )

                if (
                    "E65" in context
                    and "CrossUniform" in context
                    and "np.load" in context
                ):
                    matches.append((body, idx, node))

    assert len(matches) == 1, (
        "Expected one E65 replay block",
        len(matches)
    )

    body, idx, node = matches[0]

    print("\n===== HISTORICAL REPLAY BLOCK =====")
    print(ast.unparse(node))

    # Historical replay may contain local assignments,
    # assertions and diagnostic prints only.
    for stmt in node.body:

        if isinstance(stmt, ast.Assert):
            continue

        if print_stmt(stmt):
            continue

        if isinstance(stmt, ast.Assign):

            assert all(
                isinstance(t, ast.Name)
                for t in stmt.targets
            ), ast.unparse(stmt)

            continue

        raise RuntimeError(
            "Replay block contains unsupported logic: "
            + ast.unparse(stmt)
        )

    tainted = stores(node)

    print("Historical variables:", sorted(tainted))

    remove = {idx}

    # Check subsequent uses of historical variables.
    # Do not remove any model-fitting computation.
    for j in range(idx + 1, len(body)):

        stmt = body[j]
        used = loads(stmt) & tainted

        if not used:
            continue

        if isinstance(stmt, ast.Assert) or print_stmt(stmt):

            print(
                "Removing replay diagnostic:",
                ast.unparse(stmt)
            )

            remove.add(j)
            continue

        raise RuntimeError(
            "Historical variable may affect fitting. "
            "Manual inspection required. "
            f"Variables={sorted(used)}; "
            f"Statement={ast.unparse(stmt)}"
        )

    # Remove only verified replay statements.
    for j in sorted(remove, reverse=True):
        del body[j]

    ast.fix_missing_locations(tree)

    print("E65 historical replay checks removed.")
    print("Historical artifact read guard remains enabled.")

    return tree


def e86_worker(mode,run_dir):

    fit_dir = (
        run_dir/mode/"fresh_fit"
    ).resolve()

    fit_dir.mkdir(
        parents=True,exist_ok=True
    )

    # Prevent silent loading of historical learned
    # artifacts during fresh fitting.
    # Original source and raw data remain readable.

    results_root = Path("results").resolve()
    allowed_root = run_dir.resolve()

    def guard(event,args):

        if event!="open":
            return

        name,access,_ = args

        if not isinstance(
            name,(str,bytes,os.PathLike)
        ):
            return

        if isinstance(name,bytes):
            name = os.fsdecode(name)

        if not isinstance(access,str):
            return

        if "r" not in access:
            return

        p = Path(name).resolve()

        if (
            p.is_relative_to(results_root)
            and not p.is_relative_to(allowed_root)
            and p.suffix.lower() in {
                ".npz",".npy",".pt",".pth",
                ".pkl",".joblib",".ckpt"
            }
        ):

            raise RuntimeError(
                f"Historical artifact read blocked: {p}"
            )

    sys.addaudithook(guard)

    source = E86_SOURCE.read_text()

    source = source.replace(
        "results/E67_free_capacity",
        str(fit_dir/"bootstrap")
    )

    tree = ast.parse(source)
    tree = e86_remove_historical_replay(tree)

    matches = []

    for top_index,top in enumerate(tree.body):

        for node in ast.walk(top):

            if not isinstance(node,ast.For):
                continue

            if not (
                isinstance(node.target,ast.Name)
                and node.target.id=="seed"
            ):
                continue

            splits = [
                i for i,v in enumerate(node.body)
                if e86_split_assignment(v)
            ]

            if splits:
                matches.append(
                    (top_index,node,splits[0])
                )

    assert len(matches)==1, (
        "Cannot uniquely identify E67 main loop",
        len(matches)
    )

    top_index,loop,split_index = matches[0]

    # Exactly the same six seeds in every protocol.

    loop.iter = ast.parse(
        repr(E86_SEEDS),mode="eval"
    ).body

    original_split = loop.body[split_index]

    # Modify the original split only where required.

    if mode=="full":

        replacement = ast.parse(
            "XA,XB,XC = X.copy(),X.copy(),X.copy()"
        ).body

    elif mode=="aonly":

        replacement = [
            original_split,
            *ast.parse(
                "E86_XB_HELDOUT = XB.copy()\n"
                "XB = XA.copy()"
            ).body
        ]

    else:

        replacement = [original_split]

    loop.body[
        split_index:split_index+1
    ] = replacement

    loop.body.insert(
        0,
        ast.parse(
            "E86_T0 = __import__('time').perf_counter()"
        ).body[0]
    )

    # No spatial multiscale input to the capacity model.

    if mode=="rnaonly":

        fa_index,_ = e86_find_assignment(
            loop.body,"FA"
        )

        loop.body.insert(
            fa_index+1,
            ast.parse(
                'FA["Multi"] = FA["RNA"].copy()'
            ).body[0]
        )

    # Capture the actual freshly fitted feature space.
    # Do not reconstruct it from a historical posterior.

    y_index,_ = e86_find_assignment(
        loop.body,"y"
    )

    loop.body.insert(
        y_index+1,
        ast.parse(
            "E86_capture_initial("
            "E86_FIT_DIR,seed,y,FA,kb,"
            "kernel_statistics)"
        ).body[0]
    )

    # Capture the real held-out B for the A-only arm.

    b_name = (
        "E86_XB_HELDOUT"
        if mode=="aonly"
        else "XB"
    )

    audit_call = (
        "E86_capture_audit("
        "E86_FIT_DIR,E86_MODE,seed,"
        f"{b_name},XC,"
        "make_features,kernel_statistics,E86_T0)"
    )

    loop.body.extend(
        ast.parse(audit_call).body
    )

    # Direct all freshly fitted E67 models into this run.

    tree.body.insert(
        top_index,
        ast.parse(
            "OUT = E86_FIT_DIR\n"
            "OUT.mkdir(parents=True,exist_ok=True)"
        ).body[0]
    )

    ast.fix_missing_locations(tree)

    namespace = {
        "__name__":"__main__",
        "__file__":str(E86_SOURCE),
        "E86_FIT_DIR":fit_dir,
        "E86_MODE":mode,
        "E86_capture_initial":
            e86_capture_initial,
        "E86_capture_audit":
            e86_capture_audit
    }

    old_argv = sys.argv
    sys.argv = [str(E86_SOURCE)]

    try:

        exec(
            compile(
                tree,
                str(E86_SOURCE),
                "exec"
            ),
            namespace
        )

    finally:

        sys.argv = old_argv

    # Verify that every root model is new and complete.

    for seed in E86_SEEDS:

        for name in [
            f"Within16_{seed}.npz",
            f"features_{seed}.npz",
            f"audit_{seed}.npz"
        ]:

            assert (fit_dir/name).is_file(), name

    (fit_dir/"completed.json").write_text(
        json.dumps({
            "mode":mode,
            "seeds":E86_SEEDS,
            "source":str(E86_SOURCE),
            "fresh_fit":True
        },indent=2)
    )

    print(
        "\nFresh fitting completed:",
        fit_dir,
        flush=True
    )


# ==================================================
# 2. Load verified E80 mathematical interfaces
# ==================================================

def e86_load_search_interfaces():

    source = E86_SEARCH.read_text()

    marker = (
        "\nwith threadpool_limits(limits=4):\n"
    )

    assert source.count(marker)==1

    prefix = source.split(marker)[0]

    prefix = prefix.replace(
        "results/E80_exact_support",
        "results/E86_end_to_end/helper_init"
    ).replace(
        "results/E80_molecular_support",
        "results/E86_end_to_end/helper_molecular"
    ).replace(
        "results/E80_spatial_support",
        "results/E86_end_to_end/helper_spatial"
    )

    exec(
        compile(
            prefix,
            str(E86_SEARCH),
            "exec"
        ),
        globals()
    )

    from scipy.special import softmax
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.cluster import SpectralClustering
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import f1_score
    from sklearn.metrics import adjusted_rand_score
    from sklearn.metrics import normalized_mutual_info_score

    globals().update({
        "softmax":softmax,
        "linear_sum_assignment":
            linear_sum_assignment,
        "KMeans":KMeans,
        "SpectralClustering":
            SpectralClustering,
        "GaussianMixture":GaussianMixture,
        "f1_score":f1_score,
        "adjusted_rand_score":
            adjusted_rand_score,
        "normalized_mutual_info_score":
            normalized_mutual_info_score
    })


# ==================================================
# 3. Unified evaluation
# ==================================================

def e86_pathology(truth,p):

    _,t = np.unique(
        truth,return_inverse=True
    )

    _,p = np.unique(
        p,return_inverse=True
    )

    t = t.astype(np.int64)
    p = p.astype(np.int64)

    nt = len(np.unique(t))
    npred = len(np.unique(p))

    table = np.zeros(
        (nt,npred),dtype=np.int64
    )

    np.add.at(table,(t,p),1)

    ri,ci = linear_sum_assignment(
        -table
    )

    mapping = np.full(
        npred,-1,dtype=np.int64
    )

    mapping[ci] = ri

    mapped = mapping[p]

    f1 = f1_score(
        t,mapped,
        labels=np.arange(nt),
        average=None,
        zero_division=0
    )

    rare = np.argsort(
        np.bincount(t,minlength=nt),
        kind="stable"
    )[:5]

    return {
        "ARI":adjusted_rand_score(t,p),
        "NMI":normalized_mutual_info_score(t,p),
        "MacroF1":float(f1.mean()),
        "RareF1":float(f1[rare].mean()),
        "ActualK":npred,
        "MinSize":int(
            np.bincount(p).min()
        )
    }


def e86_kernel(z,p):

    if z.size==0:
        return np.nan

    _,p = np.unique(
        p,return_inverse=True
    )

    k = len(np.unique(p))

    if k<2:
        return np.nan

    return float(
        ExactKernel(
            z,p.astype(np.int64),k
        ).score()
    )


def e86_capacity(mask):

    if mask is None:

        return {
            "TotalDim":np.nan,
            "MeanDim":np.nan,
            "DimStd":np.nan,
            "MinDim":np.nan,
            "MaxDim":np.nan
        }

    d = np.asarray(mask).sum(1)

    return {
        "TotalDim":int(d.sum()),
        "MeanDim":float(d.mean()),
        "DimStd":float(d.std()),
        "MinDim":int(d.min()),
        "MaxDim":int(d.max())
    }


# ==================================================
# 4. Exact trust-region support optimization
# ==================================================

def e86_optimize(
    Y,q0,W0,mask0,Z,
    ops,radius,gate=False
):

    start = time.perf_counter()

    Y = np.asarray(Y,dtype=float)
    q0 = np.asarray(q0,dtype=float)

    n,k = q0.shape

    p0 = q0.argmax(1)

    floor = np.maximum(
        1,
        np.ceil(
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

    evaluated = 0
    path_flips = 0

    history = []
    snapshots = []

    def snapshot(step):

        snapshots.append({
            "step":step,
            "prediction":q.argmax(1).copy(),
            "posterior":q.copy(),
            "W":W.copy(),
            "mask":mask.copy(),
            "Operations":len(history),
            "Evaluated":evaluated,
            "PathFlips":path_flips
        })

    snapshot(0)

    for step in range(1,E86_ROUNDS+1):

        p = q.argmax(1)

        scorer = PartitionEvaluator(
            Z,p,k
        )

        current = scorer.J

        other_label,other_score = (
            prepare_competitors(L)
        )

        candidates = all_operations(
            Y,q,W,mask,ops
        )

        best = None
        delete_cache = {}

        for move in candidates:

            evaluated += 1

            op,c,r,j,coef = move

            if (
                op=="Delete"
                and mask[c].sum()<=4
            ):
                continue

            pred = trial_prediction(
                Y,L,W,move,
                other_label,other_score
            )

            flips = int(
                np.sum(pred!=p)
            )

            if flips==0 or flips>radius:
                continue

            value,_,feasible = (
                scorer.evaluate(pred,floor)
            )

            if not feasible:
                continue

            gain = value-current

            if gain<=E86_EPS:
                continue

            if gate and op=="Swap":

                key = (c,r)

                if key not in delete_cache:

                    dmove = (
                        "Delete",c,r,-1,0.
                    )

                    pd_ = trial_prediction(
                        Y,L,W,dmove,
                        other_label,other_score
                    )

                    vd,_,fd = (
                        scorer.evaluate(
                            pd_,floor
                        )
                    )

                    delete_cache[key] = (
                        vd,fd
                    )

                vd,fd = delete_cache[key]

                if (
                    not fd
                    or value-vd<=E86_EPS
                ):
                    continue

            if (
                best is None
                or gain>best[0]
            ):

                best = (
                    gain,move,pred,flips
                )

        if best is None:
            break

        gain,move,pred,flips = best

        W,mask,L,q = apply_operation(
            Y,W,mask,L,move
        )

        assert np.array_equal(
            q.argmax(1),pred
        )

        actual = ExactKernel(
            Z,pred,k
        ).score()

        assert abs(
            actual-current-gain
        )<1e-8

        assert mask.sum(1).min()>=4

        path_flips += flips

        history.append({
            "step":step,
            "operation":move[0],
            "component":move[1],
            "removed":move[2],
            "added":move[3],
            "coefficient":move[4],
            "GainSelectionKernel":gain,
            "StepFlips":flips,
            "TotalDim":int(mask.sum())
        })

        snapshot(step)

    # Verify incremental posterior reconstruction.

    direct = softmax(
        L0
        +Y@(W-W0).T
        -.5*(
            np.sum(W**2,axis=1)
            -np.sum(W0**2,axis=1)
        )[None,:],
        axis=1
    )

    assert np.max(
        np.abs(q-direct)
    )<1e-8

    return (
        snapshots,
        history,
        time.perf_counter()-start
    )


# ==================================================
# 5. Classical matched-input baselines
# ==================================================

def e86_common_gmm(F,seed):

    F = np.asarray(F,dtype=float)
    F -= F.mean(0)

    F /= max(
        np.sqrt(np.mean(F**2)),1e-12
    )

    model = GaussianMixture(
        n_components=E86_K,
        covariance_type="tied",
        n_init=10,
        max_iter=300,
        reg_covar=1e-3,
        random_state=seed
    )

    q = model.fit(F).predict_proba(F)

    return q.argmax(1)


def e86_basic_baselines(
    ids,rna,multi,seed
):

    result = []

    for name,F in [
        ("RNA",rna),
        ("Multi",multi)
    ]:

        for method in ["KMeans","GMM"]:

            t = time.perf_counter()

            if method=="KMeans":

                p = KMeans(
                    n_clusters=E86_K,
                    n_init=30,
                    random_state=seed
                ).fit_predict(F)

            else:

                p = e86_common_gmm(
                    F.copy(),seed
                )

            result.append({
                "method":f"{name}_{method}",
                "prediction":p,
                "mask":np.ones(
                    (E86_K,F.shape[1]),
                    dtype=bool
                ),
                "BaselineFitSeconds":
                    time.perf_counter()-t
            })

    t = time.perf_counter()

    xy = spatial_coordinates(
        META,ids
    )

    Ws,_,_ = build_graph(xy)

    p = SpectralClustering(
        n_clusters=E86_K,
        affinity="precomputed",
        assign_labels="kmeans",
        n_init=20,
        random_state=seed
    ).fit_predict(Ws)

    result.append({
        "method":"SpatialOnly_Spectral",
        "prediction":p,
        "mask":None,
        "BaselineFitSeconds":
            time.perf_counter()-t
    })

    return result


# ==================================================
# 6. Load only newly trained root models
# ==================================================

def e86_load_root(fit_dir,seed):

    path = (
        fit_dir/f"Within16_{seed}.npz"
    )

    with np.load(
        path,allow_pickle=False
    ) as f:

        ids = f["barcode"].astype(str)
        q = f["raw_posterior"]
        W = f["W"]
        mask = f["mask"].astype(bool)

    assert q.shape==(len(ids),E86_K)
    assert W.shape==(E86_K,32)
    assert mask.shape==W.shape
    assert np.all(mask.sum(1)==16)
    assert np.allclose(W[~mask],0.)
    assert np.allclose(q.sum(1),1.)

    with np.load(
        fit_dir/f"features_{seed}.npz",
        allow_pickle=False
    ) as f:

        y = f["y"]
        rna = f["rna"]
        multi = f["multi"]
        A_z = f["A_z"]
        Select_z = f["Select_z"]

    with np.load(
        fit_dir/f"audit_{seed}.npz",
        allow_pickle=False
    ) as f:

        B_z = f["B_z"]
        C_z = f["C_z"]

        shared_seconds = float(
            f["SharedFitSeconds"]
        )

    assert y.shape==(len(ids),32)

    # Check alignment against the original data interface.

    verify_barcode_order(ids)

    return {
        "ids":ids,
        "q":q,
        "W":W,
        "mask":mask,
        "y":y,
        "rna":rna,
        "multi":multi,
        "A_z":A_z,
        "Select_z":Select_z,
        "B_z":B_z,
        "C_z":C_z,
        "SharedFitSeconds":shared_seconds
    }


# ==================================================
# 7. Complete frozen-model experiment
# ==================================================

def e86_benchmark(run_dir,modes):

    e86_load_search_interfaces()

    rows = []
    trajectories = []
    moves = []
    timing = []

    for mode in modes:

        fit_dir = (
            run_dir/mode/"fresh_fit"
        )

        output = (
            run_dir/mode/"predictions"
        )

        output.mkdir(
            parents=True,exist_ok=True
        )

        protocol = (
            "FullCount"
            if mode=="full"
            else "MolecularSplit"
        )

        for seed in E86_SEEDS:

            print(
                "\n===== E86",
                mode,seed,"=====",
                flush=True
            )

            s = e86_load_root(
                fit_dir,seed
            )

            ids = s["ids"]
            y = s["y"]
            q0 = s["q"]
            W0 = s["W"]
            mask0 = s["mask"]

            Z = s["Select_z"]
            B_z = s["B_z"]
            C_z = s["C_z"]

            # No pathology labels are passed into
            # the feature or support optimization.

            pending = []
            path_pending = []

            if mode in ("full","split"):

                pending.extend(
                    e86_basic_baselines(
                        ids,
                        s["rna"],
                        s["multi"],
                        seed
                    )
                )

                # All E67 models from this fresh run.

                for name in E86_ARMS:

                    path = (
                        fit_dir/f"{name}_{seed}.npz"
                    )

                    if not path.is_file():

                        print(
                            "Unavailable baseline:",
                            path
                        )
                        continue

                    with np.load(
                        path,allow_pickle=False
                    ) as f:

                        assert np.array_equal(
                            f["barcode"].astype(str),
                            ids
                        )

                        if "raw_posterior" in f:
                            p = (
                                f["raw_posterior"]
                                .argmax(1)
                            )
                        else:
                            p = f["raw_prediction"]

                        mask = (
                            f["mask"].astype(bool)
                            if "mask" in f
                            else None
                        )

                        pending.append({
                            "method":"E67_"+name,
                            "prediction":p,
                            "mask":mask
                        })

                        if (
                            name=="Within16"
                            and "posterior" in f
                        ):

                            pending.append({
                                "method":"Within16_HR",
                                "prediction":
                                    f["posterior"]
                                    .argmax(1),
                                "mask":mask
                            })

            all_ops = (
                "Add","Delete","Swap"
            )

            configs = []

            if mode in ("full","split"):

                configs.extend([
                    (
                        "SpatialCapacity",
                        Z,all_ops,
                        E86_RADIUS,False
                    ),
                    (
                        "NoTrust",
                        Z,all_ops,
                        len(ids),False
                    ),
                    (
                        "FixedSwap",
                        Z,("Swap",),
                        E86_RADIUS,False
                    ),
                    (
                        "DeleteOnly",
                        Z,("Delete",),
                        E86_RADIUS,False
                    ),
                    (
                        "AddOnly",
                        Z,("Add",),
                        E86_RADIUS,False
                    ),
                    (
                        "ConditionalGate",
                        Z,all_ops,
                        E86_RADIUS,True
                    )
                ])

                if mode=="split":

                    configs.append((
                        "SelfEvidence_Post",
                        s["A_z"],
                        all_ops,E86_RADIUS,False
                    ))

                    rng = np.random.default_rng(
                        seed+86000
                    )

                    for rep in range(E86_SHUFFLES):

                        configs.append((
                            f"ShuffleEvidence_{rep}",
                            Z[rng.permutation(len(ids))],
                            all_ops,E86_RADIUS,False
                        ))

            elif mode=="aonly":

                configs.append((
                    "NoHeldoutB_E2E",
                    Z,all_ops,
                    E86_RADIUS,False
                ))

            elif mode=="rnaonly":

                configs.append((
                    "RNAOnly_E2E",
                    Z,all_ops,
                    E86_RADIUS,False
                ))

            for name,z,ops,radius,gate in configs:

                snapshots,history,seconds = (
                    e86_optimize(
                        y,q0,W0,mask0,z,
                        ops,radius,gate
                    )
                )

                final = snapshots[-1]

                pending.append({
                    "method":name,
                    "prediction":
                        final["prediction"],
                    "mask":final["mask"],
                    "Operations":
                        final["Operations"],
                    "Evaluated":
                        final["Evaluated"],
                    "PathFlips":
                        final["PathFlips"],
                    "SearchSeconds":seconds
                })

                path_pending.append((
                    name,snapshots
                ))

                for move in history:

                    moves.append({
                        "protocol":protocol,
                        "source_mode":mode,
                        "seed":seed,
                        "method":name,
                        **move
                    })

                np.savez_compressed(
                    output/f"{name}_{seed}.npz",
                    barcode=ids,
                    embedding=y,
                    prediction=final["prediction"],
                    raw_posterior=final["posterior"],
                    W=final["W"],
                    mask=final["mask"]
                )

                print(
                    name,
                    "operations:",
                    final["Operations"],
                    "capacity:",
                    final["mask"].sum(),
                    flush=True
                )

            # Pathology and audit metrics after fitting.

            truth = read_labels(ids)

            root_p = q0.argmax(1)

            root_metrics = e86_pathology(
                truth,root_p
            )

            for item in pending:

                name = item["method"]

                p = np.asarray(
                    item["prediction"],
                    dtype=np.int64
                )

                metric = e86_pathology(
                    truth,p
                )

                row = {
                    "protocol":protocol,
                    "source_mode":mode,
                    "seed":seed,
                    "method":name,
                    **metric,
                    **e86_capacity(
                        item.get("mask")
                    ),
                    "B":e86_kernel(B_z,p),
                    "C":e86_kernel(C_z,p),
                    "DeltaARI_LocalRoot":
                        metric["ARI"]
                        -root_metrics["ARI"],
                    "Operations":
                        item.get("Operations",np.nan),
                    "Evaluated":
                        item.get("Evaluated",np.nan),
                    "PathFlips":
                        item.get("PathFlips",np.nan),
                    "FlipsFromLocalRoot":
                        int(np.sum(p!=root_p)),
                    "SearchSeconds":
                        item.get("SearchSeconds",np.nan),
                    "BaselineFitSeconds":
                        item.get(
                            "BaselineFitSeconds",np.nan
                        )
                }

                rows.append(row)

                pd.DataFrame({
                    "barcode":ids,
                    "prediction":p
                }).to_csv(
                    output/f"{name}_{seed}.csv",
                    index=False
                )

                print(
                    name,
                    "ARI",round(row["ARI"],6),
                    "NMI",round(row["NMI"],6),
                    "RareF1",round(row["RareF1"],6),
                    flush=True
                )

            for name,snapshots in path_pending:

                for snap in snapshots:

                    p = snap["prediction"]

                    trajectories.append({
                        "protocol":protocol,
                        "source_mode":mode,
                        "seed":seed,
                        "method":name,
                        "step":snap["step"],
                        **e86_pathology(truth,p),
                        **e86_capacity(snap["mask"]),
                        "B":e86_kernel(B_z,p),
                        "C":e86_kernel(C_z,p),
                        "Operations":
                            snap["Operations"],
                        "Evaluated":
                            snap["Evaluated"],
                        "Flips":
                            np.sum(p!=root_p)
                    })

            timing.append({
                "protocol":protocol,
                "source_mode":mode,
                "seed":seed,
                "SharedFitAllArmsSeconds":
                    s["SharedFitSeconds"]
            })

            # Save incrementally after each seed.

            pd.DataFrame(rows).to_csv(
                run_dir/"per_seed.csv",
                index=False
            )

            pd.DataFrame(moves).to_csv(
                run_dir/"operations.csv",
                index=False
            )

            pd.DataFrame(trajectories).to_csv(
                run_dir/"trajectory.csv",
                index=False
            )

            pd.DataFrame(timing).to_csv(
                run_dir/"stage_timing.csv",
                index=False
            )

    e86_tables(run_dir)


# ==================================================
# 8. Unified manuscript-ready tables
# ==================================================

def e86_tables(run_dir):

    df = pd.read_csv(
        run_dir/"per_seed.csv"
    )

    df["arm"] = df.method.str.replace(
        r"_\d+$","",regex=True
    )

    metrics = [
        "ARI","NMI","MacroF1","RareF1",
        "B","C","TotalDim","MeanDim",
        "DimStd","MinDim","MaxDim",
        "Operations","Evaluated",
        "PathFlips","SearchSeconds",
        "BaselineFitSeconds",
        "FlipsFromLocalRoot"
    ]

    # Avoid treating random repetitions as
    # independent biological samples.

    ps = df.groupby(
        ["protocol","arm","seed"]
    ).agg(
        **{m:(m,"mean") for m in metrics},
        ActualK=("ActualK","min"),
        MinSize=("MinSize","min")
    ).reset_index()

    root = ps[
        ps.arm=="E67_Within16"
    ][["protocol","seed","ARI","C"]].rename(
        columns={
            "ARI":"RootARI",
            "C":"RootC"
        }
    )

    ps = ps.merge(
        root,
        on=["protocol","seed"],
        how="left",
        validate="many_to_one"
    )

    ps["DeltaARI"] = (
        ps.ARI-ps.RootARI
    )

    ps["DeltaC"] = (
        ps.C-ps.RootC
    )

    ps["Win"] = (
        ps.DeltaARI>E86_EPS
    ).astype(float)

    ps.loc[
        ps.RootARI.isna(),"Win"
    ] = np.nan

    ps["CWin"] = (
        ps.DeltaC>E86_EPS
    ).astype(float)

    ps.loc[
        ps.C.isna()|ps.RootC.isna(),
        "CWin"
    ] = np.nan

    summary = ps.groupby(
        ["protocol","arm"]
    ).agg(
        Runs=("seed","nunique"),
        ARI_std=("ARI","std"),
        Wins=("Win",lambda x:x.sum(min_count=1)),
        CWins=("CWin",lambda x:x.sum(min_count=1)),
        DeltaARI=("DeltaARI","mean"),
        DeltaC=("DeltaC","mean"),
        **{m:(m,"mean") for m in metrics},
        ActualK=("ActualK","min"),
        MinSize=("MinSize","min")
    ).reset_index()

    summary.to_csv(
        run_dir/"all_results.csv",
        index=False
    )

    assert (
        summary.Runs==len(E86_SEEDS)
    ).all(), "Incomplete six-seed comparison"

    cols = [
        "arm","Runs","ARI","ARI_std",
        "NMI","MacroF1","RareF1",
        "TotalDim","ActualK","MinSize"
    ]

    full = summary[
        summary.protocol=="FullCount"
    ].copy()

    baseline_names = {
        "SpatialCapacity",
        "RNA_KMeans",
        "RNA_GMM",
        "Multi_KMeans",
        "Multi_GMM",
        "SpatialOnly_Spectral",
        "Within16_HR"
    }

    baseline = full[
        full.arm.isin(baseline_names)
        |full.arm.str.startswith("E67_")
    ].sort_values(
        "ARI",ascending=False
    )

    baseline[cols].to_csv(
        run_dir/"Table1_Baselines_FullCount.csv",
        index=False
    )

    split = summary[
        summary.protocol=="MolecularSplit"
    ].sort_values(
        "ARI",ascending=False
    )

    ablation_cols = cols+[
        "DeltaARI","B","C",
        "DeltaC","Wins","CWins"
    ]

    split[ablation_cols].to_csv(
        run_dir/"Table2_Ablations_MolecularSplit.csv",
        index=False
    )

    capacity = summary[
        summary.TotalDim.notna()
    ][[
        "protocol","arm",
        "ARI","NMI","RareF1",
        "TotalDim","MeanDim",
        "DimStd","MinDim","MaxDim",
        "Operations","Evaluated",
        "SearchSeconds"
    ]]

    capacity.to_csv(
        run_dir/"Table3_Capacity_Efficiency.csv",
        index=False
    )

    # Paired comparison to the frozen main model.

    main = ps[
        ps.arm=="SpatialCapacity"
    ].copy()

    paired = ps.merge(
        main,
        on=["protocol","seed"],
        suffixes=("_control","_main")
    )

    for m in [
        "ARI","NMI","RareF1",
        "TotalDim","B","C"
    ]:

        paired["Gain"+m] = (
            paired[m+"_main"]
            -paired[m+"_control"]
        )

    paired["MainWin"] = (
        paired.GainARI>E86_EPS
    )

    effects = paired.groupby(
        ["protocol","arm_control"]
    ).agg(
        Pairs=("seed","nunique"),
        MainWins=("MainWin","sum"),
        GainARI=("GainARI","mean"),
        GainNMI=("GainNMI","mean"),
        GainRareF1=("GainRareF1","mean"),
        GainCapacity=("GainTotalDim","mean"),
        GainB=("GainB","mean"),
        GainC=("GainC","mean")
    ).reset_index()

    effects.to_csv(
        run_dir/"Table4_PairedEffects.csv",
        index=False
    )

    # Capacity/accuracy descriptive Pareto frontier.
    # Only report comparable GMM mean-support models.

    pareto_rows = []

    for protocol,group in summary.groupby(
        "protocol"
    ):

        group = group[
            group.TotalDim.notna()
            &(
                group.arm.str.startswith("E67_")
                |group.arm.isin([
                    "SpatialCapacity",
                    "FixedSwap",
                    "DeleteOnly",
                    "AddOnly",
                    "NoTrust",
                    "ConditionalGate"
                ])
            )
        ]

        for _,a in group.iterrows():

            dominated = (
                (group.TotalDim<=a.TotalDim)
                &(group.ARI>=a.ARI)
                &(
                    (group.TotalDim<a.TotalDim)
                    |(group.ARI>a.ARI)
                )
            ).any()

            pareto_rows.append({
                "protocol":protocol,
                "method":a.arm,
                "ARI":a.ARI,
                "RareF1":a.RareF1,
                "TotalDim":a.TotalDim,
                "OnParetoFront":
                    not bool(dominated)
            })

    pd.DataFrame(pareto_rows).to_csv(
        run_dir/"Table5_Pareto.csv",
        index=False
    )

    # External baseline ledger.
    # Never invent or import historical literature
    # scores as fresh experimental observations.

    external = pd.DataFrame({
        "Method":[
            "GraphST","STAGATE","SpaGCN",
            "DeepGFT","STAIG","SpatialGEO",
            "stACN","SGFST"
        ],
        "Protocol":"FullCount",
        "ARI":np.nan,
        "NMI":np.nan,
        "Status":"Pending matched reproduction"
    })

    external.to_csv(
        run_dir/"External_Baseline_Ledger.csv",
        index=False
    )

    print(
        "\n===== TABLE 1 FULLCOUNT BASELINES ====="
    )

    print(
        baseline[cols]
        .round(6).to_string(index=False)
    )

    print(
        "\n===== TABLE 2 MOLECULAR ABLATIONS ====="
    )

    print(
        split[ablation_cols]
        .round(6).to_string(index=False)
    )

    print(
        "\n===== TABLE 3 CAPACITY EFFICIENCY ====="
    )

    print(
        capacity.round(6).to_string(index=False)
    )

    print(
        "\n===== TABLE 4 PAIRED EFFECTS ====="
    )

    print(
        effects.round(6).to_string(index=False)
    )

    print(
        "\n===== TABLE 5 PARETO ====="
    )

    print(
        pd.DataFrame(pareto_rows)
        .round(6).to_string(index=False)
    )

    replay = split[
        split.arm=="E67_Within16"
    ]

    if len(replay):

        observed = float(
            replay.ARI.iloc[0]
        )

        print(
            "\nHistorical split replay:",
            "Fresh",observed,
            "Historical",0.673146,
            "Difference",
            observed-0.673146
        )

        if abs(observed-0.673146)>2e-6:

            print(
                "WARNING: fresh root differs "
                "from historical replay."
            )

    print("\nFinished:",run_dir)


# ==================================================
# 9. Experiment orchestration
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        choices=E86_MODES
    )

    parser.add_argument(
        "--run-dir",type=Path
    )

    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=E86_MODES,
        default=E86_MODES
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    run_dir = (
        args.run_dir
        or Path("results/E86_end_to_end")
        /datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    ).resolve()

    run_dir.mkdir(
        parents=True,exist_ok=True
    )

    if args.worker:

        e86_worker(
            args.worker,run_dir
        )

        return

    print("RUN DIRECTORY:",run_dir,flush=True)

    config = {
        "seeds":E86_SEEDS,
        "protocols":args.protocols,
        "K":E86_K,
        "initial_dim":16,
        "min_dim":4,
        "rounds":E86_ROUNDS,
        "radius":E86_RADIUS,
        "survival_floor":.25,
        "shuffle_replicates":E86_SHUFFLES,
        "training_source":str(E86_SOURCE),
        "search_source":str(E86_SEARCH)
    }

    (run_dir/"config.json").write_text(
        json.dumps(config,indent=2)
    )

    for mode in args.protocols:

        done = (
            run_dir/mode/"fresh_fit"
            /"completed.json"
        )

        if args.resume and done.is_file():

            print(
                "Resuming fresh fit:",mode
            )
            continue

        subprocess.run(
            [
                sys.executable,
                "-u",__file__,
                "--worker",mode,
                "--run-dir",str(run_dir)
            ],
            check=True
        )

    e86_load_search_interfaces()

    # Search and all final evaluations.

    with threadpool_limits(limits=4):

        e86_benchmark(
            run_dir,args.protocols
        )


if __name__=="__main__":

    main()
