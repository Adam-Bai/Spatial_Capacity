from pathlib import Path
from datetime import datetime
import ast

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()

OUT = ROOT / "results/E78_molecular_relation" / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=True)

E67 = ROOT / (
    "results/E67_free_capacity/"
    "20261203_142845"
)

SEEDS = [42, 123, 314, 1618, 2026, 2718]

BUDGETS = [0, 10, 25, 50, 100, 200]

EPS = 1e-12

SHUFFLES = 3

ALPHA = 1.0
BETA = 0.5

ROWS = []
REPLAY = []


# ==========================================
# 1. Recover historical molecular pipeline
# ==========================================

src = ROOT / "scripts/E67_free_capacity.py"

source = src.read_text()

tree = ast.parse(source)

main_blocks = []

for node in tree.body:

    if not isinstance(node, ast.With):
        continue

    calls = {
        n.func.id
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
    }

    if "split_counts" in calls:
        main_blocks.append(node)

assert len(main_blocks) == 1, (
    "Cannot locate unique E67 main loop"
)

prefix = "".join(
    source.splitlines(keepends=True)[
        :main_blocks[0].lineno-1
    ]
)

prefix = prefix.replace(
    "results/E67_free_capacity",
    "results/E78_molecular_support"
)

mol = {
    "__name__": "__main__",
    "__file__": str(src)
}

exec(
    compile(prefix, str(src), "exec"),
    mol
)

required = [
    "X",
    "split_counts",
    "make_features",
    "kernel_statistics",
    "kernel_score"
]

for name in required:

    assert name in mol, (
        "Missing molecular interface", name
    )

X = mol["X"]

split_counts = mol["split_counts"]
make_features = mol["make_features"]
kernel_statistics = mol["kernel_statistics"]
kernel_score = mol["kernel_score"]

print("Molecular count shape:", X.shape)


# Locate the original barcode expression.

barcode_exprs = []

for node in ast.walk(tree):

    if not isinstance(node, ast.Call):
        continue

    for kw in node.keywords:

        if kw.arg == "barcode":

            barcode_exprs.append(
                ast.unparse(kw.value)
            )

barcode_exprs = sorted(set(barcode_exprs))

print("Historical barcode expressions:",
      barcode_exprs)


# ==========================================
# 2. Recover verified E76 spatial functions
# ==========================================

src76 = ROOT / "scripts/E76_relation_energy.py"

source76 = src76.read_text()

marker = "\nPCA.fit_transform = traced_pca\n"

assert source76.count(marker) == 1

prefix76 = source76.split(marker)[0]

prefix76 = prefix76.replace(
    "results/E76_relation_energy",
    "results/E78_spatial_support"
)

spa = {
    "__name__": "__main__",
    "__file__": str(src76)
}

exec(
    compile(prefix76, str(src76), "exec"),
    spa
)

META = None


def capture(state):

    global META

    META = state["meta"].copy()

    raise spa["CaptureComplete"]


spa["capture"] = capture

spa["run_original_pipeline"]()

assert META is not None

spatial_coordinates = spa["spatial_coordinates"]
build_graph = spa["build_graph"]
relation_audit = spa["relation_audit"]
read_labels = spa["read_labels"]


# ==========================================
# 3. Historical model loading
# ==========================================

def normalize(q):

    q = np.asarray(q, dtype=np.float64)

    assert np.isfinite(q).all()
    assert q.min() >= -1e-8

    q = np.maximum(q, 0)

    total = q.sum(axis=1, keepdims=True)

    assert np.all(total > 0)

    return q / total


def load_model(seed):

    path = E67 / f"Within16_{seed}.npz"

    assert path.exists(), path

    with np.load(path, allow_pickle=False) as f:

        ids = f["barcode"].astype(str)

        q = normalize(f["raw_posterior"])

        h = normalize(f["posterior"])

    assert q.shape == h.shape
    assert q.shape == (len(ids), 20)

    assert len(np.unique(ids)) == len(ids)

    return ids, q, h


def verify_barcode_order(ids):

    for expr in barcode_exprs:

        try:

            value = eval(expr, mol)

            arr = np.asarray(value).astype(str)

        except Exception:
            continue

        if (
            arr.shape == ids.shape
            and np.array_equal(arr, ids)
        ):

            print("Verified molecular barcode order:",
                  expr)

            return

    # Fallback: inspect historical global vectors.
    # This is additionally checked through B/C
    # kernel replay below.

    for name in [
        "ids", "barcodes", "barcode",
        "spot_ids"
    ]:

        if name not in mol:
            continue

        arr = np.asarray(mol[name]).astype(str)

        if np.array_equal(arr, ids):

            print("Verified barcode vector:", name)

            return

    raise RuntimeError(
        "Cannot verify E67 molecular row order. "
        f"Historical expressions: {barcode_exprs}"
    )


# ==========================================
# 4. Exact Pearson kernel state
# ==========================================

class ExactKernel:

    def __init__(self, z, p, k):

        if hasattr(z, "toarray"):
            z = z.toarray()

        self.z = np.asarray(z, dtype=np.float64)

        self.n = len(z)
        self.k = k

        assert self.z.ndim == 2
        assert np.isfinite(self.z).all()

        self.M = (
            self.n * (self.n-1) / 2
        )

        self.diag = np.sum(
            self.z**2, axis=1
        )

        total = self.z.sum(axis=0)

        self.B = float(
            (total @ total - self.diag.sum())
            / 2
        )

        gram = self.z.T @ self.z

        self.S = float(
            (
                np.sum(gram**2)
                - np.sum(self.diag**2)
            ) / 2
        )

        self.Kvar = (
            self.S - self.B**2/self.M
        )

        assert self.Kvar > EPS

        self.sizes = np.bincount(
            p, minlength=k
        ).astype(np.int64)

        # V[i,k] is the sum of molecular
        # affinities between spot i and cluster k.

        onehot = np.eye(k)[p]

        self.V = self.z @ (
            self.z.T @ onehot
        )

        self.A = float(
            np.sum(
                self.sizes*(self.sizes-1)
            ) / 2
        )

        self.C = float(
            (
                self.V[
                    np.arange(self.n), p
                ].sum()
                - self.diag.sum()
            ) / 2
        )

    def score(self, A=None, C=None):

        if A is None:
            A = self.A

        if C is None:
            C = self.C

        var = A - A*A/self.M

        denominator = np.sqrt(
            np.maximum(
                var*self.Kvar,
                EPS
            )
        )

        return (
            C-A*self.B/self.M
        ) / denominator

    def gains(self, p):

        ar = np.arange(self.n)

        dA = (
            self.sizes[None, :]
            - self.sizes[p][:, None]
            + 1
        )

        dC = (
            self.V
            - self.V[ar, p][:, None]
            + self.diag[:, None]
        )

        new_A = self.A+dA
        new_C = self.C+dC

        gain = (
            self.score(new_A,new_C)
            - self.score()
        )

        gain[ar,p] = 0.0

        return gain

    def update(self, idx, a, b):

        assert a != b

        da = (
            self.sizes[b]
            - self.sizes[a]
            + 1
        )

        dc = (
            self.V[idx,b]
            - self.V[idx,a]
            + self.diag[idx]
        )

        self.A += da
        self.C += dc

        # Only two cluster columns need updating.

        ki = self.z @ self.z[idx]

        self.V[:,a] -= ki
        self.V[:,b] += ki

        self.sizes[a] -= 1
        self.sizes[b] += 1


# ==========================================
# 5. Verify exact historical kernel objective
# ==========================================

def verify_kernel(kb, p, seed):

    assert "z" in kb, (
        "Unexpected kernel keys", list(kb)
    )

    z = kb["z"]

    rng = np.random.default_rng(seed+78000)

    tests = [
        p,
        rng.permutation(p),
        rng.integers(0,20,size=len(p))
    ]

    for test in tests:

        old = float(
            kernel_score(test,kb)
        )

        new = float(
            ExactKernel(z,test,20).score()
        )

        err = abs(old-new)

        print(
            "Kernel replay:",
            old,new,"error:",err
        )

        assert err < 1e-7, (
            "Exact kernel objective mismatch",
            old,new,err
        )

    # Verify an actual incremental move.

    state = ExactKernel(z,p,20)

    test = p.copy()

    idx = int(rng.integers(len(p)))

    a = int(test[idx])
    b = (a+1)%20

    predicted_gain = state.gains(test)[idx,b]

    old = state.score()

    state.update(idx,a,b)

    test[idx] = b

    measured_gain = (
        kernel_score(test,kb)-old
    )

    assert abs(
        predicted_gain-measured_gain
    ) < 1e-7

    assert abs(
        state.score()
        - kernel_score(test,kb)
    ) < 1e-7

    print("Incremental kernel replay passed")


# ==========================================
# 6. Exact spatial objective
# ==========================================

def graph_energy(W,p):

    edges = W.tocoo()

    return 0.5*np.sum(
        edges.data
        * (p[edges.row]==p[edges.col])
    )


# ==========================================
# 7. Molecular relation optimization
# ==========================================

def optimize(
    z,W,q,
    molecular_weight,
    alpha,beta,
    topk
):

    n,k = q.shape

    ar = np.arange(n)

    ranking = np.argsort(
        -q,axis=1,kind="stable"
    )

    p0 = ranking[:,0]

    p = p0.copy()

    sizes = np.bincount(
        p,minlength=k
    )

    floor = np.maximum(
        1,np.ceil(.25*sizes)
    ).astype(int)

    allowed = np.zeros(
        (n,k),dtype=bool
    )

    allowed[
        ar[:,None],
        ranking[:,:topk]
    ] = True

    allowed[ar,p0] = False

    moved = np.zeros(n,dtype=bool)

    unary = (
        q-q[ar,p0][:,None]
    )

    # Exact molecular and spatial sufficient
    # statistics.

    state = ExactKernel(z,p,k)

    V = W @ np.eye(k)[p]

    J0 = (
        molecular_weight*n*state.score()
        + alpha*q[ar,p].sum()
        + beta*graph_energy(W,p)
    )

    snapshots = {0:p.copy()}

    gains = []

    reason = "BudgetCap"

    for step in range(
        1,max(BUDGETS)+1
    ):

        if molecular_weight:

            G = (
                molecular_weight
                * n
                * state.gains(p)
            )

        else:

            G = np.zeros_like(q)

        G += alpha*unary

        G += beta*(
            V-V[ar,p][:,None]
        )

        eligible = (
            (~moved)
            & (sizes[p]>floor[p])
        )

        G[~allowed] = -np.inf
        G[~eligible] = -np.inf

        idx,b = np.unravel_index(
            np.argmax(G),G.shape
        )

        gain = float(G[idx,b])

        if (
            not np.isfinite(gain)
            or gain<=1e-12
        ):

            reason = "NoPositiveMove"

            break

        a = int(p[idx])

        assert a == p0[idx]
        assert a != b

        state.update(idx,a,b)

        left = W.indptr[idx]
        right = W.indptr[idx+1]

        neighbors = W.indices[left:right]
        weights = W.data[left:right]

        V[neighbors,a] -= weights
        V[neighbors,b] += weights

        sizes[a] -= 1
        sizes[b] += 1

        p[idx] = b
        moved[idx] = True

        gains.append(gain)

        assert np.all(sizes>=floor)

        assert np.array_equal(
            sizes,state.sizes
        )

        if step in BUDGETS:

            snapshots[step] = p.copy()

    for budget in BUDGETS:

        if budget not in snapshots:

            snapshots[budget] = p.copy()

    # Recompute the complete objective
    # independently of incremental updates.

    final = ExactKernel(z,p,k)

    assert abs(
        final.score()-state.score()
    ) < 1e-8

    J1 = (
        molecular_weight*n*final.score()
        + alpha*q[ar,p].sum()
        + beta*graph_energy(W,p)
    )

    assert abs(
        (J1-J0)-sum(gains)
    ) < 1e-5

    assert J1 >= J0-1e-8

    return snapshots,reason


# ==========================================
# 8. Complete six-seed experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== E78 SEED",
            seed,"=====",
            flush=True
        )

        ids,q,h = load_model(seed)

        verify_barcode_order(ids)

        assert X.shape[0] == len(ids)

        p0 = q.argmax(axis=1)

        # Reproduce historical molecule splits.

        XA,XB,XC = split_counts(X,seed)

        FA = make_features(XA,seed)

        FB = make_features(XB,seed+1)

        kb = kernel_statistics(
            FB["RNA"]
        )

        verify_kernel(kb,p0,seed)

        z = np.asarray(
            kb["z"],dtype=np.float64
        )

        xy = spatial_coordinates(
            META,ids
        )

        W,_,_ = build_graph(xy)

        rng = np.random.default_rng(
            seed+78100
        )

        configs = [
            # name, z, molecular, alpha, beta, topk

            (
                "Molecular",
                z,1.,0.,0.,5
            ),

            (
                "AnchoredMolecular",
                z,1.,ALPHA,0.,5
            ),

            (
                "Joint",
                z,1.,ALPHA,BETA,5
            ),

            (
                "MolecularAll20",
                z,1.,0.,0.,20
            ),

            (
                "Spatial",
                z,0.,1.,.5,5
            )
        ]

        for rep in range(SHUFFLES):

            perm = rng.permutation(len(z))

            zr = z[perm]

            configs.append((
                f"ShuffledMolecular_{rep}",
                zr,1.,0.,0.,5
            ))

            configs.append((
                f"ShuffledAnchored_{rep}",
                zr,1.,ALPHA,0.,5
            ))

        saved = {}

        # ----------------------------------
        # Search using B only.
        # ----------------------------------

        for (
            name,features,
            mw,alpha,beta,topk
        ) in configs:

            snapshots,reason = optimize(
                features,W,q,
                mw,alpha,beta,topk
            )

            saved[name] = (
                snapshots,reason
            )

            terminal = snapshots[
                max(BUDGETS)
            ]

            print(
                name,
                "Flips:",
                np.sum(terminal!=p0),
                "Stop:",reason,
                flush=True
            )

            np.savez_compressed(
                OUT/f"{name}_{seed}.npz",
                barcode=ids,
                prediction=terminal,
                root_prediction=p0
            )

        # ----------------------------------
        # Introduce C and pathology only
        # after all correction paths are fixed.
        # ----------------------------------

        FC = make_features(XC,seed+2)

        kc = kernel_statistics(
            FC["RNA"]
        )

        truth_raw = read_labels(ids)

        classes,truth = np.unique(
            truth_raw,
            return_inverse=True
        )

        assert len(classes)==20

        root_ari = adjusted_rand_score(
            truth,p0
        )

        root_b = float(kernel_score(p0,kb))
        root_c = float(kernel_score(p0,kc))

        hr_pred = h.argmax(axis=1)

        REPLAY.append({
            "seed":seed,
            "RawARI":root_ari,
            "HRARI":adjusted_rand_score(
                truth,hr_pred
            ),
            "HR_B":kernel_score(
                hr_pred,kb
            ),
            "HR_C":kernel_score(
                hr_pred,kc
            )
        })

        # Diagnostic mapping only.

        table = np.zeros(
            (20,20),dtype=np.int64
        )

        np.add.at(
            table,(truth,p0),1
        )

        ri,ci = linear_sum_assignment(
            -table
        )

        mapping = np.empty(20,dtype=int)

        mapping[ri] = ci

        mapped = mapping[truth]

        wrong = p0!=mapped

        # All methods evaluated with the
        # REAL molecular kernels, including
        # randomized controls.

        saved["Baseline"] = (
            {b:p0.copy() for b in BUDGETS},
            "Baseline"
        )

        for name,(snapshots,reason) in saved.items():

            for budget,p in snapshots.items():

                moved = p!=p0

                flips = int(moved.sum())

                ari = adjusted_rand_score(
                    truth,p
                )

                b_score = float(
                    kernel_score(p,kb)
                )

                c_score = float(
                    kernel_score(p,kc)
                )

                ROWS.append({
                    "seed":seed,
                    "method":name,
                    "budget":budget,
                    "ARI":ari,
                    "DeltaARI":ari-root_ari,
                    "NMI":
                        normalized_mutual_info_score(
                            truth,p
                        ),
                    "B":b_score,
                    "C":c_score,
                    "DeltaB":b_score-root_b,
                    "DeltaC":c_score-root_c,
                    "Flips":flips,
                    "FullBudget":flips==budget,
                    "Fixed":int(
                        np.sum(
                            wrong&(p==mapped)
                        )
                    ),
                    "Damaged":int(
                        np.sum(
                            (~wrong)&(p!=mapped)
                        )
                    ),
                    "K":len(np.unique(p)),
                    "Stop":reason,
                    **relation_audit(truth,p0,p)
                })

        pd.DataFrame(ROWS).to_csv(
            OUT/"trajectory.csv",
            index=False
        )


# ==========================================
# 9. Verify historical aggregate
# ==========================================

replay = pd.DataFrame(REPLAY)

replay.to_csv(
    OUT/"historical_replay.csv",
    index=False
)

means = replay.mean(numeric_only=True)

print("\n===== E78 HISTORICAL REPLAY =====")

print(means.round(9))

expected = {
    "RawARI":0.673146,
    "HRARI":0.649063,
    "HR_B":0.297508,
    "HR_C":0.296494
}

for key,value in expected.items():

    assert abs(
        means[key]-value
    )<2e-6, (
        "Historical E67 replay mismatch",
        key,means[key],value
    )


# ==========================================
# 10. Average random replicates within seed
# ==========================================

df = pd.DataFrame(ROWS)

df["arm"] = df.method.str.replace(
    r"_\d+$","",regex=True
)

metrics = [
    "ARI","DeltaARI","NMI",
    "B","C","DeltaB","DeltaC",
    "Flips","Fixed","Damaged",
    "PairPrecision","NetCorrectPairs"
]

per_seed = df.groupby(
    ["seed","arm","budget"]
).agg(
    **{
        m:(m,"mean") for m in metrics
    },
    FullBudget=("FullBudget","all"),
    K=("K","min")
).reset_index()

per_seed["Win"] = (
    per_seed.DeltaARI>1e-12
)

per_seed["CWin"] = (
    per_seed.DeltaC>1e-12
)

summary = per_seed.groupby(
    ["arm","budget"]
).agg(
    Runs=("seed","nunique"),
    FullRuns=("FullBudget","sum"),
    ARI_std=("ARI","std"),
    Wins=("Win","sum"),
    CWins=("CWin","sum"),
    **{
        m:(m,"mean") for m in metrics
    },
    K=("K","min")
).reset_index()

assert (summary.Runs==6).all()
assert (summary.K==20).all()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print("\n===== E78 NATURAL STOP =====")

print(
    summary[summary.budget==200]
    .sort_values("ARI",ascending=False)
    .round(6).to_string(index=False)
)

print("\n===== E78 MATCHED BUDGET =====")

print(
    summary[
        summary.budget.isin([10,25,50,100])
    ].round(6).to_string(index=False)
)

# ------------------------------------------
# Exact paired real-vs-shuffle effects
# ------------------------------------------

effects = []

for real,control in [
    ("Molecular","ShuffledMolecular"),
    ("AnchoredMolecular","ShuffledAnchored"),
    ("Joint","AnchoredMolecular"),
    ("MolecularAll20","Molecular"),
    ("AnchoredMolecular","Molecular")
]:

    a = per_seed[per_seed.arm==real]
    b = per_seed[per_seed.arm==control]

    pair = a.merge(
        b,
        on=["seed","budget"],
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

    pair["WinARI"] = (
        pair.GainARI>1e-12
    )

    pair["BothFull"] = (
        pair.FullBudget_real
        & pair.FullBudget_control
    )

    effects.append(pair)

effects = pd.concat(
    effects,ignore_index=True
)

effects.to_csv(
    OUT/"paired_effects.csv",
    index=False
)

print("\n===== E78 PAIRED EFFECTS =====")

print(
    effects.groupby([
        "Real","Control","budget"
    ]).agg(
        Runs=("seed","nunique"),
        FullPairs=("BothFull","sum"),
        GainARI=("GainARI","mean"),
        GainC=("GainC","mean"),
        Wins=("WinARI","sum")
    ).round(6).to_string()
)

print("\n===== E78 STOP REASONS =====")

print(
    df[df.budget==200]
    .groupby(["arm","Stop"])
    .size().to_string()
)

print("\nFinished:",OUT)
