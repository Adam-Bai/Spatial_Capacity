import argparse
import heapq
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.linalg import solve_triangular
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ========================================
# 1. Configuration
# ========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--seeds", nargs="+", type=int,
    default=[42, 123, 2026]
)

parser.add_argument(
    "--max-dim", type=int, default=128
)

parser.add_argument(
    "--threads", type=int, default=4
)

parser.add_argument(
    "--n-init", type=int, default=5
)

parser.add_argument(
    "--mc", type=int, default=16
)

args = parser.parse_args()

assert args.max_dim >= 32
assert args.mc >= 2 and args.mc % 2 == 0

OUT = Path("results/E22_task_capacity") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

M2_SOURCE = Path(
    "results/E14_rna_all/M2_20261126_115514"
)

METHODS = [
    "OldRNA64",
    "OldRNA64_multiscale",
    "NB64_multiscale",
    "ZscoreHVG512",
    "UploadedPCA512_RMS",
    "scGPT512",
    "scGPT512_dual",
    "HybridRNA_multiscale"
]

RAW = "OldRNA64_multiscale"
SEM = "scGPT512_dual"

DIMS = [
    d for d in [4, 8, 16, 32, 64, 128, 256, 512]
    if d <= args.max_dim
]

WIDTH = 16
BLOCK = 4
NB = WIDTH // BLOCK

BUDGETS = [12, 16, 24]

CURVES = []
HIER = []
COMP = []
DYNAMIC = []
WIDTHS = []

# ========================================
# 2. Locate BRCA1 completed experiments
# ========================================

root = Path("results/E14_brca1")

candidates = sorted(
    root.glob("BRCA1_coarse_*/summary.csv"),
    reverse=True
)

BRCA_SOURCE = None

for p in candidates:

    folder = p.parent

    if not (folder / "aligned_metadata.csv").exists():
        continue

    complete = all(
        (
            folder /
            f"{method}_{seed}_features.npz"
        ).exists()
        for method in METHODS
        for seed in args.seeds
    )

    if complete:
        BRCA_SOURCE = folder
        break

assert BRCA_SOURCE is not None, (
    "No complete BRCA1 E14 results found"
)

print("M2:", M2_SOURCE)
print("BRCA1:", BRCA_SOURCE)
print("Output:", OUT)


# ========================================
# 3. Common functions
# ========================================

def rms(x):

    x = np.asarray(x, dtype=np.float64)

    return x / max(
        np.sqrt(np.mean(x*x)), 1e-12
    )


def entropy(p):

    return -np.sum(
        p * np.log(np.maximum(p, 1e-300)),
        axis=-1
    )


def encode_labels(labels, valid):

    labels = np.asarray(labels)

    classes, codes = np.unique(
        labels[valid],
        return_inverse=True
    )

    y = np.full(
        len(labels), -1, dtype=np.int64
    )

    y[valid] = codes

    return y, classes


def fit_gmm(z, k, seed):

    return GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=args.n_init,
        max_iter=300,
        random_state=seed
    ).fit(z)


def fit_pca(z, seed):

    d = min(
        args.max_dim,
        z.shape[1],
        z.shape[0] - 1
    )

    return PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)


def load_features(source, method, seed, ids):

    path = source / (
        f"{method}_{seed}_features.npz"
    )

    assert path.exists(), path

    with np.load(path, allow_pickle=False) as f:

        z = f["embedding"]

        bc = f["barcode"].astype(str)

    assert len(bc) == len(ids)
    assert len(set(bc)) == len(bc)
    assert set(bc) == set(ids)

    order = pd.Index(bc).get_indexer(ids)

    assert (order >= 0).all()

    z = z[order].astype(np.float64)

    assert np.isfinite(z).all()

    return z


def correctness(y, pred, valid):

    yy = y[valid]

    _, pp = np.unique(
        np.asarray(pred)[valid],
        return_inverse=True
    )

    table = np.zeros(
        (yy.max()+1, pp.max()+1),
        dtype=np.int64
    )

    np.add.at(table, (yy, pp), 1)

    rr, cc = linear_sum_assignment(-table)

    mapping = np.full(
        table.shape[1], -1,
        dtype=np.int64
    )

    mapping[cc] = rr

    return mapping[pp] == yy


def metrics(y, pred, valid):

    pred = np.asarray(pred)

    return {
        "ARI": adjusted_rand_score(
            y[valid], pred[valid]
        ),

        "NMI": normalized_mutual_info_score(
            y[valid], pred[valid]
        ),

        "accuracy": correctness(
            y, pred, valid
        ).mean()
    }


# ========================================
# 4. M2 reference labels
# ========================================

src = Path("scripts/E08_graph.py").read_text()

marker = "for seed in SEEDS:"

assert src.count(marker) == 1

prefix = src.split(marker, 1)[0]

prefix = prefix.replace(
    "results/E08_graph",
    "results/E22_task_capacity/_m2_context"
)

ctx = {
    "__name__": "__main__",
    "__file__": "scripts/E08_graph.py"
}

exec(
    compile(prefix, "M2_context", "exec"),
    ctx
)

m2_ids = np.asarray(
    ctx["barcodes"]
).astype(str)

m2_valid = np.asarray(
    ctx["valid"]
).astype(bool)

m2_y, m2_classes = encode_labels(
    ctx["y"], m2_valid
)

assert len(m2_ids) == 1848
assert m2_valid.sum() == 1630
assert len(m2_classes) == 4

del ctx

print("M2 labels: PASS")


# ========================================
# 5. BRCA1 reference labels
# ========================================

brca = pd.read_csv(
    BRCA_SOURCE / "aligned_metadata.csv",
    dtype={"barcode": str}
)

assert brca.barcode.is_unique

brca_ids = brca.barcode.to_numpy()

coarse = brca["annot_type"]
fine = brca["fine_annot_type"]

cv = (
    coarse.notna()
    & coarse.astype(str).str.strip().ne("")
).to_numpy()

fv = (
    fine.notna()
    & fine.astype(str).str.strip().ne("")
).to_numpy()

cy, cc = encode_labels(
    coarse.astype(str), cv
)

fy, fc = encode_labels(
    fine.astype(str), fv
)

assert len(cc) == 4
assert len(fc) == 20

print("BRCA1 labels: PASS")

DATASETS = [
    (
        "M2",
        M2_SOURCE,
        m2_ids,
        [
            ("M2_K4", m2_y, m2_valid, 4)
        ]
    ),

    (
        "BRCA1",
        BRCA_SOURCE,
        brca_ids,
        [
            ("BRCA1_K4", cy, cv, 4),
            ("BRCA1_K20", fy, fv, 20)
        ]
    )
]


# ========================================
# 6. E22-A: Annotation hierarchy
# ========================================

both = cv & fv

table = pd.crosstab(
    fine[both], coarse[both]
)

table.to_csv(
    OUT / "annotation_hierarchy.csv"
)

joint = table.to_numpy(dtype=float)

joint /= joint.sum()

pf = joint.sum(axis=1)

pc = joint.sum(axis=0)

conditional = joint / np.maximum(
    pf[:, None], 1e-300
)

hc = float(entropy(pc))

hcf = float(
    np.dot(pf, entropy(conditional))
)

purity = (
    table.max(axis=1).sum()
    / table.to_numpy().sum()
)

print("\n===== E22-A HIERARCHY =====")

print(table.to_string())

print("H(Coarse):", hc)

print("H(Coarse | Fine):", hcf)

print("Fine-to-coarse purity:", purity)

pd.DataFrame([{
    "H_coarse": hc,
    "H_coarse_given_fine": hcf,
    "hierarchy_purity": purity
}]).to_csv(
    OUT / "hierarchy_entropy.csv",
    index=False
)


# ========================================
# 7. E22-B: Hierarchical cluster merging
# ========================================

def merge_clusters(z, pred, target=4):

    groups = {}

    for c in np.unique(pred):

        idx = np.flatnonzero(pred == c)

        groups[int(c)] = (
            idx,
            len(idx),
            z[idx].mean(axis=0)
        )

    assert len(groups) >= target

    counter = int(np.max(pred)) + 1

    while len(groups) > target:

        keys = sorted(groups)

        best = None

        for i, a in enumerate(keys):

            for b in keys[i+1:]:

                ia, na, ma = groups[a]
                ib, nb, mb = groups[b]

                cost = (
                    na * nb / (na + nb)
                    * np.sum((ma-mb)**2)
                )

                candidate = (cost, a, b)

                if best is None or candidate < best:

                    best = candidate

        _, a, b = best

        ia, na, ma = groups.pop(a)
        ib, nb, mb = groups.pop(b)

        groups[counter] = (
            np.concatenate([ia, ib]),
            na + nb,
            (na*ma + nb*mb)/(na+nb)
        )

        counter += 1

    merged = np.empty(
        len(pred), dtype=np.int64
    )

    for j, (idx, _, _) in enumerate(groups.values()):

        merged[idx] = j

    return merged


def oracle_merge(pred):

    mapped = np.full(
        len(pred), -1, dtype=np.int64
    )

    for c in np.unique(pred):

        mask = cv & (pred == c)

        if mask.any():

            label = np.bincount(
                cy[mask], minlength=4
            ).argmax()

            mapped[pred == c] = label

    return {
        "ARI": adjusted_rand_score(
            cy[cv], mapped[cv]
        ),

        "NMI": normalized_mutual_info_score(
            cy[cv], mapped[cv]
        ),

        "accuracy": (
            cy[cv] == mapped[cv]
        ).mean()
    }


# ========================================
# 8. Exact partial GMM posterior
# ========================================

def indices(a, b):

    return np.r_[
        np.arange(a*BLOCK),
        WIDTH + np.arange(b*BLOCK)
    ].astype(np.int64)


def next_block(a, b, branch):

    if branch == 0:

        return np.arange(
            a*BLOCK, (a+1)*BLOCK
        )

    return WIDTH + np.arange(
        b*BLOCK, (b+1)*BLOCK
    )


def marginal_posterior(z, model, idx):

    cov = model.covariances_[
        np.ix_(idx, idx)
    ]

    L = np.linalg.cholesky(cov)

    x = solve_triangular(
        L, z[:, idx].T,
        lower=True
    ).T

    m = solve_triangular(
        L, model.means_[:, idx].T,
        lower=True
    ).T

    score = (
        x @ m.T
        - 0.5*(m*m).sum(axis=1)
        + np.log(model.weights_)
    )

    return softmax(score, axis=1)


# ========================================
# 9. Conditional information gain
# ========================================

def conditional_means(model, S, B):

    cov = model.covariances_

    SS = cov[np.ix_(S, S)]
    SB = cov[np.ix_(S, B)]
    BB = cov[np.ix_(B, B)]

    beta = np.linalg.solve(SS, SB)

    conditional_cov = BB - SB.T @ beta

    conditional_cov = (
        conditional_cov
        + conditional_cov.T
    ) / 2

    mu = (
        model.means_[:, B]
        - model.means_[:, S] @ beta
    )

    L = np.linalg.cholesky(
        conditional_cov
    )

    return solve_triangular(
        L, mu.T, lower=True
    ).T


def expected_gain(p, means, rng):

    k, d = means.shape

    eps = rng.normal(
        size=(k, args.mc//2, d)
    )

    eps = np.concatenate(
        [eps, -eps], axis=1
    )

    samples = (
        means[:, None, :] + eps
    ).reshape(-1, d)

    delta = (
        samples[:, None, :]
        - means[None, :, :]
    )

    loglik = -0.5 * (
        delta**2
    ).sum(axis=2)

    loglik -= loglik.max(
        axis=1, keepdims=True
    )

    likelihood = np.exp(loglik)

    gen = np.repeat(
        np.arange(k), args.mc
    )

    own = loglik[
        np.arange(len(samples)), gen
    ]

    results = []

    for start in range(0, len(p), 256):

        q = p[start:start+256]

        mixture = q @ likelihood.T

        ratio = (
            own[None, :]
            - np.log(
                np.maximum(mixture, 1e-300)
            )
        )

        per_class = ratio.reshape(
            len(q), k, args.mc
        ).mean(axis=2)

        gain = (
            q * per_class
        ).sum(axis=1)

        results.append(
            np.maximum(gain, 0.0)
        )

    return np.concatenate(results)


def prepare_states(z, model, seed):

    P = {}
    G = {}

    rng = np.random.default_rng(seed+5000)

    for a in range(1, NB+1):

        for b in range(1, NB+1):

            S = indices(a, b)

            p = marginal_posterior(
                z, model, S
            )

            P[(a, b)] = p

            for branch in [0, 1]:

                if [a, b][branch] >= NB:
                    continue

                B = next_block(a, b, branch)

                means = conditional_means(
                    model, S, B
                )

                G[(a, b, branch)] = (
                    expected_gain(
                        p, means, rng
                    )
                )

    error = np.max(
        np.abs(
            P[(NB, NB)]
            - model.predict_proba(z)
        )
    )

    assert error < 1e-6, error

    print(
        "Posterior reconstruction error:",
        error,
        flush=True
    )

    return P, G


# ========================================
# 10. Dynamic budget allocation
# ========================================

def allocate(P, G, strategy):

    n = len(P[(1,1)])

    state = np.ones(
        (n,2), dtype=np.int64
    )

    heap = []

    def priority(i):

        a, b = state[i]

        allowed = [
            j for j in [0,1]
            if state[i,j] < NB
        ]

        if not allowed:
            return None

        if strategy == "Information":

            branch = max(
                allowed,
                key=lambda j:
                    G[(a,b,j)][i]
            )

            score = G[(a,b,branch)][i]

        elif strategy == "Entropy":

            branch = min(
                allowed,
                key=lambda j: state[i,j]
            )

            score = entropy(
                P[(a,b)][i]
            )

        else:
            raise ValueError(strategy)

        return (-float(score), i, branch)

    for i in range(n):

        heapq.heappush(
            heap, priority(i)
        )

    total = n*2

    snapshots = {}

    for budget in BUDGETS:

        target = n*budget//BLOCK

        while total < target:

            _, i, j = heapq.heappop(heap)

            state[i,j] += 1

            total += 1

            item = priority(i)

            if item is not None:

                heapq.heappush(
                    heap, item
                )

        assert state.sum()*BLOCK == n*budget

        snapshots[budget] = state.copy()

    return snapshots


def dynamic_eval(
    task, method, seed, budget,
    state, P, y, valid, ids,
    save=False
):

    full = P[(NB,NB)]

    q = np.empty_like(full)

    for a in range(1,NB+1):

        for b in range(1,NB+1):

            mask = (
                (state[:,0] == a)
                & (state[:,1] == b)
            )

            q[mask] = P[(a,b)][mask]

    pred = q.argmax(axis=1)

    kl = (
        full * (
            np.log(
                np.maximum(full, 1e-300)
            )
            - np.log(
                np.maximum(q, 1e-300)
            )
        )
    ).sum(axis=1)

    d = state*BLOCK

    DYNAMIC.append({
        "task": task,
        "method": method,
        "seed": seed,
        "budget": budget,

        **metrics(y, pred, valid),

        "raw_dim": d[:,0].mean(),

        "semantic_dim": d[:,1].mean(),

        "total_dim": d.sum(axis=1).mean(),

        "std_dim": d.sum(axis=1).std(),

        "entropy": entropy(q).mean(),

        "full_KL": kl.mean(),

        "full_agreement": (
            pred == full.argmax(axis=1)
        ).mean()
    })

    if save:

        unique, counts = np.unique(
            d, axis=0,
            return_counts=True
        )

        for pair, num in zip(unique, counts):

            WIDTHS.append({
                "task": task,
                "method": method,
                "seed": seed,
                "budget": budget,
                "raw_dim": pair[0],
                "semantic_dim": pair[1],
                "fraction": num/len(d)
            })

        np.savez_compressed(
            OUT / (
                f"{task}_{seed}_"
                f"{method}{budget}.npz"
            ),

            barcode=ids,

            raw_dim=d[:,0],

            semantic_dim=d[:,1],

            posterior=q
        )


# ========================================
# 11. Save progress
# ========================================

def save_progress():

    for filename, rows in [
        ("capacity_curves.csv", CURVES),
        ("hierarchy.csv", HIER),
        ("complementarity.csv", COMP),
        ("dynamic_metrics.csv", DYNAMIC),
        ("dimension_distribution.csv", WIDTHS)
    ]:

        pd.DataFrame(rows).to_csv(
            OUT / filename,
            index=False
        )


# ========================================
# 12. Main experiment
# ========================================

with threadpool_limits(limits=args.threads):

    for dataset, source, ids, tasks in DATASETS:

        n = len(ids)

        for seed in args.seeds:

            print(
                "\n=====", dataset,
                "SEED", seed, "=====",
                flush=True
            )

            nested = {}

            for method in METHODS:

                z = load_features(
                    source, method, seed, ids
                )

                nested[method] = fit_pca(
                    z, seed
                )

            pred32 = {}

            for task, y, valid, k in tasks:

                print(
                    "\nTASK:", task,
                    flush=True
                )

                # E22-C: Capacity curves

                for method, z in nested.items():

                    for d in DIMS:

                        if d > z.shape[1]:
                            continue

                        x = rms(z[:,:d])

                        km = KMeans(
                            n_clusters=k,
                            n_init=30,
                            random_state=seed
                        ).fit_predict(x)

                        gm = fit_gmm(
                            x, k, seed
                        ).predict(x)

                        for head, pred in [
                            ("KM", km),
                            ("GMM", gm)
                        ]:

                            CURVES.append({
                                "task": task,
                                "method": method,
                                "head": head,
                                "seed": seed,
                                "dimension": d,
                                **metrics(y, pred, valid)
                            })

                        if d == 32:

                            pred32[(task,method)] = gm

                    print(
                        "Capacity:", method,
                        "DONE",
                        flush=True
                    )

                # E22-D: Complementarity

                cr = correctness(
                    y, pred32[(task,RAW)], valid
                )

                cs = correctness(
                    y, pred32[(task,SEM)], valid
                )

                COMP.append({
                    "task": task,
                    "seed": seed,

                    "both_correct": (
                        cr & cs
                    ).mean(),

                    "raw_only": (
                        cr & ~cs
                    ).mean(),

                    "semantic_only": (
                        ~cr & cs
                    ).mean(),

                    "both_wrong": (
                        ~cr & ~cs
                    ).mean(),

                    "oracle_accuracy": (
                        cr | cs
                    ).mean()
                })

                # E22-E: Two-source dynamic capacity

                raw = rms(
                    nested[RAW][:,:WIDTH]
                )

                sem = rms(
                    nested[SEM][:,:WIDTH]
                )

                z = np.column_stack(
                    [raw,sem]
                )

                assert z.shape == (n,32)

                model = fit_gmm(
                    z, k, seed
                )

                P,G = prepare_states(
                    z, model, seed
                )

                full = np.full(
                    (n,2), NB,
                    dtype=np.int64
                )

                dynamic_eval(
                    task,"Full32",seed,32,
                    full,P,y,valid,ids
                )

                info = allocate(
                    P,G,"Information"
                )

                ent = allocate(
                    P,G,"Entropy"
                )

                rng = np.random.default_rng(
                    seed+8000
                )

                for budget in BUDGETS:

                    blocks = budget//BLOCK

                    # All feasible fixed allocations

                    for a in range(1,NB+1):

                        b = blocks-a

                        if not 1 <= b <= NB:
                            continue

                        fixed = np.tile(
                            [a,b],(n,1)
                        )

                        dynamic_eval(
                            task,
                            f"Fixed_R{a*4}_S{b*4}",
                            seed,budget,
                            fixed,P,y,valid,ids
                        )

                    dynamic_eval(
                        task,"Information",
                        seed,budget,
                        info[budget],P,y,valid,
                        ids,save=True
                    )

                    dynamic_eval(
                        task,"Entropy",
                        seed,budget,
                        ent[budget],P,y,valid,
                        ids,save=True
                    )

                    for rep in range(10):

                        shuffled = info[budget][
                            rng.permutation(n)
                        ]

                        dynamic_eval(
                            task,"Shuffle",
                            seed,budget,
                            shuffled,P,y,valid,
                            ids
                        )

                    print(
                        "Budget:", budget,
                        "Raw dimension:",
                        info[budget][:,0].mean()*4,
                        "Semantic dimension:",
                        info[budget][:,1].mean()*4,
                        flush=True
                    )

                save_progress()

            # E22-B: BRCA hierarchical merging

            if dataset == "BRCA1":

                for method in METHODS:

                    x = rms(
                        nested[method][:,:32]
                    )

                    p4 = pred32[
                        ("BRCA1_K4",method)
                    ]

                    p20 = pred32[
                        ("BRCA1_K20",method)
                    ]

                    merged = merge_clusters(
                        x,p20,4
                    )

                    for name,pred in [
                        ("Direct4",p4),
                        ("Merge20to4",merged)
                    ]:

                        HIER.append({
                            "method": method,
                            "seed": seed,
                            "strategy": name,
                            **metrics(cy,pred,cv)
                        })

                    HIER.append({
                        "method": method,
                        "seed": seed,
                        "strategy": "Oracle20to4",
                        **oracle_merge(p20)
                    })

            save_progress()


# ========================================
# 13. Summary
# ========================================

curves = pd.DataFrame(CURVES)

summary = curves.groupby(
    ["task","method","head","dimension"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean")
).reset_index()

summary.to_csv(
    OUT / "capacity_summary.csv",
    index=False
)

best = summary.loc[
    summary.groupby(
        ["task","method","head"]
    ).ARI.idxmax()
]

best = best.sort_values(
    ["task","ARI"],
    ascending=[True,False]
)

best.to_csv(
    OUT / "best_capacities.csv",
    index=False
)

print("\n===== E22-C BEST CAPACITIES =====")

print(best.round(4).to_string(index=False))


h = pd.DataFrame(HIER).groupby(
    ["method","strategy"]
)[["ARI","NMI","accuracy"]].mean()

h.to_csv(
    OUT / "hierarchy_summary.csv"
)

print("\n===== E22-B HIERARCHICAL MERGING =====")

print(h.round(4).to_string())


c = pd.DataFrame(COMP).groupby(
    "task"
)[[
    "both_correct",
    "raw_only",
    "semantic_only",
    "both_wrong",
    "oracle_accuracy"
]].mean()

c.to_csv(
    OUT / "complementarity_summary.csv"
)

print("\n===== E22-D COMPLEMENTARITY =====")

print(c.round(4).to_string())


d = pd.DataFrame(DYNAMIC)

cols = [
    "ARI","NMI","accuracy",
    "raw_dim","semantic_dim",
    "total_dim","std_dim",
    "entropy","full_KL",
    "full_agreement"
]

seed_summary = d.groupby(
    ["task","budget","method","seed"]
)[cols].mean().reset_index()

s = seed_summary.groupby(
    ["task","budget","method"]
)[cols].mean()

s["ARI_std"] = seed_summary.groupby(
    ["task","budget","method"]
).ARI.std()

s.to_csv(
    OUT / "dynamic_summary.csv"
)

print("\n===== E22-E DYNAMIC CAPACITY =====")

print(s.round(4).to_string())

print("\nFinished:", OUT)

