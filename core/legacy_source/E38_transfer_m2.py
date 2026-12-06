import ast
import os
import math

from collections import Counter
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ========================================
# 1. Frozen configurations
# ========================================

DMAX = 32
REG = 1e-3
STEPS = 64
CHECKPOINTS = [64]

AVG = 8
SEEDS = [42,123,2026]

OUT = Path("results/E38_transfer") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

BRCA = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

M2 = Path(
    "results/E14_rna_all/M2_20261126_115514"
)

TASKS = [("M2_K4", M2, 4)]

# ========================================
# 2. Import original functions
# ========================================

def import_functions(path,names):

    tree = ast.parse(
        Path(path).read_text()
    )

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(
                body=nodes,
                type_ignores=[]
            ),
            path,
            "exec"
        ),
        globals()
    )


import_functions(
    "scripts/E33_region_dimension.py",
    ["whiten","align","vote"]
)

import_functions(
    "scripts/E35_subspace.py",
    ["free_mask","run"]
)

# ========================================
# 3. Feature alignment
# ========================================

def feature_path(root,method,seed):

    path = root / (
        f"{method}_{seed}_features.npz"
    )

    assert path.exists(), path

    return path


def read_feature(root,method,seed,ids=None):

    path = feature_path(
        root,method,seed
    )

    with np.load(
        path,allow_pickle=True
    ) as f:

        bc = f["barcode"].astype(str)
        z = f["embedding"].astype(np.float64)

    assert len(set(bc)) == len(bc)
    assert len(z)==len(bc)

    if ids is not None:

        assert set(ids)==set(bc)

        idx = pd.Index(bc).get_indexer(ids)

        assert (idx>=0).all()

        z = z[idx]
        bc = ids

    assert np.isfinite(z).all()

    return z,bc


def nested(z,seed):

    d = min(128,z.shape[1],len(z)-1)

    return PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)


def rms(z):

    return z / max(
        np.sqrt(np.mean(z*z)),
        1e-12
    )


def fit_gmm(z,k,seed):

    z = rms(z)

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=5 if k==20 else 10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    return gmm.predict_proba(z)

# ========================================
# 4. Reference labels: evaluation only
# ========================================

def read_brca_labels(ids,k):

    meta = pd.read_csv(
        BRCA/"aligned_metadata.csv",
        dtype={"barcode":str}
    ).set_index("barcode")

    col = (
        "fine_annot_type"
        if k==20
        else "annot_type"
    )

    y = pd.Categorical(
        meta.loc[ids,col]
    ).codes

    assert (y>=0).all()
    assert len(np.unique(y))==k

    return y,y>=0


def read_m2_labels(ids):

    import re
    import unicodedata

    path = Path(
        "data/geo/raw/"
        "GSM6592049_M2_pathologist_annotations.csv.gz"
    )

    assert path.exists(), path

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    barcode_col = max(
        df.columns,
        key=lambda c: df[c].str.strip().isin(ids).sum()
    )

    df[barcode_col] = df[barcode_col].str.strip()

    assert df[barcode_col].is_unique
    assert df[barcode_col].isin(ids).sum() == len(ids)

    label_col = "Annotations"

    assert label_col in df.columns

    def clean(s):

        s = unicodedata.normalize(
            "NFKC", str(s)
        ).casefold()

        s = "".join(
            c for c in s
            if unicodedata.category(c) != "Cf"
        )

        s = s.replace("tumour", "tumor")

        s = re.sub(r"[\W_]+", " ", s)

        return s.strip()

    aliases = {

        "tumor cells": "tumor cells",
        "tumor cell": "tumor cells",
        "tumor": "tumor cells",

        "adipose": "adipose",
        "adipose tissue": "adipose",
        "adipose cells": "adipose",
        "adipocytes": "adipose",
        "fat": "adipose",
        "fat tissue": "adipose",
        "fat cells": "adipose",

        "fibrous stroma": "fibrous stroma",
        "fibrous tissue": "fibrous stroma",
        "fibrotic stroma": "fibrous stroma",
        "fibrosis": "fibrous stroma",
        "fibrotic tissue": "fibrous stroma",

        "inflammation stroma": "inflammation stroma",
        "inflammatory stroma": "inflammation stroma",
        "inflamed stroma": "inflammation stroma",
        "inflamation stroma": "inflammation stroma",
        "stromal inflammation": "inflammation stroma",
        "stroma inflammation": "inflammation stroma",
        "stroma with inflammation": "inflammation stroma",
        "inflammation": "inflammation stroma"
    }

    raw = df.set_index(
        barcode_col
    )[label_col].reindex(ids).fillna("")

    normalized = raw.map(clean)

    mapped = normalized.map(aliases)

    print("\n===== M2 LABEL AUDIT =====")

    for value, count in raw.value_counts().items():

        key = clean(value)

        print(
            repr(value),
            "->", repr(key),
            "->", aliases.get(key, "EXCLUDED"),
            "N =", count
        )

    expected = {
        "adipose": 259,
        "tumor cells": 312,
        "fibrous stroma": 206,
        "inflammation stroma": 853
    }

    counts = mapped.value_counts().to_dict()

    print("\nMapped counts:", counts)

    assert counts == expected, (
        "Unexpected label mapping. "
        "Inspect M2 LABEL AUDIT above."
    )

    valid = mapped.notna().to_numpy()

    y = np.full(
        len(ids), -1, dtype=int
    )

    y[valid] = pd.Categorical(
        mapped[valid]
    ).codes

    assert valid.sum() == 1630
    assert len(np.unique(y[valid])) == 4

    print("M2 valid labels:", valid.sum())

    return y, valid

# ========================================
# 5. Capacity permutation bank
# ========================================

def permutation_bank(dims,seed):

    rng = np.random.default_rng(seed)

    total = math.factorial(len(dims))

    for n in Counter(dims.tolist()).values():

        total //= math.factorial(n)

    limit = min(
        4096,total-1
    )

    seen = {tuple(dims)}

    bank = []

    for _ in range(max(1000,limit*20)):

        if len(bank)>=limit:
            break

        d = rng.permutation(dims)

        key = tuple(d)

        if key not in seen:

            seen.add(key)
            bank.append(d)

    return bank

# ========================================
# 6. Capacity expert
# ========================================

def fit_expert(y,qr,dims=None):

    snapshots,_ = run(
        y,
        qr,
        qr,
        AVG,
        kind="free",
        lam=0.,
        fixed_dims=dims
    )

    return snapshots[STEPS]

# ========================================
# 7. Cross-bank model selection
# ========================================

def cross_bank(y,qh,qr,dynamic,seed):

    dims = dynamic["dims"]

    pool = permutation_bank(
        dims,seed+36000+AVG
    )

    # K4 can have far fewer permutations.

    n = min(16,len(pool)//2)

    if n==0:

        p = dynamic["posterior"]

        return vote(qh,p),0,0,np.nan

    pool = np.stack(pool)

    # Random candidate bank.

    candidate_dims = pool[:n]

    # Separate reference bank:
    # no duplicated capacity allocation.

    remaining = pool[n:]

    mass = qr.mean(axis=0)

    target = mass@dims

    order = np.argsort(
        np.abs(remaining@mass-target),
        kind="stable"
    )

    reference_dims = remaining[
        order[:n]
    ]

    candidate = []

    reference = []

    for d in candidate_dims:

        p = fit_expert(
            y,qr,d
        )["posterior"]

        candidate.append(
            vote(qh,p)
        )

    for d in reference_dims:

        p = fit_expert(
            y,qr,d
        )["posterior"]

        reference.append(
            vote(qh,p)
        )

    A = np.array([
        [
            adjusted_rand_score(
                a.argmax(axis=1),
                b.argmax(axis=1)
            )
            for b in reference
        ]
        for a in candidate
    ])

    score = A.mean(axis=1)

    index = int(score.argmax())

    return (
        candidate[index],
        len(candidate),
        len(reference),
        score[index]
    )

# ========================================
# 8. Evaluation
# ========================================

records = []


def evaluate(task,name,q,ytrue,valid,seed,
             **extra):

    pred = q.argmax(axis=1)

    row = {
        "task":task,
        "method":name,
        "seed":seed,
        "ARI":adjusted_rand_score(
            ytrue[valid],pred[valid]
        ),
        "NMI":normalized_mutual_info_score(
            ytrue[valid],pred[valid]
        ),
        "AMI":adjusted_mutual_info_score(
            ytrue[valid],pred[valid]
        ),
        "clusters":len(np.unique(pred)),
        "valid_clusters":len(
            np.unique(pred[valid])
        ),
        "min_size":np.bincount(
            pred,minlength=K
        ).min(),
        **extra
    }

    records.append(row)

    print(
        task,seed,name,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        "K",row["clusters"],
        flush=True
    )

    np.savez_compressed(
        OUT/f"{task}_{name}_{seed}.npz",
        barcode=ids,
        posterior=q,
        prediction=pred
    )

# ========================================
# 9. Run frozen protocol
# ========================================

with threadpool_limits(limits=4):

    for task,root,k in TASKS:

        K = k

        for seed in SEEDS:

            raw,ids = read_feature(
                root,
                "OldRNA64_multiscale",
                seed
            )

            N = len(ids)

            hybrid,_ = read_feature(
                root,
                "HybridRNA_multiscale",
                seed,ids
            )

            r = nested(raw,seed)
            h = nested(hybrid,seed)

            qr = fit_gmm(
                r[:,:8],K,seed
            )

            qh = fit_gmm(
                h[:,:16],K,seed
            )

            y = whiten(
                r[:,:DMAX],qr
            )

            fixed = fit_expert(
                y,qr,
                np.full(K,AVG)
            )

            dynamic = fit_expert(
                y,qr
            )

            qcross,nc,nr,score = cross_bank(
                y,qh,qr,dynamic,seed
            )

            # Labels are not read until
            # all model predictions are ready.

            if task.startswith("BRCA1"):

                ytrue,valid = read_brca_labels(
                    ids,K
                )

            else:

                ytrue,valid = read_m2_labels(
                    ids
                )

            methods = {

                "OriginalRaw":qr,

                "OriginalHybrid":qh,

                "OriginalHR":vote(qh,qr),

                "FixedHR":vote(
                    qh,fixed["posterior"]
                ),

                "DynamicHR":vote(
                    qh,dynamic["posterior"]
                )
            }

            for name,q in methods.items():

                evaluate(
                    task,name,q,
                    ytrue,valid,seed
                )

            evaluate(
                task,"CrossBankHR",
                qcross,ytrue,valid,seed,
                candidate_count=nc,
                reference_count=nr,
                stability=score
            )

            print(
                "Dynamic dimensions:",
                dynamic["dims"].tolist()
            )

            print(
                "Expert bank sizes:",nc,nr
            )

            pd.DataFrame(records).to_csv(
                OUT/"metrics.csv",
                index=False
            )

# ========================================
# 10. Summary
# ========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["task","method"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    runs=("ARI","size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E38 TRANSFER =====")

print(
    summary.sort_values(
        ["task","ARI"],
        ascending=[True,False]
    ).round(5).to_string(index=False)
)

pivot = summary.pivot(
    index="task",
    columns="method",
    values="ARI"
)

pivot["DynamicGain"] = (
    pivot["DynamicHR"]-pivot["FixedHR"]
)

pivot["SelectionGain"] = (
    pivot["CrossBankHR"]-pivot["DynamicHR"]
)

pivot["TotalGain"] = (
    pivot["CrossBankHR"]-pivot["OriginalHR"]
)

print("\n===== TRANSFER GAINS =====")

print(pivot.round(5).to_string())

pivot.to_csv(
    OUT/"transfer_gains.csv"
)

print("\nFinished:",OUT)
