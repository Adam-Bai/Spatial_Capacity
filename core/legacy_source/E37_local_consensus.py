from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

# ==========================================
# 1. Configuration
# ==========================================

K = 20

SEEDS = [42, 123, 2026]
BUDGETS = [8, 12]

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E37_local_consensus") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels >= 0).all()
assert len(np.unique(labels)) == K

records = []
diagnostics = []
candidate_records = []

# ==========================================
# 2. Load E36 posterior bank
# ==========================================

def load_bank(arm, avg, seed):

    bank = []

    for rep in range(16):

        name = f"{arm}{rep:02d}"

        path = E36 / (
            f"{name}_B{avg}_{seed}.npz"
        )

        with np.load(
            path, allow_pickle=True
        ) as f:

            bc = f["barcode"].astype(str)

            assert len(set(bc)) == N

            index = pd.Index(bc).get_indexer(ids)

            assert (index >= 0).all()

            q = f["posterior"][index]
            raw = f["raw_posterior"][index]
            dims = f["dimensions"].astype(int)

        assert q.shape == (N, K)
        assert raw.shape == (N, K)

        assert np.isfinite(q).all()
        assert np.isfinite(raw).all()

        assert dims.sum() == K * avg

        bank.append({
            "name": name,
            "HR": q,
            "Raw": raw,
            "dims": dims
        })

    return bank


# ==========================================
# 3. Label-free agreement
# ==========================================

def agreement(bank_a, bank_b, head):

    pa = [
        b[head].argmax(axis=1)
        for b in bank_a
    ]

    pb = [
        b[head].argmax(axis=1)
        for b in bank_b
    ]

    return np.array([
        [
            adjusted_rand_score(a, b)
            for b in pb
        ]
        for a in pa
    ])


def medoid(bank, head):

    A = agreement(bank, bank, head)

    score = (
        A.sum(axis=1) - np.diag(A)
    ) / (len(bank) - 1)

    i = int(score.argmax())

    return i, A, score


# ==========================================
# 4. Local posterior consensus
# ==========================================

def align(anchor, q):

    rows, cols = linear_sum_assignment(
        -(anchor.T @ q)
    )

    out = np.zeros_like(q)

    out[:, rows] = q[:, cols]

    return out


def local_consensus(
    bank, center, A, neighbors
):

    order = np.argsort(
        -A[center],
        kind="stable"
    )

    order = [
        i for i in order
        if i != center
    ]

    selected = (
        [center] + order[:neighbors-1]
    )

    anchor = bank[center]["HR"]

    qs = [
        align(anchor, bank[i]["HR"])
        for i in selected
    ]

    q = np.mean(qs, axis=0)

    return q, [
        bank[i]["name"]
        for i in selected
    ]


# ==========================================
# 5. Evaluation only
# ==========================================

def evaluate(name, q, avg, seed,
             selected=""):

    pred = q.argmax(axis=1)

    counts = np.bincount(
        pred, minlength=K
    )

    row = {

        "method": name,
        "budget": avg,
        "seed": seed,

        "ARI": adjusted_rand_score(
            labels, pred
        ),

        "NMI": normalized_mutual_info_score(
            labels, pred
        ),

        "AMI": adjusted_mutual_info_score(
            labels, pred
        ),

        "clusters": len(np.unique(pred)),
        "min_size": counts.min(),
        "selected": str(selected)
    }

    records.append(row)

    np.savez_compressed(
        OUT / f"{name}_B{avg}_{seed}.npz",
        barcode=ids,
        posterior=q,
        prediction=pred
    )

    print(
        seed, name, avg,
        "ARI", round(row["ARI"], 5),
        "K", row["clusters"],
        "min_size", row["min_size"],
        flush=True
    )


# ==========================================
# 6. Cross-bank stability selection
# ==========================================

def cross_select(candidates, reference, head):

    A = agreement(
        candidates, reference, head
    )

    # Exclude identical allocations.

    for i, a in enumerate(candidates):

        for j, b in enumerate(reference):

            if np.array_equal(
                a["dims"], b["dims"]
            ):

                A[i, j] = np.nan

    assert np.isfinite(A).any(axis=1).all()

    score = np.nanmean(
        A, axis=1
    )

    center = int(score.argmax())

    return center, score


# ==========================================
# 7. Main experiment
# ==========================================

for seed in SEEDS:

    for avg in BUDGETS:

        R = load_bank(
            "Random", avg, seed
        )

        M = load_bank(
            "Matched", avg, seed
        )

        for arm, bank in [
            ("Random", R),
            ("Matched", M)
        ]:

            for head in ["Raw", "HR"]:

                center, A, score = medoid(
                    bank, head
                )

                selected = bank[center]

                evaluate(
                    f"{arm}_{head}Medoid",
                    selected["HR"],
                    avg, seed,
                    selected["name"]
                )

                # Local consensus.

                for neighbors in [3, 5, 8]:

                    q, names = local_consensus(
                        bank,
                        center,
                        A,
                        neighbors
                    )

                    evaluate(
                        f"{arm}_{head}Local{neighbors}",
                        q,
                        avg, seed,
                        names
                    )

                # Diagnostic only:
                # labels do not affect selection.

                aris = np.array([
                    adjusted_rand_score(
                        labels,
                        b["HR"].argmax(axis=1)
                    )
                    for b in bank
                ])

                diagnostics.append({
                    "arm": arm,
                    "head": head,
                    "seed": seed,
                    "budget": avg,

                    "spearman":
                        spearmanr(score, aris).statistic,

                    "medoid_ARI": aris[center],
                    "bank_mean_ARI": aris.mean(),
                    "bank_best_ARI": aris.max()
                })

                for j,b in enumerate(bank):

                    candidate_records.append({
                        "arm": arm,
                        "head": head,
                        "seed": seed,
                        "budget": avg,
                        "expert": b["name"],
                        "agreement": score[j],
                        "ARI": aris[j]
                    })

        # Independent capacity-bank comparison.
        # Same tissue data, distinct allocations.

        for name, cand, ref in [
            ("RandomCross", R, M),
            ("MatchedCross", M, R)
        ]:

            for head in ["Raw", "HR"]:

                i, score = cross_select(
                    cand, ref, head
                )

                evaluate(
                    f"{name}_{head}",
                    cand[i]["HR"],
                    avg, seed,
                    cand[i]["name"]
                )

        # Split random bank into disjoint halves.

        for name, cand, ref in [
            ("SplitA", R[:8], R[8:]),
            ("SplitB", R[8:], R[:8])
        ]:

            i, score = cross_select(
                cand, ref, "Raw"
            )

            evaluate(
                name,
                cand[i]["HR"],
                avg, seed,
                cand[i]["name"]
            )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

# ==========================================
# 8. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["method", "budget"]
).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    NMI=("NMI", "mean"),
    AMI=("AMI", "mean"),
    clusters=("clusters", "min"),
    min_size=("min_size", "min"),
    runs=("ARI", "size")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E37 TOP 30 =====")

print(
    summary.sort_values(
        "ARI", ascending=False
    ).head(30)
    .round(5)
    .to_string(index=False)
)

print("\n===== ALL 20 CLUSTERS =====")

print(
    summary[
        (summary.clusters == 20)
        & (summary.runs == 3)
    ].sort_values(
        "ARI", ascending=False
    ).head(25)
    .round(5)
    .to_string(index=False)
)

diag = pd.DataFrame(diagnostics)

diag.to_csv(
    OUT/"stability_diagnostics.csv",
    index=False
)

pd.DataFrame(candidate_records).to_csv(
    OUT/"candidate_audit.csv",
    index=False
)

print("\n===== STABILITY VS QUALITY =====")

print(
    diag.round(5).to_string(index=False)
)

print("\n===== MEAN CORRELATION =====")

print(
    diag.groupby(
        ["arm","head","budget"]
    ).spearman.agg(
        ["mean","std","min","max"]
    ).round(5).to_string()
)

print("\nFinished:", OUT)
