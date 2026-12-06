from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import adjusted_rand_score

E65 = Path(
    "results/E65_cross_refit/20261201_155759"
)

OUT = Path("results/E66_fusion_audit")

SEEDS = [42, 123, 2026, 314, 2718, 1618]

meta_paths = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)

assert meta_paths, "BRCA1 metadata not found"

meta = pd.read_csv(
    meta_paths[-1],
    dtype={"barcode": str}
).set_index("barcode")

OUT.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. Count unordered pairs without N^2 matrix
# ==========================================

def pairs(*arrays):

    x = np.column_stack(arrays)

    _, counts = np.unique(
        x, axis=0, return_counts=True
    )

    counts = counts.astype(np.int64)

    return int(
        np.sum(counts*(counts-1)//2)
    )


def ari_formula(a, b, c, m):

    expected = b*c/m

    denominator = (b+c)/2-expected

    if abs(denominator) < 1e-14:
        return 1.

    return (a-expected)/denominator


# ==========================================
# 2. Exact relational decomposition
# ==========================================

def audit(y, raw, fused):

    n = len(y)
    m = n*(n-1)//2

    a = pairs(y, raw)
    b = pairs(raw)
    c = pairs(y)

    af = pairs(y, fused)
    bf = pairs(fused)

    # Same true, raw and fused class.
    both_true = pairs(y, raw, fused)

    # Same raw and fused class.
    both = pairs(raw, fused)

    good_merge = af-both_true
    bad_split = a-both_true

    total_merge = bf-both
    total_split = b-both

    bad_merge = total_merge-good_merge
    good_split = total_split-bad_split

    assert min(
        good_merge, bad_split,
        bad_merge, good_split
    ) >= 0

    anew = a+good_merge-bad_split

    bnew = (
        b+good_merge+bad_merge
        -good_split-bad_split
    )

    assert anew == af
    assert bnew == bf

    raw_ari = ari_formula(a,b,c,m)
    fused_ari = ari_formula(anew,bnew,c,m)

    assert np.isclose(
        raw_ari,
        adjusted_rand_score(y,raw)
    )

    assert np.isclose(
        fused_ari,
        adjusted_rand_score(y,fused)
    )

    good = good_merge+good_split
    bad = bad_merge+bad_split

    return {
        "RawARI": raw_ari,
        "FusedARI": fused_ari,
        "DeltaARI": fused_ari-raw_ari,

        "GoodMerge": good_merge,
        "GoodSplit": good_split,

        "BadMerge": bad_merge,
        "BadSplit": bad_split,

        "ChangedPairs": good+bad,

        "CorrectionPrecision":
            good/max(good+bad,1),

        "NetCorrectPairs": good-bad,

        "DeltaTruePositivePairs": anew-a,
        "DeltaPredictedPositivePairs": bnew-b
    }


# ==========================================
# 3. Per-class relationship quality
# ==========================================

def class_relation(y, pred, k):

    take = y == k

    n = int(take.sum())

    total = np.bincount(pred)

    inside = np.bincount(
        pred[take], minlength=len(total)
    )

    # Directed pair counts anchored in class k.
    tp = np.sum(inside*(inside-1))

    predicted_positive = np.sum(
        inside*(total-1)
    )

    true_positive = n*(n-1)

    recall = tp/max(true_positive,1)
    precision = tp/max(predicted_positive,1)

    f1 = (
        2*precision*recall
        /max(precision+recall,1e-14)
    )

    return precision, recall, f1


# ==========================================
# 4. Main audit
# ==========================================

records = []
classes = []

for seed in SEEDS:

    for method in [
        "CrossRefitWithin",
        "CrossRefitTransfer"
    ]:

        with np.load(
            E65/f"{method}_{seed}.npz"
        ) as f:

            ids = f["barcode"].astype(str)
            fused = f["prediction"].astype(
                np.int64
            )

        with np.load(
            E65/f"{method}_Raw_{seed}.npz"
        ) as f:

            assert np.array_equal(
                ids, f["barcode"].astype(str)
            )

            raw = f["prediction"].astype(
                np.int64
            )

        assert len(np.unique(ids)) == len(ids)

        labels = pd.Categorical(
            meta.loc[ids,"fine_annot_type"]
        )

        y = labels.codes.astype(np.int64)

        assert (y >= 0).all()
        assert len(labels.categories) == 20
        assert len(y) == len(raw) == len(fused)

        row = audit(y,raw,fused)

        records.append({
            "seed":seed,
            "method":method,
            **row
        })

        for k,name in enumerate(labels.categories):

            rp,rr,rf = class_relation(y,raw,k)
            fp,fr,ff = class_relation(y,fused,k)

            classes.append({

                "seed":seed,
                "method":method,
                "class":str(name),
                "size":int((y==k).sum()),

                "RawPairPrecision":rp,
                "FusedPairPrecision":fp,

                "RawPairRecall":rr,
                "FusedPairRecall":fr,

                "RawPairF1":rf,
                "FusedPairF1":ff,

                "DeltaPrecision":fp-rp,
                "DeltaRecall":fr-rr,
                "DeltaF1":ff-rf

            })

df = pd.DataFrame(records)
cl = pd.DataFrame(classes)

df.to_csv(
    OUT/"pair_audit.csv",index=False
)

cl.to_csv(
    OUT/"class_audit.csv",index=False
)

print("\n===== E66 EXACT PAIR DECOMPOSITION =====")

print(
    df.groupby("method")
    .mean(numeric_only=True)
    .drop(columns="seed")
    .round(6).to_string()
)

print("\n===== E66 CLASS RELATION EFFECTS =====")

print(
    cl.groupby(["method","class"])
    .mean(numeric_only=True)
    .drop(columns="seed")
    .round(5).to_string()
)

print("\n===== E66 TRANSFER CLASS RANKING =====")

print(
    cl[cl.method=="CrossRefitTransfer"]
    .groupby("class")[
        ["size","DeltaPrecision",
         "DeltaRecall","DeltaF1"]
    ]
    .mean()
    .sort_values("DeltaF1")
    .round(5).to_string()
)

print("\nFinished:",OUT)
