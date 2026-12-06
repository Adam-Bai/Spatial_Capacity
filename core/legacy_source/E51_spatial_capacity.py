from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error
)

from threadpoolctl import threadpool_limits

# ==========================================
# 1. Configuration
# ==========================================

K = 20
SEEDS = [42, 123, 2026]

E47 = Path(
    "results/E47_relational_rank/"
    "20261129_143011"
)

E50 = Path(
    "results/E50_direct_capacity/"
    "20261129_145233"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

SPATIAL = Path(
    "data/external/BRCA1/spatial"
)

OUT = Path(
    "results/E51_spatial_capacity"
) / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14/"aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Spatial coordinates
# ==========================================

def load_coordinates():

    candidates = sorted(
        SPATIAL.glob("tissue_positions*.csv*")
    )

    assert candidates, (
        "No spatial coordinate file",
        SPATIAL
    )

    for path in candidates:

        df = pd.read_csv(
            path,
            header=None,
            dtype=str
        )

        if df.shape[1] < 6:
            continue

        df = df[
            df.iloc[:,0].isin(ids)
        ]

        if df.iloc[:,0].duplicated().any():
            continue

        if len(df) != N:
            continue

        df = df.set_index(
            df.columns[0]
        ).loc[ids]

        # Original full-resolution
        # image coordinates.
        #
        # x = pixel column
        # y = pixel row

        xy = df.iloc[:,[4,3]].astype(
            float
        ).to_numpy()

        assert np.isfinite(xy).all()

        print(
            "Spatial coordinates:",path,
            xy.shape,
            flush=True
        )

        return xy

    raise RuntimeError(
        "Could not align all 3798 barcodes"
    )


xy = load_coordinates()

# ==========================================
# 3. Physical spatial neighborhood
# ==========================================

tree = cKDTree(xy)

distance, neighbors = tree.query(
    xy, k=7
)

distance = distance[:,1:]
neighbors = neighbors[:,1:]

spacing = np.median(
    distance[:,0]
)

assert spacing > 0

# Exclude long-distance connections
# across missing tissue regions.

valid_neighbor = (
    distance <= 1.35*spacing
)

degree = valid_neighbor.sum(axis=1)

print(
    "Median spot spacing:",spacing
)

print(
    "Neighborhood degree:",
    pd.Series(degree)
    .value_counts()
    .sort_index()
    .to_dict()
)

# ==========================================
# 4. Neighborhood statistics
# ==========================================

def neighborhood_stats(pred):

    other = pred[neighbors]

    disagree = (
        (other != pred[:,None])
        & valid_neighbor
    )

    fraction = (
        disagree.sum(axis=1)
        / np.maximum(degree,1)
    )

    counts = np.stack([

        (
            (other == k)
            & valid_neighbor
        ).sum(axis=1)

        for k in range(K)

    ],axis=1)

    p = (
        counts
        / np.maximum(degree,1)[:,None]
    )

    entropy = -np.sum(
        p*np.log(
            np.maximum(p,1e-15)
        ),
        axis=1
    )

    return fraction,entropy


def posterior_entropy(q):

    return -np.sum(
        q*np.log(
            np.maximum(q,1e-15)
        ),
        axis=1
    )


def margin(q):

    top = np.partition(
        q,-2,axis=1
    )[:,-2:]

    return (
        top.max(axis=1)
        -top.min(axis=1)
    )


def rho(a,b):

    if np.std(a)==0 or np.std(b)==0:
        return np.nan

    return spearmanr(a,b).statistic

# ==========================================
# 5. Load existing models
# ==========================================

def load_source(source,seed):

    path = E47 / (
        f"{source}_None_Source_"
        f"B0_R-1_{seed}.npz"
    )

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str),
            ids
        )

        raw = f["raw_posterior"]
        hr = f["posterior"]

    h = np.clip(
        2*hr-raw,0.,1.
    )

    h /= h.sum(
        axis=1,keepdims=True
    )

    return raw,hr,h


def load_capacity(source,policy,seed):

    path = E50 / (
        f"{source}_{policy}_Pair_{seed}.npz"
    )

    with np.load(path) as f:

        assert np.array_equal(
            f["barcode"].astype(str),
            ids
        )

        return (
            f["prediction"],
            f["dot_terms"],
            f["rounds"]
        )

# ==========================================
# 6. Spatially held-out folds
# ==========================================

# Five contiguous strips along the
# first image coordinate.
#
# Exclude nearby training spots to
# reduce immediate-neighbor leakage.

edges = np.quantile(
    xy[:,0],
    [.2,.4,.6,.8]
)

fold = np.searchsorted(
    edges,xy[:,0],
    side="right"
)

splits = []

for f in range(5):

    test = np.flatnonzero(fold==f)
    train = np.flatnonzero(fold!=f)

    assert len(test)>0

    test_tree = cKDTree(
        xy[test]
    )

    nearest,_ = test_tree.query(
        xy[train],k=1
    )

    train = train[
        nearest>2*spacing
    ]

    assert len(train)>100

    splits.append((train,test))

# ==========================================
# 7. Capacity prediction models
# ==========================================

def crossfit(X,target):

    pred = np.full(N,np.nan)

    for train,test in splits:

        model = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=15,
            learning_rate=.08,
            l2_regularization=2.,
            random_state=42
        )

        model.fit(
            X[train],
            target[train]
        )

        pred[test] = model.predict(
            X[test]
        )

    assert np.isfinite(pred).all()

    return pred

# ==========================================
# 8. Ground truth: diagnostic only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K

true_boundary,true_entropy = (
    neighborhood_stats(labels)
)

eligible = degree>=2

boundary = (
    (true_boundary>0)
    & eligible
)

interior = (
    (true_boundary==0)
    & eligible
)

print(
    "Boundary spots:",boundary.sum()
)

print(
    "Interior spots:",interior.sum()
)

# ==========================================
# 9. Matched residual comparison
# ==========================================

def matched_boundary_gap(
    residual,confidence
):

    # Ground truth class is used
    # only for retrospective matching.

    confidence_bin = pd.qcut(
        confidence,
        q=5,
        labels=False,
        duplicates="drop"
    )

    df = pd.DataFrame({
        "label":labels,
        "bin":confidence_bin,
        "boundary":boundary,
        "eligible":eligible,
        "residual":residual
    })

    gaps = []
    weights = []

    for _,g in df[
        df.eligible
    ].groupby(["label","bin"]):

        a = g.loc[
            g.boundary,"residual"
        ]

        b = g.loc[
            ~g.boundary,"residual"
        ]

        if min(len(a),len(b))<3:
            continue

        gaps.append(
            a.mean()-b.mean()
        )

        weights.append(
            min(len(a),len(b))
        )

    if not gaps:
        return np.nan,0,0

    return (
        np.average(
            gaps,weights=weights
        ),
        len(gaps),
        int(2*sum(weights))
    )

# ==========================================
# 10. Main mechanism audit
# ==========================================

records = []
spot_records = []
consistency = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        source_costs = {}

        for source in [
            "CrossFrozen","Full32"
        ]:

            raw,hr,h = load_source(
                source,seed
            )

            teacher = hr.argmax(
                axis=1
            )

            rawpred = raw.argmax(
                axis=1
            )

            confidence = hr.max(
                axis=1
            )

            hr_margin = margin(hr)
            raw_margin = margin(raw)
            hybrid_margin = margin(h)

            predicted_boundary,\
            predicted_entropy = (
                neighborhood_stats(
                    teacher
                )
            )

            # ----------------------------------
            # Baseline predictors:
            # no spatial features, no labels.
            # ----------------------------------

            Xbase = np.column_stack([

                confidence,
                hr_margin,
                raw_margin,
                hybrid_margin,

                posterior_entropy(hr),
                posterior_entropy(raw),
                posterior_entropy(h),

                raw.max(axis=1),
                h.max(axis=1),

                (
                    rawpred
                    !=h.argmax(axis=1)
                ).astype(float),

                np.abs(raw-h).sum(axis=1),

                np.eye(K)[teacher],
                np.eye(K)[rawpred]

            ])

            # Predicted neighborhood statistics:
            # no pathology labels.

            Xspace = np.column_stack([

                Xbase,

                predicted_boundary,
                predicted_entropy,
                degree

            ])

            full_terms = (
                160
                if source=="CrossFrozen"
                else 640
            )

            costs = {}

            for policy in [
                "Uniform",
                "Dynamic",
                "Shared"
            ]:

                pred,terms,rounds = (
                    load_capacity(
                        source,policy,seed
                    )
                )

                assert np.array_equal(
                    pred,teacher
                )

                # Normalize across source models.

                cost = (
                    terms.astype(float)
                    /full_terms
                )

                costs[policy] = cost

                basehat = crossfit(
                    Xbase,cost
                )

                spacehat = crossfit(
                    Xspace,cost
                )

                residual = (
                    cost-basehat
                )

                r2base = r2_score(
                    cost,basehat
                )

                r2space = r2_score(
                    cost,spacehat
                )

                matched,groups,support = (
                    matched_boundary_gap(
                        residual,
                        hr_margin
                    )
                )

                row = {
                    "seed":seed,
                    "source":source,
                    "policy":policy,

                    "mean_cost":cost.mean(),

                    "boundary_cost":
                        cost[boundary].mean(),

                    "interior_cost":
                        cost[interior].mean(),

                    "boundary_gap":
                        cost[boundary].mean()
                        -cost[interior].mean(),

                    "rho_margin":
                        rho(cost,hr_margin),

                    "rho_true_entropy":
                        rho(
                            cost[eligible],
                            true_entropy[eligible]
                        ),

                    "rho_pred_entropy":
                        rho(
                            cost[eligible],
                            predicted_entropy[
                                eligible
                            ]
                        ),

                    "R2_confidence":
                        r2base,

                    "R2_spatial":
                        r2space,

                    "Delta_R2":
                        r2space-r2base,

                    "MAE_confidence":
                        mean_absolute_error(
                            cost,basehat
                        ),

                    "MAE_spatial":
                        mean_absolute_error(
                            cost,spacehat
                        ),

                    "residual_boundary_gap":
                        residual[boundary].mean()
                        -residual[interior].mean(),

                    "matched_residual_gap":
                        matched,

                    "matched_groups":
                        groups,

                    "matched_support":
                        support
                }

                records.append(row)

                spot_records.append(
                    pd.DataFrame({
                        "barcode":ids,
                        "seed":seed,
                        "source":source,
                        "policy":policy,

                        "x":xy[:,0],
                        "y":xy[:,1],

                        "label":labels,
                        "prediction":teacher,

                        "cost":cost,
                        "dot_terms":terms,
                        "rounds":rounds,

                        "true_boundary":
                            true_boundary,

                        "pred_boundary":
                            predicted_boundary,

                        "true_entropy":
                            true_entropy,

                        "pred_entropy":
                            predicted_entropy,

                        "hr_margin":
                            hr_margin,

                        "hr_entropy":
                            posterior_entropy(hr),

                        "confidence_prediction":
                            basehat,

                        "spatial_prediction":
                            spacehat,

                        "residual":
                            residual,

                        "spatial_fold":
                            fold
                    })
                )

                print(
                    seed,source,policy,
                    "BoundaryGap",
                    round(row["boundary_gap"],5),
                    "MatchedGap",
                    round(matched,5),
                    "DeltaR2",
                    round(row["Delta_R2"],5),
                    flush=True
                )

            # Same teacher, different
            # acquisition strategies.

            for a,b in [
                ("Uniform","Dynamic"),
                ("Uniform","Shared"),
                ("Dynamic","Shared")
            ]:

                consistency.append({
                    "seed":seed,
                    "source":source,
                    "comparison":a+"_"+b,

                    "rho":
                        rho(
                            costs[a],costs[b]
                        )
                })

            source_costs[source] = costs

        # Different teacher models:
        # check whether capacity demand
        # remains associated across models.

        for policy in [
            "Uniform","Dynamic","Shared"
        ]:

            consistency.append({

                "seed":seed,

                "source":"CrossModel",

                "comparison":policy,

                "rho":rho(

                    source_costs[
                        "CrossFrozen"
                    ][policy],

                    source_costs[
                        "Full32"
                    ][policy]
                )
            })

# ==========================================
# 11. Summary
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUT/"metrics.csv",
    index=False
)

spots = pd.concat(
    spot_records,
    ignore_index=True
)

spots.to_csv(
    OUT/"spots.csv.gz",
    index=False,
    compression="gzip"
)

summary = df.groupby(
    ["source","policy"]
).mean(
    numeric_only=True
).drop(
    columns="seed"
)

summary.to_csv(
    OUT/"summary.csv"
)

print("\n===== E51 SPATIAL CAPACITY =====")

print(
    summary.round(5).to_string()
)

print("\n===== E51 CONFIDENCE CONTROL =====")

print(
    df[
        [
            "seed",
            "source",
            "policy",
            "R2_confidence",
            "R2_spatial",
            "Delta_R2",
            "boundary_gap",
            "residual_boundary_gap",
            "matched_residual_gap",
            "matched_support"
        ]
    ].round(5).to_string(index=False)
)

consistency = pd.DataFrame(
    consistency
)

consistency.to_csv(
    OUT/"policy_consistency.csv",
    index=False
)

print("\n===== E51 CAPACITY CONSISTENCY =====")

print(
    consistency.groupby(
        ["source","comparison"]
    ).rho.agg(
        ["mean","std","min"]
    ).round(5).to_string()
)

print("\nFinished:",OUT)

