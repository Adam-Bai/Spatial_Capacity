import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ==========================================
# 1. Configuration
# ==========================================

K = 20
DMAX = 32
REG = 1e-3
AVG = 8
BUDGET = K * AVG
STEPS = 64

SEEDS = [42,123,2026]
REPS_PER_GROUP = 4

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E37 = Path(
    "results/E37_local_consensus/20261129_130457"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E40_marginal_capacity") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14/"aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Exact previous preprocessing
# ==========================================

def import_functions(path,names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(body=nodes,type_ignores=[]),
            path,"exec"
        ),
        globals()
    )


import_functions(
    "scripts/E33_region_dimension.py",
    [
        "reorder",
        "load_rna",
        "load_q",
        "nested_pca",
        "whiten",
        "align",
        "vote"
    ]
)

# ==========================================
# 3. Frozen capacity baselines
# ==========================================

def load_dims(name,seed):

    path = E36/f"{name}_B8_{seed}.npz"

    with np.load(path,allow_pickle=True) as f:

        d = f["dimensions"].astype(int)

    assert d.shape == (K,)
    assert d.sum() == BUDGET
    assert (d >= 4).all()
    assert (d <= DMAX).all()

    return d


def baseline_dims(seed):

    metrics = pd.read_csv(E37/"metrics.csv")

    row = metrics[
        (metrics.method=="RandomCross_HR")
        & (metrics.budget==8)
        & (metrics.seed==seed)
    ]

    assert len(row)==1

    selected = str(row.iloc[0]["selected"])

    print("CrossBank selected:",selected)

    return {
        "Uniform":np.full(K,8,dtype=int),
        "Dynamic":load_dims("Dynamic",seed),
        "CrossBank":load_dims(selected,seed)
    }

# ==========================================
# 4. Sufficient statistics
# ==========================================

def statistics(y,q):

    nk = q.sum(axis=0)

    assert (nk>0).all()

    mu = (q.T@y)/nk[:,None]

    gain = .5*nk[:,None]*mu**2

    order = np.argsort(
        -gain,axis=1,kind="stable"
    )

    sorted_gain = np.take_along_axis(
        gain,order,axis=1
    )

    return nk,mu,order,sorted_gain


def parameters(stats,dims):

    nk,mu,order,_ = stats

    mask = np.zeros(
        (K,DMAX),dtype=bool
    )

    for k,d in enumerate(dims):

        mask[k,order[k,:d]] = True

    assert mask.sum()==BUDGET

    W = mu*mask

    pi = nk/nk.sum()

    return W,pi,mask


def posterior(y,W,pi):

    logits = (
        y@W.T
        - .5*(W*W).sum(axis=1)[None,:]
        + np.log(pi)[None,:]
    )

    lse = logsumexp(logits,axis=1)

    logq = logits-lse[:,None]

    q = np.exp(logq)

    return q,logq,logits,lse.mean()

# ==========================================
# 5. Recurrent EM with fixed capacities
# ==========================================

def fit(y,q0,dims):

    q = q0.copy()

    history = []

    for t in range(STEPS):

        stats = statistics(y,q)

        W,pi,mask = parameters(
            stats,dims
        )

        q,logq,logits,ll = posterior(
            y,W,pi
        )

        if history:

            assert ll >= history[-1]-1e-7

        history.append(ll)

    return {
        "q":q,
        "logq":logq,
        "logits":logits,
        "ll":ll,
        "W":W,
        "pi":pi,
        "mask":mask,
        "history":np.asarray(history)
    }

# ==========================================
# 6. Evaluation only
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels))==K


def quality(q,qh,base=None,mapping=None):

    raw = q.argmax(axis=1)

    hr = vote(qh,q).argmax(axis=1)

    result = {
        "ARI":adjusted_rand_score(labels,hr),
        "RawARI":adjusted_rand_score(labels,raw),
        "NMI":normalized_mutual_info_score(labels,hr),
        "clusters":len(np.unique(hr)),
        "min_size":np.bincount(hr,minlength=K).min()
    }

    if base is not None:

        result["partition_agreement"] = (
            adjusted_rand_score(
                base.argmax(axis=1),raw
            )
        )

        result["posterior_L1"] = (
            np.abs(q-base).sum(axis=1).mean()
        )

    # Keep Hybrid alignment fixed as an
    # additional diagnostic.

    if mapping is not None:

        rows,cols = mapping

        aligned = np.zeros_like(q)
        aligned[:,rows] = q[:,cols]

        fixed = (
            (qh+aligned)/2
        ).argmax(axis=1)

        result["FixedAlignARI"] = (
            adjusted_rand_score(labels,fixed)
        )

    return result

# ==========================================
# 7. Single-coordinate interventions
# ==========================================

def marginal_audit(y,qh,base,dims,
                   seed,name):

    q = base["q"]

    stats = statistics(y,q)

    nk,mu,order,g = stats

    mapping = linear_sum_assignment(
        -(qh.T@q)
    )

    baseline = quality(
        q,qh,mapping=mapping
    )

    # One additional M-step using the
    # original capacity configuration.

    W0,pi0,_ = parameters(stats,dims)

    _,_,logits0,_ = posterior(
        y,W0,pi0
    )

    base_gap = np.mean(
        np.sum(
            q*(logits0-base["logits"]),
            axis=1
        )
    )

    rows = []

    for a in range(K):

        if dims[a]<=4:
            continue

        for b in range(K):

            if a==b or dims[b]>=DMAX:
                continue

            d = dims.copy()

            d[a] -= 1
            d[b] += 1

            assert d.sum()==BUDGET

            # Exact fixed-posterior
            # coordinate transfer gain.

            gain = (
                g[b,dims[b]]
                - g[a,dims[a]-1]
            )/N

            W,pi,mask = parameters(
                stats,d
            )

            p,logp,logits,ll = posterior(
                y,W,pi
            )

            direct = np.mean(
                np.sum(
                    q*(logits-base["logits"]),
                    axis=1
                )
            )

            kl = np.mean(
                np.sum(
                    q*(base["logq"]-logp),
                    axis=1
                )
            )

            delta_ll = ll-base["ll"]

            # Verify both exact identities.

            assert abs(
                direct-base_gap-gain
            )<1e-8

            assert abs(
                delta_ll-direct-kl
            )<1e-8

            met = quality(
                p,qh,q,mapping
            )

            rows.append({

                "seed":seed,
                "base":name,

                "donor":a,
                "receiver":b,

                "donor_dim":dims[a],
                "receiver_dim":dims[b],

                "donor_mass":nk[a],
                "receiver_mass":nk[b],

                # Capacity change under
                # the original posterior.

                "delta_cost_fixed":
                    (nk[b]-nk[a])/N,

                "marginal_gain":gain,

                "direct_gain":direct,

                "posterior_KL":kl,

                "delta_LL_one":delta_ll,

                "delta_ARI_one":
                    met["ARI"]-baseline["ARI"],

                "delta_RawARI_one":
                    met["RawARI"]-baseline["RawARI"],

                "delta_FixedAlignARI":
                    met["FixedAlignARI"]
                    -baseline["FixedAlignARI"],

                **met
            })

    return pd.DataFrame(rows),mapping

# ==========================================
# 8. Label-free refit selection
# ==========================================

def select_interventions(df,seed):

    chosen = {}

    def add(indices,tag):

        for i in indices:

            chosen.setdefault(
                int(i),[]
            ).append(tag)

    m = REPS_PER_GROUP

    add(
        df.nlargest(m,"marginal_gain").index,
        "PositiveGain"
    )

    add(
        df.nsmallest(m,"marginal_gain").index,
        "NegativeGain"
    )

    add(
        df.delta_cost_fixed.abs()
        .nsmallest(m).index,
        "MassMatched"
    )

    rng = np.random.default_rng(seed)

    add(
        rng.choice(
            df.index.to_numpy(),
            size=min(m,len(df)),
            replace=False
        ),
        "Random"
    )

    return chosen

# ==========================================
# 9. Complete warm/cold refits
# ==========================================

def refit_audit(y,qr,qh,base,dims,
                df,mapping,seed,name):

    selected = select_interventions(
        df,seed+40000
    )

    qbase = base["q"]

    # Same-capacity continuation control.

    continuation = fit(
        y,qbase,dims
    )

    warm_ref = quality(
        continuation["q"],qh
    )

    cold_ref = quality(
        qbase,qh
    )

    rows = []

    for idx,tags in selected.items():

        row = df.loc[idx]

        a = int(row.donor)
        b = int(row.receiver)

        d = dims.copy()
        d[a] -= 1
        d[b] += 1

        for mode,qinit,reference,refmet in [

            (
                "Warm",
                qbase,
                continuation,
                warm_ref
            ),

            (
                "Cold",
                qr,
                base,
                cold_ref
            )

        ]:

            result = fit(y,qinit,d)

            q = result["q"]

            met = quality(
                q,qh,qbase,mapping
            )

            rows.append({

                "seed":seed,
                "base":name,
                "mode":mode,
                "donor":a,
                "receiver":b,
                "selection":"|".join(tags),

                "marginal_gain":
                    row.marginal_gain,

                "delta_cost_fixed":
                    row.delta_cost_fixed,

                "delta_cost_final":
                    (q@d).mean()
                    -(reference["q"]@dims).mean(),

                "delta_LL_final":
                    result["ll"]-reference["ll"],

                "delta_ARI_final":
                    met["ARI"]-refmet["ARI"],

                **met
            })

    return pd.DataFrame(rows)

# ==========================================
# 10. Main experiment
# ==========================================

all_pairs = []
all_refits = []
baselines = []

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q("RawMulti8",seed)
        qh = load_q("Hybrid16",seed)

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",
                seed
            ),
            seed
        )

        y = whiten(x,qr)

        for name,dims in baseline_dims(seed).items():

            base = fit(y,qr,dims)

            met = quality(
                base["q"],qh
            )

            baselines.append({

                "seed":seed,
                "base":name,

                "LL":base["ll"],

                "spot_dim":
                    (base["q"]@dims).mean(),

                "dim_std":dims.std(),

                **met
            })

            print(
                "\nBASE",seed,name,
                "ARI",round(met["ARI"],5),
                "dimensions",dims.tolist(),
                flush=True
            )

            df,mapping = marginal_audit(
                y,qh,base,dims,
                seed,name
            )

            all_pairs.append(df)

            print(
                "Feasible transfers:",len(df),
                "Positive likelihood moves:",
                int((df.marginal_gain>0).sum()),
                flush=True
            )

            refits = refit_audit(
                y,qr,qh,base,dims,
                df,mapping,seed,name
            )

            all_refits.append(refits)

            pd.concat(
                all_pairs,ignore_index=True
            ).to_csv(
                OUT/"all_single_transfers.csv",
                index=False
            )

            pd.concat(
                all_refits,ignore_index=True
            ).to_csv(
                OUT/"refits.csv",
                index=False
            )

            pd.DataFrame(
                baselines
            ).to_csv(
                OUT/"baselines.csv",
                index=False
            )

# ==========================================
# 11. Mechanism summary
# ==========================================

base = pd.DataFrame(baselines)

pairs = pd.concat(
    all_pairs,ignore_index=True
)

refits = pd.concat(
    all_refits,ignore_index=True
)


def corr(x,y):

    if np.std(x)==0 or np.std(y)==0:
        return np.nan

    return spearmanr(x,y).statistic


def audit(g,ari_col,ll_col):

    v = g["marginal_gain"].to_numpy()
    a = g[ari_col].to_numpy()
    ll = g[ll_col].to_numpy()

    return pd.Series({

        "moves":len(g),

        "rho_gain_ARI":corr(v,a),

        "rho_LL_ARI":corr(ll,a),

        "ARI_improve_rate":
            np.mean(a>1e-8),

        "LL_down_ARI_up":
            np.mean(
                (ll < -1e-8)
                & (a > 1e-8)
            ),

        "mean_delta_ARI":a.mean(),

        # Diagnostic oracle only.
        "max_delta_ARI":a.max()
    })


single_rows = []

for (name,seed),g in pairs.groupby(
    ["base","seed"]
):

    row = audit(
        g,"delta_ARI_one","delta_LL_one"
    ).to_dict()

    row.update(base=name,seed=seed)

    single_rows.append(row)

single = pd.DataFrame(single_rows)

single.to_csv(
    OUT/"single_transfer_audit.csv",
    index=False
)

refit_rows = []

for (name,seed,mode),g in refits.groupby(
    ["base","seed","mode"]
):

    row = audit(
        g,"delta_ARI_final","delta_LL_final"
    ).to_dict()

    row.update(
        base=name,seed=seed,mode=mode
    )

    refit_rows.append(row)

refit_summary = pd.DataFrame(refit_rows)

refit_summary.to_csv(
    OUT/"refit_audit.csv",
    index=False
)

print("\n===== E40 BASELINES =====")

print(
    base.groupby("base")[
        ["ARI","RawARI","NMI",
         "spot_dim","dim_std","LL"]
    ].mean().round(5).to_string()
)

print("\n===== ALL SINGLE TRANSFERS =====")

print(
    single.round(5).to_string(index=False)
)

print("\n===== MASS-MATCHED TRANSFERS =====")

matched = pairs[
    pairs.delta_cost_fixed.abs()<=.02
]

print(
    matched.groupby("base").agg(
        moves=("donor","size"),
        mean_gain=("delta_ARI_one","mean"),
        best_gain=("delta_ARI_one","max"),
        mean_abs_cost=(
            "delta_cost_fixed",
            lambda x:np.abs(x).mean()
        )
    ).round(5).to_string()
)

print("\n===== WARM COLD REFITS =====")

print(
    refit_summary.round(5)
    .to_string(index=False)
)

print("\n===== WARM COLD PAIRED =====")

paired = refits.pivot(
    index=["seed","base","donor","receiver"],
    columns="mode",
    values="ARI"
)

paired["Warm_minus_Cold"] = (
    paired.Warm-paired.Cold
)

paired.to_csv(
    OUT/"warm_cold_paired.csv"
)

print(
    paired.groupby("base").agg(
        Warm=("Warm","mean"),
        Cold=("Cold","mean"),
        path_gap=("Warm_minus_Cold","mean"),
        absolute_path_gap=(
            "Warm_minus_Cold",
            lambda x:np.abs(x).mean()
        )
    ).round(5).to_string()
)

print("\nFinished:",OUT)
