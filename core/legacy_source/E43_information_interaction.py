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
BUDGET = K*AVG
STEPS = 64

TAU = 64.
VMIN = .5
VMAX = 2.
MAX_RANK = 8

SEEDS = [42,123,2026]
RANKS = [1,2]

PAIR_REPEATS = 128
SWAP_STEPS = 8
REMOVE_SHORTLIST = 4

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E36 = Path(
    "results/E36_capacity_ensemble/20261129_125842"
)

E37 = Path(
    "results/E37_local_consensus/20261129_130457"
)

E42 = Path(
    "results/E42_conditional_capacity/20261129_134258"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E43_information_interaction") / (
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
# 2. Reuse exact previous functions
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
            ast.Module(
                body=nodes,
                type_ignores=[]
            ),
            path,"exec"
        ),
        globals()
    )


import_functions(
    "scripts/E33_region_dimension.py",
    [
        "reorder","load_rna","load_q",
        "nested_pca","whiten","align","vote"
    ]
)

import_functions(
    "scripts/E40_marginal_capacity.py",
    [
        "load_dims","baseline_dims",
        "statistics","parameters",
        "posterior","fit"
    ]
)

import_functions(
    "scripts/E41_covariance_rank.py",
    ["covariance_bank"]
)

import_functions(
    "scripts/E42_conditional_capacity.py",
    [
        "build_dictionary",
        "logprob","prob",
        "cross_entropy","apply_mask",
        "conditional_scores"
    ]
)

# ==========================================
# 3. Load frozen E42 references
# ==========================================

def load_reference(seed):

    path = E42/f"reference_bank_{seed}.npz"

    with np.load(path,allow_pickle=True) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        target = f["train_reference"]
        audit = f["audit_reference"]

    assert target.shape == (N,K)
    assert audit.shape == (N,K)

    assert np.allclose(
        target.sum(axis=1),1
    )

    assert np.allclose(
        audit.sum(axis=1),1
    )

    return target,audit


def load_mask(name,avg,seed):

    path = E42/f"{name}_R{avg}_{seed}.npz"

    with np.load(path,allow_pickle=True) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        mask = f["mask"].astype(bool)
        logits = f["logits"]

    assert mask.shape == (K,DMAX)
    assert mask.sum() == K*avg

    return mask,logits

# ==========================================
# 4. Evaluation utilities
# ==========================================

labels = pd.Categorical(
    meta.fine_annot_type
).codes

assert (labels>=0).all()
assert len(np.unique(labels)) == K


def fixed_mapping(qh,q):

    rows,cols = linear_sum_assignment(
        -(qh.T@q)
    )

    order = np.empty(K,dtype=int)
    order[rows] = cols

    return order


def quality(logits,qh,order):

    q = prob(logits)

    fixed = (
        qh+q[:,order]
    )/2

    hr = vote(qh,q)

    pred = hr.argmax(axis=1)

    return {
        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,q.argmax(axis=1)
            ),

        "FixedAlignARI":
            adjusted_rand_score(
                labels,fixed.argmax(axis=1)
            ),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "clusters":
            len(np.unique(pred)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min()
    }


def oracle_reference(q):

    # DIAGNOSTIC ONLY.
    # Never passed to a direction selector.

    onehot = np.eye(K)[labels]

    rows,cols = linear_sum_assignment(
        -(onehot.T@q)
    )

    oracle = np.zeros_like(q)

    oracle[:,cols] = onehot[:,rows]

    return oracle

# ==========================================
# 5. Single-direction objective audit
# ==========================================

single_records = []
pair_records = []
swap_records = []
model_records = []


def single_audit(
    base,C,G,bank,active,
    qh,target,audit,oracle,
    order,seed
):

    z = base["logits"]

    zero = np.zeros_like(active)

    quota = np.full(K,MAX_RANK)

    gt = conditional_scores(
        z,C,target,zero,quota,active
    )

    ga = conditional_scores(
        z,C,audit,zero,quota,active
    )

    go = conditional_scores(
        z,C,oracle,zero,quota,active
    )

    bmet = quality(z,qh,order)

    # Verify the reference-bias identity.

    bias = np.einsum(
        "ik,kji->kj",
        target-oracle,C
    )/N

    assert np.allclose(
        (gt-go)[active],
        bias[active],
        atol=1e-8
    )

    result = {}

    raw0 = base["q"].argmax(axis=1)

    for k,j in np.argwhere(active):

        znew = z.copy()
        znew[:,k] += C[k,j]

        q = prob(znew)

        met = quality(
            znew,qh,order
        )

        row = {
            "seed":seed,
            "component":k,
            "direction":j,

            "variance":
                bank[k]["v"][j],

            "generative_gain":
                G[k,j]/N,

            "reference_gain":
                gt[k,j],

            "audit_gain":
                ga[k,j],

            "oracle_CE_gain":
                go[k,j],

            "reference_bias":
                bias[k,j],

            "delta_ARI":
                met["FixedAlignARI"]
                -bmet["FixedAlignARI"],

            "delta_RawARI":
                met["RawARI"]
                -bmet["RawARI"],

            "changed_fraction":
                np.mean(
                    q.argmax(axis=1)!=raw0
                )
        }

        single_records.append(row)

        result[(int(k),int(j))] = row

    return result

# ==========================================
# 6. Sample information pairs
# ==========================================

def sample_pairs(active,seed,same):

    rng = np.random.default_rng(seed)

    eligible = [
        np.flatnonzero(active[k])
        for k in range(K)
    ]

    groups = [
        k for k in range(K)
        if len(eligible[k]) >= (
            2 if same else 1
        )
    ]

    pairs = set()

    for attempt in range(100000):

        if same:

            k = int(rng.choice(groups))

            j,h = rng.choice(
                eligible[k],
                size=2,
                replace=False
            )

            e = (k,int(j))
            f = (k,int(h))

        else:

            k,l = rng.choice(
                groups,
                size=2,
                replace=False
            )

            e = (
                int(k),
                int(rng.choice(eligible[k]))
            )

            f = (
                int(l),
                int(rng.choice(eligible[l]))
            )

        pairs.add(
            tuple(sorted([e,f]))
        )

        if len(pairs)==PAIR_REPEATS:
            break

    assert len(pairs)==PAIR_REPEATS

    return sorted(pairs)

# ==========================================
# 7. Exact pairwise interaction
# ==========================================

def pair_audit(
    base,C,active,qh,
    target,audit,oracle,
    order,single,seed
):

    z = base["logits"]
    q = base["q"]

    ce_t = cross_entropy(target,z)
    ce_a = cross_entropy(audit,z)
    ce_o = cross_entropy(oracle,z)

    bmet = quality(z,qh,order)

    for same in [True,False]:

        pairs = sample_pairs(
            active,
            seed+43000+int(same),
            same
        )

        for e,f in pairs:

            k,j = e
            l,h = f

            a = C[k,j]
            b = C[l,h]

            znew = z.copy()

            znew[:,k] += a
            znew[:,l] += b

            gain_t = (
                ce_t-cross_entropy(
                    target,znew
                )
            )

            gain_a = (
                ce_a-cross_entropy(
                    audit,znew
                )
            )

            gain_o = (
                ce_o-cross_entropy(
                    oracle,znew
                )
            )

            se = single[e]
            sf = single[f]

            interaction_t = (
                gain_t
                -se["reference_gain"]
                -sf["reference_gain"]
            )

            interaction_a = (
                gain_a
                -se["audit_gain"]
                -sf["audit_gain"]
            )

            interaction_o = (
                gain_o
                -se["oracle_CE_gain"]
                -sf["oracle_CE_gain"]
            )

            # Interaction must be independent
            # of the reference distribution.

            assert abs(
                interaction_t-interaction_a
            )<1e-8

            assert abs(
                interaction_t-interaction_o
            )<1e-8

            # Local mixed Hessian at baseline.

            if same:

                hessian = -np.mean(
                    q[:,k]*(1-q[:,k])*a*b
                )

            else:

                hessian = np.mean(
                    q[:,k]*q[:,l]*a*b
                )

            met = quality(
                znew,qh,order
            )

            delta_ari = (
                met["FixedAlignARI"]
                -bmet["FixedAlignARI"]
            )

            delta_raw = (
                met["RawARI"]
                -bmet["RawARI"]
            )

            interaction_ari = (
                delta_ari
                -se["delta_ARI"]
                -sf["delta_ARI"]
            )

            pair_records.append({
                "seed":seed,

                "type":
                    "SameRegion"
                    if same
                    else "CrossRegion",

                "component_e":k,
                "direction_e":j,
                "component_f":l,
                "direction_f":h,

                "reference_gain":gain_t,
                "oracle_gain":gain_o,

                "interaction":
                    interaction_t,

                "local_hessian":
                    hessian,

                "delta_ARI":
                    delta_ari,

                "delta_RawARI":
                    delta_raw,

                "ARI_interaction":
                    interaction_ari,

                "both_single_nonpositive":
                    se["delta_ARI"]<=0
                    and sf["delta_ARI"]<=0,

                "pair_positive":
                    delta_ari>0
            })

# ==========================================
# 8. Budget-preserving swap loop
# ==========================================

def swap_refine(
    base,C,target,active,
    mask,quota,seed,name,avg
):

    mask = mask.copy()

    budget = int(mask.sum())

    logits = apply_mask(
        base["logits"],C,mask
    )

    ce = cross_entropy(
        target,logits
    )

    for step in range(SWAP_STEPS):

        removals = []

        # Find inexpensive directions to remove.

        for k,j in np.argwhere(mask):

            reduced = logits.copy()
            reduced[:,k] -= C[k,j]

            reduced_ce = cross_entropy(
                target,reduced
            )

            removals.append((
                reduced_ce-ce,
                int(k),
                int(j)
            ))

        removals.sort()

        best = None
        best_gain = 1e-10

        # For each shortlisted removal,
        # evaluate every eligible addition.

        for loss,k,j in removals[
            :REMOVE_SHORTLIST
        ]:

            candidate_mask = mask.copy()
            candidate_mask[k,j] = False

            reduced = logits.copy()
            reduced[:,k] -= C[k,j]

            scores = conditional_scores(
                reduced,C,target,
                candidate_mask,
                quota,active
            )

            # Exclude adding back
            # the removed direction.

            scores[k,j] = -np.inf

            idx = int(scores.argmax())

            l,h = divmod(idx,DMAX)

            gain = scores[l,h]-loss

            if gain>best_gain:

                best_gain = gain
                best = (k,j,l,h)

        if best is None:
            break

        k,j,l,h = best

        mask[k,j] = False
        mask[l,h] = True

        logits[:,k] -= C[k,j]
        logits[:,l] += C[l,h]

        ce_new = cross_entropy(
            target,logits
        )

        assert abs(
            ce-ce_new-best_gain
        )<1e-8

        assert ce_new<ce
        assert mask.sum()==budget

        assert (
            mask.sum(axis=1)<=quota
        ).all()

        swap_records.append({
            "seed":seed,
            "method":name,
            "budget":avg,
            "step":step+1,

            "removed_component":k,
            "removed_direction":j,

            "added_component":l,
            "added_direction":h,

            "gain":best_gain,
            "reference_CE":ce_new
        })

        ce = ce_new

    # Verify incremental update.

    assert np.allclose(
        logits,
        apply_mask(
            base["logits"],C,mask
        ),
        atol=1e-8
    )

    return mask,logits

# ==========================================
# 9. Final model evaluation
# ==========================================

def evaluate(
    name,avg,seed,
    mask,logits,base,qh,
    order,target,audit,oracle
):

    met = quality(
        logits,qh,order
    )

    rank = mask.sum(axis=1)

    row = {
        "method":name,
        "budget":avg,
        "seed":seed,

        "reference_gain":
            cross_entropy(
                target,base["logits"]
            )
            -cross_entropy(
                target,logits
            ),

        "audit_gain":
            cross_entropy(
                audit,base["logits"]
            )
            -cross_entropy(
                audit,logits
            ),

        # Evaluation only.
        "oracle_gain":
            cross_entropy(
                oracle,base["logits"]
            )
            -cross_entropy(
                oracle,logits
            ),

        "rank_std":rank.std(),

        "mean_rank":rank.mean(),

        "spot_rank":
            (prob(logits)@rank).mean(),

        **met
    }

    model_records.append(row)

    np.savez_compressed(
        OUT/f"{name}_R{avg}_{seed}.npz",
        barcode=ids,
        mask=mask,
        logits=logits,
        posterior=vote(qh,prob(logits))
    )

    print(
        seed,name,avg,
        "ARI",round(row["ARI"],5),
        "Reference",
        round(row["reference_gain"],5),
        "Oracle",
        round(row["oracle_gain"],5),
        flush=True
    )

# ==========================================
# 10. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        qr = load_q(
            "RawMulti8",seed
        )

        qh = load_q(
            "Hybrid16",seed
        )

        x = nested_pca(
            load_rna(
                "OldRNA64_multiscale",seed
            ),
            seed
        )

        y = whiten(x,qr)

        dims = baseline_dims(
            seed
        )["CrossBank"]

        base = fit(
            y,qr,dims
        )

        target,audit = load_reference(
            seed
        )

        C,G,bank,active = (
            build_dictionary(y,base)
        )

        order = fixed_mapping(
            qh,base["q"]
        )

        # A. Model selection.
        # No oracle labels passed.

        models = {}

        for avg in RANKS:

            for name in [
                "GenUniform",
                "GenDynamic",
                "RefUniform",
                "RefDynamic"
            ]:

                mask,saved = load_mask(
                    name,avg,seed
                )

                rebuilt = apply_mask(
                    base["logits"],C,mask
                )

                assert np.allclose(
                    saved,rebuilt,
                    atol=1e-6,
                    rtol=1e-8
                ), (
                    "E42 dictionary replay mismatch",
                    seed,name,avg
                )

                models[name,avg] = (
                    mask,rebuilt
                )

                if name not in [
                    "RefUniform",
                    "RefDynamic"
                ]:

                    continue

                quota = np.full(
                    K,
                    avg
                    if name=="RefUniform"
                    else MAX_RANK
                )

                swap_name = name+"_Swap"

                new_mask,new_logits = (
                    swap_refine(
                        base,C,target,active,
                        mask,quota,
                        seed,swap_name,avg
                    )
                )

                models[swap_name,avg] = (
                    new_mask,new_logits
                )

        # B. Evaluation and oracle audit.
        # All model selections are finished.

        oracle = oracle_reference(
            base["q"]
        )

        evaluate(
            "MeanOnly",0,seed,
            np.zeros_like(active),
            base["logits"],
            base,qh,order,
            target,audit,oracle
        )

        for (name,avg),(mask,z) in (
            models.items()
        ):

            evaluate(
                name,avg,seed,
                mask,z,base,qh,order,
                target,audit,oracle
            )

        single = single_audit(
            base,C,G,bank,active,
            qh,target,audit,oracle,
            order,seed
        )

        pair_audit(
            base,C,active,qh,
            target,audit,oracle,
            order,single,seed
        )

        pd.DataFrame(
            single_records
        ).to_csv(
            OUT/"single_directions.csv",
            index=False
        )

        pd.DataFrame(
            pair_records
        ).to_csv(
            OUT/"pair_interactions.csv",
            index=False
        )

        pd.DataFrame(
            swap_records
        ).to_csv(
            OUT/"swap_trace.csv",
            index=False
        )

        pd.DataFrame(
            model_records
        ).to_csv(
            OUT/"metrics.csv",
            index=False
        )

# ==========================================
# 11. Summary
# ==========================================

def rho(x,y):

    if np.std(x)==0 or np.std(y)==0:
        return np.nan

    return spearmanr(x,y).statistic


single = pd.DataFrame(single_records)
pairs = pd.DataFrame(pair_records)
models = pd.DataFrame(model_records)

print("\n===== E43 SINGLE DIRECTION BIAS =====")

rows = []

for seed,g in single.groupby("seed"):

    row = {
        "seed":seed,

        "reference_oracle_rho":
            rho(
                g.reference_gain,
                g.oracle_CE_gain
            ),

        "reference_ARI_rho":
            rho(
                g.reference_gain,
                g.delta_ARI
            ),

        "oracle_ARI_rho":
            rho(
                g.oracle_CE_gain,
                g.delta_ARI
            ),

        "oracle_RawARI_rho":
            rho(
                g.oracle_CE_gain,
                g.delta_RawARI
            ),

        "mean_abs_bias":
            g.reference_bias.abs().mean(),

        "opposite_gain_sign":
            np.mean(
                g.reference_gain
                *g.oracle_CE_gain<0
            ),

        "ARI_unchanged":
            np.mean(
                g.delta_ARI.abs()<1e-12
            )
    }

    rows.append(row)

bias = pd.DataFrame(rows)

bias.to_csv(
    OUT/"bias_summary.csv",index=False
)

print(
    bias.round(5).to_string(index=False)
)

print("\n===== E43 PAIR INTERACTION =====")

rows = []

for name,g in pairs.groupby("type"):

    row = {
        "type":name,
        "pairs":len(g),

        "positive_interaction":
            np.mean(
                g.interaction>1e-10
            ),

        "negative_interaction":
            np.mean(
                g.interaction<-1e-10
            ),

        "mean_abs_interaction":
            g.interaction.abs().mean(),

        "hessian_rho":
            rho(
                g.local_hessian,
                g.interaction
            ),

        "ARI_interaction_rho":
            rho(
                g.interaction,
                g.ARI_interaction
            ),

        "ARI_synergy_fraction":
            np.mean(
                g.both_single_nonpositive
                & g.pair_positive
            )
    }

    rows.append(row)

interaction = pd.DataFrame(rows)

interaction.to_csv(
    OUT/"interaction_summary.csv",
    index=False
)

print(
    interaction.round(5)
    .to_string(index=False)
)

print("\n===== E43 SWAP MODELS =====")

summary = models.groupby([
    "method","budget"
]).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),
    clusters=("clusters","min"),
    min_size=("min_size","min"),
    reference_gain=(
        "reference_gain","mean"
    ),
    audit_gain=("audit_gain","mean"),
    oracle_gain=("oracle_gain","mean"),
    rank_std=("rank_std","mean"),
    spot_rank=("spot_rank","mean")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",index=False
)

print(
    summary.sort_values(
        ["budget","ARI"],
        ascending=[True,False]
    ).round(5).to_string(index=False)
)

print("\n===== E43 PAIRED SWAP GAINS =====")

for name in [
    "RefUniform",
    "RefDynamic"
]:

    original = models[
        models.method==name
    ].set_index(["seed","budget"])

    swapped = models[
        models.method==name+"_Swap"
    ].set_index(["seed","budget"])

    cols = [
        "ARI","RawARI",
        "reference_gain",
        "audit_gain",
        "oracle_gain"
    ]

    delta = (
        swapped[cols]-original[cols]
    )

    print("\n",name)

    print(
        delta.groupby("budget")
        .mean().round(5).to_string()
    )

print("\nFinished:",OUT)
