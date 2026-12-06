import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.optimize import linear_sum_assignment

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

# ========================================
# 1. Configuration
# ========================================

OUT = Path("results/E31_consensus") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

E30 = Path(
    "results/E30_rna_dominant/20261127_203707"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

SCGPT = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

SEEDS = [42,123,2026]

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)

N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ========================================
# 2. Reuse exact previous implementations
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
    "scripts/E23_evaluate.py",
    [
        "unit",
        "adjacency",
        "load_embedding",
        "spatial_graph",
        "expression_graph",
        "rw",
        "dual_features"
    ]
)

import_functions(
    "scripts/E30_rna_dominant.py",
    [
        "reorder",
        "load_rna",
        "nested_pca",
        "pca_dim",
        "rms",
        "block_norm",
        "weak_fusion",
        "region_average"
    ]
)

# ========================================
# 3. Load existing RNA posteriors
# ========================================

def load_q(method,k,seed):

    path = E30 / (
        f"{method}_K{k}_{seed}.npz"
    )

    with np.load(
        path,allow_pickle=True
    ) as f:

        q = reorder(
            f["posterior"],
            f["barcode"]
        )

    assert q.shape == (N,k)
    assert np.isfinite(q).all()
    assert (q>=0).all()

    q /= q.sum(axis=1,keepdims=True)

    return q


As = spatial_graph(E14,ids)

zlegacy = load_embedding(
    SCGPT/"Legacy1200_CLS.npz",
    ids
)

z4096 = load_embedding(
    SCGPT/"Random4096_CLS.npz",
    ids
)

Ag = expression_graph(
    zlegacy,k=10
)

zdual = dual_features(
    zlegacy,As,Ag
)

# ========================================
# 4. Gaussian mixture heads
# ========================================

def gmm(z,k,seed,cov="tied",reg=1e-3):

    z = rms(z)

    model = GaussianMixture(
        n_components=k,
        covariance_type=cov,
        reg_covar=reg,
        n_init=5 if k==20 else 10,
        max_iter=300,
        random_state=seed
    ).fit(z)

    return model.predict_proba(z)


# ========================================
# 5. Consensus relationships
# ========================================

def spectral_consensus(qs,k,seed,hard=False):

    blocks = []

    for q in qs:

        if hard:

            q = np.eye(k)[
                q.argmax(axis=1)
            ]

        blocks.append(q)

    B = np.column_stack(
        blocks
    ) / np.sqrt(len(blocks))

    # A = B @ B.T
    # Do not materialize dense NxN graph.

    degree = B @ B.sum(axis=0)

    assert (degree>0).all()

    C = B / np.sqrt(
        degree[:,None]
    )

    U,S,V = np.linalg.svd(
        C,
        full_matrices=False
    )

    assert len(S)>=k

    U = normalize(U[:,:k])

    pred = KMeans(
        n_clusters=k,
        n_init=30,
        random_state=seed
    ).fit_predict(U)

    return pred


def align_posteriors(anchor,q):

    # Align component IDs without labels.

    rows,cols = linear_sum_assignment(
        -(anchor.T @ q)
    )

    aligned = np.zeros_like(q)

    aligned[:,rows] = q[:,cols]

    return aligned


def consensus_posterior(qs):

    anchor = qs[0]

    aligned = [anchor]

    for q in qs[1:]:

        aligned.append(
            align_posteriors(anchor,q)
        )

    return np.mean(
        aligned,axis=0
    )


# ========================================
# 6. Evaluation only
# ========================================

LABELS = {
    4:pd.Categorical(
        meta.annot_type
    ).codes,

    20:pd.Categorical(
        meta.fine_annot_type
    ).codes
}

for k,y in LABELS.items():

    assert (y>=0).all()
    assert len(np.unique(y))==k


records = []


def evaluate(name,pred,k,seed):

    pred = np.asarray(pred)

    assert pred.shape == (N,)

    y = LABELS[k]

    row = {
        "method":name,
        "K":k,
        "seed":seed,

        "ARI":
            adjusted_rand_score(y,pred),

        "NMI":
            normalized_mutual_info_score(
                y,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                y,pred
            ),

        "clusters":
            len(np.unique(pred))
    }

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_K{k}_{seed}.npz",
        barcode=ids,
        prediction=pred
    )

    print(
        seed,
        f"K{k}",
        name,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        flush=True
    )


def eval_q(name,q,k,seed):

    evaluate(
        name,q.argmax(axis=1),k,seed
    )


# ========================================
# 7. Main experiment
# ========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print(
            "\n===== SEED",seed,"=====",
            flush=True
        )

        # --------------------------------
        # A. Strong RNA representations
        # --------------------------------

        hybrid = nested_pca(
            load_rna(
                "HybridRNA_multiscale",seed
            ),
            seed
        )

        raw = nested_pca(
            load_rna(
                "OldRNA64_multiscale",seed
            ),
            seed
        )

        nb = nested_pca(
            load_rna(
                "NB64_multiscale",seed
            ),
            seed
        )

        FINE = {
            "Hybrid16":hybrid[:,:16],

            "RawMulti8":raw[:,:8],

            "NB16":nb[:,:16]
        }

        COARSE = {
            "LegacyDual32":
                pca_dim(zdual,32,seed),

            "Random4096_32":
                pca_dim(z4096,32,seed)
        }

        # Existing exact E30 posteriors.

        fine_q = {
            name:load_q(name,20,seed)
            for name in FINE
        }

        coarse_q = {
            name:load_q(name,4,seed)
            for name in COARSE
        }

        for k,bank in [
            (4,coarse_q),
            (20,fine_q)
        ]:

            for name,q in bank.items():

                eval_q(
                    name+"_Baseline",
                    q,k,seed
                )

        # --------------------------------
        # B. Covariance ablation
        # --------------------------------

        for k,bank in [
            (4,COARSE),
            (20,FINE)
        ]:

            for name,z in bank.items():

                for cov,reg in [
                    ("tied",.01),
                    ("tied",.10),
                    ("diag",.001),
                    ("full",.001),
                    ("full",.01),
                    ("spherical",.001)
                ]:

                    q = gmm(
                        z,k,seed,cov,reg
                    )

                    eval_q(
                        f"{name}_{cov}_{reg}",
                        q,k,seed
                    )

        # --------------------------------
        # C. RNA consensus at K20
        # --------------------------------

        banks = {

            "H_R":[
                fine_q["Hybrid16"],
                fine_q["RawMulti8"]
            ],

            "H_N":[
                fine_q["Hybrid16"],
                fine_q["NB16"]
            ],

            "R_N":[
                fine_q["RawMulti8"],
                fine_q["NB16"]
            ],

            "H_R_N":[
                fine_q["Hybrid16"],
                fine_q["RawMulti8"],
                fine_q["NB16"]
            ]
        }

        partitions = {
            "Hybrid":fine_q[
                "Hybrid16"
            ].argmax(axis=1)
        }

        for name,qs in banks.items():

            pred = spectral_consensus(
                qs,20,seed
            )

            evaluate(
                f"Consensus_{name}_Soft",
                pred,20,seed
            )

            if name=="H_R_N":

                partitions[
                    "Consensus"
                ] = pred

            pred_hard = spectral_consensus(
                qs,20,seed,hard=True
            )

            evaluate(
                f"Consensus_{name}_Hard",
                pred_hard,20,seed
            )

            q = consensus_posterior(qs)

            eval_q(
                f"Consensus_{name}_Vote",
                q,20,seed
            )

        # --------------------------------
        # D. Coarse semantic consensus
        # --------------------------------

        qs = list(coarse_q.values())

        qcoarse = consensus_posterior(qs)

        eval_q(
            "CoarseConsensus_Vote",
            qcoarse,4,seed
        )

        pred = spectral_consensus(
            qs,4,seed
        )

        evaluate(
            "CoarseConsensus_Spectral",
            pred,4,seed
        )

        for name,q in [
            *coarse_q.items(),
            ("CoarseConsensus",qcoarse)
        ]:

            for part,groups in (
                partitions.items()
            ):

                qr = region_average(
                    q,groups
                )

                eval_q(
                    f"{name}_{part}_Region",
                    qr,4,seed
                )

        # --------------------------------
        # E. Random-feature controls
        # --------------------------------

        rng = np.random.default_rng(
            seed+30000
        )

        for name,z in FINE.items():

            gaussian = rng.normal(
                size=(N,8)
            )

            shuffled = hybrid[
                rng.permutation(N),:8
            ]

            for tag,noise in [
                ("GaussianNoise",gaussian),
                ("ShuffledRNA",shuffled)
            ]:

                x = weak_fusion(
                    z,noise,.25
                )

                q = gmm(
                    x,20,seed
                )

                eval_q(
                    f"{name}_{tag}",
                    q,20,seed
                )

            # Reuse the original shuffled
            # visual experiment for comparison.

            q = load_q(
                name+"_HEshuffle0.25",
                20,seed
            )

            eval_q(
                name+"_ShuffledVisual",
                q,20,seed
            )

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

# ========================================
# 8. Summary
# ========================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["K","method"]
).agg(
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    clusters=("clusters","min")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

for k in [4,20]:

    print(f"\n===== E31 K{k} TOP 30 =====")

    print(
        summary[summary.K==k]
        .sort_values(
            "ARI",ascending=False
        )
        .head(30)
        .round(5)
        .to_string(index=False)
    )

print("\n===== RANDOM FEATURE AUDIT =====")

print(
    summary[
        summary.method.str.contains(
            "GaussianNoise|ShuffledRNA|ShuffledVisual"
        )
    ].sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

print("\nFinished:",OUT)
