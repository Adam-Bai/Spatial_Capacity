import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy import sparse as sp

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

from threadpoolctl import threadpool_limits

OUT = Path("results/E30_rna_dominant") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

VIS = Path(
    "results/E29_brca1_visual/multiscale_features.npz"
)

SCGPT = Path(
    "results/E23_scgpt/BRCA1_20261126_183219"
)

SEEDS = [42, 123, 2026]

meta = pd.read_csv(
    E14 / "aligned_metadata.csv",
    dtype={"barcode": str}
)

ids = meta.barcode.to_numpy(dtype=str)

N = len(ids)

assert N == 3798
assert len(set(ids)) == N

# ========================================
# 1. Import verified graph functions
# ========================================

def import_functions(path, names):

    tree = ast.parse(Path(path).read_text())

    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in names
    ]

    assert {n.name for n in nodes} == set(names)

    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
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

# ========================================
# 2. Data alignment
# ========================================

def reorder(z, bc):

    bc = np.asarray(bc).astype(str)

    assert len(set(bc)) == N
    assert set(bc) == set(ids)

    idx = pd.Index(bc).get_indexer(ids)

    assert (idx >= 0).all()

    z = z[idx]

    assert np.isfinite(z).all()

    return z.astype(np.float64)


def load_rna(method, seed):

    path = E14 / f"{method}_{seed}_features.npz"

    with np.load(path, allow_pickle=True) as f:

        return reorder(
            f["embedding"], f["barcode"]
        )


with np.load(VIS, allow_pickle=False) as f:

    H = reorder(
        f["features"], f["barcode"]
    )

    assert np.array_equal(
        f["scales_um"],
        [55,100,200,400,800]
    )

assert H.shape == (N,5,1024)

As = spatial_graph(E14, ids).tocsr()

zlegacy = load_embedding(
    SCGPT / "Legacy1200_CLS.npz", ids
)

z4096 = load_embedding(
    SCGPT / "Random4096_CLS.npz", ids
)

Ag = expression_graph(zlegacy, k=10)

zdual = dual_features(zlegacy, As, Ag)

# ========================================
# 3. Nested PCA and block normalization
# ========================================

def nested_pca(z, seed):

    dmax = min(128, z.shape[1], len(z)-1)

    return PCA(
        n_components=dmax,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)


def pca_dim(z, d, seed):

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


def block_norm(z):

    # Center and normalize total block energy.
    # Preserve the relative RNA geometry.

    z = z-z.mean(axis=0,keepdims=True)

    return z / max(
        np.sqrt(np.mean(np.sum(z*z,axis=1))),
        1e-12
    )


def weak_fusion(r,h,w):

    if w == 0:

        return rms(r)

    return rms(
        np.column_stack([
            block_norm(r),
            w*block_norm(h)
        ])
    )


def visual_features(seed):

    hs = [
        normalize(
            pca_dim(H[:,j,:],64,seed)
        )
        for j in range(5)
    ]

    local = normalize(
        np.column_stack(hs[:3])
    )

    context = normalize(
        np.column_stack(hs[2:])
    )

    return {
        "local":pca_dim(local,8,seed),
        "context":pca_dim(context,8,seed)
    }, local


# ========================================
# 4. Clustering posterior
# ========================================

def posterior(z,k,seed,n_init):

    z = rms(z)

    model = GaussianMixture(
        n_components=k,
        covariance_type="tied",
        reg_covar=1e-3,
        n_init=n_init,
        max_iter=300,
        random_state=seed
    ).fit(z)

    return model.predict_proba(z)


# ========================================
# 5. Visual-guided spatial graph
# ========================================

def row_normalize(A):

    d = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return sp.diags(
        1/np.maximum(d,1e-12)
    ) @ A


Wsp = row_normalize(As)


def visual_graph(h):

    h = normalize(h)

    e = As.tocoo()

    cosine = np.sum(
        h[e.row]*h[e.col],
        axis=1
    )

    cosine = np.clip(cosine,-1,1)

    # A fixed temperature.
    # Do not tune using reference labels.

    weight = e.data * (
        .10 + .90*np.exp(
            (cosine-1)/.25
        )
    )

    A = sp.csr_matrix(
        (weight,(e.row,e.col)),
        shape=As.shape
    )

    return row_normalize(A)


def diffuse(q,W,alpha,steps):

    p = q.copy()

    for _ in range(steps):

        p = (
            (1-alpha)*q
            + alpha*(W@p)
        )

    return p


def region_average(q,groups):

    out = np.zeros_like(q)

    for g in np.unique(groups):

        mask = groups==g

        out[mask] = q[mask].mean(axis=0)

    return out


# ========================================
# 6. Evaluation
# ========================================

LABELS = {
    4:pd.Categorical(meta.annot_type).codes,
    20:pd.Categorical(meta.fine_annot_type).codes
}

for k,y in LABELS.items():

    assert (y>=0).all()

    assert len(np.unique(y))==k


records = []


def evaluate(name,q,k,seed):

    pred = q.argmax(axis=1)

    y = LABELS[k]

    row = {
        "method":name,
        "K":k,
        "seed":seed,
        "ARI":adjusted_rand_score(y,pred),
        "NMI":normalized_mutual_info_score(y,pred),
        "AMI":adjusted_mutual_info_score(y,pred),
        "clusters":len(np.unique(pred))
    }

    records.append(row)

    np.savez_compressed(
        OUT/f"{name}_K{k}_{seed}.npz",
        barcode=ids,
        prediction=pred,
        posterior=q
    )

    print(
        seed,
        f"K{k}",
        name,
        "ARI",round(row["ARI"],5),
        "NMI",round(row["NMI"],5),
        flush=True
    )


# ========================================
# 7. Main experiment
# ========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        print("\n===== SEED",seed,"=====")

        visual,local_full = visual_features(seed)

        Whe = visual_graph(local_full)

        rng = np.random.default_rng(seed+10000)

        permutation = rng.permutation(N)

        Wshuffle = visual_graph(
            local_full[permutation]
        )

        # --------------------------------
        # 7A. Restore strong RNA baselines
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

        # Match E22 GMM settings.

        fine_specs = {
            "Hybrid16":hybrid[:,:16],
            "RawMulti8":raw[:,:8],
            "NB16":nb[:,:16]
        }

        fine_posteriors = {}

        for name,z in fine_specs.items():

            q = posterior(z,20,seed,5)

            fine_posteriors[name] = q

            evaluate(name,q,20,seed)

        # Fixed-dimension controls.

        for d in [24,32,64]:

            q = posterior(
                hybrid[:,:d],20,seed,5
            )

            evaluate(
                f"Hybrid{d}",q,20,seed
            )

        groups = fine_posteriors[
            "Hybrid16"
        ].argmax(axis=1)

        # --------------------------------
        # 7B. Restore strong coarse experts
        # --------------------------------

        coarse_specs = {
            "LegacyDual32":
                pca_dim(zdual,32,seed),

            "Random4096_32":
                pca_dim(z4096,32,seed)
        }

        coarse_posteriors = {}

        for name,z in coarse_specs.items():

            q = posterior(z,4,seed,10)

            coarse_posteriors[name] = q

            evaluate(name,q,4,seed)

            qr = region_average(q,groups)

            evaluate(
                name+"_Region",
                qr,4,seed
            )

        # --------------------------------
        # 7C. RNA-dominant weak fusion
        # --------------------------------

        for k,specs,n_init,h in [
            (20,fine_specs,5,visual["context"]),
            (4,coarse_specs,10,visual["local"])
        ]:

            for name,z in specs.items():

                for w in [.10,.25,.50]:

                    x = weak_fusion(
                        z,h,w
                    )

                    q = posterior(
                        x,k,seed,n_init
                    )

                    evaluate(
                        f"{name}_HE{w}",
                        q,k,seed
                    )

                    if k==4:

                        evaluate(
                            f"{name}_HE{w}_Region",
                            region_average(
                                q,groups
                            ),
                            k,seed
                        )

                # Shuffled vision control:
                # same dimensions and weight.

                q = posterior(
                    weak_fusion(
                        z,h[permutation],.25
                    ),
                    k,seed,n_init
                )

                evaluate(
                    name+"_HEshuffle0.25",
                    q,k,seed
                )

        # --------------------------------
        # 7D. Posterior boundary correction
        # --------------------------------

        for k,bank in [
            (20,fine_posteriors),
            (4,coarse_posteriors)
        ]:

            for name,q in bank.items():

                for alpha in [.40,.70]:

                    for graph_name,W in [
                        ("Spatial",Wsp),
                        ("Visual",Whe),
                        ("ShuffleVisual",Wshuffle)
                    ]:

                        p = diffuse(
                            q,W,alpha,3
                        )

                        evaluate(
                            f"{name}_{graph_name}"
                            f"_Smooth{alpha}",
                            p,k,seed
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

    print(f"\n===== E30 K{k} TOP 25 =====")

    print(
        summary[summary.K==k]
        .sort_values(
            "ARI",ascending=False
        )
        .head(25)
        .round(5)
        .to_string(index=False)
    )

print("\nFinished:",OUT)

