import ast
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np
import pandas as pd

from scipy import sparse
from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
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

HVG = 2000
PCA_DIM = 64

SEEDS = [42,123,2026]
BANK_SIZE = 16
POOL_SIZE = 1024

DATA = Path("data/external/BRCA1")

E51 = Path(
    "results/E51_spatial_capacity/"
    "20261129_145749"
)

E14 = sorted(
    Path("results/E14_brca1").glob(
        "BRCA1_coarse_*/aligned_metadata.csv"
    )
)[-1].parent

OUT = Path("results/E52_molecular_capacity") / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True)

meta = pd.read_csv(
    E14/"aligned_metadata.csv",
    dtype={"barcode":str}
)

ids = meta.barcode.to_numpy(dtype=str)
N = len(ids)
M = N*(N-1)/2

assert N == 3798
assert len(set(ids)) == N

# ==========================================
# 2. Import stable capacity EM
# ==========================================

path = Path(
    "scripts/E46_basis_invariance_stable.py"
)

names = {
    "stable_posterior",
    "stable_statistics",
    "stable_allocate",
    "stable_fit"
}

tree = ast.parse(path.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n,ast.FunctionDef)
    and n.name in names
]

assert {n.name for n in nodes} == names

exec(
    compile(
        ast.Module(
            body=nodes,type_ignores=[]
        ),
        str(path),
        "exec"
    ),
    globals()
)

# ==========================================
# 3. Load raw integer UMI counts
# ==========================================

def load_counts():

    path = DATA/"filtered_feature_bc_matrix.h5"

    with h5py.File(path,"r") as f:

        g = f["matrix"]

        shape = tuple(
            int(v) for v in g["shape"][:]
        )

        X = sparse.csc_matrix(
            (
                g["data"][:],
                g["indices"][:],
                g["indptr"][:]
            ),
            shape=shape
        ).T.tocsr()

        bc = g["barcodes"][:].astype(str)

        if "feature_type" in g["features"]:

            ft = g["features"][
                "feature_type"
            ][:].astype(str)

            X = X[:,ft=="Gene Expression"]

    index = pd.Index(bc).get_indexer(ids)

    assert (index>=0).all()

    X = X[index].tocsr()

    X.sum_duplicates()

    assert (X.data>=0).all()

    assert np.all(
        X.data==np.floor(X.data)
    )

    X = X.astype(np.int64)

    X.eliminate_zeros()

    print(
        "Raw counts:",X.shape,
        "UMIs:",int(X.sum()),
        "NNZ:",X.nnz,
        flush=True
    )

    return X


X = load_counts()

# ==========================================
# 4. Split molecules without overlap
# ==========================================

def split_counts(X,seed):

    rng = np.random.default_rng(
        seed+52000
    )

    original = X.data

    a = rng.binomial(
        original,.5
    )

    remaining = original-a

    b = rng.binomial(
        remaining,.5
    )

    c = remaining-b

    assert np.array_equal(
        a+b+c,original
    )

    views = []

    for values in [a,b,c]:

        V = sparse.csr_matrix(
            (
                values,
                X.indices.copy(),
                X.indptr.copy()
            ),
            shape=X.shape
        )

        V.eliminate_zeros()

        views.append(V)

    assert sum(
        int(v.sum()) for v in views
    ) == int(X.sum())

    print(
        "Molecular split:",
        [int(v.sum()) for v in views],
        flush=True
    )

    return views

# ==========================================
# 5. Fixed physical spatial graph
# ==========================================

sp = pd.read_csv(
    E51/"spots.csv.gz",
    dtype={"barcode":str}
)

sp = sp[
    (sp.seed==42)
    &(sp.source=="CrossFrozen")
    &(sp.policy=="Uniform")
]

assert not sp.barcode.duplicated().any()

xy = sp.set_index(
    "barcode"
).loc[ids,["x","y"]].to_numpy()

assert np.isfinite(xy).all()

tree = cKDTree(xy)

dist,idx = tree.query(
    xy,k=7
)

spacing = np.median(
    dist[:,1]
)

rows = np.repeat(
    np.arange(N),6
)

cols = idx[:,1:].ravel()

keep = (
    dist[:,1:].ravel()
    <=1.35*spacing
)

G = sparse.csr_matrix(
    (
        np.ones(keep.sum()),
        (
            rows[keep],
            cols[keep]
        )
    ),
    shape=(N,N)
)

G = G.maximum(G.T)

G = G+sparse.eye(
    N,format="csr"
)

degree = np.asarray(
    G.sum(axis=1)
).ravel()

P = sparse.diags(
    1./degree
)@G

# ==========================================
# 6. Independent feature construction
# ==========================================

def rms_scale(z):

    z = z-z.mean(
        axis=0,keepdims=True
    )

    return z/max(
        np.sqrt(np.mean(z*z)),
        1e-12
    )


def make_features(V,seed):

    library = np.asarray(
        V.sum(axis=1)
    ).ravel()

    print(
        "Empty spots in view:",
        int((library==0).sum())
    )

    L = V.astype(
        np.float64
    ).multiply(
        (
            1e4/np.maximum(library,1)
        )[:,None]
    ).tocsr()

    L.data = np.log1p(
        L.data
    )

    mean = np.asarray(
        L.mean(axis=0)
    ).ravel()

    variance = np.asarray(
        L.multiply(L).mean(axis=0)
    ).ravel()-mean**2

    available = np.flatnonzero(
        variance>1e-12
    )

    assert len(available)>=PCA_DIM

    genes = available[
        np.argsort(
            -variance[available],
            kind="stable"
        )[:HVG]
    ]

    dense = L[:,genes].toarray()

    # RNA-only feature basis.
    Z = PCA(
        n_components=PCA_DIM,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(dense)

    rna = rms_scale(
        Z[:,:DMAX]
    )

    # Spatial multiscale expression.
    Z1 = P@Z
    Z2 = P@Z1

    combined = np.column_stack([
        rms_scale(Z),
        rms_scale(Z1),
        rms_scale(Z2)
    ])

    multi = PCA(
        n_components=DMAX,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(combined)

    multi = rms_scale(multi)

    return {
        "RNA":rna,
        "Multi":multi
    }

# ==========================================
# 7. GMM initialization and fusion
# ==========================================

def gmm_q(x,d,seed):

    model = GaussianMixture(
        n_components=K,
        covariance_type="tied",
        reg_covar=REG,
        n_init=5,
        max_iter=200,
        random_state=seed
    )

    model.fit(x[:,:d])

    q = model.predict_proba(
        x[:,:d]
    )

    assert np.isfinite(q).all()

    assert (
        q.sum(axis=0)>0
    ).all()

    return q


def fuse(anchor,q):

    rows,cols = linear_sum_assignment(
        -(anchor.T@q)
    )

    aligned = np.zeros_like(q)

    aligned[:,rows] = q[:,cols]

    return (
        anchor+aligned
    )/2


def whiten(x,q):

    x = x-x.mean(
        axis=0,keepdims=True
    )

    nk = q.sum(axis=0)

    mu = (
        q.T@x
    )/nk[:,None]

    C = (
        x.T@x
        -(mu.T*nk)@mu
    )/len(x)

    C = (
        C+C.T
    )/2+REG*np.eye(DMAX)

    L = np.linalg.cholesky(C)

    return solve_triangular(
        L,x.T,lower=True
    ).T


def reference_partitions(features,seed):

    refs = {}

    for name,x in features.items():

        q8 = gmm_q(x,8,seed)
        q16 = gmm_q(x,16,seed)

        refs[name] = [

            q8.argmax(axis=1),

            q16.argmax(axis=1),

            fuse(q16,q8).argmax(axis=1)
        ]

    return refs

# ==========================================
# 8. Exact pairwise relation correlation
# ==========================================

def choose2(x):

    x = np.asarray(
        x,dtype=np.float64
    )

    return x*(x-1)/2


def relation_mcc(p,r):

    # Pearson correlation between
    # two binary co-assignment vectors.
    #
    # No N x N matrix is constructed.

    a = choose2(
        np.bincount(p,minlength=K)
    ).sum()

    b = choose2(
        np.bincount(r,minlength=K)
    ).sum()

    table = np.bincount(
        p*K+r,
        minlength=K*K
    )

    c = choose2(table).sum()

    numerator = c-a*b/M

    denominator = np.sqrt(
        max(a*(1-a/M),0.)
        *max(b*(1-b/M),0.)
    )

    if denominator<=1e-12:

        return 0.

    return numerator/denominator


def agreement(p,refs,kind):

    if kind=="MCC":

        return np.mean([
            relation_mcc(p,r)
            for r in refs
        ])

    if kind=="ARI":

        return np.mean([
            adjusted_rand_score(p,r)
            for r in refs
        ])

    raise ValueError(kind)

# ==========================================
# 9. Capacity permutation bank
# ==========================================

def make_dimension_bank(dims,q0,seed):

    rng = np.random.default_rng(
        seed+52100
    )

    seen = {
        tuple(dims.tolist())
    }

    pool = []

    for _ in range(20000):

        d = rng.permutation(dims)

        key = tuple(d.tolist())

        if key in seen:
            continue

        seen.add(key)

        pool.append(d)

        if len(pool)>=POOL_SIZE:
            break

    random_bank = pool[:BANK_SIZE]

    rest = pool[BANK_SIZE:]

    # Match initial posterior-weighted
    # capacity as closely as possible.

    mass = q0.mean(axis=0)

    target = mass@dims

    rest.sort(
        key=lambda d:abs(mass@d-target)
    )

    matched_bank = rest[:BANK_SIZE]

    output = [
        (f"Random{j:02d}",d)
        for j,d in enumerate(random_bank)
    ]

    output += [
        (f"Matched{j:02d}",d)
        for j,d in enumerate(matched_bank)
    ]

    print(
        "Unique permutations:",len(pool),
        "Bank experts:",len(output),
        flush=True
    )

    return output

# ==========================================
# 10. Candidate model construction
# ==========================================

def pack(name,result,qh,dims):

    raw = result["q"]

    hr = fuse(qh,raw)

    return {
        "name":name,
        "dims":np.asarray(dims),
        "raw":raw,
        "hr":hr,
        "pred":hr.argmax(axis=1),
        "LL":result["ll"]
    }


def fit_candidate(name,y,q0,qh,dims):

    result = stable_fit(
        y,q0,dims=dims
    )

    return pack(
        name,result,qh,dims
    )


def score_candidates(
    bank,refsB,refsC
):

    allB = refsB["RNA"]+refsB["Multi"]

    allC = refsC["RNA"]+refsC["Multi"]

    for i,model in enumerate(bank):

        p = model["pred"]

        others = [
            m["pred"]
            for j,m in enumerate(bank)
            if j!=i
        ]

        model["A_Medoid"] = (
            agreement(p,others,"ARI")
            if others else 0.
        )

        model["B_ARI"] = agreement(
            p,allB,"ARI"
        )

        model["B_MCC"] = agreement(
            p,allB,"MCC"
        )

        model["B_RNA"] = agreement(
            p,refsB["RNA"],"MCC"
        )

        model["B_Multi"] = agreement(
            p,refsB["Multi"],"MCC"
        )

        # C scores are audit only.
        # Never use them for selection.

        model["C_ARI"] = agreement(
            p,allC,"ARI"
        )

        model["C_MCC"] = agreement(
            p,allC,"MCC"
        )

    return bank

# ==========================================
# 11. Evaluation
# ==========================================

records = []
bank_records = []
view_records = []
correlation_records = []

score_names = [
    "A_Medoid",
    "B_ARI",
    "B_MCC",
    "B_RNA",
    "B_Multi",
    "C_ARI",
    "C_MCC"
]


def evaluate(model,labels,q0):

    pred = model["pred"]

    raw = model["raw"].argmax(
        axis=1
    )

    dims = model["dims"]

    return {
        "ARI":
            adjusted_rand_score(
                labels,pred
            ),

        "RawARI":
            adjusted_rand_score(
                labels,raw
            ),

        "NMI":
            normalized_mutual_info_score(
                labels,pred
            ),

        "AMI":
            adjusted_mutual_info_score(
                labels,pred
            ),

        "clusters":
            len(np.unique(pred)),

        "raw_clusters":
            len(np.unique(raw)),

        "min_size":
            np.bincount(
                pred,minlength=K
            ).min(),

        "mean_dim":dims.mean(),

        "dim_std":dims.std(),

        "initial_spot_dim":
            (q0@dims).mean(),

        "final_spot_dim":
            (model["raw"]@dims).mean(),

        "LL":model["LL"],

        **{
            key:model.get(key,np.nan)
            for key in score_names
        }
    }


def rho(a,b):

    if np.std(a)==0 or np.std(b)==0:
        return np.nan

    return spearmanr(a,b).statistic

# ==========================================
# 12. Main experiment
# ==========================================

with threadpool_limits(limits=4):

    for seed in SEEDS:

        XA,XB,XC = split_counts(
            X,seed
        )

        FA = make_features(XA,seed)
        FB = make_features(XB,seed+1)
        FC = make_features(XC,seed+2)

        # ------------------------------
        # A trains every candidate model
        # ------------------------------

        x = FA["Multi"]

        q0 = gmm_q(x,8,seed)

        qh = gmm_q(x,16,seed)

        y = whiten(x,q0)

        uniform = fit_candidate(
            "Uniform8",y,q0,qh,
            np.full(K,8)
        )

        full = fit_candidate(
            "Full32",y,q0,qh,
            np.full(K,DMAX)
        )

        dynamic_result = stable_fit(
            y,q0,dims=None
        )

        dims = dynamic_result["dims"]

        dynamic = pack(
            "Dynamic8",
            dynamic_result,
            qh,dims
        )

        frozen = fit_candidate(
            "Frozen8",y,q0,qh,dims
        )

        assert dims.sum()==BUDGET

        print(
            "Dynamic capacities:",
            dims.tolist(),
            flush=True
        )

        bank = [frozen]

        for name,d in make_dimension_bank(
            dims,q0,seed
        ):

            model = fit_candidate(
                name,y,q0,qh,d
            )

            bank.append(model)

        # ------------------------------
        # B and C obtain independent
        # split-count representations.
        # ------------------------------

        refsB = reference_partitions(
            FB,seed+100
        )

        refsC = reference_partitions(
            FC,seed+200
        )

        bank = score_candidates(
            bank,refsB,refsC
        )

        # Score the fixed/full controls.
        controls = [
            uniform,full,dynamic
        ]

        allB = (
            refsB["RNA"]
            +refsB["Multi"]
        )

        allC = (
            refsC["RNA"]
            +refsC["Multi"]
        )

        for model in controls:

            p = model["pred"]

            model["B_ARI"] = agreement(
                p,allB,"ARI"
            )

            model["B_MCC"] = agreement(
                p,allB,"MCC"
            )

            model["C_ARI"] = agreement(
                p,allC,"ARI"
            )

            model["C_MCC"] = agreement(
                p,allC,"MCC"
            )

        # ------------------------------
        # Selection: no pathology labels.
        # C cannot participate.
        # ------------------------------

        selected = {

            "Uniform8":uniform,
            "Full32":full,
            "Dynamic8":dynamic,
            "Frozen8":frozen
        }

        for method in [

            "A_Medoid",
            "B_ARI",
            "B_MCC",
            "B_RNA",
            "B_Multi"

        ]:

            best = max(
                bank,key=lambda m:m[method]
            )

            selected[method] = best

        # Allow the uniform model to compete
        # in the same total-capacity budget.

        selected["B_MCC_AllowUniform"] = max(
            bank+[uniform],
            key=lambda m:m["B_MCC"]
        )

        # ------------------------------
        # All capacity selections frozen.
        # Pathology evaluation begins.
        # ------------------------------

        labels = pd.Categorical(
            meta.fine_annot_type
        ).codes

        assert (labels>=0).all()
        assert len(np.unique(labels))==K

        for method,model in selected.items():

            row = {
                "seed":seed,
                "method":method,
                "selected":model["name"],

                **evaluate(
                    model,labels,q0
                )
            }

            records.append(row)

            np.savez_compressed(
                OUT/f"{method}_{seed}.npz",
                barcode=ids,
                prediction=model["pred"],
                posterior=model["hr"],
                raw_posterior=model["raw"],
                dimensions=model["dims"]
            )

            print(
                seed,method,
                model["name"],
                "ARI",round(row["ARI"],5),
                "B_MCC",
                round(row["B_MCC"],5),
                "C_MCC",
                round(row["C_MCC"],5),
                flush=True
            )

        # Reference quality audit.

        for view,refs in [
            ("B",refsB),
            ("C",refsC)
        ]:

            for kind,partitions in refs.items():

                for j,p in enumerate(
                    partitions
                ):

                    view_records.append({
                        "seed":seed,
                        "view":view,
                        "representation":kind,
                        "reference":j,

                        "ARI":
                            adjusted_rand_score(
                                labels,p
                            ),

                        "NMI":
                            normalized_mutual_info_score(
                                labels,p
                            )
                    })

        # Complete expert-bank audit.

        local = []

        for model in bank:

            row = {
                "seed":seed,
                "expert":model["name"],

                **evaluate(
                    model,labels,q0
                )
            }

            local.append(row)
            bank_records.append(row)

        g = pd.DataFrame(local)

        for name in score_names:

            correlation_records.append({
                "seed":seed,
                "score":name,

                "rho_ARI":
                    rho(
                        g[name],g.ARI
                    ),

                "rho_RawARI":
                    rho(
                        g[name],g.RawARI
                    ),

                "rho_C_MCC":
                    rho(
                        g[name],g.C_MCC
                    ),

                "bank_size":len(g)
            })

        pd.DataFrame(records).to_csv(
            OUT/"metrics.csv",
            index=False
        )

        pd.DataFrame(bank_records).to_csv(
            OUT/"bank_audit.csv",
            index=False
        )

        pd.DataFrame(view_records).to_csv(
            OUT/"reference_audit.csv",
            index=False
        )

        pd.DataFrame(
            correlation_records
        ).to_csv(
            OUT/"correlations.csv",
            index=False
        )

# ==========================================
# 13. Summary
# ==========================================

df = pd.DataFrame(records)

summary = df.groupby("method").agg(

    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    RawARI=("RawARI","mean"),
    NMI=("NMI","mean"),

    clusters=("clusters","min"),
    raw_clusters=("raw_clusters","min"),
    min_size=("min_size","min"),

    dim_std=("dim_std","mean"),

    spot_dim=(
        "final_spot_dim","mean"
    ),

    B_MCC=("B_MCC","mean"),
    C_MCC=("C_MCC","mean"),

    B_ARI=("B_ARI","mean"),
    C_ARI=("C_ARI","mean"),

    LL=("LL","mean")
).reset_index()

summary.to_csv(
    OUT/"summary.csv",
    index=False
)

print("\n===== E52 MOLECULAR CAPACITY =====")

print(
    summary.sort_values(
        "ARI",ascending=False
    ).round(5).to_string(index=False)
)

print("\n===== E52 REFERENCE QUALITY =====")

print(
    pd.DataFrame(
        view_records
    ).groupby([
        "view","representation"
    ])[["ARI","NMI"]]
    .mean().round(5).to_string()
)

corr = pd.DataFrame(
    correlation_records
)

print("\n===== E52 UTILITY CORRELATIONS =====")

print(
    corr.groupby("score")[
        [
            "rho_ARI",
            "rho_RawARI",
            "rho_C_MCC"
        ]
    ].mean().round(5).to_string()
)

# ==========================================
# 14. Selection gap
# ==========================================

bank = pd.DataFrame(bank_records)

p = df.pivot(
    index="seed",
    columns="method",
    values="ARI"
)

p["OracleBank"] = bank.groupby(
    "seed"
).ARI.max()

p["MolecularSelectionGain"] = (
    p.B_MCC-p.A_Medoid
)

p["HeterogeneityGain"] = (
    p.B_MCC-p.Uniform8
)

p["RemainingSelectionGap"] = (
    p.OracleBank-p.B_MCC
)

p.to_csv(
    OUT/"paired_gains.csv"
)

print("\n===== E52 PAIRED CAPACITY GAINS =====")

print(
    p.round(5).to_string()
)

print("\nFinished:",OUT)

