from pathlib import Path
import importlib.util
from datetime import datetime
import json
import time
import traceback

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, SpectralClustering
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]

E87 = ROOT/"plot_data/full_count"

OUT = (
    ROOT/"runs/fullcount_ablation"
    /datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True,exist_ok=False)

paths = [
    ROOT/"algorithm/spatialcapacity.py",
    ROOT/"scripts/E87_full.py",
    ROOT/"E87_full_model/E87_full.py",
    ROOT/"../MouseBrain52/E87_full_model/E87_full.py"
]

source = next(
    (p for p in paths if p.is_file()),
    None
)

assert source is not None

spec = importlib.util.spec_from_file_location(
    "E87",source
)

m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

config = json.loads(
    (E87/"config.json").read_text()
)

SEEDS = [42,123,2026]
K = 20

m.K = K
m.BUDGET = K*8
m.REL_BUDGET = K

X,ids,genes,pos,truth,valid,lab = m.load_data(
    Path(config["data"]),
    K,
    config["label_column"]
)

m.N = len(ids)
m.M = m.N*(m.N-1)/2

assert m.N == 3798

G = m.read_embedding(
    Path(config["scgpt"]),
    ids
)

m.lattice = np.column_stack([
    pos.array_col.to_numpy()/2.,
    pos.array_row.to_numpy()*np.sqrt(3)/2.
])

xy = pos[
    ["pxl_col_in_fullres","pxl_row_in_fullres"]
].to_numpy(dtype=float)

m.W1 = m.row_stochastic(
    m.radius_adjacency(1.01)
)

m.W3 = m.row_stochastic(
    m.radius_adjacency(3.01)
)

W,_,_ = m.build_graph(xy)

ROWS = []
FAILURES = []
DIMENSIONS = []

# ==========================================
# 1. Common evaluation
# ==========================================

def record(
    seed,name,p,mask=None,rank=None,
    seconds=np.nan,complete=True,group="Ablation"
):

    p = np.asarray(p,dtype=int)

    assert p.shape==(m.N,)

    result = m.score(truth,valid,p)

    if mask is None:
        dims = None
    else:
        dims = mask.sum(axis=1)

    row = {
        "seed":seed,
        "method":name,
        "group":group,
        **result,
        "MeanCoordinates":
            float(mask.sum())
            if mask is not None else np.nan,
        "DimStd":
            float(dims.std())
            if dims is not None else np.nan,
        "MinDim":
            float(dims.min())
            if dims is not None else np.nan,
        "MaxDim":
            float(dims.max())
            if dims is not None else np.nan,
        "CovarianceRank":rank,
        "Seconds":seconds,
        "Complete":bool(complete)
    }

    ROWS.append(row)

    np.savez_compressed(
        OUT/f"{name}_{seed}.npz",
        barcode=ids,
        prediction=p
    )

    if dims is not None:

        for k,d in enumerate(dims):

            DIMENSIONS.append({
                "seed":seed,
                "method":name,
                "component":k,
                "dimension":int(d),
                "size":int((p==k).sum())
            })

    print(
        name,
        "ARI",round(result["ARI"],6),
        "NMI",round(result["NMI"],6),
        "RareF1",round(result["RareF1"],6),
        "K",result["K"],
        "complete",complete,
        flush=True
    )


def flush():

    pd.DataFrame(ROWS).to_csv(
        OUT/"per_seed.csv",index=False
    )

    pd.DataFrame(FAILURES).to_csv(
        OUT/"failures.csv",index=False
    )

    pd.DataFrame(DIMENSIONS).to_csv(
        OUT/"dimensions.csv",index=False
    )


# ==========================================
# 2. Frozen downstream pipeline
# ==========================================

def downstream(
    seed,name,y,base,qh,qs,
    covariance="Reference",
    growth=True,
    fusion=True,
    correction=True
):

    h = m.fixed_hybrid(
        qh,base["q"]
    )

    # Reference experts are aligned to the
    # current base model, not pathology.
    qs = np.stack([
        m.align(base["q"],q)
        for q in qs
    ])

    C,gains,bank,active = (
        m.build_dictionary(y,base)
    )

    refs = (
        qs+h[None,:,:]
    ).argmax(axis=2)

    train = refs[:8]

    if covariance=="Reference":

        cov_mask,_ = m.search(
            base,C,active,h,train,
            True,seed,name
        )

    elif covariance=="Likelihood":

        cov_mask = np.zeros_like(
            active,dtype=bool
        )

        for k in range(K):

            feasible = np.flatnonzero(
                active[k]
            )

            assert len(feasible)>0

            j = feasible[
                np.argmax(gains[k,feasible])
            ]

            cov_mask[k,j] = True

    elif covariance=="None":

        cov_mask = np.zeros_like(
            active,dtype=bool
        )

    else:
        raise ValueError(covariance)

    logits = m.apply_mask(
        base["logits"],C,cov_mask
    )

    raw = m.prob(logits)
    peak = m.hr_posterior(logits,h)

    if growth:

        directory = OUT/name
        directory.mkdir(exist_ok=True)

        q,hr,mask,qhy,order = m.grow(
            y,base,raw,peak,qs,
            seed,directory
        )

        complete = mask.sum()==15*K

    else:

        q = raw
        hr = peak
        mask = base["mask"].copy()
        complete = mask.sum()==8*K

    posterior = hr if fusion else q

    if correction:

        p,ok = m.correct(
            W,posterior
        )

        complete = complete and ok

    else:

        p = posterior.argmax(1)

    return (
        p,mask,int(cov_mask.sum()),
        bool(complete)
    )


# ==========================================
# 3. Feature-level ablations
# ==========================================

def multiview_no_gradient(z):

    return m.combine(
        m.unit(z),
        m.unit(m.W1@z),
        m.unit(m.W3@z)
    )


def build_variant(
    seed,RNA,hvg64,
    remove_gradient=False,
    remove_scgpt=False
):

    mv = (
        multiview_no_gradient
        if remove_gradient
        else m.multi_view
    )

    old = mv(
        m.project(RNA,seed)
    )

    if remove_scgpt:

        hybrid = mv(hvg64)

    else:

        hybrid = m.combine(
            mv(hvg64),
            mv(m.project(G,seed))
        )

    raw_pca = m.nested_pca(
        old.astype(np.float64),seed
    )

    hy_pca = m.nested_pca(
        hybrid.astype(np.float64),seed
    )

    qr = m.gmm_posterior(
        raw_pca[:,:8],K,seed,5
    )

    qh = m.gmm_posterior(
        hy_pca[:,:16],K,seed,5
    )

    qr /= qr.sum(1,keepdims=True)
    qh /= qh.sum(1,keepdims=True)

    y = m.whiten(
        raw_pca[:,:32],qr
    )

    base,_,qs,_,_,_ = m.crossbank(
        y,qr,qh,seed
    )

    return y,base,qh,qs


# ==========================================
# 4. Safe experiment execution
# ==========================================

def run_arm(seed,name,function):

    start = time.perf_counter()

    try:

        p,mask,rank,complete = function()

        record(
            seed,name,p,mask,rank,
            time.perf_counter()-start,
            complete
        )

    except Exception as exc:

        FAILURES.append({
            "seed":seed,
            "method":name,
            "error":repr(exc)
        })

        print(
            "FAILED:",name,repr(exc),
            flush=True
        )

        traceback.print_exc()

    flush()


# ==========================================
# 5. Complete ablation experiment
# ==========================================

with threadpool_limits(limits=4):

    RNA,hvg64,_,_ = m.raw_features(X)

    for seed in SEEDS:

        print(
            "\n===== E88 SEED",seed,"=====",
            flush=True
        )

        with np.load(
            E87/f"model_{seed}.npz",
            allow_pickle=False
        ) as f:

            s = {
                key:f[key].copy()
                for key in f.files
            }

        assert np.array_equal(
            s["barcode"].astype(str),ids
        )

        y = s["y"]
        qr = s["qr"]
        qh = s["qh"]
        qs = s["ref_experts"]

        # Refit the same selected capacity.
        # Verify that the E87 base is reproduced.

        base = m.fit(
            y,qr,s["cross_dims"]
        )

        assert np.max(
            np.abs(
                base["q"]-s["base_posterior"]
            )
        )<1e-8

        assert np.array_equal(
            base["mask"],s["base_mask"]
        )

        # ----------------------------------
        # Full model numerical verification
        # ----------------------------------

        p,mask,rank,complete = downstream(
            seed,"Full",y,base,qh,qs
        )

        assert np.array_equal(
            p,s["prediction"]
        ), "Full model replay mismatch"

        assert np.array_equal(
            mask,s["grown_mask"]
        )

        record(
            seed,"Full",
            p,mask,rank,
            complete=complete
        )

        # ----------------------------------
        # Equal-capacity allocation controls
        # ----------------------------------

        uniform = m.fit(
            y,qr,np.full(K,8,dtype=int)
        )

        native = m.fit(
            y,qr,s["dynamic_dims"]
        )

        run_arm(
            seed,"Uniform8",
            lambda:downstream(
                seed,"Uniform8",
                y,uniform,qh,qs
            )
        )

        run_arm(
            seed,"NativeDynamic",
            lambda:downstream(
                seed,"NativeDynamic",
                y,native,qh,qs
            )
        )

        # ----------------------------------
        # Covariance ablations
        # ----------------------------------

        run_arm(
            seed,"NoCovariance",
            lambda:downstream(
                seed,"NoCovariance",
                y,base,qh,qs,
                covariance="None"
            )
        )

        run_arm(
            seed,"LikelihoodCov",
            lambda:downstream(
                seed,"LikelihoodCov",
                y,base,qh,qs,
                covariance="Likelihood"
            )
        )

        # ----------------------------------
        # Capacity and fusion ablations
        # ----------------------------------

        run_arm(
            seed,"NoGrowth",
            lambda:downstream(
                seed,"NoGrowth",
                y,base,qh,qs,
                growth=False
            )
        )

        # Use the same frozen grown model.
        # Remove only its final reference fusion.

        raw_p,ok = m.correct(
            W,s["grown_raw"]
        )

        record(
            seed,"NoFinalHR",
            raw_p,s["grown_mask"],
            int(s["covariance_mask"].sum()),
            complete=ok
        )

        record(
            seed,"NoCorrection",
            s["grown_hr"].argmax(1),
            s["grown_mask"],
            int(s["covariance_mask"].sum())
        )

        # ----------------------------------
        # Full retraining of upstream modules
        # ----------------------------------

        def no_gradient():

            Y,B,H,Q = build_variant(
                seed,RNA,hvg64,
                remove_gradient=True
            )

            return downstream(
                seed,"NoGradient",
                Y,B,H,Q
            )

        run_arm(
            seed,"NoGradient",
            no_gradient
        )

        def no_scgpt():

            Y,B,H,Q = build_variant(
                seed,RNA,hvg64,
                remove_scgpt=True
            )

            return downstream(
                seed,"NoScGPT",
                Y,B,H,Q
            )

        run_arm(
            seed,"NoScGPT",
            no_scgpt
        )

        # ----------------------------------
        # Internal matched-input baselines
        # ----------------------------------

        raw64 = m.project(RNA,seed)

        representations = {
            "RNA":
                m.nested_pca(
                    raw64.astype(float),seed
                )[:,:32],

            "Multi":
                m.nested_pca(
                    s["old_multiscale"].astype(float),
                    seed
                )[:,:32],

            "Hybrid":
                m.nested_pca(
                    s["hybrid_multiscale"].astype(float),
                    seed
                )[:,:32],

            "scGPT":
                m.nested_pca(
                    m.multi_view(
                        m.project(G,seed)
                    ).astype(float),
                    seed
                )[:,:32]
        }

        for name,z in representations.items():

            t = time.perf_counter()

            p = KMeans(
                n_clusters=K,
                n_init=30,
                random_state=seed
            ).fit_predict(z)

            record(
                seed,name+"_KMeans32",p,
                seconds=time.perf_counter()-t,
                group="Baseline"
            )

            t = time.perf_counter()

            p = m.gmm_posterior(
                z,K,seed,10
            ).argmax(1)

            record(
                seed,name+"_GMM32",p,
                seconds=time.perf_counter()-t,
                group="Baseline"
            )

        t = time.perf_counter()

        p = SpectralClustering(
            n_clusters=K,
            affinity="precomputed",
            assign_labels="kmeans",
            n_init=20,
            random_state=seed
        ).fit_predict(W)

        record(
            seed,"SpatialOnly_Spectral",p,
            seconds=time.perf_counter()-t,
            group="Baseline"
        )

        # Include original two-branch initialization.

        for name,p in [
            ("RawMulti8",qr.argmax(1)),
            ("Hybrid16",qh.argmax(1)),
            ("OriginalHR",
             m.vote(qh,qr).argmax(1))
        ]:

            record(
                seed,name,p,
                group="Baseline"
            )

        flush()


# ==========================================
# 6. Manuscript-ready tables
# ==========================================

df = pd.DataFrame(ROWS)

full = df[
    df.method=="Full"
][["seed","ARI","NMI","RareF1"]].rename(
    columns={
        "ARI":"FullARI",
        "NMI":"FullNMI",
        "RareF1":"FullRareF1"
    }
)

df = df.merge(
    full,on="seed",
    validate="many_to_one"
)

df["LossARI"] = df.FullARI-df.ARI
df["LossNMI"] = df.FullNMI-df.NMI
df["LossRareF1"] = df.FullRareF1-df.RareF1
df["FullWin"] = df.LossARI>1e-12

summary = df.groupby(
    ["group","method"]
).agg(
    Runs=("seed","nunique"),
    CompleteRuns=("Complete","sum"),
    ARI=("ARI","mean"),
    ARI_std=("ARI","std"),
    NMI=("NMI","mean"),
    AMI=("AMI","mean"),
    MacroF1=("MacroF1","mean"),
    RareF1=("RareF1","mean"),
    LossARI=("LossARI","mean"),
    LossNMI=("LossNMI","mean"),
    LossRareF1=("LossRareF1","mean"),
    FullWins=("FullWin","sum"),
    MeanCoordinates=("MeanCoordinates","mean"),
    CovarianceRank=("CovarianceRank","mean"),
    DimStd=("DimStd","mean"),
    K=("K","min"),
    MinSize=("MinSize","min")
).reset_index()

summary["ValidComparison"] = (
    (summary.Runs==len(SEEDS))
    &(summary.CompleteRuns==len(SEEDS))
    &(summary.K==K)
)

summary = summary.sort_values(
    "ARI",ascending=False
)

ablation = summary[
    summary.group=="Ablation"
]

baseline = summary[
    (summary.group=="Baseline")
    |(summary.method=="Full")
]

ablation.to_csv(
    OUT/"Table1_FullCount_Ablation.csv",
    index=False
)

baseline.to_csv(
    OUT/"Table2_FullCount_Baselines.csv",
    index=False
)

summary.to_csv(
    OUT/"summary.csv",index=False
)

df.to_csv(
    OUT/"paired_results.csv",index=False
)

pd.DataFrame(m.trace).to_csv(
    OUT/"covariance_trace.csv",
    index=False
)

print("\n===== E88 FULLCOUNT ABLATIONS =====")

print(
    ablation.round(6).to_string(index=False)
)

print("\n===== E88 FULLCOUNT BASELINES =====")

print(
    baseline.round(6).to_string(index=False)
)

print("\n===== E88 FAILURES =====")
print(pd.DataFrame(FAILURES).to_string(index=False))

print("\nFinished:",OUT)
