from pathlib import Path
import importlib.util
import argparse
import json
import time
import resource

import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["Full","Lite"], required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

E87 = ROOT/"plot_data/full_count"
E88 = ROOT/"plot_data/ablation"

OUT = ROOT/"runs/efficiency"
OUT.mkdir(parents=True,exist_ok=True)

paths = [
    ROOT/"algorithm/spatialcapacity.py",
    ROOT/"scripts/E87_full.py",
    ROOT/"E87_full_model/E87_full.py",
    ROOT/"../MouseBrain52/E87_full_model/E87_full.py"
]

source = next(p for p in paths if p.is_file())

spec = importlib.util.spec_from_file_location(
    "E87",source
)

m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

cfg = json.loads((E87/"config.json").read_text())

seed = args.seed
mode = args.mode

m.K = 20
m.BUDGET = 160
m.REL_BUDGET = 20

rows = []

def timed(name, fn):

    t = time.perf_counter()
    c = time.process_time()

    value = fn()

    row = {
        "method":mode,
        "seed":seed,
        "stage":name,
        "WallSeconds":time.perf_counter()-t,
        "CPUSeconds":time.process_time()-c,
        "PeakRSS_MB":
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss/1024
    }

    rows.append(row)

    print(
        "PROFILE",
        name,
        round(row["WallSeconds"],4),
        "seconds",
        flush=True
    )

    return value


with threadpool_limits(limits=4):

    start = time.perf_counter()
    cpu_start = time.process_time()

    X,ids,genes,pos,truth,valid,lab = timed(
        "LoadCounts",
        lambda:m.load_data(
            Path(cfg["data"]),
            20,
            cfg["label_column"]
        )
    )

    m.N = len(ids)
    m.M = m.N*(m.N-1)/2

    assert m.N==3798

    G = timed(
        "LoadScGPT",
        lambda:m.read_embedding(
            Path(cfg["scgpt"]),ids
        )
    )

    def graphs():

        m.lattice = np.column_stack([
            pos.array_col.to_numpy()/2.,
            pos.array_row.to_numpy()*np.sqrt(3)/2.
        ])

        m.W1 = m.row_stochastic(
            m.radius_adjacency(1.01)
        )

        m.W3 = m.row_stochastic(
            m.radius_adjacency(3.01)
        )

        xy = pos[
            ["pxl_col_in_fullres",
             "pxl_row_in_fullres"]
        ].to_numpy(dtype=float)

        W,_,_ = m.build_graph(xy)

        return W

    W = timed("SpatialGraphs",graphs)

    RNA,hvg64,_,_ = timed(
        "RNAPreprocessing",
        lambda:m.raw_features(X)
    )

    def encode():

        old = m.multi_view(
            m.project(RNA,seed)
        )

        hybrid = m.combine(
            m.multi_view(hvg64),
            m.multi_view(
                m.project(G,seed)
            )
        )

        rp = m.nested_pca(
            old.astype(np.float64),seed
        )

        hp = m.nested_pca(
            hybrid.astype(np.float64),seed
        )

        return rp,hp

    rp,hp = timed(
        "MultiscaleEncoder",encode
    )

    def initialize():

        qr = m.gmm_posterior(
            rp[:,:8],20,seed,5
        )

        qh = m.gmm_posterior(
            hp[:,:16],20,seed,5
        )

        qr = qr/qr.sum(1,keepdims=True)
        qh = qh/qh.sum(1,keepdims=True)

        y = m.whiten(rp[:,:32],qr)

        return y,qr,qh

    y,qr,qh = timed(
        "Initialization",initialize
    )

    base,selected,qs,ds,dyn,cross = timed(
        "CrossBank",
        lambda:m.crossbank(
            y,qr,qh,seed
        )
    )

    h = m.fixed_hybrid(qh,base["q"])

    C,gains,bank,active = timed(
        "CovarianceDictionary",
        lambda:m.build_dictionary(y,base)
    )

    refs = (qs+h[None,:,:]).argmax(2)

    cov_mask,_ = timed(
        "CovarianceSearch",
        lambda:m.search(
            base,C,active,h,
            refs[:8],True,seed,"RefUniform"
        )
    )

    logits = m.apply_mask(
        base["logits"],C,cov_mask
    )

    raw = m.prob(logits)
    hr = m.hr_posterior(logits,h)

    work = OUT/f"{mode}_{seed}"
    work.mkdir(exist_ok=True)

    if mode=="Full":

        q,hr,mask,qhy,order = timed(
            "UniformGrow",
            lambda:m.grow(
                y,base,raw,hr,qs,
                seed,work
            )
        )

        assert mask.sum()==300

    else:

        mask = base["mask"].copy()

        assert mask.sum()==160

    p,ok = timed(
        "SpatialCorrection",
        lambda:m.correct(W,hr)
    )

    assert ok

    wall = time.perf_counter()-start
    cpu = time.process_time()-cpu_start

    peak = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss/1024

    # All fitting is finished.
    # Historical artifacts are used only for audit.

    historical = (
        E87/f"model_{seed}.npz"
        if mode=="Full"
        else E88/f"NoGrowth_{seed}.npz"
    )

    with np.load(
        historical,allow_pickle=False
    ) as f:

        assert np.array_equal(
            f["barcode"].astype(str),ids
        )

        assert np.array_equal(
            p,f["prediction"]
        ), "Prediction replay mismatch"

    metrics = m.score(truth,valid,p)

    result = {
        "method":mode,
        "seed":seed,
        **metrics,
        "MeanCoordinates":int(mask.sum()),
        "CovarianceRank":int(cov_mask.sum()),
        "WallSeconds":wall,
        "CPUSeconds":cpu,
        "CPUCoreHours":cpu/3600,
        "PeakRSS_MB":peak,
        "GPUSeconds":0,
        "ExactReplay":True
    }

    pd.DataFrame(rows).to_csv(
        work/"stages.csv",index=False
    )

    pd.DataFrame([result]).to_csv(
        work/"result.csv",index=False
    )

    print(
        "\n===== E89 RESULT ====="
    )

    print(
        pd.DataFrame([result])
        .round(6).to_string(index=False)
    )
