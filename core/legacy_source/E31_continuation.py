import argparse
import re

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import solve_triangular

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from threadpoolctl import threadpool_limits


# ==========================================
# 0. Configuration
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--source",
    default=(
        "results/E30_dimension_audit/"
        "joint_20261127_190638_621633"
    )
)

parser.add_argument(
    "--samples", nargs="+", default=["all"]
)

parser.add_argument(
    "--models", nargs="+",
    default=["GraphLoop", "FusionTransformer"]
)

parser.add_argument(
    "--steps", nargs="+",
    type=int, default=[0, 1, 2, 3]
)

parser.add_argument(
    "--dims", nargs="+",
    type=int,
    default=[4,8,16,24,32,48,64,96,128]
)

parser.add_argument(
    "--restarts", type=int, default=10
)

parser.add_argument(
    "--threads", type=int, default=4
)

args = parser.parse_args()

SOURCE = Path(args.source)

BASE = Path("results/E26_frozen_fusion")

OUT = Path("results/E31_continuation") / (
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

REG = 1e-3

RECORDS = []

print("Source:", SOURCE)
print("Output:", OUT)


# ==========================================
# 1. Exact GMM likelihood and posterior
# ==========================================

def gaussian_posterior(x, means, cov, weights):

    d = x.shape[1]

    cov = (cov + cov.T) / 2

    L = np.linalg.cholesky(cov)

    logdet = 2 * np.log(
        np.diag(L)
    ).sum()

    log_joint = []

    for mu, weight in zip(means, weights):

        whitened = solve_triangular(
            L,
            (x - mu).T,
            lower=True
        )

        mahal = (
            whitened ** 2
        ).sum(axis=0)

        lp = (
            np.log(max(weight, 1e-30))
            - 0.5 * (
                d * np.log(2*np.pi)
                + logdet
                + mahal
            )
        )

        log_joint.append(lp)

    log_joint = np.stack(
        log_joint, axis=1
    )

    log_density = logsumexp(
        log_joint, axis=1
    )

    q = np.exp(
        log_joint - log_density[:, None]
    )

    return q, float(log_density.mean())


# ==========================================
# 2. Responsibility-based lifting
# ==========================================

def lift_parameters(x, q):

    n, d = x.shape

    k = q.shape[1]

    nk = q.sum(axis=0).clip(
        min=1e-8
    )

    weights = nk / nk.sum()

    means = (
        q.T @ x
    ) / nk[:, None]

    covariance = np.zeros(
        (d, d),
        dtype=np.float64
    )

    for j in range(k):

        residual = x - means[j]

        covariance += (

            residual.T

            @ (
                residual
                * q[:, j, None]
            )
        )

    covariance /= n

    covariance += REG * np.eye(d)

    covariance = (
        covariance + covariance.T
    ) / 2

    return means, covariance, weights


# ==========================================
# 3. Controlled EM fitting
# ==========================================

def fit_em(x, k, seed, initial=None):

    kwargs = {}

    if initial is not None:

        means, covariance, weights = initial

        weights = np.asarray(weights, dtype=np.float64).copy()
        assert np.isfinite(weights).all()
        assert (weights >= 0).all()
        assert weights.sum() > 0
        weights /= weights.sum()
        assert abs(weights.sum() - 1.0) < 1e-12

        precision = np.linalg.inv(
            covariance
        )

        precision = (
            precision + precision.T
        ) / 2

        kwargs = {

            "weights_init": weights,

            "means_init": means,

            "precisions_init": precision,

            "init_params": "random"
        }

    model = GaussianMixture(

        n_components=k,

        covariance_type="tied",

        reg_covar=REG,

        n_init=(
            args.restarts
            if initial is None
            else 1
        ),

        max_iter=500,

        tol=1e-3,

        random_state=seed,

        **kwargs

    ).fit(x)

    return {

        "q": model.predict_proba(x),

        "ll": float(model.score(x)),

        "converged": bool(model.converged_),

        "iterations": int(model.n_iter_)
    }


# ==========================================
# 4. Biological evaluation
# ==========================================

def evaluate(
    candidate,
    sample,
    model,
    step,
    seed,
    dim,
    method,
    labels,
    valid,
    baseline_ll,
    selected_from=""
):

    q = candidate["q"]

    prediction = q.argmax(axis=1)

    record = {

        "sample": sample,

        "model": model,

        "step": step,

        "seed": seed,

        "dim": dim,

        "method": method,

        "selected_from": selected_from,

        "ARI": adjusted_rand_score(

            labels[valid],
            prediction[valid]
        ),

        "NMI": normalized_mutual_info_score(

            labels[valid],
            prediction[valid]
        ),

        "log_likelihood": candidate["ll"],

        "LL_gain_vs_cold": (
            candidate["ll"] - baseline_ll
        ),

        "converged":
            candidate["converged"],

        "iterations":
            candidate["iterations"]
    }

    RECORDS.append(record)

    return record


# ==========================================
# 5. Main dimension continuation audit
# ==========================================

def audit(path, meta):

    sample = meta["sample"]
    model = meta["model"]
    step = int(meta["step"])
    seed = int(meta["seed"])

    with np.load(
        path, allow_pickle=False
    ) as f:

        ids = f["barcode"].astype(str)

        pc = f["latent"].astype(np.float64)

        means = f["means"].astype(np.float64)

        covariance = (
            f["covariance"].astype(np.float64)
        )

        weights = f["weights"].astype(np.float64)

        posterior_full = f["posterior_full"]

    n, D = pc.shape
    k = len(weights)

    assert np.isfinite(pc).all()
    assert means.shape == (k, D)
    assert covariance.shape == (D, D)

    with np.load(

        BASE / sample / "rna_assets.npz",

        allow_pickle=False

    ) as f:

        assert np.array_equal(
            ids,
            f["barcode"].astype(str)
        )

        labels = f["labels"].astype(str)
        valid = f["valid"].astype(bool)

    assert len(np.unique(labels[valid])) == k

    q_check, ll_check = gaussian_posterior(
        pc,
        means,
        covariance,
        weights
    )

    parity = np.max(
        np.abs(q_check - posterior_full)
    )

    assert parity < 5e-4, parity

    print(
        "\nSAMPLE", sample,
        model,
        "STAGE", step,
        "PARITY", parity,
        flush=True
    )

    dimensions = sorted({

        min(d, D)

        for d in args.dims

        if d > 0

    } | {D})

    previous_q = None

    saved_dims = []
    saved_q = []
    saved_source = []

    for d in dimensions:

        x = pc[:, :d]

        mu = means[:, :d]

        cov = covariance[:d, :d]

        # ----------------------------------
        # A. Original marginalized model
        # ----------------------------------

        q_marginal, ll_marginal = (
            gaussian_posterior(
                x, mu, cov, weights
            )
        )

        marginal = {

            "q": q_marginal,

            "ll": ll_marginal,

            "converged": True,

            "iterations": 0
        }

        # ----------------------------------
        # B. Independent cold EM
        # ----------------------------------

        cold = fit_em(
            x, k, seed
        )

        # ----------------------------------
        # C. Teacher-initialized EM
        # ----------------------------------

        warm = fit_em(

            x, k, seed,

            initial=(
                mu, cov, weights
            )
        )

        candidates = {

            "Marginal": marginal,

            "ColdEM": cold,

            "WarmEM": warm
        }

        # ----------------------------------
        # D. Dimension continuation
        # ----------------------------------

        if previous_q is not None:

            initialization = lift_parameters(
                x, previous_q
            )

            continuation = fit_em(

                x, k, seed,

                initial=initialization
            )

            candidates["ContinuationEM"] = (
                continuation
            )

        else:

            # First dimension starts from
            # low-dimensional cold EM only.

            continuation = cold

        # Strict bottom-up continuation.
        # Never initialize this branch
        # from the full teacher.

        previous_q = continuation["q"].copy()

        # ----------------------------------
        # E. Label-free likelihood selection
        # ----------------------------------

        selected_name = max(

            candidates,

            key=lambda name:
                candidates[name]["ll"]
        )

        selected = candidates[selected_name]

        candidates["LikelihoodSelect"] = (
            selected
        )

        scores = {}

        for method, candidate in candidates.items():

            row = evaluate(

                candidate,

                sample, model,

                step, seed, d,

                method,

                labels, valid,

                cold["ll"],

                selected_from=(

                    selected_name

                    if method == "LikelihoodSelect"

                    else ""
                )
            )

            scores[method] = round(
                row["ARI"], 4
            )

        saved_dims.append(d)

        saved_q.append(
            selected["q"]
        )

        saved_source.append(
            selected_name
        )

        print(

            "d =", d,

            scores,

            "Selected =", selected_name,

            "LL gain =",

            round(
                selected["ll"] - cold["ll"],
                6
            ),

            flush=True
        )

    np.savez_compressed(

        OUT / path.name,

        barcode=ids,

        dims=np.asarray(saved_dims),

        posterior_by_dim=np.stack(
            saved_q
        ),

        selected_from=np.asarray(
            saved_source
        )
    )

    pd.DataFrame(RECORDS).to_csv(

        OUT / "metrics.csv",

        index=False
    )


# ==========================================
# 6. Discover E30 artifacts
# ==========================================

pattern = re.compile(

    r"(?P<model>.+)_joint_"
    r"(?P<seed>\d+)__"
    r"(?P<sample>M\d+)_"
    r"stage(?P<step>\d+)\.npz"
)

jobs = []

for path in sorted(
    SOURCE.glob("*.npz")
):

    match = pattern.fullmatch(
        path.name
    )

    if not match:
        continue

    meta = match.groupdict()

    if meta["model"] not in args.models:
        continue

    if int(meta["step"]) not in args.steps:
        continue

    if (

        args.samples != ["all"]

        and meta["sample"] not in args.samples

    ):
        continue

    jobs.append(
        (path, meta)
    )

assert jobs, "No matching E30 artifacts."

print("Jobs:", len(jobs))


# ==========================================
# 7. Execute
# ==========================================

with threadpool_limits(
    limits=args.threads
):

    for path, meta in jobs:

        audit(path, meta)


# ==========================================
# 8. Summary
# ==========================================

df = pd.DataFrame(RECORDS)

df.to_csv(

    OUT / "metrics.csv",

    index=False
)

print("\n===== M16 CONTINUATION =====")

m16 = df[
    df["sample"] == "M16"
]

if len(m16):

    print(

        m16.pivot_table(

            index=[
                "model",
                "step",
                "dim"
            ],

            columns="method",

            values="ARI"

        ).round(4).to_string()
    )

print("\n===== ALL-SLICE CONTINUATION =====")

summary = df.groupby(

    ["model", "step", "dim", "method"]

)[["ARI", "NMI"]].mean().reset_index()

summary.to_csv(

    OUT / "summary.csv",

    index=False
)

print(

    summary.pivot_table(

        index=["model","step","dim"],

        columns="method",

        values="ARI"

    ).round(4).to_string()
)

print("\n===== M16 LIKELIHOOD AUDIT =====")

if len(m16):

    print(

        m16[
            [
                "model", "step", "dim",
                "method", "ARI",
                "LL_gain_vs_cold"
            ]
        ].round(5).to_string(index=False)
    )

print("\nFinished:", OUT)

