"""E87: portable full-count E14/E30/E35/E36/E37/E40/E42/E45/E68/E76.
Original selected functions copied from user-supplied source archive.
Only data loading, orchestration, cross-species adapter and reporting are new.
"""
from pathlib import Path
import argparse, json, time, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
from scipy import sparse as sp
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, expit
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score, f1_score
from threadpoolctl import threadpool_limits

DMAX = D = 32
PCA_DIM = 512
HVG = 3000
REG = 1e-3
AVG = 8
STEPS = 64
CHECKPOINTS = [64]
REPEATS = 16
POOL_SIZE = 4096
TAU = 64.
VMIN = .5
VMAX = 2.
MAX_RANK = 8
EPS = 1e-12
PAIR_COUNT = 100000
SCREEN = 24
BUDGETS = [0,10,25,50,100,200]
trace = []

# Original E14_brca1.py:414-439
def project(features, seed):

    features = np.asarray(
        features,
        dtype=np.float32
    )

    d = min(
        64,
        features.shape[1],
        features.shape[0] - 1
    )

    z = PCA(
        n_components=d,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(features)

    norm = np.linalg.norm(
        z, axis=1, keepdims=True
    )

    return (
        z / np.maximum(norm, 1e-8)
    ).astype(np.float32)


# Original E14_brca1.py:718-728
def unit(x):

    x = np.asarray(x, dtype=np.float32)

    norm = np.linalg.norm(
        x, axis=1, keepdims=True
    )

    return x / np.maximum(
        norm, 1e-8
    )


# Original E14_brca1.py:731-738
def rms_scale(x):

    x = np.asarray(x, dtype=np.float32)

    return x / max(
        np.sqrt(np.mean(x * x)),
        1e-8
    )


# Original E14_brca1.py:741-754
def zscore_gene(x):

    x = np.asarray(x, dtype=np.float32)

    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)

    sd[sd < 1e-8] = 1.0

    z = (x - mu) / sd

    assert np.isfinite(z).all()

    return z


# Original E14_brca1.py:757-761
def combine(*views):

    return unit(
        np.concatenate(views, axis=1)
    )


# Original E14_brca1.py:888-931
def uploaded_pca(features):

    n, g = features.shape

    rank = min(
        PCA_DIM, n - 1, g
    )

    sketch = min(
        rank + 32, n, g
    )

    rng = np.random.default_rng(0)

    omega = rng.standard_normal(
        (g, sketch)
    ).astype(np.float32)

    y = features @ omega

    for _ in range(2):

        q, _ = np.linalg.qr(
            y, mode="reduced"
        )

        y = features @ (
            features.T @ q
        )

    q, _ = np.linalg.qr(
        y, mode="reduced"
    )

    u, singular, _ = np.linalg.svd(
        q.T @ features,
        full_matrices=False
    )

    scores = (
        q @ u[:, :rank]
    ) * singular[:rank]

    return rms_scale(scores)


# Original E14_brca1.py:1174-1195
def make_adjacency(edges):

    row = np.concatenate([
        edges[:, 0],
        edges[:, 1]
    ])

    col = np.concatenate([
        edges[:, 1],
        edges[:, 0]
    ])

    return sp.csr_matrix(
        (
            np.ones(
                len(row),
                dtype=np.float32
            ),
            (row, col)
        ),
        shape=(N, N)
    )


# Original E14_brca1.py:1198-1218
def row_stochastic(A):

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    # Retain own features for isolated nodes

    A = A + sp.diags(
        (degree == 0).astype(np.float32)
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return (
        sp.diags(
            1.0 / np.maximum(degree, 1e-8)
        ) @ A
    ).tocsr()


# Original E14_brca1.py:1221-1230
def radius_adjacency(radius):

    edges = cKDTree(
        lattice
    ).query_pairs(
        radius,
        output_type="ndarray"
    )

    return make_adjacency(edges)


# Original E14_brca1.py:1323-1335
def multi_view(z):

    local = W1 @ z
    context = W3 @ z

    gradient = z - local

    return combine(
        unit(z),
        unit(local),
        unit(context),
        unit(gradient)
    )


# Original E30_rna_dominant.py:158-166
def nested_pca(z, seed):

    dmax = min(128, z.shape[1], len(z)-1)

    return PCA(
        n_components=dmax,
        svd_solver="randomized",
        random_state=seed
    ).fit_transform(z)


# Original E30_rna_dominant.py:178-183
def rms(z):

    return z / max(
        np.sqrt(np.mean(z*z)),
        1e-12
    )


# Original E30_rna_dominant.py:240-253
def gmm_posterior(z,k,seed,n_init):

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


# Original E33_region_dimension.py:146-184
def whiten(x, q0):

    x = x-x.mean(
        axis=0, keepdims=True
    )

    x /= max(
        np.sqrt(np.mean(x*x)),
        1e-12
    )

    nk = q0.sum(axis=0)

    assert (nk > 0).all()

    mu = (
        q0.T @ x
    ) / nk[:, None]

    # Estimate shared within-component covariance.

    cov = (
        x.T @ x
        - (mu.T * nk) @ mu
    ) / N

    cov = (cov+cov.T)/2

    cov += REG*np.eye(DMAX)

    L = np.linalg.cholesky(cov)

    y = solve_triangular(
        L, x.T, lower=True
    ).T

    assert np.isfinite(y).all()

    return y


# Original E33_region_dimension.py:408-418
def align(anchor, q):

    rows, cols = linear_sum_assignment(
        -(anchor.T @ q)
    )

    out = np.zeros_like(q)

    out[:, rows] = q[:, cols]

    return out


# Original E33_region_dimension.py:421-425
def vote(qh, qr):

    return (
        qh + align(qh, qr)
    )/2


# Original E35_subspace.py:112-174
def free_mask(gain, budget, fixed_dims=None):

    assert gain.shape == (K, DMAX)

    order = np.argsort(
        -gain, axis=1,
        kind="stable"
    )

    mask = np.zeros(
        (K, DMAX), dtype=bool
    )

    # Fixed regional capacity,
    # but independently selected coordinates.

    if fixed_dims is not None:

        for k,d in enumerate(fixed_dims):

            mask[k, order[k,:d]] = True

        assert mask.sum() == budget

        return mask

    # Reserve four coordinates per region.

    for k in range(K):

        mask[k, order[k,:4]] = True

    remaining = budget-mask.sum()

    assert remaining >= 0

    # Optimal global allocation.

    flat_order = np.argsort(
        -gain.ravel(),
        kind="stable"
    )

    for idx in flat_order:

        if remaining == 0:
            break

        k,j = divmod(
            int(idx), DMAX
        )

        if not mask[k,j]:

            mask[k,j] = True

            remaining -= 1

    assert remaining == 0
    assert mask.sum() == budget
    assert (mask.sum(axis=1)>=4).all()

    return mask


# Original E35_subspace.py:204-351
def run(
    y,q0,qref,avg,
    kind="free",
    step=1,
    lam=0.,
    fixed_dims=None
):

    budget = K*avg

    q = q0.copy()

    logref = np.log(
        np.maximum(qref,1e-8)
    )

    # Normalize the smoothed reference.

    logref -= logsumexp(
        logref,axis=1,keepdims=True
    )

    history = []

    snapshots = {}

    previous_mask = None

    for t in range(1,STEPS+1):

        nk = q.sum(axis=0)

        assert (nk>0).all(), (
            "Zero soft component mass"
        )

        S = q.T@y

        mu = S/nk[:,None]

        gain = (
            .5*S*S/nk[:,None]
        )

        if kind == "free":

            mask = free_mask(
                gain,
                budget,
                fixed_dims
            )

        elif kind == "prefix":

            mask = prefix_mask(
                gain,
                budget,
                step,
                fixed_dims
            )

        else:

            raise ValueError(kind)

        mu *= mask

        pi = nk/nk.sum()

        logits = (
            y@mu.T
            - .5*np.sum(
                mu*mu,axis=1
            )[None,:]
            + np.log(pi)[None,:]
        )

        # Exact regularized E-step.

        a = (
            logits + lam*logref
        )/(1+lam)

        normalizer = logsumexp(
            a,axis=1
        )

        qnew = np.exp(
            a-normalizer[:,None]
        )

        # Maximized variational objective.
        # The shared Gaussian background
        # constant is omitted.

        objective = (
            (1+lam)
            * normalizer.sum()
        )

        if history:

            tolerance = (
                1e-8
                * max(
                    1.,
                    abs(history[-1])
                )
            )

            assert objective >= (
                history[-1]-tolerance
            ), (
                "Objective decreased",
                history[-1],
                objective
            )

        history.append(objective)

        residual = np.mean(
            np.abs(qnew-q)
        )

        changes = (
            mask.size
            if previous_mask is None
            else np.count_nonzero(
                mask!=previous_mask
            )
        )

        q = qnew

        if t in CHECKPOINTS:

            snapshots[t] = {
                "posterior":q.copy(),
                "mask":mask.copy(),
                "dims":mask.sum(axis=1),
                "objective":objective/N,
                "residual":residual,
                "support_changes":changes
            }

        previous_mask = mask.copy()

    return snapshots,np.array(history)


# Original E36_capacity_ensemble.py:159-183
def permutation_pool(dims,seed):

    rng = np.random.default_rng(seed)

    bank = []
    seen = {tuple(dims)}

    for _ in range(POOL_SIZE*2):

        d = rng.permutation(dims)

        key = tuple(d)

        if key in seen:
            continue

        seen.add(key)
        bank.append(d)

        if len(bank) >= POOL_SIZE:
            break

    assert len(bank)>=REPEATS*2

    return np.stack(bank)


# Original E36_capacity_ensemble.py:197-213
def fit_expert(y,qr,avg,dims):

    snapshots,history = run(
        y,
        qr,
        qr,
        avg,
        kind="free",
        lam=0.,
        fixed_dims=dims
    )

    result = snapshots[STEPS]

    assert result["dims"].sum() == K*avg

    return result


# Original E37_local_consensus.py:117-135
def agreement(bank_a, bank_b, head):

    pa = [
        b[head].argmax(axis=1)
        for b in bank_a
    ]

    pb = [
        b[head].argmax(axis=1)
        for b in bank_b
    ]

    return np.array([
        [
            adjusted_rand_score(a, b)
            for b in pb
        ]
        for a in pa
    ])


# Original E37_local_consensus.py:259-285
def cross_select(candidates, reference, head):

    A = agreement(
        candidates, reference, head
    )

    # Exclude identical allocations.

    for i, a in enumerate(candidates):

        for j, b in enumerate(reference):

            if np.array_equal(
                a["dims"], b["dims"]
            ):

                A[i, j] = np.nan

    assert np.isfinite(A).any(axis=1).all()

    score = np.nanmean(
        A, axis=1
    )

    center = int(score.argmax())

    return center, score


# Original E40_marginal_capacity.py:154-172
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


# Original E40_marginal_capacity.py:175-193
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


# Original E40_marginal_capacity.py:196-210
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


# Original E40_marginal_capacity.py:216-249
class EmptyComponentMass(RuntimeError):
    pass


def fit(y,q0,dims):

    q = q0.copy()

    history = []

    for t in range(STEPS):

        nk_check = q.sum(axis=0)

        empty = np.flatnonzero(nk_check <= 0)

        if len(empty):
            raise EmptyComponentMass(
                f"EM iteration {t}: "
                f"empty components {empty.tolist()}"
            )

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


# Original E41_covariance_rank.py:143-206
def covariance_bank(residuals, q, side="Both"):

    nk = q.sum(axis=0)

    bank = []

    for k in range(K):

        R = residuals[k]
        weight = q[:, k]

        scatter = (
            R.T * weight
        ) @ R

        C = (
            scatter + TAU*np.eye(DMAX)
        ) / (nk[k]+TAU)

        C = (C+C.T)/2

        s, U = np.linalg.eigh(C)

        assert (s > 0).all()

        if side == "Both":

            v = np.clip(s, VMIN, VMAX)

        elif side == "Expand":

            v = np.clip(s, 1., VMAX)

        elif side == "Contract":

            v = np.clip(s, VMIN, 1.)

        else:

            raise ValueError(side)

        gain = (
            .5*(nk[k]+TAU)
            * (s-s/v-np.log(v))
        )

        assert gain.min() >= -1e-8

        gain = np.maximum(gain, 0.)

        order = np.argsort(
            -gain,
            kind="stable"
        )

        bank.append({
            "s": s[order],
            "v": v[order],
            "U": U[:, order],
            "gain": gain[order],
            "mass": nk[k]
        })

    return bank


# Original E42_conditional_capacity.py:223-274
def build_dictionary(y,base):

    residuals = [
        y-base["W"][k]
        for k in range(K)
    ]

    bank = covariance_bank(
        residuals,
        base["q"],
        side="Both"
    )

    # C[k,j,i] is the exact logit
    # correction on spot i from direction j
    # of component k.

    C = np.empty(
        (K,DMAX,N),
        dtype=np.float64
    )

    G = np.empty(
        (K,DMAX),
        dtype=np.float64
    )

    active = np.zeros(
        (K,DMAX),
        dtype=bool
    )

    for k,b in enumerate(bank):

        Z = residuals[k]@b["U"]
        v = b["v"]

        correction = (
            .5*Z**2*(1.-1./v)[None,:]
            -.5*np.log(v)[None,:]
        )

        C[k] = correction.T
        G[k] = b["gain"]

        active[k] = (
            np.abs(v-1.)>1e-8
        )

    assert np.isfinite(C).all()

    return C,G,bank,active


# Original E42_conditional_capacity.py:281-287
def logprob(logits):

    return logits-logsumexp(
        logits,
        axis=1,
        keepdims=True
    )


# Original E42_conditional_capacity.py:290-294
def prob(logits):

    return np.exp(
        logprob(logits)
    )


# Original E42_conditional_capacity.py:307-319
def apply_mask(base_logits,C,mask):

    logits = base_logits.copy()

    for k in range(K):

        if mask[k].any():

            logits[:,k] += (
                C[k,mask[k]].sum(axis=0)
            )

    return logits


# Original E44_relational_capacity.py:151-162
def fixed_hybrid(qh,qraw):

    rows,cols = linear_sum_assignment(
        -(qh.T@qraw)
    )

    # Hybrid columns in Raw coordinates.
    h = np.zeros_like(qh)

    h[:,cols] = qh[:,rows]

    return h


# Original E44_relational_capacity.py:165-167
def hr_posterior(logits,h):

    return (prob(logits)+h)/2


# Original E45_capacity_oracle.py:181-183
def choose2(x):

    return x*(x-1)/2


# Original E45_capacity_oracle.py:186-243
def bank_scores(preds,refs):

    preds = np.atleast_2d(
        np.asarray(preds,dtype=np.int64)
    )

    refs = np.atleast_2d(refs)

    J = len(preds)

    offset = np.arange(
        J,dtype=np.int64
    )[:,None]

    counts = np.bincount(
        (offset*K+preds).ravel(),
        minlength=J*K
    ).reshape(J,K)

    a = choose2(counts).sum(axis=1)

    total = np.zeros(J)

    for ref in refs:

        b = choose2(
            np.bincount(
                ref,minlength=K
            )
        ).sum()

        table = np.bincount(
            (
                offset*K*K
                +preds*K
                +ref[None,:]
            ).ravel(),
            minlength=J*K*K
        ).reshape(J,K*K)

        c = choose2(table).sum(axis=1)

        expected = a*b/M

        den = .5*(a+b)-expected

        value = np.ones(J)

        np.divide(
            c-expected,
            den,
            out=value,
            where=np.abs(den)>1e-12
        )

        total += value

    return total/len(refs)


# Original E45_capacity_oracle.py:250-291
def candidate_predictions(z,h,k,Ck):

    """
    Compute hard HR predictions for all
    candidate directions of component k.

    No N x N relationship matrix required.
    """

    others = np.arange(K)!=k

    log_other = logsumexp(
        z[:,others],
        axis=1
    )

    conditional = np.zeros_like(z)

    conditional[:,others] = np.exp(
        z[:,others]-log_other[:,None]
    )

    delta = (
        z[:,k][None,:]
        +Ck
        -log_other[None,:]
    )

    pk = expit(delta)
    remain = expit(-delta)

    scores = (
        remain[:,:,None]
        *conditional[None,:,:]
        +h[None,:,:]
    )

    scores[:,:,k] = (
        pk+h[:,k][None,:]
    )

    return scores.argmax(axis=2)


# Original E45_capacity_oracle.py:322-450
def search(
    base,C,active,h,refs,
    uniform,seed,name
):

    z = base["logits"].copy()

    mask = np.zeros_like(active)

    quota = 1 if uniform else MAX_RANK

    pred = hr_posterior(
        z,h
    ).argmax(axis=1)

    current = bank_scores(
        pred,refs
    )[0]

    stopped = None

    available_rank = int(
        np.minimum(active.sum(axis=1), quota).sum()
    )

    effective_rank_budget = min(
        REL_BUDGET, available_rank
    )

    print(
        name,
        "Requested rank:", REL_BUDGET,
        "Feasible rank:", effective_rank_budget,
        "Inactive components:",
        np.flatnonzero(~active.any(axis=1)).tolist(),
        flush=True
    )

    for step in range(effective_rank_budget):

        best = None
        best_value = -np.inf

        evaluated = 0

        # Exhaustive search over every
        # currently feasible addition.

        for k in range(K):

            if mask[k].sum()>=quota:
                continue

            js = np.flatnonzero(
                active[k]&~mask[k]
            )

            if not len(js):
                continue

            preds = candidate_predictions(
                z,h,k,C[k,js]
            )

            scores = bank_scores(
                preds,refs
            )

            if K == 52:

                # Exact raw prediction for each
                # proposed covariance direction.

                other_logits = z.copy()
                other_logits[:,k] = -np.inf

                other = other_logits.argmax(1)

                best_other = z[
                    np.arange(N),other
                ]

                new_logit = (
                    z[:,k][None,:]+C[k,js]
                )

                wins = (
                    new_logit>best_other[None,:]
                ) | (
                    (
                        new_logit
                        ==best_other[None,:]
                    )
                    & (k<other[None,:])
                )

                raw_preds = np.where(
                    wins,k,other[None,:]
                )

                feasible = np.array([
                    (
                        np.bincount(
                            rp,minlength=K
                        ).min()>0
                    )
                    and
                    (
                        np.bincount(
                            hp,minlength=K
                        ).min()>0
                    )
                    for rp,hp in zip(
                        raw_preds,preds
                    )
                ])

                scores[~feasible] = -np.inf

            i = int(scores.argmax())

            evaluated += len(js)

            if scores[i]>best_value:

                best_value = scores[i]

                best = (
                    k,int(js[i])
                )

        if best is None:

            print(
                "[Survival] RefUniform stop:",
                "no feasible covariance addition",
                "rank",int(mask.sum()),
                flush=True
            )

            break

        gain = best_value-current

        # Preserve the first stopping point.
        # Continue separately to measure the
        # exact-budget solution.

        if gain<=1e-12 and stopped is None:

            stopped = mask.copy()

        k,j = best

        mask[k,j] = True

        z[:,k] += C[k,j]

        # Verify accelerated score.

        pred = hr_posterior(
            z,h
        ).argmax(axis=1)

        exact = bank_scores(
            pred,refs
        )[0]

        assert abs(
            exact-best_value
        )<1e-10

        trace.append({
            "seed":seed,
            "method":name,
            "step":step+1,
            "component":k,
            "direction":j,
            "gain":gain,
            "score":exact,
            "evaluated":evaluated
        })

        current = exact

        print(
            seed,name,
            "step",step+1,
            "gain",round(gain,7),
            "score",round(current,6),
            flush=True
        )

    assert mask.sum()<=effective_rank_budget

    if uniform:
        assert (mask.sum(axis=1)<=1).all()

    if K==52:
        raw_final = prob(z).argmax(1)
        hr_final = hr_posterior(z,h).argmax(1)

        assert len(np.unique(raw_final))==K
        assert len(np.unique(hr_final))==K

    if stopped is None:

        stopped = mask.copy()

    return mask,stopped


# Original E68_capacity_expansion.py:48-50
def normalize_q(q):
    q = np.maximum(np.asarray(q, dtype=np.float64), EPS)
    return q / q.sum(axis=1, keepdims=True)


# Original E68_capacity_expansion.py:53-59
def align_columns(target, source):
    r, c = linear_sum_assignment(
        -(target.T @ source)
    )
    order = np.empty(K, dtype=int)
    order[r] = c
    return order


# Original E68_capacity_expansion.py:127-169
def reference_pairs(ref, i, j, n):

    a = np.asarray(ref)

    if a.ndim == 1 and len(a) == n:
        return (a[i] == a[j]).astype(float)

    if a.ndim == 2:

        if a.shape == (n, n):
            return a[i, j].astype(float)

        if a.shape[0] != n and a.shape[1] == n:
            a = a.T

        if a.shape[0] == n:

            if (
                np.min(a) >= -EPS
                and np.allclose(a.sum(axis=1), 1, atol=1e-4)
            ):
                return np.einsum(
                    "ij,ij->i", a[i], a[j]
                )

            if np.allclose(a, np.round(a)):
                return (a[i] == a[j]).mean(axis=1)

    if a.ndim == 3:

        if a.shape[1] == n:
            return np.einsum(
                "eik,eik->i", a[:, i], a[:, j]
            ) / a.shape[0]

        if a.shape[0] == n and a.shape[-1] == K:
            return np.einsum(
                "iek,iek->i", a[i], a[j]
            ) / a.shape[1]

    raise RuntimeError(
        f"Unsupported reference shape: {a.shape}"
    )


# Original E68_capacity_expansion.py:205-220
def relation_score(pred, i, j, reference):

    z, zz = reference

    same = pred[i] == pred[j]
    count = same.sum()
    total = len(same)

    denom = np.sqrt(
        count * (1 - count / total) * zz
    )

    if denom <= EPS:
        return -1.0

    return float(z[same].sum() / denom)


# Original E68_capacity_expansion.py:227-243
def add_direction(q, y, k, j, coefficient):

    delta = (
        y[:, j] * coefficient
        - 0.5 * coefficient ** 2
    )

    factor = np.exp(
        np.clip(delta, -40, 40)
    )

    denom = 1 + q[:, k] * (factor - 1)

    new_q = q / denom[:, None]
    new_q[:, k] *= factor

    return normalize_q(new_q)


# Original E68_capacity_expansion.py:246-249
def fuse(q, qh, order):
    return 0.5 * (
        q[:, order] + qh
    )


# Original E75_graph_competition.py:119-150
def knn_graph(x, k):

    x = np.asarray(x, dtype=float)

    distances, indices = cKDTree(x).query(
        x, k=k+1
    )

    rows = []

    for i in range(len(x)):

        valid = indices[i] != i

        rows.append(
            indices[i][valid][:k]
        )

    neighbors = np.asarray(rows, dtype=int)

    assert neighbors.shape == (len(x), k)

    assert not np.any(
        neighbors == np.arange(len(x))[:, None]
    )

    distance = np.linalg.norm(
        x[neighbors] - x[:, None, :],
        axis=2
    )

    return neighbors, distance


# Original E76_relation_energy.py:32-75
def build_graph(xy):

    neighbors, distances = knn_graph(xy, 6)

    spacing = np.median(distances[:, 0])

    weights = (
        distances <= 1.30 * spacing
    ).astype(float)

    n = len(xy)

    W = csr_matrix(
        (
            weights.ravel(),
            (
                np.repeat(np.arange(n), 6),
                neighbors.ravel()
            )
        ),
        shape=(n, n)
    )

    W = W.maximum(W.T).tocsr()

    W.setdiag(0)
    W.eliminate_zeros()

    degree = np.asarray(
        W.sum(axis=1)
    ).ravel()

    # Keep the graph symmetric, while normalizing
    # the maximum total incident edge weight.
    W = W / max(float(degree.max()), 1.0)

    assert (W-W.T).nnz == 0

    print(
        "Physical degree:",
        degree.mean()
    )

    return W.tocsr(), neighbors, weights


# Original E76_relation_energy.py:82-89
def graph_energy(W, p):

    edges = W.tocoo()

    return 0.5 * np.sum(
        edges.data
        * (p[edges.row] == p[edges.col])
    )


# Original E76_relation_energy.py:92-101
def energy(W, h, p, anchor, lam):

    unary = h[
        np.arange(len(p)), p
    ].sum()

    return (
        anchor * unary
        + lam * graph_energy(W, p)
    )


# Original E76_relation_energy.py:108-254
def correction_path(
    W, h, p0, candidate_mask,
    region, floor,
    anchor, lam, sequential,
    soft_vote=None
):

    n, k = h.shape
    ar = np.arange(n)

    p = p0.copy()

    size = np.bincount(
        p, minlength=k
    )

    changed = np.zeros(n, dtype=bool)

    # Current hard neighborhood support.
    V = W @ np.eye(k)[p]

    frozen = V.copy()

    unary_gain = (
        h - h[ar, p0][:, None]
    )

    allowed = candidate_mask.copy()
    allowed[ar, p0] = False

    snapshots = {0: p.copy()}

    gains = []

    for step in range(1, max(BUDGETS)+1):

        if soft_vote is not None:

            support = soft_vote

            G = (
                support
                - support[ar, p0][:, None]
            )

        else:

            support = (
                V if sequential else frozen
            )

            G = (
                anchor * unary_gain
                + lam * (
                    support
                    - support[ar, p0][:, None]
                )
            )

        eligible = (
            region
            & (~changed)
            & (size[p0] > floor[p0])
        )

        G = G.copy()

        G[~allowed] = -np.inf
        G[~eligible] = -np.inf

        flat = np.argmax(G)

        idx, b = np.unravel_index(
            flat, G.shape
        )

        score = float(G[idx, b])

        if (
            not np.isfinite(score)
            or score <= 1e-12
        ):
            break

        a = int(p[idx])

        assert a == p0[idx]
        assert a != b

        # True change under the CURRENT graph
        # configuration, even for frozen ranking.
        exact_gain = (
            anchor * (h[idx,b]-h[idx,a])
            + lam * (V[idx,b]-V[idx,a])
        )

        if sequential and soft_vote is None:

            assert abs(
                exact_gain-score
            ) < 1e-9

            assert exact_gain > 0

        p[idx] = b

        changed[idx] = True

        size[a] -= 1
        size[b] += 1

        # Changing this spot changes the
        # neighborhood evidence of its neighbors.
        left = W.indptr[idx]
        right = W.indptr[idx+1]

        nei = W.indices[left:right]
        weight = W.data[left:right]

        V[nei, a] -= weight
        V[nei, b] += weight

        gains.append(float(exact_gain))

        assert np.all(size >= floor)

        if step in BUDGETS:
            snapshots[step] = p.copy()

    terminal = p.copy()

    for budget in BUDGETS:

        if budget not in snapshots:
            snapshots[budget] = terminal.copy()

    # Validate the incremental energy calculation.
    measured = (
        energy(W,h,p,anchor,lam)
        - energy(W,h,p0,anchor,lam)
    )

    assert abs(
        measured-sum(gains)
    ) < 1e-7

    return snapshots


def load_data(root,k,label_column):
    with h5py.File(root/"filtered_feature_bc_matrix.h5","r") as f:
        m=f["matrix"]
        X=sp.csc_matrix((m["data"][:],m["indices"][:],m["indptr"][:]),
                        shape=tuple(m["shape"][:]))
        ids=m["barcodes"][:].astype(str)
        genes=m["features/name"][:].astype(str)
        if "feature_type" in m["features"]:
            keep=m["features/feature_type"][:].astype(str)=="Gene Expression"
            X=X[keep,:]; genes=genes[keep]
    X=X.T.tocsr().astype(np.float32)
    X.sum_duplicates(); X.eliminate_zeros()
    assert len(ids)==X.shape[0] and len(set(ids))==len(ids)
    assert np.isfinite(X.data).all() and (X.data>=0).all() and np.all(X.data==np.floor(X.data))
    spatial=root/"spatial"
    old=spatial/"tissue_positions_list.csv"
    if old.exists():
        pos=pd.read_csv(old,header=None,names=["barcode","in_tissue","array_row","array_col",
               "pxl_row_in_fullres","pxl_col_in_fullres"],dtype={"barcode":str})
        if pos.iloc[0,0]=="barcode": pos=pos.iloc[1:]
    else:
        pos=pd.read_csv(spatial/"tissue_positions.csv",dtype={"barcode":str})
    assert pos.barcode.is_unique
    assert set(ids).issubset(set(pos.barcode))
    pos=pos.set_index("barcode").loc[ids].copy()
    cols=["in_tissue","array_row","array_col","pxl_row_in_fullres","pxl_col_in_fullres"]
    for col in cols: pos[col]=pd.to_numeric(pos[col],errors="raise")
    valid=(pos.in_tissue.to_numpy()==1)&(np.asarray(X.sum(1)).ravel()>0)
    X=X[valid].tocsr(); ids=ids[valid]; pos=pos.iloc[np.flatnonzero(valid)]
    assert len(ids)>max(k,128)
    # Reference used only for end-of-fit metrics. K is an externally set benchmark input.
    meta=pd.read_csv(root/"metadata.tsv",sep="\t",dtype=str)
    matches={c:int(meta[c].isin(ids).sum()) for c in meta.columns}
    key=max(matches,key=matches.get)
    assert matches[key]>0, ("No barcode matches in metadata", matches)
    assert meta[key].is_unique
    meta=meta.set_index(key).reindex(ids)
    candidates=[c for c in meta.columns if meta[c].dropna().nunique()==k]
    if label_column:
        chosen=label_column
    else:
        preferred=[c for c in candidates if c.lower() in
                    {"fine_annot_type","ground_truth","groundtruth","label","labels","annotation","region","cluster","domain","annot_type"}]
        if len(preferred)==1: chosen=preferred[0]
        elif len(candidates)==1: chosen=candidates[0]
        else: raise ValueError(f"Annotation columns with {k} classes: {candidates}. Use --label-column.")
    labels=meta[chosen]
    valid=labels.notna().to_numpy() & (labels.fillna("").to_numpy()!="")
    assert labels[valid].nunique()==k, (chosen,labels[valid].nunique(),k)
    print("DATA:",root,"N",len(ids),"genes",X.shape[1],"K",k,"label column",chosen,"annotated",int(valid.sum()),flush=True)
    return X,ids,genes,pos,labels.to_numpy(),valid,chosen

def read_embedding(path,ids):
    with np.load(path,allow_pickle=False) as f:
        bc=f["barcode"].astype(str)
        assert len(set(bc))==len(bc)
        ix=pd.Index(bc).get_indexer(ids)
        assert (ix>=0).all()
        G=f["embedding"][ix].astype(np.float32)
    assert G.shape==(len(ids),512) and np.isfinite(G).all()
    return G

def raw_features(X):
    # E14 original two independent HVG selectors.
    umi=np.asarray(X.sum(axis=1)).ravel()
    logcounts=(sp.diags(10000.0/umi)@X).tocsr()
    logcounts.data=np.log1p(logcounts.data)
    mu_old=np.asarray(logcounts.mean(axis=0)).ravel()
    var_old=np.maximum(np.asarray(logcounts.power(2).mean(axis=0)).ravel()-mu_old**2,0.)
    idx_old=np.argsort(-var_old,kind="mergesort")[:3000]
    RNA=logcounts[:,idx_old].toarray().astype(np.float32)
    detected=np.asarray((X>0).sum(axis=0)).ravel()
    eligible=np.flatnonzero(detected>=max(1,int(np.ceil(.01*N))))
    candidate=logcounts[:,eligible]
    gene_mean=np.asarray(candidate.mean(axis=0)).ravel()
    gene_var=np.maximum(np.asarray(candidate.power(2).mean(axis=0)).ravel()-gene_mean**2,0.)
    selected=eligible[np.argsort(-gene_var,kind="mergesort")[:HVG]]
    RNA_STD=zscore_gene(logcounts[:,selected].toarray().astype(np.float32))
    assert RNA_STD.shape[1]>=64
    RNA_PCA512=uploaded_pca(RNA_STD)
    assert RNA_PCA512.shape[1]>=64
    return RNA,unit(RNA_PCA512[:,:64]),idx_old,selected

def crossbank(y,qr,qh,seed):
    # E35 dynamic capacity multiset; E36 4096 permutation pool,
    # E37 RandomCross_HR selection against Matched bank.
    qref=(qr+align(qr,qh))/2
    dynamic=run(y,qr,qref,AVG,kind="free",lam=0.)[0][STEPS]
    dims=dynamic["dims"]
    assert dims.sum()==BUDGET
    pool=permutation_pool(dims,seed+36000+AVG)
    mass=qr.mean(axis=0)
    random_dims=pool[:REPEATS]
    matched_dims=pool[np.argsort(np.abs(pool@mass-mass@dims))[:REPEATS]]
    cache={}
    banks=[]
    for arm,bank in [("Random",random_dims),("Matched",matched_dims)]:
        items=[]
        for rep,d in enumerate(bank):
            key=tuple(d)
            if key not in cache:
                cache[key]=fit_expert(y,qr,AVG,d)
            p=cache[key]["posterior"]
            items.append({"name":f"{arm}{rep:02d}","HR":vote(qh,p),"Raw":p,"dims":d})
        banks.append(items)
    idx,score=cross_select(banks[0],banks[1],"HR")
    selected=banks[0][idx]
    print("CrossBank selected",selected["name"],"score",score[idx],flush=True)
    # E40 refits selected capacity from QR, as E45 did.

    # E87_SURVIVAL_PATCH

    if K != 52:

        base=fit(y,qr,selected["dims"])

    else:

        def valid_base(result):

            q = result["q"]

            if not np.isfinite(q).all():
                return False

            if not (q.sum(axis=0)>0).all():
                return False

            if not np.isfinite(
                result["logits"]
            ).all():
                return False

            h0 = fixed_hybrid(qh,q)

            hr0 = (q+h0)/2

            return (
                len(np.unique(q.argmax(1)))==K
                and
                len(np.unique(hr0.argmax(1)))==K
            )

        ranked = np.argsort(
            -score,kind="stable"
        )

        base = None

        # Prefer ordinary full EM fits.
        for ix in ranked:

            candidate = banks[0][int(ix)]

            try:

                fitted = fit(
                    y,qr,candidate["dims"]
                )

            except EmptyComponentMass:

                print(
                    "[Survival] Empty mass:",
                    candidate["name"],
                    flush=True
                )
                continue

            q0 = fitted["q"]

            h0 = fixed_hybrid(qh,q0)

            raw_k = len(
                np.unique(q0.argmax(1))
            )

            hr_k = len(
                np.unique(
                    ((q0+h0)/2).argmax(1)
                )
            )

            print(
                "[Survival]",
                candidate["name"],
                "RawK",raw_k,
                "HRK",hr_k,
                flush=True
            )

            if valid_base(fitted):

                base = fitted
                selected = candidate

                print(
                    "[Survival] Selected full EM:",
                    selected["name"],
                    flush=True
                )

                break

        # If terminal EM collapses, retain the
        # latest valid historical EM checkpoint.
        # No artificial posterior mass injection.

        if base is None:

            print(
                "[Survival] Full EM candidates "
                "infeasible; checking trajectories",
                flush=True
            )

            def fit_checkpoint(dims):

                q = qr.copy()
                history = []
                checkpoint = None

                for t in range(STEPS):

                    if not np.isfinite(q).all():
                        break

                    if not (q.sum(0)>0).all():
                        break

                    stats = statistics(y,q)

                    W,pi,mask = parameters(
                        stats,dims
                    )

                    if not (pi>0).all():
                        break

                    q,logq,L,ll = posterior(
                        y,W,pi
                    )

                    history.append(ll)

                    result = {
                        "q":q,
                        "logq":logq,
                        "logits":L,
                        "ll":ll,
                        "W":W,
                        "pi":pi,
                        "mask":mask,
                        "history":np.asarray(history)
                    }

                    if valid_base(result):

                        checkpoint = {
                            key: (
                                value.copy()
                                if isinstance(
                                    value,np.ndarray
                                )
                                else value
                            )
                            for key,value
                            in result.items()
                        }

                        checkpoint["em_step"] = t+1

                return checkpoint

            for ix in ranked:

                candidate = banks[0][int(ix)]

                checkpoint = fit_checkpoint(
                    candidate["dims"]
                )

                if checkpoint is not None:

                    base = checkpoint
                    selected = candidate

                    print(
                        "[Survival] Selected checkpoint:",
                        selected["name"],
                        "EM step:",
                        base["em_step"],
                        flush=True
                    )

                    break

        if base is None:

            raise RuntimeError(
                "No feasible CrossBank expert "
                "or EM checkpoint preserves all "
                "52 components. Do not silently "
                "report an incomplete model."
            )

        assert valid_base(base)

        print(
            "[Survival] CrossBank final:",
            selected["name"],
            "RawK=52 HRK=52",
            flush=True
        )

    seen={tuple(dims)}
    for bank in banks:
        seen.update(tuple(item["dims"]) for item in bank)
    rng=np.random.default_rng(seed+420000)
    qs=[]; ds=[]
    for _ in range(10000):
        d=rng.permutation(dims); key=tuple(d)
        if key in seen: continue
        seen.add(key)
        try:
            result=fit(y,qr,d)

            empty = np.flatnonzero(
                result["q"].sum(axis=0) <= 0
            )

            if len(empty):
                raise EmptyComponentMass(
                    f"Terminal empty components: "
                    f"{empty.tolist()}"
                )

        except EmptyComponentMass as exc:

            print(
                "[E42] Reject degenerate expert:",
                str(exc),
                flush=True
            )

            continue

        qs.append(align(base["q"],result["q"]))

        print(
            f"[E42] Valid reference experts: {len(qs)}/16",
            flush=True
        )
        ds.append(d)
        if len(qs)==16: break
    assert len(qs)==16, "Unable to produce E42 fresh expert bank"
    return base,selected["name"],np.stack(qs),np.stack(ds),dims,selected["dims"]

def make_reference_memory(seed,qs):
    rng=np.random.default_rng(seed+67000)
    i=rng.integers(0,N,PAIR_COUNT)
    j=rng.integers(0,N,PAIR_COUNT)
    valid=i!=j
    i,j=i[valid],j[valid]
    def prepare(ref):
        v=reference_pairs(ref,i,j,N).astype(np.float64)
        v-=v.mean()
        return v,np.sum(v*v)
    return i,j,prepare(qs[:8].mean(axis=0)),prepare(qs[8:].mean(axis=0))

def grow(y,base,raw,hr,qs,seed,out):
    # E68 reconstructs alignment from its saved E45 RefUniform and MeanOnly.
    raw=normalize_q(raw)
    hr=normalize_q(hr)
    mean_raw=normalize_q(prob(base["logits"]))
    base_q=normalize_q(base["q"])
    p=align_columns(mean_raw,base_q)
    assert np.max(np.abs(mean_raw-base_q[:,p]))<1e-4
    p2=align_columns(raw,mean_raw)
    mask=base["mask"][p][p2].copy()
    assert mask.sum()==BUDGET
    order=align_columns(hr,raw)
    qh=2*hr-raw[:,order]
    assert qh.min()>=-1e-5, "E68 HR alignment reconstruction failed"
    qh=normalize_q(qh)
    assert np.max(np.abs(fuse(raw,qh,order)-hr))<1e-5
    i,j,ref_train,ref_audit=make_reference_memory(seed,qs)
    root_raw=raw.argmax(axis=1); root_hr=hr.argmax(axis=1)
    raw_min=np.maximum(1,np.ceil(.25*np.bincount(root_raw,minlength=K)))
    hr_min=np.maximum(1,np.ceil(.25*np.bincount(root_hr,minlength=K)))
    q=raw.copy(); added=np.zeros(K,dtype=int)
    rows=[]
    initial=relation_score(hr.argmax(1),i,j,ref_train)
    rows.append(dict(seed=seed,step=0,budget=int(mask.sum()),Train=initial,
                     Audit=relation_score(hr.argmax(1),i,j,ref_audit)))
    for step in range(1,7*K+1): # BRCA: 140 additions; Mouse: 364 additions.
        nk=q.sum(axis=0)
        mu=(q.T@y)/np.maximum(nk[:,None],EPS)
        gains=.5*nk[:,None]*mu**2
        gains[mask]=-np.inf
        eligible=(~mask).any(axis=1)
        if not eligible.any(): break
        available=eligible & (added<=added[eligible].min())
        gains[~available]=-np.inf
        candidates=np.argsort(gains.ravel())[::-1]

        if K != 52:
            candidates=candidates[:SCREEN]
        best=None
        for candidate_index,idx in enumerate(candidates):

            # Original screening size retained.
            # Only expand search if no feasible
            # candidate has yet been found.

            if (
                candidate_index>=SCREEN
                and candidate_index%SCREEN==0
                and best is not None
            ):
                break

            if (
                candidate_index>=SCREEN
                and candidate_index%SCREEN==0
            ):
                print(
                    "[Growth] Expand candidate screen:",
                    candidate_index+SCREEN,
                    flush=True
                )
            k,j0=np.unravel_index(idx,(K,D))
            if not np.isfinite(gains[k,j0]): continue
            coef=mu[k,j0]
            trial=add_direction(q,y,k,j0,coef)
            h=fuse(trial,qh,order)
            if (np.bincount(trial.argmax(1),minlength=K)<raw_min).any(): continue
            if (np.bincount(h.argmax(1),minlength=K)<hr_min).any(): continue
            score=relation_score(h.argmax(1),i,j,ref_train)
            if best is None or score>best[0]:
                best=(score,k,j0,coef,trial)
        if best is None:
            print("E68 natural early stop: no feasible addition",step,flush=True)
            break
        score,k,j0,coef,q=best
        mask[k,j0]=True; added[k]+=1
        h=fuse(q,qh,order)
        rows.append(dict(seed=seed,step=step,budget=int(mask.sum()),Train=score,
                         Audit=relation_score(h.argmax(1),i,j,ref_audit),
                         component=int(k),direction=int(j0),coefficient=float(coef)))
        if step%10==0 or step==7*K:
            print("UniformGrow",step,"budget",int(mask.sum()),"train",round(score,6),flush=True)
    pd.DataFrame(rows).to_csv(out/f"growth_{seed}.csv",index=False)
    return q,fuse(q,qh,order),mask,qh,order

def correct(W,h):
    n,k=h.shape
    ranking=np.argsort(-h,axis=1,kind="stable")
    p0=ranking[:,0]
    floor=np.maximum(1,np.ceil(.25*np.bincount(p0,minlength=k))).astype(int)
    allowed=np.zeros((n,k),dtype=bool)
    allowed[np.arange(n)[:,None],ranking[:,:5]]=True
    if len(np.unique(p0))!=k:
        print("E76 skipped: original floor requires all K components present",flush=True)
        return p0.copy(),False
    snapshots=correction_path(W,h,p0,allowed,np.ones(n,dtype=bool),
                              floor,1.,.5,True)
    return snapshots[max(BUDGETS)],True

def score(truth,valid,p):
    t=truth[valid].astype(str)
    pv=p[valid]
    _,t=np.unique(t,return_inverse=True)
    table=np.zeros((K,K),dtype=np.int64)
    np.add.at(table,(t,pv),1)
    ri,ci=linear_sum_assignment(-table)
    mapping=np.empty(K,dtype=int); mapping[ci]=ri
    f1=f1_score(t,mapping[pv],labels=np.arange(K),average=None,zero_division=0)
    rare=np.argsort(np.bincount(t,minlength=K),kind="stable")[:5]
    return {"ARI":float(adjusted_rand_score(t,pv)),
            "NMI":float(normalized_mutual_info_score(t,pv)),
            "AMI":float(adjusted_mutual_info_score(t,pv)),
            "MacroF1":float(f1.mean()),"RareF1":float(f1[rare].mean()),
            "K":int(len(np.unique(p))),"MinSize":int(np.bincount(p,minlength=K).min())}

def main():
    global K,N,M,BUDGET,REL_BUDGET,lattice,W1,W3
    ap=argparse.ArgumentParser(description="Exact historical full-count E76 migration")
    ap.add_argument("--data",required=True,type=Path)
    ap.add_argument("--scgpt",required=True,type=Path)
    ap.add_argument("--k",required=True,type=int)
    ap.add_argument("--label-column",default=None)
    ap.add_argument("--seeds",nargs="+",type=int,default=[42,123,2026])
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--out",type=Path,default=None)
    ap.add_argument("--history-root",type=Path,default=None,
                    help="BRCA project only: compare replay with historical E14/E30/E45/E68 artifacts")
    args=ap.parse_args()
    K=args.k; BUDGET=K*AVG; REL_BUDGET=K
    out=args.out or Path("results/E87_full_model")/datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True,exist_ok=False)
    print("OUTPUT:",out,flush=True)
    X,ids,genes,pos,truth,valid,lab=load_data(args.data,K,args.label_column)
    N=len(ids); M=N*(N-1)/2
    G=read_embedding(args.scgpt,ids)
    lattice=np.column_stack([pos.array_col.to_numpy()/2.,pos.array_row.to_numpy()*np.sqrt(3)/2.])
    xy=pos[["pxl_col_in_fullres","pxl_row_in_fullres"]].to_numpy(dtype=float)
    assert len(np.unique(xy,axis=0))==N
    W1=row_stochastic(radius_adjacency(1.01))
    W3=row_stochastic(radius_adjacency(3.01))
    W,_,_=build_graph(xy)
    config={"data":str(args.data),"scgpt":str(args.scgpt),"K":K,"N":N,
            "mean_budget":BUDGET,"grow_budget":15*K,"covariance_rank_budget":K,
            "seed":args.seeds,"label_column":lab,"lambda":.5,"flip_cap":200,
            "source":"E14/E30/E35/E36/E37/E40/E41/E42/E44/E45/E68/E75/E76"}
    (out/"config.json").write_text(json.dumps(config,indent=2))
    rows=[]; replay_rows=[]
    with threadpool_limits(limits=args.threads):
        RNA,hvg64,old_ids,hvg_ids=raw_features(X)
        np.savez_compressed(out/"gene_indices.npz",old_hvg=old_ids,hybrid_hvg=hvg_ids)
        for seed in args.seeds:
            start=time.perf_counter()
            print("\n===== E87 SEED",seed,"=====",flush=True)
            old=multi_view(project(RNA,seed))
            hybrid=combine(multi_view(hvg64),multi_view(project(G,seed)))
            # E30 reorder() explicitly cast features to float64 before PCA.
            raw_pca=nested_pca(old.astype(np.float64),seed)
            hybrid_pca=nested_pca(hybrid.astype(np.float64),seed)
            qr=gmm_posterior(raw_pca[:,:8],K,seed,5)
            qh=gmm_posterior(hybrid_pca[:,:16],K,seed,5)
            # E33 load_q normalized stored E30 posteriors.
            qr=qr/qr.sum(1,keepdims=True); qh=qh/qh.sum(1,keepdims=True)
            y=whiten(raw_pca[:,:DMAX],qr)
            print("RawMulti8 / Hybrid16 initialized",flush=True)
            base,selected,qs,ds,dyn_dims,cross_dims=crossbank(y,qr,qh,seed)
            h=fixed_hybrid(qh,base["q"])
            C,_,_,active=build_dictionary(y,base)
            # E45 uses the 16 aligned reference expert posteriors from E42.
            refs=(qs+h[None,:,:]).argmax(axis=2)
            train,audit=refs[:8],refs[8:]
            # Verify actual single-coordinate prediction implementation.
            for k,j in [(0,0),(min(5,K-1),3),(K-1,31)]:
                p=candidate_predictions(base["logits"],h,k,C[k,j:j+1])[0]
                z=base["logits"].copy(); z[:,k]+=C[k,j]
                assert np.array_equal(p,hr_posterior(z,h).argmax(1))
            cov_mask,stopped=search(base,C,active,h,train,True,seed,"RefUniform")
            actual_cov_rank = int(cov_mask.sum())

            print(
                "RefUniform covariance rank:",
                actual_cov_rank, "/", K,
                "Natural-stop rank:",
                int(stopped.sum()),
                flush=True
            )

            z=apply_mask(base["logits"],C,cov_mask)
            raw=prob(z); peak=hr_posterior(z,h)
            print("RefUniform complete; rank",int(cov_mask.sum()),flush=True)
            q,hr,mask,qhy,order=grow(y,base,raw,peak,qs,seed,out)
            final,correction_ok=correct(W,hr)
            root=hr.argmax(1)
            delta=float(energy(W,hr,final,1.,.5)-energy(W,hr,root,1.,.5))
            assert delta>=-1e-8
            full_budget=int(mask.sum())==15*K
            if full_budget and correction_ok:
                status = (
                    "Complete" if actual_cov_rank == K
                    else "CompleteFeasibleRank"
                )
            else:
                status = "IncompleteGrowthOrK" 
            print("E76",status,"flips",int((final!=root).sum()),"energy gain",delta,flush=True)
            # All fitting & selections complete. Annotation use starts here.
            variants=[
                ("RawMulti8",qr.argmax(1),None,None),
                ("Hybrid16",qh.argmax(1),None,None),
                ("OriginalHR",vote(qh,qr).argmax(1),None,None),
                ("CrossBank",((base["q"]+h)/2).argmax(1),base["mask"],0),
                ("RefUniform",peak.argmax(1),base["mask"],actual_cov_rank),
                ("UniformGrow_Raw",q.argmax(1),mask,actual_cov_rank),
                ("UniformGrow_HR",root,mask,actual_cov_rank),
                ("E76_AnchorSequential",final,mask,actual_cov_rank)
            ]
            predictions=pd.DataFrame({"barcode":ids,"reference":truth,
                       "pixel_x":xy[:,0],"pixel_y":xy[:,1]})
            for name,p,mm,rk in variants:
                rec={"seed":seed,"method":name,**score(truth,valid,p),
                     "MeanCoordinates":int(mm.sum()) if mm is not None else np.nan,
                     "CovarianceRank":rk,"selected_expert":selected,
                     "growth_complete":full_budget,"status":status if name.startswith("E76") else "Stage"}
                rows.append(rec); predictions[name]=p
                print(name,round(rec["ARI"],6),"NMI",round(rec["NMI"],6),"K",rec["K"],flush=True)
            np.savez_compressed(out/f"model_{seed}.npz",
                barcode=ids,old_multiscale=old,hybrid_multiscale=hybrid,
                y=y,qr=qr,qh=qh,base_posterior=base["q"],base_W=base["W"],
                base_mask=base["mask"],base_pi=base["pi"],
                covariance_mask=cov_mask,covariance_correction=C,
                refuniform_raw=raw,refuniform_hr=peak,
                ref_experts=qs,ref_dimensions=ds,dynamic_dims=dyn_dims,cross_dims=cross_dims,
                grown_raw=q,grown_hr=hr,grown_mask=mask,fixed_hybrid=qhy,order=order,
                prediction=final,dimensions=mask.sum(1),energy_gain=delta)
            predictions.to_csv(out/f"predictions_{seed}.csv",index=False)
            pd.DataFrame(rows).to_csv(out/"per_seed.csv",index=False)
            pd.DataFrame(trace).to_csv(out/"covariance_search.csv",index=False)
            print("Seed seconds",round(time.perf_counter()-start,2),flush=True)
            # Optional replay against known BRCA checkpoints, never used for selection.
            if args.history_root:
                assert K==20, "--history-root only for historical BRCA1"
                hr0=args.history_root
                checks=[
                    ("RawMulti8",hr0/"results/E30_rna_dominant/20261127_203707"/f"RawMulti8_K20_{seed}.npz","posterior",qr),
                    ("Hybrid16",hr0/"results/E30_rna_dominant/20261127_203707"/f"Hybrid16_K20_{seed}.npz","posterior",qh),
                    ("RefUniform",hr0/"results/E45_capacity_oracle/20261129_140626"/f"RefUniform_{seed}.npz","posterior",peak),
                    ("UniformGrow",hr0/"results/E68_capacity_expansion/20261201_165717"/f"UniformGrow_{seed}_B300.npz","posterior",hr)
                ]
                for name,path,key,new in checks:
                    if not path.exists():
                        print("Historical cache missing",path); continue
                    with np.load(path,allow_pickle=False) as f:
                        ix=pd.Index(f["barcode"].astype(str)).get_indexer(ids)
                        assert (ix>=0).all()
                        oldq=f[key][ix].astype(float)
                    aligned=align(new,oldq)
                    err=float(np.max(np.abs(new-aligned)))
                    ar=float(adjusted_rand_score(new.argmax(1),aligned.argmax(1)))
                    replay_rows.append({"seed":seed,"stage":name,"MaxPosteriorError":err,"PartitionARI":ar})
                pd.DataFrame(replay_rows).to_csv(out/"historical_replay.csv",index=False)
    df=pd.DataFrame(rows)
    summary=df.groupby("method").agg(
       Runs=("seed","nunique"),ARI=("ARI","mean"),ARI_std=("ARI","std"),
       NMI=("NMI","mean"),AMI=("AMI","mean"),MacroF1=("MacroF1","mean"),
       RareF1=("RareF1","mean"),MeanCoordinates=("MeanCoordinates","mean"),
       CovarianceRank=("CovarianceRank","mean"),K=("K","min"),MinSize=("MinSize","min"),
       CompleteGrowth=("growth_complete","sum")).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    print("\n===== E87 COMPLETE FULL MODEL =====")
    print(summary.sort_values("ARI",ascending=False).round(6).to_string(index=False))
    if replay_rows:
        print("\n===== E87 HISTORICAL REPLAY =====")
        print(pd.DataFrame(replay_rows).round(9).to_string(index=False))
    print("Finished:",out)

if __name__=="__main__":
    main()
