import ast
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score
)

ROOT = Path.cwd()

E45 = ROOT / "results/E45_capacity_oracle/20261129_140626"
E42 = ROOT / "results/E42_conditional_capacity/20261129_134258"

SOURCE = ROOT / "scripts/E45_capacity_oracle.py"

OUT = ROOT / "results/E68_capacity_expansion" / (
    datetime.now().strftime("%Y%m%d_%H%M%S")
)
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]

K = 20
D = 32

MAX_ADD = 160
SCREEN = 24
PAIR_COUNT = 100000

EPS = 1e-12

RECORDS = []
COMPLETED = set()


# =========================================
# 1. Utilities
# =========================================

def normalize_q(q):
    q = np.maximum(np.asarray(q, dtype=np.float64), EPS)
    return q / q.sum(axis=1, keepdims=True)


def align_columns(target, source):
    r, c = linear_sum_assignment(
        -(target.T @ source)
    )
    order = np.empty(K, dtype=int)
    order[r] = c
    return order


def read_peak(seed, name):
    path = E45 / f"{name}_{seed}.npz"

    assert path.exists(), path

    with np.load(path, allow_pickle=False) as f:
        print(name, "keys:", f.files)

        return {
            key: f[key].copy()
            for key in f.files
        }


def extract_mean_mask(base):

    for key in ["mask", "support", "active", "W", "w"]:
        if key not in base:
            continue

        a = np.asarray(base[key])

        if a.shape == (K, D):
            m = np.abs(a) > EPS
        elif a.shape == (D, K):
            m = np.abs(a.T) > EPS
        else:
            continue

        if m.sum() == 160:
            return m

    raise RuntimeError(
        f"Cannot identify mean support. Base keys: "
        f"{list(base.keys())}"
    )


def read_labels(ids):

    paths = sorted(
        ROOT.glob(
            "results/E14_brca1/BRCA1_coarse_*/aligned_metadata.csv"
        )
    )

    assert paths

    meta = pd.read_csv(paths[-1], dtype={"barcode": str})

    meta = meta.set_index("barcode").loc[ids]

    labels = meta["fine_annot_type"].astype(str)

    y, names = pd.factorize(labels)

    assert len(names) == K

    return y


# =========================================
# 2. Reference relation scoring
# =========================================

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


def make_reference(seed, n):

    path = E42 / f"reference_bank_{seed}.npz"

    assert path.exists(), path

    rng = np.random.default_rng(seed + 67000)

    i = rng.integers(0, n, PAIR_COUNT)
    j = rng.integers(0, n, PAIR_COUNT)

    valid = i != j
    i, j = i[valid], j[valid]

    with np.load(path, allow_pickle=False) as f:

        print("Reference keys:", f.files)

        train = reference_pairs(
            f["train_reference"], i, j, n
        )
        audit = reference_pairs(
            f["audit_reference"], i, j, n
        )

    def prepare(v):
        v = v.astype(np.float64)
        v -= v.mean()
        return v, np.sum(v * v)

    return i, j, prepare(train), prepare(audit)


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


# =========================================
# 3. Add one discriminative coordinate
# =========================================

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


def fuse(q, qh, order):
    return 0.5 * (
        q[:, order] + qh
    )


# =========================================
# 4. Main experiment per seed
# =========================================

def experiment(seed, y, base):

    seed = int(seed)

    print("\n===== E68 SEED", seed, "=====")

    y = np.asarray(y, dtype=np.float64)

    assert y.shape[1] == D

    peak = read_peak(seed, "RefUniform")
    mean = read_peak(seed, "MeanOnly")

    raw = normalize_q(peak["raw_posterior"])
    hr = normalize_q(peak["posterior"])

    mean_raw = normalize_q(mean["raw_posterior"])

    base_q = normalize_q(base["q"])
    base_mask = extract_mean_mask(base)

    # Verify that the historical CrossBank model
    # is reproduced before adding any coordinates.

    p = align_columns(mean_raw, base_q)

    replay_error = np.max(
        np.abs(mean_raw - base_q[:, p])
    )

    print("Mean replay error:", replay_error)

    assert replay_error < 1e-4, (
        "Historical mean baseline mismatch"
    )

    p2 = align_columns(raw, mean_raw)

    mask = base_mask[p][p2].copy()

    assert mask.sum() == 160

    # Reconstruct the unchanged Hybrid reference
    # and freeze posterior column alignment.

    order = align_columns(hr, raw)

    qh = 2 * hr - raw[:, order]

    assert qh.min() >= -1e-5, (
        "Cannot reconstruct fixed HR fusion"
    )

    qh = normalize_q(qh)

    hr_check = fuse(raw, qh, order)

    assert np.max(
        np.abs(hr_check - hr)
    ) < 1e-5

    ids = peak["barcode"].astype(str)
    truth = read_labels(ids)

    n = len(ids)

    assert y.shape == (n, D)

    i, j, ref_train, ref_audit = make_reference(seed, n)

    root_raw = raw.argmax(axis=1)
    root_hr = hr.argmax(axis=1)

    root_raw_size = np.bincount(
        root_raw, minlength=K
    )

    root_hr_size = np.bincount(
        root_hr, minlength=K
    )

    raw_min = np.maximum(
        1, np.ceil(0.25 * root_raw_size)
    )

    hr_min = np.maximum(
        1, np.ceil(0.25 * root_hr_size)
    )

    def feasible(q, h):

        a = np.bincount(
            q.argmax(axis=1), minlength=K
        )
        b = np.bincount(
            h.argmax(axis=1), minlength=K
        )

        return (
            np.all(a >= raw_min)
            and np.all(b >= hr_min)
        )

    def record(method, step, q, m, move=None):

        h = fuse(q, qh, order)

        raw_pred = q.argmax(axis=1)
        pred = h.argmax(axis=1)

        dims = m.sum(axis=1)

        row = {
            "seed": seed,
            "method": method,
            "step": step,
            "budget": int(m.sum()),
            "ARI": adjusted_rand_score(truth, pred),
            "RawARI": adjusted_rand_score(truth, raw_pred),
            "NMI": normalized_mutual_info_score(truth, pred),
            "AMI": adjusted_mutual_info_score(truth, pred),
            "Train": relation_score(
                pred, i, j, ref_train
            ),
            "Audit": relation_score(
                pred, i, j, ref_audit
            ),
            "min_dim": int(dims.min()),
            "max_dim": int(dims.max()),
            "mean_dim": float(dims.mean()),
            "spot_dim": float(
                q.mean(axis=0) @ dims
            ),
            "clusters": len(np.unique(pred)),
            "raw_clusters": len(np.unique(raw_pred)),
            "min_size": int(
                np.bincount(pred, minlength=K).min()
            )
        }

        if move is not None:
            row["added_component"] = move[0]
            row["added_direction"] = move[1]
            row["coefficient"] = move[2]

        RECORDS.append(row)

        print(
            method,
            "Budget", row["budget"],
            "ARI", round(row["ARI"], 6),
            "RawARI", round(row["RawARI"], 6),
            "Train", round(row["Train"], 7),
            "Audit", round(row["Audit"], 7),
            flush=True
        )

        if step % 10 == 0:
            np.savez_compressed(
                OUT / f"{method}_{seed}_B{m.sum()}.npz",
                barcode=ids,
                posterior=h,
                raw_posterior=q,
                prediction=pred,
                mask=m,
                dims=dims
            )

    record("PeakBaseline", 0, raw, mask)

    # =====================================
    # 5. Uniform versus adaptive growth
    # =====================================

    for method in ["UniformGrow", "AdaptiveGrow"]:

        q = raw.copy()
        m = mask.copy()

        added = np.zeros(K, dtype=int)

        current = relation_score(
            fuse(q, qh, order).argmax(axis=1),
            i, j, ref_train
        )

        for step in range(1, MAX_ADD + 1):

            nk = q.sum(axis=0)

            mu = (
                q.T @ y
            ) / np.maximum(nk[:, None], EPS)

            gains = (
                0.5 * nk[:, None] * mu ** 2
            )

            gains[m] = -np.inf

            if method == "UniformGrow":

                # Every component gets approximately
                # the same number of additional terms.

                eligible = (~m).any(axis=1)
                if not eligible.any():
                    break
                available = eligible & (
                    added <= added[eligible].min()
                )

                gains[~available] = -np.inf

            candidates = np.argsort(
                gains.ravel()
            )[::-1][:SCREEN]

            best = None

            for idx in candidates:

                k, j0 = np.unravel_index(
                    idx, (K, D)
                )

                if not np.isfinite(gains[k, j0]):
                    continue

                coef = mu[k, j0]

                trial = add_direction(
                    q, y, k, j0, coef
                )

                h = fuse(trial, qh, order)

                if not feasible(trial, h):
                    continue

                score = relation_score(
                    h.argmax(axis=1),
                    i, j, ref_train
                )

                if best is None or score > best[0]:
                    best = (
                        score, k, j0, coef, trial
                    )

            if best is None:
                print(method, "No feasible candidate")
                break

            score, k, j0, coef, q = best

            # Fixed-budget frontier:
            # Record the best feasible addition even
            # when reference improvement is negative.

            m[k, j0] = True
            added[k] += 1

            print(
                "ADD",
                k,
                j0,
                "DeltaTrain",
                round(score - current, 8),
                flush=True
            )

            current = score

            record(
                method, step, q, m,
                move=(k, j0, coef)
            )

        print(method, "Final dimensions:", m.sum(axis=1))

    COMPLETED.add(seed)


# =========================================
# 6. Reuse the original E45 feature pipeline
# =========================================

class CaptureComplete(Exception):
    pass


def capture(state):

    required = ["seed", "y", "base"]

    missing = [
        k for k in required
        if k not in state
    ]

    assert not missing, (
        "Missing E45 variables", missing
    )

    experiment(
        state["seed"],
        state["y"],
        state["base"]
    )

    if COMPLETED == set(SEEDS):
        raise CaptureComplete


def run_original_pipeline():

    source = SOURCE.read_text()

    tree = ast.parse(source)

    hooks = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.target, ast.Name):
            continue

        if node.target.id != "seed":
            continue

        for idx, stmt in enumerate(node.body):

            if not isinstance(stmt, ast.Assign):
                continue

            names = [
                t.id
                for t in stmt.targets
                if isinstance(t, ast.Name)
            ]

            if "base" not in names:
                continue

            expression = ast.unparse(stmt.value)

            if "fit" not in expression:
                continue

            hooks.append((node, idx))

    assert len(hooks) == 1, (
        "Cannot uniquely locate E45 mean-model fit.",
        "Inspect E45 source before changing the hook.",
        len(hooks)
    )

    loop, idx = hooks[0]

    # Retain original feature construction and
    # original CrossBank fit, but skip old search.

    loop.body = loop.body[:idx + 1] + ast.parse(
        "__e67_capture({**globals(), **locals()})\n"
        "continue\n"
    ).body

    ast.fix_missing_locations(tree)

    namespace = {
        "__name__": "__main__",
        "__file__": str(SOURCE),
        "__e67_capture": capture
    }

    sys.path.insert(0, str(ROOT / "scripts"))

    try:
        exec(
            compile(tree, str(SOURCE), "exec"),
            namespace
        )
    except CaptureComplete:
        pass


# =========================================
# 7. Save and summarize
# =========================================

run_original_pipeline()

assert COMPLETED == set(SEEDS), COMPLETED

df = pd.DataFrame(RECORDS)

df.to_csv(
    OUT / "trajectory.csv",
    index=False
)

summary = df.groupby(
    ["method", "budget"]
).agg(
    ARI=("ARI", "mean"),
    ARI_std=("ARI", "std"),
    RawARI=("RawARI", "mean"),
    NMI=("NMI", "mean"),
    Train=("Train", "mean"),
    Audit=("Audit", "mean"),
    SpotDim=("spot_dim", "mean"),
    MinSize=("min_size", "min"),
    Runs=("seed", "count")
).reset_index()

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

print("\n===== E68 CAPACITY FRONTIER =====")

print(
    summary[
        summary.budget.isin(
            list(range(160, 321, 10))
        )
    ].round(6).to_string(index=False)
)

print("\n===== E68 REFERENCE-SELECTED STOP =====")

selected = []

for (seed, method), g in df.groupby(
    ["seed", "method"]
):

    if method == "PeakBaseline":
        continue

    root = df[
        (df.seed == seed)
        & (df.method == "PeakBaseline")
    ]

    bank = pd.concat([root, g])

    # Select by reference only, never pathology ARI.
    best = bank.loc[bank.Train.idxmax()].copy()

    best["selection_arm"] = method

    selected.append(best)

selected = pd.DataFrame(selected)

print(
    selected.groupby("selection_arm")[
        ["budget", "ARI", "RawARI", "NMI", "Train", "Audit"]
    ].mean().round(6)
)

selected.to_csv(
    OUT / "reference_selected.csv",
    index=False
)

print("\nFinished:", OUT)
