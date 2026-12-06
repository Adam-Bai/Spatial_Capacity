from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/E03_biological")
OUT = Path("results/E03_allocation")

OUT.mkdir(parents=True, exist_ok=True)

source = ROOT / "M2_20261125_152536"

df = pd.read_csv(
    source / "biological_task_losses.csv"
)

rng = np.random.default_rng(2026)

# Low, fixed, high
CONFIGS = [
    (8, 16, 32),
    (16, 32, 64),
    (32, 64, 128),
    (64, 128, 256)
]

records = []
regional_records = []
node_records = []

for (method, task), sub in df.groupby(
    ["method", "task"]
):

    meta = sub[
        ["barcode", "label", "umi", "valid_label"]
    ].drop_duplicates("barcode").set_index("barcode")

    # Average across seeds for exploratory analysis
    loss = sub.groupby(
        ["barcode", "dimension"]
    ).loss.mean().unstack()

    base = sub.groupby(
        "barcode"
    ).baseline.mean().reindex(loss.index)

    meta = meta.reindex(loss.index)

    N = len(loss)

    for low, fixed, high in CONFIGS:

        L0 = loss[low].to_numpy()
        LF = loss[fixed].to_numpy()
        L1 = loss[high].to_numpy()

        # Gain from allocating extra dimensions
        gain = L0 - L1

        n_high = round(
            N * (fixed - low) / (high - low)
        )

        budget = (
            N * low + n_high * (high - low)
        )

        fixed_loss = LF.mean()

        masks = {}

        # Fixed dimension
        masks["fixed"] = None

        # UMI-driven allocation
        umi_idx = np.argsort(
            -meta.umi.to_numpy()
        )[:n_high]

        umi_mask = np.zeros(N, dtype=bool)
        umi_mask[umi_idx] = True

        masks["umi"] = umi_mask

        # Oracle allocation:
        # Uses observed losses, NOT deployable
        oracle_idx = np.argsort(
            -gain
        )[:n_high]

        oracle_mask = np.zeros(N, dtype=bool)
        oracle_mask[oracle_idx] = True

        masks["oracle"] = oracle_mask

        # Random allocation distribution
        random_losses = []

        for _ in range(100):

            idx = rng.choice(
                N, n_high, replace=False
            )

            mask = np.zeros(N, dtype=bool)
            mask[idx] = True

            L = np.where(mask, L1, L0)

            random_losses.append(L.mean())

        records.append({
            "method": method,
            "task": task,
            "fixed_dimension": fixed,
            "policy": "random",
            "mean_dimension": budget / N,
            "loss": np.mean(random_losses),
            "loss_p05": np.quantile(
                random_losses, 0.05
            ),
            "loss_p95": np.quantile(
                random_losses, 0.95
            ),
            "relative_improvement":
                1 - np.mean(random_losses) / fixed_loss
        })

        for policy, mask in masks.items():

            if policy == "fixed":

                L = LF
                dims = np.full(N, fixed)

            else:

                L = np.where(mask, L1, L0)
                dims = np.where(mask, high, low)

            records.append({
                "method": method,
                "task": task,
                "fixed_dimension": fixed,
                "policy": policy,
                "mean_dimension": dims.mean(),
                "loss": L.mean(),
                "relative_improvement":
                    1 - L.mean() / fixed_loss,
                "skill":
                    1 - L.mean() /
                    max(base.mean(), 1e-8)
            })

            if policy == "oracle":

                node_records.append(pd.DataFrame({
                    "barcode": loss.index,
                    "method": method,
                    "task": task,
                    "budget_dimension": fixed,
                    "allocated_dimension": dims,
                    "marginal_gain": gain,
                    "label": meta.label.to_numpy(),
                    "umi": meta.umi.to_numpy()
                }))

            for label in meta.loc[
                meta.valid_label, "label"
            ].unique():

                sel = (
                    meta.label.eq(label)
                    & meta.valid_label
                ).to_numpy()

                regional_records.append({
                    "method": method,
                    "task": task,
                    "fixed_dimension": fixed,
                    "policy": policy,
                    "label": label,
                    "mean_dimension": dims[sel].mean(),
                    "loss": L[sel].mean(),
                    "relative_improvement":
                        1 - L[sel].mean() /
                        max(LF[sel].mean(), 1e-8)
                })

        print(
            method, task,
            f"budget={fixed}",
            f"positive_gain={(gain > 0).mean():.3f}"
        )

summary = pd.DataFrame(records)

summary.to_csv(
    OUT / "allocation_summary.csv",
    index=False
)

pd.DataFrame(regional_records).to_csv(
    OUT / "regional_allocation.csv",
    index=False
)

pd.concat(node_records).to_csv(
    OUT / "oracle_dimension_map.csv",
    index=False
)

print("\n===== RELATIVE IMPROVEMENT =====")

print(summary.pivot(
    index=["method", "task", "fixed_dimension"],
    columns="policy",
    values="relative_improvement"
).round(4).to_string())

print("\n===== MEAN DIMENSION =====")

print(summary.pivot(
    index=["method", "task", "fixed_dimension"],
    columns="policy",
    values="mean_dimension"
).round(4).to_string())
