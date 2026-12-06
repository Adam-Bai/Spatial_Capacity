# SpatialCapacity v1 — extended ablation

Frozen BRCA1 complete-count algorithm, reference result 0.731391 (3 seeds). The included `frozen_spatialcapacity.py` is copied unchanged from the user's uploaded archive. The new runner uses saved upstream E87 states as conditional intervention anchors for C/D/E/F/G, with exact downstream replay, not as fresh end-to-end timing measurements. A/B and selected H controls refit feature/encoder and bank stages. No annotations select a model. No new BRCA1 results are included; `existing_tables/` is copied verbatim from the user's earlier archive.

## Ubuntu

Extract into project root, then:

```bash
cd /home/dell/jiaxing/bby/GSE213688
bash SpatialCapacity_ablation/run_ablation.sh --smoke --seeds 42
bash SpatialCapacity_ablation/run_ablation.sh --groups C D F --repeats 10 --out results/extended_ablation/capacity_core
bash SpatialCapacity_ablation/run_ablation.sh --groups A B E G H --repeats 10 --out results/extended_ablation/mechanism
```

Or run everything in one directory: `bash SpatialCapacity_ablation/run_ablation.sh --repeats 10 --out results/extended_ablation/full_suite`. Resume by repeating the identical command with `--resume`. Failed arms are retried; completed and incomplete arms are retained. If you need to change seeds, groups, repeats, use a new output directory. Default original seed list is 42,123,2026. Reference and algorithm paths can be overridden using `E87_REFERENCE` and `SPATIAL_ALGORITHM`.

## Output

- `Table_All_Ablations.csv`: grouped main table; `Table_A_*` to `Table_H_*`: panel tables; `Table_F_Capacity_Frontier.csv` compares at identical requested budgets; `Table_Pareto_Valid.csv`: complete frontier only.
- `per_run.csv`, `per_seed.csv`, `incomplete_and_failed.csv`, `Table_CompleteCases_Exploratory.csv`: retain all failures, per-seed random replicate averages, and complete-only exploratory estimates. `ValidComparison` means all attempted runs reached the intended capacity/rank and K; it does not prove equal computation across configurations. Incomplete numeric results are retained, not imputed. When a whole stage cannot be constructed, the driver stops with a traceback and preserves completed results.
- `Table_SmallComponent_Audit.csv`: final small-cluster sizes and pathology composition, not a pathology-informed selection step.
- `arms/.../prediction.npz`, `components.csv`, `initial_capacity.npz`, `growth_*.csv`: plot-ready states. `plot_data/bank_selection_*.csv`: original 16 candidate consensus scores. Class identifiers are latent and are not interchangeable across seeds; `hr_to_raw` aligns the final HR prediction and mean mask within a run. `SpotDim` uses pre-correction posterior.
- `Seconds` is per-arm elapsed time, often excludes shared preparation. Not a comparable end-to-end speed measurement. D candidate-count sweep varies candidate-bank width with reference width 16 fixed; shared bank construction is timed separately. Frontier snapshots have no independent runtime measurement. Existing efficiency table is the appropriate CPU comparison.

## Limits

The actual BRCA1 runs must be executed on Ubuntu. Syntax checked and synthetic 20-class/600-spot pipeline test verified covariance, growth trajectory and terminal correction. H thinning intentionally keeps the old scGPT embedding fixed: measures only the count/HVG branch; a true lower-depth cold-start benchmark must re-extract scGPT from perturbed counts. Cross-patient/dataset validation remains separate; no claim of full protocol transfer. External baselines remain pending, and the existing external ledger is not filled with unverified numbers. D uses a shared fixed later reference bank to isolate mean capacity selection; it is not a full end-to-end benchmark of smaller expert banks. G perturbations operate only on the final graph. No new scientific claims are implied by the test code.
