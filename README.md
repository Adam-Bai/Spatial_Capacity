# SpatialCapacity — complete research archive (BRCA1)

Frozen Full ARI 0.731391; Lite ARI 0.727655. This archive merges the uploaded v1 code/tables and extended ablation package. The two frozen main implementations are byte-identical. Original E-number source files remain intact in `core/legacy_source/`.

## Contents

- `core/`: original main algorithm, scGPT extractor, E88/E89/E86 experiments, 11 original tables, configuration, 144 legacy Python files.
- `SpatialCapacity_ablation/`: A–H extended ablation code and original launcher.
- `extended_results_from_log/`: 144 unique reported conditions, including incomplete runs, eight panel tables, complete-target-budget frontier, and the original repeated console output. These CSVs are derived from displayed six-decimal results, not the original precise CSVs. No missing metrics were imputed.
- `collect_ubuntu.py`: collects the original E86–E89 and extended suite results. It checks required files and the frozen replay, then writes a compact code/table archive and (by default) an all-results archive including NPZs, per-arm results, predictions, posterior arrays, and plotting foundations. It does not retrain, overwrite inputs, or delete files.

## Ubuntu packaging (no training)

Extract this archive anywhere on Ubuntu and run from the extracted directory:

```bash
python collect_ubuntu.py --root /home/dell/jiaxing/bby/GSE213688
```

Use `--compact-only` to leave large results on Ubuntu and create only the code/tables archive. Optional `--with-inputs` includes BRCA1 counts/spatial files and cached scGPT embeddings in the full archive; pretrained model weights are excluded. `--out` changes the archive destination (default: original project's `publication/`).

The generated `verified_ubuntu_tables/` contains original full-precision CSVs. Use those instead of the console-derived tables when available. Raw data and model checkpoints are not included in the compact download. Original experiment scripts may still depend on the original Ubuntu project paths and environment. In a full archive, E87/E88 output data is included under `core/plot_data/` as needed by the copied experiment scripts; configuration paths for counts and embeddings still point to the original project. The extended launcher accepts `SPATIAL_ROOT`, `E87_REFERENCE`, and `SPATIAL_ALGORITHM` overrides. E86 retains legacy dependencies. This is a research archive, not a portable preinstalled environment.

## Evidence boundaries

The external published-baseline ledger is pending verification, and no external runtime results are fabricated. Full-count and molecular-split protocols are separate. Invalid/incomplete runs remain visible. Repeated randomized controls are summarized by seed, not treated as biological replicates. Fixed-scGPT RNA thinning is not a complete lower-depth sequencing benchmark. The main model is unchanged. Do not silently tune the frozen model based on the sensitivity sweep.
