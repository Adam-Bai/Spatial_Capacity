# SpatialCapacity

Domain-specific discriminative capacity
for spatial transcriptomics.

## Frozen model

- SpatialCapacity-Full: ARI 0.731391
- SpatialCapacity-Lite: ARI 0.727655
- BRCA1, 3798 spots, K=20
- Seeds: 42, 123, 2026

## Architecture

1. Multiscale RNA encoder
2. Molecular reference encoder
3. Shared covariance whitening
4. Domain-specific capacity allocation
5. Reference-guided capacity ensemble
6. Relational covariance selection
7. Balanced capacity expansion
8. Aligned posterior fusion
9. Spatial relation optimization

## Directories

algorithm:
    Frozen full-count implementation.

experiments:
    Full-count ablation, efficiency profiling,
    and molecular-split mechanism analysis.

tables:
    Publication-ready experimental summaries.
    External baseline ledger is not a final
    validated literature comparison.

plot_data:
    Predictions, model states, capacity
    distributions, and optimization trajectories.
    Retained locally on Ubuntu.

legacy_source:
    Original E-number scripts preserved for
    historical reproducibility.

## Running the full model

Use algorithm/spatialcapacity.py with --data,
--scgpt, --k, and --label-column arguments.

Original input locations are in
config/manifest.json.

## Evaluation protocols

Full-count results and molecular-split results
must not be combined as one benchmark.

Runtime measurements reuse scGPT embeddings.
They exclude original scGPT inference.

Mean-coordinate counts measure discriminative
support, not total model parameter count.

Incomplete ablations must retain their
completion and ValidComparison flags.

Capacity and final HR labels use an explicit
column alignment.

Molecular evidence audit retains dependencies
on the original scripts and should be executed
from the original research workspace.

## Release policy

Original experimental files are preserved.
Raw data, pretrained weights and plot_data
are excluded from the compact release archive.
