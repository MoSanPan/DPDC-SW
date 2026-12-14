# Experimental results

The CSV files summarize runs on Synthetic, NYC, and TKY. Use `python -m experiments.plot_figures` at the repository root to generate the four experimental plots and selected LaTeX rows. No raw records are required for this step.

| File | Measurement |
| --- | --- |
| [exp1_privacy_summary.csv](exp1_privacy_summary.csv) | Clustering, event F1, and runtime across privacy budgets |
| [exp2_window_summary.csv](exp2_window_summary.csv) | Window sizes 4, 8, 12, 16, and 20, evaluated from the twentieth batch onward |
| [exp3a_ablation_summary.csv](exp3a_ablation_summary.csv) | Histogram reuse, hysteresis, and connectivity ablations |
| [exp3b_hysteresis_summary.csv](exp3b_hysteresis_summary.csv) | Hysteresis parameter sweep |
| [exp4_event_breakdown_summary.csv](exp4_event_breakdown_summary.csv) | Event types and overall tracking against the noiseless grid |
| [exp5a_eadf_grid_summary.csv](exp5a_eadf_grid_summary.csv) | Connectivity time, replacement links, and probes at five grid resolutions |
| [exp5b_batch_scaling_summary.csv](exp5b_batch_scaling_summary.csv) | Release cost for 12-, 24-, and 48-hour batches |
| [exp6_event_thresholds_summary.csv](exp6_event_thresholds_summary.csv) | Event extraction over 16 support and overlap threshold pairs |

The three `*_wilcoxon.csv` files contain paired, two-sided signed-rank comparisons. Columns ending in `_mean`, `_std` and `_count` give the mean, sample standard deviation, and number of available observations. Deterministic references may have a single observation. The runner uses ten seeds by default, five for the batch-duration experiment and five for the grid sweep except for three at grid side 160.

## Interpreting the measurements

- The main configuration uses a window of 8 batches, privacy budget 1, hysteresis multiplier 0.35, margin cap 0.40, minimum event support 16 cells, and overlap threshold 0.05. The grid timing sweep uses budget 2.
- `NP-DPDC` is the noiseless reference. `MOSAIC` identifies our implementation of Mosaic. It takes point-level DBSCAN labels as input. Its noise calibration treats those labels as fixed and does not account for computing the labels from raw points.
- ARI and AMI with the suffix `db` refer to non-private point-level DBSCAN. Event scores use the noiseless grid. For comparison methods that return point labels, the evaluation maps each non-noise cluster onto occupied grid cells.
- Candidate events must have the same type, differ by at most two release steps, and have a similarity of at least 0.30. Births use Jaccard similarity on successor regions. Deaths use predecessor regions. Other event types average the two similarities. The matcher selects pairs greedily in descending similarity order and prefers smaller time differences on ties. Each event can match once.
- Delay columns measure absolute timing error in steps among matched events. Runs with no matches have missing timing errors. Overall event scores include false positives for types without reference events.
- Runtime is in milliseconds. Memory columns with `mb` in their names use MiB. The main peak covers model construction through the first 12 full windows of the first seed. The separate connectivity replay excludes the public grid and expiration scoring.

The overall event F1 scores for TKY at budget 1 are 0.660 for DPDC-SW and 0.230 for DP-DBSCAN-Reuse. Neither method matched the single reference death. The single observation limits conclusions about that event type.
