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
| [repetition_audit.csv](repetition_audit.csv) | Distinct seeds, reference repetitions, peak measurements and summary counts by experiment |

The repetition audit checks the underlying measurements for each group. The event breakdown groups the same releases by event type, so its rows share trials with the privacy sweep. The grid and batch sweeps each contain 30 groups with ten seeds per group.

Each DPDC model update now extracts events once. The benchmark uses these events directly and scores only transitions within the evaluation interval. It includes clustering, label and region conversion, and event extraction in the release time. Input preparation, I/O, serialization and scoring are outside the timer. Mosaic includes the point-level DBSCAN cost measured once for each window and shared across seeds.

We reran the affected timing measurements for ten trials per setting across the privacy (45 settings), window (45), ablation (45), hysteresis (36) and batch-duration (12) sweeps. These 1,830 full-stream replays used four workers with one numerical thread each. Each run contributes its mean and 95th percentile across evaluated windows, plus the mean connectivity time. We aggregate the run-level measurements across seeds. The three paired test files use the updated timings.

The original quality scores, separate peak-memory measurements, external method timings and dedicated grid sweep are retained. For 24-hour batches, 50 records originally came from matching privacy or ablation runs. We timed each affected batch setting separately, including the 24-hour setting. Timings from different sessions can vary with system load.

The three `*_wilcoxon.csv` files contain paired, two-sided signed-rank comparisons. Columns ending in `_mean`, `_std` and `_count` give the mean, sample standard deviation, and number of available observations. The full benchmark uses the same ten fixed seeds for each randomized configuration, including all five grid resolutions and all three batch durations. A conditional metric such as delay can have fewer valid observations when no events match.

`NP-DPDC` has one deterministic quality observation per configuration. The privacy and window sweeps repeat its runtime measurements ten times. The privacy sweep also measures peak memory on each run. Reruns write the individual measurements to `exp1_nonprivate_timing_raw.csv` and `exp2_nonprivate_timing_raw.csv`. The first observation also appears in the respective main raw file and is counted only once in the summary.

## Interpreting the measurements

- The main configuration uses a window of 8 batches, privacy budget 1, hysteresis multiplier 0.35, margin cap 0.40, minimum event support 16 cells, and overlap threshold 0.05. The grid timing sweep uses budget 2.
- `NP-DPDC` is the noiseless reference. `MOSAIC` identifies our implementation of Mosaic. It takes point-level DBSCAN labels as input. Its noise calibration treats those labels as fixed and does not account for computing the labels from raw points.
- ARI and AMI with the suffix `db` refer to non-private point-level DBSCAN. Event scores use the noiseless grid. For comparison methods that return point labels, the evaluation maps each non-noise cluster onto occupied grid cells.
- Candidate events must have the same type, differ by at most two release steps, and have a similarity of at least 0.30. Births use Jaccard similarity on successor regions. Deaths use predecessor regions. Other event types average the two similarities. The matcher selects pairs greedily in descending similarity order and prefers smaller time differences on ties. Each event can match once.
- Delay columns measure absolute timing error in steps among matched events. Runs with no matches have missing timing errors. Overall event scores include false positives for types without reference events.
- Runtime is in milliseconds. Memory columns with `mb` in their names use MiB. For every seed, the main memory replay covers model construction through the first 12 full windows. The privacy and ablation sweeps measure this peak at budget 1, and the batch sweep measures it at every duration. The separate connectivity replay uses each seed's active cores and excludes the public grid and expiration scoring. Reported memory means average the individual peaks.

The overall event F1 scores for TKY at budget 1 are 0.660 for DPDC-SW and 0.230 for DP-DBSCAN-Reuse. Neither method matched the single reference death. The single observation limits conclusions about that event type.
