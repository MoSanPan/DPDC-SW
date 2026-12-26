# DPDC-SW

DPDC-SW tracks density-based clusters in two-dimensional streams over sliding windows. It privatizes a grid histogram once per fixed time interval and reuses that histogram until its batch expires. A hysteresis rule stabilizes core membership. An expiration-aware dynamic forest (EADF) updates connectivity, and the overlap graph between consecutive core partitions identifies changes in the clusters.

## Install

Use Python 3.10 or later. Run the commands from the repository root.

```bash
git clone https://github.com/MoSanPan/DPDC-SW.git
cd DPDC-SW
python -m pip install -e .
python -m examples.minimal_stream
python -m examples.csv_stream --input dataset/synthetic.csv
```

The core package uses NumPy and SciPy. Install the additional dependencies for the experiments, tests, and plots with `python -m pip install -e ".[experiments]"`.

## Process a stream

```python
from dpdc_sw import DPDCConfig, DPDCSW, release_to_dict
from examples.minimal_stream import generated_stream

config = DPDCConfig(
    x_min=0, x_max=10, y_min=0, y_max=10,
    grid_size=16, radius=1.0, min_pts=20,
    window_size=4, epsilon=2.0, confidence_z=0.35, seed=42,
)
model = DPDCSW(config)
for timestamp, points in generated_stream():
    result = model.step(timestamp, points)
    print(release_to_dict(model, result))
```

Call `step` once per public interval, including empty intervals. Each point is an `(x, y)` pair. The example uses small demonstration parameters. See [input preparation](dataset/README.md) for the benchmark data.

- `release_to_dict` returns exactly `time`, `clusters`, and `events`. Each cluster includes its core cells and assigned border cells. Positions in the cluster list are local to each snapshot.
- Event records contain `time`, `type`, `before`, and `after`. The two support lists contain core components from the preceding and current snapshots. Regions and event supports both use zero-based `[x, y]` grid indices. The serializer reads events already computed by `step`.
- For local diagnostics, `result_to_dict` retains the legacy core-only schema, integer event cell indices, and topology certificates. The stream examples use `release_to_dict`.
- `connectivity_backend="dynamic"` selects EADF. `"rebuild"` recomputes components, and `"hybrid"` can switch to a rebuild on large changes. Set `verify_dynamic_forest=True` for a comparison against a full traversal after each update.
- EADF peels deleted leaves, interleaves searches from cut endpoints, and probes public neighbors for replacement edges. It evaluates projected exit times on demand. Expiration scores choose among valid edges, so they can change the forest while preserving its connected components.
- Event extraction filters weak overlap edges before deciding one-to-one shrinkage. Event evaluation is separate. For births it compares successor regions, and for deaths it compares predecessor regions. See [evaluation details](results/README.md).

## Reproduce the figures

The [aggregate results](results/) are sufficient to render the four experimental figures without obtaining the original check-ins.

```bash
python -m pip install -e ".[experiments]"
python -m experiments.plot_figures
```

The command writes four PDFs and selected LaTeX table rows to `figures/`. The privacy, window, and event plots compare methods. The connectivity plot contains only the full method and its two connectivity ablations.

## Test and rerun

```bash
python -m pytest -q tests
python -m experiments.run_experiments --synthetic-only --smoke --workers 1
```

The short synthetic run checks the experiment pipeline. For a full rerun, first follow the [Foursquare data instructions](dataset/README.md). Use an empty output directory to keep results from different runs separate.

```bash
python -m experiments.run_experiments --seeds 10 --workers 4 --out-dir results/rerun
python -m experiments.plot_figures --res-dir results/rerun --fig-dir figures/rerun
```

Both runners use the same ten fixed seeds by default for every randomized configuration, including every grid resolution and batch duration. Use `--seeds N` to select the first N seeds (1 to 10). The `--smoke` option overrides this with one seed and shorter streams. Each runner checks for missing or duplicate runs before aggregating results.

To repeat just the five-resolution connectivity sweep with numerical libraries limited to one thread, run the following commands.

```bash
python -m experiments.run_grid5
python -m experiments.plot_figures --grid-dir results/rerun-grid5 --fig-dir figures/grid-rerun
```

The full grid sweep produces 300 runs (two cities, five resolutions, three backends, ten seeds) and 30 summary rows. The [measurement notes](results/README.md) explain the peak-memory replays and the noiseless reference.

The full benchmark includes point-level DBSCAN and may require substantial memory. Use fewer workers on memory-constrained machines. Runtime and memory depend on the machine and software environment.

## Privacy model and scope

The model assumes a trusted curator and public spatial bounds, grid geometry, fixed time intervals, and clustering parameters. Under add/remove adjacency, one location event changes one batch histogram with sensitivity 1. Replacement within a batch has sensitivity 2. Reusing the noisy synopsis across windows is post-processing. This guarantee applies to individual events. A single person's trajectory can contain many events.

The implementation is for research. The examples, benchmark, and configuration defaults use deterministic seeds for repeatable measurements. Public or reused seeds must not be used for private releases. Keep raw inputs, random state, and internal diagnostics private. The evaluation runner also uses non-private reference labels and provides no private release interface for those labels.

## License

The code is available under the [MIT License](LICENSE). Third-party data remain subject to the providers' terms.
