# DPDC-SW

DPDC-SW is an implementation of **Differentially Private Density-Based
Clustering over Sliding Windows**. It continually releases grid-based cluster
snapshots from a two-dimensional stream under event-level differential
privacy.

This repository provides the algorithm, a small synthetic CSV example, and
instructions for preparing input streams. Full experimental datasets,
baselines, parameter-search scripts, and paper results are not bundled.
The examples demonstrate the interface; they do not reproduce the paper's results.

## Method overview

For every timestamp, DPDC-SW:

1. maps the arriving points to a public fixed-grid histogram;
2. perturbs that batch histogram once with the Laplace mechanism;
3. reuses retained private batch synopses to update the current window;
4. updates private core-cell states with a hysteresis rule;
5. maintains exact core-graph connectivity with an expiration-aware dynamic
   forest (EADF); and
6. releases private cluster regions and evolution events by post-processing.

The privacy model assumes event-level adjacency: neighboring streams differ by
one point in one arrival batch. Each point is privatized once, and later reuse
of its fixed private synopsis is post-processing. With add/remove adjacency,
the histogram sensitivity is 1; with replacement adjacency, it is 2.

## Repository layout

```text
DPDC-SW/
├── dataset/
│   ├── README.md          # Input format and data preparation
│   └── synthetic.csv      # Tiny synthetic interface example
├── method/
│   └── dpdc_sw/
│       ├── config.py          # Public parameters and validation
│       ├── model.py           # Private synopsis, hysteresis, releases, events
│       ├── dynamic_forest.py  # EADF connectivity maintenance
│       └── serialization.py   # Public release serialization
├── examples/
│   ├── minimal_stream.py  # Generated stream
│   └── csv_stream.py      # CSV input
├── tests/
│   └── test_core.py
├── LICENSE
└── pyproject.toml
```

## Installation

DPDC-SW requires Python 3.10 or later.

```bash
git clone https://github.com/MoSanPan/DPDC-SW.git
cd DPDC-SW
python -m pip install -e .
```

## Quick start

```python
from dpdc_sw import DPDCConfig, DPDCSW, result_to_dict

config = DPDCConfig(
    x_min=0.0,
    x_max=10.0,
    y_min=0.0,
    y_max=10.0,
    grid_size=16,
    radius=1.0,
    min_pts=12.0,
    window_size=4,
    epsilon=2.0,
    seed=42,
)

model = DPDCSW(config)
for timestamp, batch in stream:
    result = model.step(timestamp, batch)
    public_release = result_to_dict(model, result)
```

Each `batch` is a sequence of `(x, y)` pairs. `result_to_dict` returns only the
timestamp, private grid regions, evolution events, and optional topology
certificates. It does not expose raw coordinates, point identifiers, the noisy
histogram, or internal dynamic-forest state.

Run the included demonstration with:

```bash
python -m examples.minimal_stream
```

Or run the included CSV example from the repository root:

```bash
python -m examples.csv_stream --input dataset/synthetic.csv
```

See [dataset/README.md](dataset/README.md) for the input contract.
The import name remains `dpdc_sw`; install the package before running examples.

## Configuration notes

- Spatial bounds, grid resolution, radius, and density threshold are public
  parameters and must be fixed independently of private evaluation data.
- Negative Laplace measurements are retained by default. Clipping every batch
  to zero introduces positive bias over empty cells.
- `connectivity_backend="dynamic"` enables EADF. `"rebuild"` is provided for
  correctness checks, and `"hybrid"` can rebuild when the changed-core ratio
  exceeds `dynamic_rebuild_ratio`.
- `verify_dynamic_forest=True` checks every maintained component partition
  against a full graph traversal. This is useful for testing but adds runtime.
- Optional topology certificates are disabled by default because they require
  additional full-graph traversals.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover one-time synopsis reuse and expiration, privacy accounting,
dynamic-forest equivalence to full reconstruction, deterministic seeding, and
the public serialization boundary.

## Scope

The current implementation supports two-dimensional streams and a public
fixed grid. The EADF backend is a correctness-first Python implementation; its
expiration scores select among graph-valid replacement edges but never alter
the connected-component partition.

## License

Released under the MIT License. See [LICENSE](LICENSE).
