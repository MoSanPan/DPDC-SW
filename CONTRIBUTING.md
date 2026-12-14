# Contributing

1. Keep each change focused and explain any effect on the privacy model, adjacency relation, or public output.
2. Add a test for behavior changes. For connectivity updates, check that the partition matches full recomputation.
3. Install the test dependencies with `python -m pip install -e ".[experiments]"` and run `python -m pytest -q tests` from the repository root.
4. For changes to a benchmark, describe the parameters and evaluation range and explain any changes to the saved aggregate results.

Keep personal records, raw check-ins, local paths, caches, environments, and generated figures out of commits. Store local reruns in a separate directory under `results/`.
