# Contributing

Contributions that improve correctness, documentation, tests, or the core
DPDC-SW implementation are welcome.

1. Create a focused branch.
2. Keep real datasets, generated results, and paper artifacts outside this repository.
   Small synthetic examples and data preparation instructions belong in dataset/.
3. Add or update a test for every behavioral change.
4. Run `python -m unittest discover -s tests -v` before opening a pull request.
5. Describe any change to the privacy model, adjacency relation, or released
   output explicitly in the pull request.

Please do not commit private trajectory data, credentials, local absolute
paths, generated experiment results, or environment directories.
